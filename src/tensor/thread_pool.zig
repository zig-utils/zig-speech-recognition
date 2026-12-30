//! Persistent, zero-idle-CPU work-stealing thread pool for ASR compute kernels
//! (quantized GEMM/GEMV, Flash-Attention heads, LayerNorm, Log-Mel frames).
//! Eliminates hundreds of OS `std.Thread.spawn` / `join` syscalls per second!
const std = @import("std");
const builtin = @import("builtin");

pub const MaxWorkers: usize = 8;

/// Returns true iff spawning background Zig threads is safe in the current process.
/// On Linux without libc, `std.Thread.spawn` uses raw `clone()` backed by Zig's `_start` TLS
/// descriptor (`std.os.linux.tls.area_desc`, which is `undefined` in Debug / `0` in Release when
/// a C/Bun/Python host loads a static or shared library). Only spawn raw Linux threads in `.Exe`
/// outputs or libc-linked binaries.
pub inline fn canSpawnThreads() bool {
    if (comptime builtin.os.tag == .linux and !builtin.link_libc and builtin.output_mode != .Exe) {
        return false;
    }
    return true;
}

pub const WorkFn = *const fn (ctx: *anyopaque, item_idx: usize) void;

const Pool = struct {
    mutex: std.Io.Mutex = .init,
    cond_work: std.Io.Condition = .init,
    cond_done: std.Io.Condition = .init,

    started: bool = false,
    n_workers: usize = 0, // background workers (main thread also participates!)
    threads: [MaxWorkers - 1]?std.Thread = @splat(null),

    // Lock-free atomic hot-path dispatch state:
    // `dispatch_state` packs `(generation << 8) | active_bg` into ONE atomic u64 so any
    // worker observing generation `G` atomically observes `G`'s exact `active_bg` (making
    // cross-generation active_bg races impossible!). All parking/wakeup pairs use `.seq_cst`
    // Dekker ordering to guarantee zero lost wakeups on weakly-ordered ARM64 CPUs!
    dispatch_state: std.atomic.Value(u64) = .init(0),
    remaining_atomic: std.atomic.Value(usize) = .init(0),
    parked_workers: std.atomic.Value(usize) = .init(0),
    main_waiting: std.atomic.Value(u32) = .init(0),

    work_fn: ?WorkFn = null,
    work_ctx: ?*anyopaque = null,
    total_items: usize = 0,
    chunk_size: usize = 1,
    next_item: std.atomic.Value(usize) = .init(0),

    const WorkerSpinIters: usize = 256;
    const MainSpinIters: usize = 512;

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    fn ensureStarted(self: *Pool, desired_total: usize) void {
        const want_bg = @min(@max(desired_total, 1), MaxWorkers) - 1;
        if (self.n_workers >= want_bg) return;

        self.mutex.lockUncancelable(io());
        defer self.mutex.unlock(io());

        while (self.n_workers < want_bg) {
            if (builtin.is_test and self.n_workers + 1 >= test_capacity) {
                _ = shortfalls.fetchAdd(1, .monotonic);
                break;
            }
            const idx = self.n_workers;
            const cur_gen = self.dispatch_state.load(.seq_cst) >> 8;
            if (std.Thread.spawn(.{}, workerLoop, .{ self, idx, cur_gen })) |th| {
                self.threads[idx] = th;
                self.n_workers += 1;
                capacity.store(self.n_workers + 1, .monotonic);
                self.started = true;
            } else |_| {
                _ = shortfalls.fetchAdd(1, .monotonic);
                break;
            }
        }
    }

    fn workerLoop(self: *Pool, worker_id: usize, initial_gen: u64) void {
        const i = io();
        var seen_gen: u64 = initial_gen;

        while (true) {
            // Fast short spin for back-to-back inference barriers (zero kernel syscalls!)
            var cur_state = self.dispatch_state.load(.seq_cst);
            if ((cur_state >> 8) == seen_gen) {
                var spins: usize = 0;
                while (spins < WorkerSpinIters) : (spins += 1) {
                    std.atomic.spinLoopHint();
                    cur_state = self.dispatch_state.load(.acquire);
                    if ((cur_state >> 8) != seen_gen) break;
                }
            }
            // Park cleanly on condvar if idle (0% CPU when not transcribing, .seq_cst Dekker-safe!)
            if ((cur_state >> 8) == seen_gen) {
                self.mutex.lockUncancelable(i);
                _ = self.parked_workers.fetchAdd(1, .seq_cst);
                while (true) {
                    cur_state = self.dispatch_state.load(.seq_cst);
                    if ((cur_state >> 8) != seen_gen) break;
                    self.cond_work.waitUncancelable(i, &self.mutex);
                }
                _ = self.parked_workers.fetchSub(1, .seq_cst);
                self.mutex.unlock(i);
            }
            seen_gen = cur_state >> 8;
            const batch_active_bg: usize = @intCast(cur_state & 0xFF);

            // Only the first `batch_active_bg` workers participate in this exact generation!
            if (worker_id >= batch_active_bg) continue;

            const f = self.work_fn;
            const ctx = self.work_ctx;
            const total = self.total_items;
            const chunk = self.chunk_size;

            if (f) |func| {
                if (ctx) |c| {
                    self.drainItems(func, c, total, chunk);
                }
            }

            // Lock-free .seq_cst Dekker completion decrement; only signal if main actually parked!
            const prev = self.remaining_atomic.fetchSub(1, .seq_cst);
            if (prev == 1 and self.main_waiting.load(.seq_cst) != 0) {
                self.mutex.lockUncancelable(i);
                self.cond_done.signal(i);
                self.mutex.unlock(i);
            }
        }
    }

    /// Single-instruction hardware atomic (`ldadd`/`lock xadd`) work stealer: zero CAS retry storms
    /// under 8+ threads while keeping tail chunks small enough to prevent E-core stragglers!
    inline fn drainItems(self: *Pool, func: WorkFn, ctx: *anyopaque, total: usize, chunk: usize) void {
        var counted = false;
        defer if (counted) {
            _ = working.fetchSub(1, .monotonic);
        };
        in_kernel = true;
        defer in_kernel = false;
        while (true) {
            const start = self.next_item.fetchAdd(chunk, .monotonic);
            if (start >= total) break;
            if (!counted and !measuring) {
                enterWorker();
                counted = true;
            }
            const end = @min(total, start + chunk);
            for (start..end) |idx| func(ctx, idx);
        }
    }
};

var global_pool: Pool = .{};
var working = std.atomic.Value(usize).init(0);
var high_water = std.atomic.Value(usize).init(0);
const Counter = std.atomic.Value(u64);
var test_capacity: usize = MaxWorkers;
var capacity = std.atomic.Value(usize).init(1);
var fallbacks = Counter.init(0);
var shortfalls = Counter.init(0);
var wait_ns = Counter.init(0);
var wakeups = Counter.init(0);
var broadcasts = Counter.init(0);
var direct_handoffs = Counter.init(0);
var queue_peak = Counter.init(0);
var interval_peak = std.atomic.Value(usize).init(0);
pub const Statistics = struct { capacity: usize, reduced_dispatches: u64, spawn_failures: u64, ticket_wait_ns: u64, ticket_wakeups: u64, handoff_broadcasts: u64, directed_handoffs: u64, peak_waiters: u64, peak_workers: usize };
pub fn snapshot() Statistics {
    return .{ .capacity = capacity.load(.monotonic), .reduced_dispatches = fallbacks.load(.monotonic), .spawn_failures = shortfalls.load(.monotonic), .ticket_wait_ns = wait_ns.load(.monotonic), .ticket_wakeups = wakeups.load(.monotonic), .directed_handoffs = direct_handoffs.load(.monotonic), .peak_waiters = queue_peak.load(.monotonic), .handoff_broadcasts = broadcasts.load(.monotonic), .peak_workers = interval_peak.load(.monotonic) };
}
/// Process-wide reporting interval. Lifetime peakWorkers is unaffected.
pub fn takeInterval() Statistics {
    return .{ .capacity = capacity.load(.monotonic), .reduced_dispatches = fallbacks.swap(0, .monotonic), .spawn_failures = shortfalls.swap(0, .monotonic), .ticket_wait_ns = wait_ns.swap(0, .monotonic), .ticket_wakeups = wakeups.swap(0, .monotonic), .directed_handoffs = direct_handoffs.swap(0, .monotonic), .peak_waiters = queue_peak.swap(0, .monotonic), .handoff_broadcasts = broadcasts.swap(0, .monotonic), .peak_workers = interval_peak.swap(working.load(.monotonic), .monotonic) };
}
fn enterWorker() void {
    const active = working.fetchAdd(1, .monotonic) + 1;
    _ = high_water.fetchMax(active, .monotonic);
    _ = interval_peak.fetchMax(active, .monotonic);
}
pub fn peakWorkers() usize {
    return high_water.load(.monotonic);
}
threadlocal var in_kernel = false;
threadlocal var measuring = false;
// Hand the shared pool to independent callers in arrival order. The ticket
// covers one kernel, never a full decode, source read or user callback.
var dispatch_mutex: std.Io.Mutex = .init;
const Waiter = struct {
    ready: std.Io.Condition = .init,
    next: ?*Waiter = null,
};
// Nodes live on blocked callers' stacks. The dispatcher removes each node
// before signalling, under the same mutex its owner reacquires before return.
var first_waiter: ?*Waiter = null;
var last_waiter: ?*Waiter = null;
var test_broadcast = false;
var dispatch_ready: std.Io.Condition = .init;
var issued: u64 = 0;
var serving: u64 = 0;

fn acquire(io: std.Io) void {
    dispatch_mutex.lockUncancelable(io);
    defer dispatch_mutex.unlock(io);
    const mine = issued;
    issued +%= 1;
    if (mine != serving) {
        const start = std.Io.Clock.awake.now(io).nanoseconds;
        _ = queue_peak.fetchMax(mine -% serving, .monotonic);
        var node = Waiter{};
        const legacy = builtin.is_test and test_broadcast;
        if (!legacy) {
            if (last_waiter) |tail| tail.next = &node else first_waiter = &node;
            last_waiter = &node;
        }
        while (mine != serving) {
            if (legacy) dispatch_ready.waitUncancelable(io, &dispatch_mutex) else node.ready.waitUncancelable(io, &dispatch_mutex);
            _ = wakeups.fetchAdd(1, .monotonic);
        }
        _ = wait_ns.fetchAdd(@intCast(@max(0, std.Io.Clock.awake.now(io).nanoseconds - start)), .monotonic);
    }
}
fn release(io: std.Io) void {
    dispatch_mutex.lockUncancelable(io);
    defer dispatch_mutex.unlock(io);
    serving +%= 1;
    if (serving != issued) {
        if (builtin.is_test and test_broadcast) {
            _ = broadcasts.fetchAdd(1, .monotonic);
            dispatch_ready.broadcast(io);
        } else {
            const next = first_waiter.?;
            first_waiter = next.next;
            if (first_waiter == null) last_waiter = null;
            _ = direct_handoffs.fetchAdd(1, .monotonic);
            next.ready.signal(io);
        }
    }
}

/// Execute `func(ctx, idx)` for every `idx` in `0..total_items` across up to `n_threads`
/// threads (reusing the persistent spin-park worker pool; falls back cleanly to inline execution
/// when `n_threads <= 1` or `total_items <= 1` or nested inside a pool worker!).
pub fn parallelFor(
    total_items: usize,
    chunk_size: usize,
    n_threads: usize,
    ctx: *anyopaque,
    func: WorkFn,
) void {
    if (total_items == 0) return;
    const chunks = 1 + (total_items - 1) / @max(chunk_size, 1);
    const clamped_threads = @min(@max(n_threads, 1), MaxWorkers, chunks);
    if (in_kernel or clamped_threads <= 1 or total_items <= 1 or !canSpawnThreads()) {
        const outer = !in_kernel and !measuring;
        if (outer) {
            enterWorker();
            measuring = true;
        }
        defer if (outer) {
            measuring = false;
            _ = working.fetchSub(1, .monotonic);
        };
        for (0..total_items) |i| func(ctx, i);
        return;
    }

    const i = Pool.io();
    acquire(i);
    defer release(i);

    global_pool.ensureStarted(clamped_threads);
    const chunk = @max(chunk_size, 1);
    const active_bg = @min(global_pool.n_workers, clamped_threads - 1, if (builtin.is_test) test_capacity - 1 else MaxWorkers - 1);

    if (active_bg + 1 < clamped_threads) _ = fallbacks.fetchAdd(1, .monotonic);
    global_pool.work_fn = func;
    global_pool.work_ctx = ctx;
    global_pool.total_items = total_items;
    global_pool.chunk_size = chunk;
    global_pool.next_item.store(0, .monotonic);
    global_pool.remaining_atomic.store(active_bg, .seq_cst);

    // Atomically publish `(next_gen << 8) | active_bg` (.seq_cst pairs with worker parked_workers!)
    const next_gen = (global_pool.dispatch_state.load(.monotonic) >> 8) + 1;
    global_pool.dispatch_state.store((next_gen << 8) | @as(u64, active_bg), .seq_cst);

    // Only pay mutex + broadcast syscall if at least one background worker was parked!
    if (global_pool.parked_workers.load(.seq_cst) > 0) {
        global_pool.mutex.lockUncancelable(i);
        global_pool.cond_work.broadcast(i);
        global_pool.mutex.unlock(i);
    }

    // Main thread immediately participates in stealing work!
    global_pool.drainItems(func, ctx, total_items, chunk);

    // Lock-free short spin for active workers to finish, falling back to Dekker-safe cond_done
    if (active_bg > 0) {
        var spins: usize = 0;
        while (global_pool.remaining_atomic.load(.acquire) > 0) {
            if (spins < Pool.MainSpinIters) {
                std.atomic.spinLoopHint();
                spins += 1;
            } else {
                global_pool.mutex.lockUncancelable(i);
                global_pool.main_waiting.store(1, .seq_cst);
                while (global_pool.remaining_atomic.load(.seq_cst) > 0) {
                    global_pool.cond_done.waitUncancelable(i, &global_pool.mutex);
                }
                global_pool.main_waiting.store(0, .seq_cst);
                global_pool.mutex.unlock(i);
                break;
            }
        }
        global_pool.work_fn = null;
        global_pool.work_ctx = null;
    }
}

test "reduced pool completes every item and reports interval capacity" {
    if (!canSpawnThreads()) return error.SkipZigTest;
    // The persistent pool may have grown during an earlier test. Simulate
    // reduced capacity at dispatch as well as at initial creation.
    _ = takeInterval();
    test_capacity = 2;
    defer test_capacity = MaxWorkers;
    var sum = std.atomic.Value(usize).init(0);
    parallelFor(128, 1, 4, &sum, struct {
        fn item(ctx: *anyopaque, _: usize) void {
            const count: *std.atomic.Value(usize) = @ptrCast(@alignCast(ctx));
            _ = count.fetchAdd(1, .monotonic);
        }
    }.item);
    try std.testing.expectEqual(128, sum.load(.monotonic));
    const stats = takeInterval();
    try std.testing.expectEqual(1, stats.reduced_dispatches);
    try std.testing.expect(stats.peak_workers > 0 and stats.peak_workers <= 2);
    try std.testing.expect(stats.capacity >= stats.peak_workers);
    if (stats.capacity <= 2) try std.testing.expect(stats.spawn_failures != 0);
    try std.testing.expectEqual(0, snapshot().reduced_dispatches);
    try std.testing.expectEqual(0, snapshot().peak_workers);
}

test "parallelFor executes every item exactly once across varying thread counts (stress)" {
    const N = 256;
    var out: [N]std.atomic.Value(u32) = undefined;
    const thread_pattern = [_]usize{ 8, 2, 7, 3, 8, 4, 2, 6, 8, 5 };

    for (0..400) |iter| {
        for (&out) |*v| v.* = .init(0);
        const Ctx = struct { arr: *[N]std.atomic.Value(u32) };
        var ctx = Ctx{ .arr = &out };
        const nt = thread_pattern[iter % thread_pattern.len];
        parallelFor(N, 4, nt, @ptrCast(&ctx), struct {
            fn run(raw: *anyopaque, idx: usize) void {
                const c: *Ctx = @ptrCast(@alignCast(raw));
                _ = c.arr[idx].fetchAdd(1, .monotonic);
            }
        }.run);

        for (&out) |*v| {
            try std.testing.expectEqual(@as(u32, 1), v.load(.acquire));
        }
    }
}

test "independent callers share the pool while nested kernels run inline" {
    if (!canSpawnThreads()) return error.SkipZigTest;
    const Caller = struct {
        sum: std.atomic.Value(usize) = .init(0),
        fn item(ctx: *anyopaque, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.sum.fetchAdd(1, .monotonic);
        }
        fn kernel(ctx: *anyopaque, _: usize) void {
            parallelFor(3, 1, 2, ctx, item);
        }
        fn run(self: *@This()) void {
            for (0..20) |_| parallelFor(16, 1, 4, self, kernel);
        }
    };
    var one = Caller{};
    var two = Caller{};
    const thread = try std.Thread.spawn(.{}, Caller.run, .{&one});
    two.run();
    thread.join();
    try std.testing.expectEqual(960, one.sum.load(.monotonic));
    try std.testing.expectEqual(960, two.sum.load(.monotonic));
}

test "ticket handoff comparison preserves FIFO under sustained contention" {
    if (!canSpawnThreads()) return error.SkipZigTest;
    const Caller = struct {
        durations: [100]u64 = undefined,
        fn run(self: *@This()) void {
            const io = Pool.io();
            for (&self.durations) |*ns| {
                const t = std.Io.Clock.awake.now(io).nanoseconds;
                acquire(io);
                for (0..256) |_| std.atomic.spinLoopHint();
                release(io);
                ns.* = @intCast(@max(0, std.Io.Clock.awake.now(io).nanoseconds - t));
            }
        }
    };
    defer test_broadcast = false;
    for ([_]bool{ true, false }) |legacy| {
        test_broadcast = legacy;
        for ([_]usize{ 1, 2, 4, 8 }) |n| {
            var callers: [8]Caller = @splat(.{});
            var threads: [7]std.Thread = undefined;
            _ = takeInterval();
            var spawned: usize = 0;
            {
                defer for (threads[0..spawned]) |t| t.join();
                for (callers[1..n]) |*caller| {
                    threads[spawned] = try std.Thread.spawn(.{}, Caller.run, .{caller});
                    spawned += 1;
                }
                callers[0].run();
            }
            const stats = takeInterval();
            try std.testing.expectEqual(issued, serving);
            try std.testing.expect(first_waiter == null and last_waiter == null);
            if (!legacy) try std.testing.expectEqual(0, stats.handoff_broadcasts);
            if (n == 1) try std.testing.expectEqual(0, stats.ticket_wait_ns);
            var samples: [800]u64 = undefined;
            for (callers[0..n], 0..) |c, j| @memcpy(samples[j * 100 ..][0..100], &c.durations);
            std.mem.sort(u64, samples[0 .. 100 * n], {}, std.sort.asc(u64));
            if (try std.testing.environ.containsUnempty(std.testing.allocator, "ASR_POOL_REPORT")) {
                std.debug.print("\n{s} callers={d} p95_ns={d} wait_ns={d} peak_queue={d} wakes={d} handoffs={d}\n", .{ if (legacy) @as([]const u8, "broadcast") else "directed", n, samples[95 * n - 1], stats.ticket_wait_ns, stats.peak_waiters, stats.ticket_wakeups, stats.directed_handoffs + stats.handoff_broadcasts });
            }
        }
    }
}
