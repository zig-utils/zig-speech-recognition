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
inline fn canSpawnThreads() bool {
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
            const idx = self.n_workers;
            const cur_gen = self.dispatch_state.load(.seq_cst) >> 8;
            if (std.Thread.spawn(.{}, workerLoop, .{ self, idx, cur_gen })) |th| {
                self.threads[idx] = th;
                self.n_workers += 1;
                self.started = true;
            } else |_| break;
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
        in_kernel = true;
        defer in_kernel = false;
        while (true) {
            const start = self.next_item.fetchAdd(chunk, .monotonic);
            if (start >= total) break;
            const end = @min(total, start + chunk);
            for (start..end) |idx| func(ctx, idx);
        }
    }
};

var global_pool: Pool = .{};
threadlocal var in_kernel = false;
// Hand the shared pool to independent callers in arrival order. The ticket
// covers one kernel, never a full decode, source read or user callback.
var dispatch_mutex: std.Io.Mutex = .init;
var dispatch_ready: std.Io.Condition = .init;
var issued: u64 = 0;
var serving: u64 = 0;

fn acquire(io: std.Io) void {
    dispatch_mutex.lockUncancelable(io);
    defer dispatch_mutex.unlock(io);
    const mine = issued;
    issued +%= 1;
    while (mine != serving) dispatch_ready.waitUncancelable(io, &dispatch_mutex);
}
fn release(io: std.Io) void {
    dispatch_mutex.lockUncancelable(io);
    defer dispatch_mutex.unlock(io);
    serving +%= 1;
    if (serving != issued) dispatch_ready.broadcast(io);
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
    const clamped_threads = @min(@max(n_threads, 1), MaxWorkers);
    if (in_kernel or clamped_threads <= 1 or total_items <= 1 or !canSpawnThreads()) {
        for (0..total_items) |i| func(ctx, i);
        return;
    }

    const i = Pool.io();
    acquire(i);
    defer release(i);

    global_pool.ensureStarted(clamped_threads);
    const chunk = @max(chunk_size, 1);
    const active_bg = @min(global_pool.n_workers, clamped_threads - 1);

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
