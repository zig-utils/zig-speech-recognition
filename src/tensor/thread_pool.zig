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

    // Lock-free atomic hot-path dispatch state (eliminates mutex/condvar syscalls across
    // hundreds of consecutive back-to-back matmul barriers during active inference, while
    // cleanly parking on cond_work after ~20us of inactivity for 0% idle CPU!).
    generation_atomic: std.atomic.Value(u64) = .init(0),
    remaining_atomic: std.atomic.Value(usize) = .init(0),
    parked_workers: std.atomic.Value(usize) = .init(0),
    main_waiting: std.atomic.Value(u32) = .init(0),

    work_fn: ?WorkFn = null,
    work_ctx: ?*anyopaque = null,
    total_items: usize = 0,
    chunk_size: usize = 1,
    active_bg: usize = 0,
    next_item: std.atomic.Value(usize) = .init(0),

    const WorkerSpinIters: usize = 256;
    const MainSpinIters: usize = 2048;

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
            if (std.Thread.spawn(.{}, workerLoop, .{ self, idx, self.generation_atomic.load(.acquire) })) |th| {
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
            var cur_gen = self.generation_atomic.load(.acquire);
            if (cur_gen == seen_gen) {
                var spins: usize = 0;
                while (spins < WorkerSpinIters) : (spins += 1) {
                    std.atomic.spinLoopHint();
                    cur_gen = self.generation_atomic.load(.acquire);
                    if (cur_gen != seen_gen) break;
                }
            }
            // Park cleanly on condvar if idle (0% CPU when not transcribing!)
            if (cur_gen == seen_gen) {
                self.mutex.lockUncancelable(i);
                _ = self.parked_workers.fetchAdd(1, .acq_rel);
                while (self.generation_atomic.load(.acquire) == seen_gen) {
                    self.cond_work.waitUncancelable(i, &self.mutex);
                }
                _ = self.parked_workers.fetchSub(1, .acq_rel);
                cur_gen = self.generation_atomic.load(.acquire);
                self.mutex.unlock(i);
            }
            seen_gen = cur_gen;

            // Only the first `active_bg` workers participate in this batch!
            if (worker_id >= self.active_bg) continue;

            const f = self.work_fn;
            const ctx = self.work_ctx;
            const total = self.total_items;
            const max_chunk = self.chunk_size;
            const active_total = self.active_bg + 1;

            if (f) |func| {
                if (ctx) |c| {
                    self.drainItems(func, c, total, max_chunk, active_total);
                }
            }

            // Lock-free completion decrement; only lock/signal if main thread actually parked!
            const prev = self.remaining_atomic.fetchSub(1, .acq_rel);
            if (prev == 1 and self.main_waiting.load(.acquire) != 0) {
                self.mutex.lockUncancelable(i);
                self.cond_done.signal(i);
                self.mutex.unlock(i);
            }
        }
    }

    /// Guided self-scheduling work stealer: starts with large chunks (`max_chunk`) for minimal
    /// atomic contention and decays smoothly down to `1` item near the tail so slow E-cores on
    /// heterogeneous CPUs (Apple Silicon M1-M4 / Intel hybrid) never stall fast P-cores!
    inline fn drainItems(self: *Pool, func: WorkFn, ctx: *anyopaque, total: usize, max_chunk: usize, active_total: usize) void {
        if (max_chunk <= 1) {
            while (true) {
                const idx = self.next_item.fetchAdd(1, .monotonic);
                if (idx >= total) break;
                func(ctx, idx);
            }
            return;
        }
        const denom = active_total * 3;
        while (true) {
            var cur = self.next_item.load(.monotonic);
            while (true) {
                if (cur >= total) return;
                const rem = total - cur;
                const take = @min(max_chunk, @max(@as(usize, 1), rem / denom));
                const next = cur + take;
                if (self.next_item.cmpxchgWeak(cur, next, .monotonic, .monotonic)) |actual| {
                    cur = actual;
                } else {
                    for (cur..next) |idx| func(ctx, idx);
                    break;
                }
            }
        }
    }
};

var global_pool: Pool = .{};
var dispatch_mutex: std.Io.Mutex = .init;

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
    if (clamped_threads <= 1 or total_items <= 1 or !canSpawnThreads()) {
        for (0..total_items) |i| func(ctx, i);
        return;
    }

    // Try non-blocking lock so nested calls execute inline without ever deadlocking
    const i = Pool.io();
    if (!dispatch_mutex.tryLock()) {
        for (0..total_items) |idx| func(ctx, idx);
        return;
    }
    defer dispatch_mutex.unlock(i);

    global_pool.ensureStarted(clamped_threads);
    const chunk = @max(chunk_size, 1);
    const active_bg = @min(global_pool.n_workers, clamped_threads - 1);

    global_pool.work_fn = func;
    global_pool.work_ctx = ctx;
    global_pool.total_items = total_items;
    global_pool.chunk_size = chunk;
    global_pool.active_bg = active_bg;
    global_pool.next_item.store(0, .monotonic);
    global_pool.remaining_atomic.store(active_bg, .release);

    // Publish new generation (release barrier ensures all work fields are visible to spinning workers!)
    _ = global_pool.generation_atomic.fetchAdd(1, .acq_rel);

    // Only pay mutex + broadcast syscall if at least one background worker was parked!
    if (global_pool.parked_workers.load(.acquire) > 0) {
        global_pool.mutex.lockUncancelable(i);
        global_pool.cond_work.broadcast(i);
        global_pool.mutex.unlock(i);
    }

    // Main thread immediately participates in stealing work!
    global_pool.drainItems(func, ctx, total_items, chunk, active_bg + 1);

    // Lock-free short spin for active workers to finish, falling back to cond_done if a worker takes longer
    if (active_bg > 0) {
        var spins: usize = 0;
        while (global_pool.remaining_atomic.load(.acquire) > 0) {
            if (spins < Pool.MainSpinIters) {
                std.atomic.spinLoopHint();
                spins += 1;
            } else {
                global_pool.mutex.lockUncancelable(i);
                global_pool.main_waiting.store(1, .release);
                while (global_pool.remaining_atomic.load(.acquire) > 0) {
                    global_pool.cond_done.waitUncancelable(i, &global_pool.mutex);
                }
                global_pool.main_waiting.store(0, .release);
                global_pool.mutex.unlock(i);
                break;
            }
        }
        global_pool.work_fn = null;
        global_pool.work_ctx = null;
    }
}

test "parallelFor executes every item exactly once across worker threads" {
    const N = 256;
    var out: [N]std.atomic.Value(u32) = undefined;
    for (&out) |*v| v.* = .init(0);

    const Ctx = struct { arr: *[N]std.atomic.Value(u32) };
    var ctx = Ctx{ .arr = &out };
    parallelFor(N, 8, 4, @ptrCast(&ctx), struct {
        fn run(raw: *anyopaque, idx: usize) void {
            const c: *Ctx = @ptrCast(@alignCast(raw));
            _ = c.arr[idx].fetchAdd(1, .monotonic);
        }
    }.run);

    for (&out) |*v| {
        try std.testing.expectEqual(@as(u32, 1), v.load(.acquire));
    }
}
