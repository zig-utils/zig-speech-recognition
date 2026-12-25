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

    // Current dispatch batch (protected by `mutex` for generation transitions)
    generation: u64 = 0,
    work_fn: ?WorkFn = null,
    work_ctx: ?*anyopaque = null,
    total_items: usize = 0,
    chunk_size: usize = 1,
    next_item: std.atomic.Value(usize) = .init(0),
    remaining_workers: usize = 0,

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    fn ensureStarted(self: *Pool, desired_total: usize) void {
        const want_bg = @min(@max(desired_total, 1), MaxWorkers) - 1;
        self.mutex.lockUncancelable(io());
        defer self.mutex.unlock(io());

        if (self.n_workers >= want_bg) return;
        while (self.n_workers < want_bg) {
            const idx = self.n_workers;
            if (std.Thread.spawn(.{}, workerLoop, .{ self, self.generation })) |th| {
                self.threads[idx] = th;
                self.n_workers += 1;
                self.started = true;
            } else |_| break;
        }
    }

    fn workerLoop(self: *Pool, initial_gen: u64) void {
        const i = io();
        var seen_gen: u64 = initial_gen;

        while (true) {
            self.mutex.lockUncancelable(i);
            while (self.generation == seen_gen) {
                self.cond_work.waitUncancelable(i, &self.mutex);
            }
            seen_gen = self.generation;
            const f = self.work_fn;
            const ctx = self.work_ctx;
            const total = self.total_items;
            const chunk = self.chunk_size;
            self.mutex.unlock(i);

            if (f) |func| {
                if (ctx) |c| {
                    self.drainItems(func, c, total, chunk);
                }
            }

            self.mutex.lockUncancelable(i);
            if (self.remaining_workers > 0) {
                self.remaining_workers -= 1;
                if (self.remaining_workers == 0) {
                    self.cond_done.signal(i);
                }
            }
            self.mutex.unlock(i);
        }
    }

    inline fn drainItems(self: *Pool, func: WorkFn, ctx: *anyopaque, total: usize, chunk: usize) void {
        while (true) {
            const start = self.next_item.fetchAdd(chunk, .monotonic);
            if (start >= total) break;
            const end = @min(total, start + chunk);
            for (start..end) |idx| func(ctx, idx);
        }
    }
};

var global_pool: Pool = .{};
var dispatch_mutex: std.Io.Mutex = .init;

/// Execute `func(ctx, idx)` for every `idx` in `0..total_items` across up to `n_threads`
/// threads (reusing the persistent worker pool; falls back cleanly to inline execution when
/// `n_threads <= 1` or `total_items <= 1` or nested inside a pool worker!).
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

    global_pool.mutex.lockUncancelable(i);
    global_pool.work_fn = func;
    global_pool.work_ctx = ctx;
    global_pool.total_items = total_items;
    global_pool.chunk_size = chunk;
    global_pool.next_item.store(0, .release);
    global_pool.remaining_workers = global_pool.n_workers;
    global_pool.generation += 1;
    const expected_bg = global_pool.n_workers;
    global_pool.cond_work.broadcast(i);
    global_pool.mutex.unlock(i);

    // Main thread immediately participates in stealing work!
    global_pool.drainItems(func, ctx, total_items, chunk);

    // Wait for every background worker to finish this generation cleanly
    if (expected_bg > 0) {
        global_pool.mutex.lockUncancelable(i);
        while (global_pool.remaining_workers > 0) {
            global_pool.cond_done.waitUncancelable(i, &global_pool.mutex);
        }
        global_pool.work_fn = null;
        global_pool.work_ctx = null;
        global_pool.mutex.unlock(i);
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
