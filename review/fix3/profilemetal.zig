const std = @import("std");
const speech = @import("speech");
const mt = speech.tensor.metal;
pub fn main(init: std.process.Init) !void {
    const a = std.heap.page_allocator;
    const m = 128;
    const n = 384;
    const k = 384;
    const x = try a.alloc(f32, m * k);
    defer a.free(x);
    const w = try a.alloc(f32, n * k);
    defer a.free(w);
    const y = try a.alloc(f32, 3 * m * n);
    defer a.free(y);
    @memset(x, 0.5);
    @memset(w, 0.25);
    var targets: [3]mt.Projection = undefined;
    for (&targets, 0..) |*row, i| row.* = .{ .qtype = .f32, .weights = std.mem.sliceAsBytes(w), .n = n, .y = y[i * m * n ..][0 .. m * n], .storage = try mt.Storage.create(a) };
    defer for (targets) |row| row.storage.?.destroy(a);
    if (!mt.project(m, k, x, &targets)) return error.NoMetal;
    for ([_]bool{ false, true }) |batch| {
        var times: [25]i96 = undefined;
        for (&times) |*elapsed| {
            const t = std.Io.Clock.awake.now(init.io).nanoseconds;
            if (batch) {
                if (!mt.project(m, k, x, &targets)) return error.NoMetal;
            } else for (targets) |row| {
                if (!mt.matmulStored(row.storage, .f32, m, n, k, x, row.weights, null, row.y)) return error.NoMetal;
            }
            elapsed.* = std.Io.Clock.awake.now(init.io).nanoseconds - t;
            for (y) |v| if (v != 48) return error.Mismatch;
        }
        std.mem.sort(i96, &times, {}, std.sort.asc(i96));
        std.debug.print("batch={} median_ns={d} p95_ns={d}\n", .{ batch, times[12], times[23] });
    }
}
