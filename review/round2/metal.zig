const std = @import("std");
const metal = @import("speech").tensor.metal;
test "a reused matrix address must reflect the new contents" {
    const a = std.testing.allocator;
    const x = try a.alloc(f32, 64 * 128);
    defer a.free(x);
    const y = try a.alloc(f32, 64 * 128);
    defer a.free(y);
    const w = try a.alloc(f32, 128 * 128);
    defer a.free(w);
    @memset(x, 1);
    for ([_]f32{ 1, 2 }) |value| {
        @memset(w, value);
        if (!metal.matmul(.f32, 64, 128, 128, x, std.mem.sliceAsBytes(w), null, y)) return error.SkipZigTest;
        std.debug.print("\nweight={d} expected={d} observed={d}\n", .{ value, value * 128, y[0] });
        try std.testing.expectEqual(value * 128, y[0]);
    }
}
