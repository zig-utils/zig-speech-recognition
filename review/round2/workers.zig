const std = @import("std");
const s = @import("speech");
const a = std.testing.allocator;
test "conv1 projection on four threads" {
    const x = try a.alloc(f32, 696 * 240);
    defer a.free(x);
    @memset(x, 0.2);
    const y = try a.alloc(f32, 696 * 384);
    defer a.free(y);
    var w = try s.tensor.Tensor.WeightMatrix.initEmpty(a, 384, 240, .f16);
    defer w.deinit(a);
    s.tensor.gemm.linearForward(696, &w, x, null, y, 4);
}
