//! Dense `Tensor` and quantized/LoRA-capable `WeightMatrix` storage for ASR inference & fine-tuning.
const std = @import("std");
const quant = @import("quant.zig");

pub const QuantType = quant.QuantType;

/// Owned or borrowed dense float32 tensor (up to 4D, row-major).
pub const Tensor = struct {
    data: []f32,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    ndim: u8 = 0,
    owned: bool = true,

    pub fn init1D(allocator: std.mem.Allocator, d0: usize) !Tensor {
        const data = try allocator.alloc(f32, d0);
        @memset(data, 0);
        return .{ .data = data, .shape = .{ d0, 0, 0, 0 }, .ndim = 1, .owned = true };
    }

    pub fn init2D(allocator: std.mem.Allocator, rows: usize, cols: usize) !Tensor {
        const data = try allocator.alloc(f32, rows * cols);
        @memset(data, 0);
        return .{ .data = data, .shape = .{ rows, cols, 0, 0 }, .ndim = 2, .owned = true };
    }

    pub fn init3D(allocator: std.mem.Allocator, d0: usize, d1: usize, d2: usize) !Tensor {
        const data = try allocator.alloc(f32, d0 * d1 * d2);
        @memset(data, 0);
        return .{ .data = data, .shape = .{ d0, d1, d2, 0 }, .ndim = 3, .owned = true };
    }

    pub fn deinit(self: *const Tensor, allocator: std.mem.Allocator) void {
        if (self.owned and self.data.len > 0) allocator.free(self.data);
    }

    pub fn numel(self: *const Tensor) usize {
        return self.data.len;
    }

    pub fn row(self: *const Tensor, r: usize) []f32 {
        const cols = self.shape[1];
        return self.data[r * cols .. (r + 1) * cols];
    }
};

/// Optional low-rank adapter (`W_eff = W + scale * (B @ A)`), where:
/// - `a`: `[rank, in_features]`
/// - `b`: `[out_features, rank]`
pub const LoraAdapter = struct {
    pub const max_rank = 64;
    pub fn validate(rank: usize, alpha: f32) !void {
        if (rank == 0 or rank > max_rank) return error.InvalidLoraRank;
        if (!std.math.isFinite(alpha) or alpha <= 0) return error.InvalidLoraAlpha;
    }
    rank: usize,
    scale: f32,
    a: []f32,
    b: []f32,

    pub fn init(allocator: std.mem.Allocator, out_features: usize, in_features: usize, rank: usize, alpha: f32) !LoraAdapter {
        try validate(rank, alpha);
        const a = try allocator.alloc(f32, rank * in_features);
        errdefer allocator.free(a);
        const b = try allocator.alloc(f32, out_features * rank);
        @memset(b, 0.0); // Standard LoRA zero-init on B so initial delta is exactly 0
        // Kaiming-style uniform init on A
        var prng = std.Random.DefaultPrng.init(0x51a7_104a ^ @as(u64, out_features) ^ (@as(u64, in_features) << 16));
        const rng = prng.random();
        const bound: f32 = @sqrt(3.0 / @as(f32, @floatFromInt(in_features)));
        for (a) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * bound;
        return .{
            .rank = rank,
            .scale = alpha / @as(f32, @floatFromInt(rank)),
            .a = a,
            .b = b,
        };
    }

    pub fn deinit(self: *const LoraAdapter, allocator: std.mem.Allocator) void {
        allocator.free(self.a);
        allocator.free(self.b);
    }
};

/// Only immutable checkpoint weights may retain a converted copy. Limit
/// total resident expansion and exclude outsized heads from the cache.
pub const Packed = struct {
    const budget = 128 * 1024 * 1024;
    var reserved: std.atomic.Value(usize) = .init(0);
    lock: std.Io.Mutex = .init,
    data: []f32 = &.{},

    pub fn create(a: std.mem.Allocator, q: QuantType, rows: usize, cols: usize) !?*Packed {
        if (!@import("build_options").use_accelerate or @import("builtin").os.tag != .macos or q == .f32 or rows * cols > budget / 32) return null;
        const p = try a.create(Packed);
        p.* = .{};
        return p;
    }

    pub fn get(self: *Packed, w: *const WeightMatrix) ?[]const f32 {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.lock.lockUncancelable(io);
        defer self.lock.unlock(io);
        if (self.data.len != 0) return self.data;
        const size = w.rows * w.cols * @sizeOf(f32);
        if (reserved.fetchAdd(size, .monotonic) > budget - size) {
            _ = reserved.fetchSub(size, .monotonic);
            return null;
        }
        self.data = w.toF32Alloc(std.heap.smp_allocator) catch {
            _ = reserved.fetchSub(size, .monotonic);
            return null;
        };
        return self.data;
    }

    fn clear(self: *Packed) void {
        if (self.data.len != 0) {
            std.heap.smp_allocator.free(self.data);
            _ = reserved.fetchSub(self.data.len * @sizeOf(f32), .monotonic);
            self.data = &.{};
        }
    }

    pub fn destroy(self: *Packed, a: std.mem.Allocator) void {
        self.clear();
        a.destroy(self);
    }
};

/// Resident linear weight matrix `[rows (out_features), cols (in_features)]` stored directly
/// in its native quantization format (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q2_K..Q6_K`)
/// so quantized models consume 4x–8x less RAM without upcasting to FP32.
pub const WeightMatrix = struct {
    rows: usize = 0,
    cols: usize = 0,
    qtype: QuantType = .f32,
    bytes: []const u8 = &.{},
    owned: bool = true,
    lora: ?LoraAdapter = null,
    pack: ?*Packed = null,
    gpu: ?*@import("metal.zig").Storage = null,

    pub fn initEmpty(allocator: std.mem.Allocator, rows: usize, cols: usize, qtype: QuantType) !WeightMatrix {
        const total_bytes = rows * qtype.rowBytes(cols);
        const buf = try allocator.alloc(u8, total_bytes);
        @memset(buf, 0);
        return .{ .rows = rows, .cols = cols, .qtype = qtype, .bytes = buf, .owned = true };
    }

    pub fn fromF32(allocator: std.mem.Allocator, rows: usize, cols: usize, src: []const f32) !WeightMatrix {
        const buf = try allocator.alloc(u8, rows * cols * 4);
        @memcpy(buf, std.mem.sliceAsBytes(src[0 .. rows * cols]));
        return .{ .rows = rows, .cols = cols, .qtype = .f32, .bytes = buf, .owned = true };
    }

    pub fn deinit(self: *WeightMatrix, allocator: std.mem.Allocator) void {
        if (self.pack) |p| p.destroy(allocator);
        if (self.gpu) |gpu| gpu.destroy(allocator);
        if (self.owned and self.bytes.len > 0) allocator.free(@constCast(self.bytes));
        if (self.lora) |*l| l.deinit(allocator);
        self.* = .{};
    }

    pub fn rowBytes(self: *const WeightMatrix) usize {
        return self.qtype.rowBytes(self.cols);
    }

    pub fn rowSlice(self: *const WeightMatrix, r: usize) []const u8 {
        const rb = self.rowBytes();
        return self.bytes[r * rb .. (r + 1) * rb];
    }

    pub fn mutableBytes(self: *WeightMatrix) []u8 {
        std.debug.assert(self.owned);
        if (self.pack) |p| p.clear();
        return @constCast(self.bytes);
    }

    pub fn asF32(self: *const WeightMatrix) ?[]const f32 {
        if (self.qtype != .f32) return null;
        if ((@intFromPtr(self.bytes.ptr) & (@alignOf(f32) - 1)) != 0) return null;
        const aligned: []align(@alignOf(f32)) const u8 = @alignCast(self.bytes);
        return std.mem.bytesAsSlice(f32, aligned);
    }

    /// Dequantize entire matrix into a caller-owned FP32 slice (for conversion/quantization/training).
    pub fn toF32Alloc(self: *const WeightMatrix, allocator: std.mem.Allocator) ![]f32 {
        const out = try allocator.alloc(f32, self.rows * self.cols);
        for (0..self.rows) |r| {
            quant.dequantizeRow(self.qtype, self.rowSlice(r), out[r * self.cols .. (r + 1) * self.cols]);
        }
        return out;
    }
};
