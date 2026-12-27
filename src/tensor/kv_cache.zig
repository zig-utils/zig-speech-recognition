//! Preallocated Cross-Attention & Self-Attention KV-Caches for O(1)-per-step Whisper/Moonshine
//! autoregressive decoding, with beam-fork cloning and speculative-decoding rollback!
const std = @import("std");

/// Precomputed encoder cross-attention Keys and Values for all decoder layers.
/// Computed ONCE per audio chunk, reused across all decode steps and all beams.
/// Layout: `[layer][t_enc][d_model]`
pub const CrossKVCache = struct {
    n_layers: usize,
    max_enc_len: usize,
    d_model: usize,
    enc_len: usize = 0,
    k: []f32,
    v: []f32,

    pub fn init(allocator: std.mem.Allocator, n_layers: usize, max_enc_len: usize, d_model: usize) !CrossKVCache {
        const total = n_layers * max_enc_len * d_model;
        const k = try allocator.alloc(f32, total);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, total);
        // Only the projected prefix is readable. Unused capacity is never cleared.
        return .{
            .n_layers = n_layers,
            .max_enc_len = max_enc_len,
            .d_model = d_model,
            .k = k,
            .v = v,
        };
    }

    pub fn deinit(self: *CrossKVCache, allocator: std.mem.Allocator) void {
        allocator.free(self.k);
        allocator.free(self.v);
        self.* = undefined;
    }

    pub fn layerK(self: *const CrossKVCache, layer: usize) []f32 {
        const stride = self.max_enc_len * self.d_model;
        return self.k[layer * stride .. layer * stride + self.enc_len * self.d_model];
    }

    pub fn layerV(self: *const CrossKVCache, layer: usize) []f32 {
        const stride = self.max_enc_len * self.d_model;
        return self.v[layer * stride .. layer * stride + self.enc_len * self.d_model];
    }

    pub fn layerKFull(self: *const CrossKVCache, layer: usize) []f32 {
        const stride = self.max_enc_len * self.d_model;
        return self.k[layer * stride .. (layer + 1) * stride];
    }

    pub fn layerVFull(self: *const CrossKVCache, layer: usize) []f32 {
        const stride = self.max_enc_len * self.d_model;
        return self.v[layer * stride .. (layer + 1) * stride];
    }
};

/// Preallocated decoder self-attention Keys and Values across all decoder layers.
/// Layout: `[layer][pos][d_model]`
pub const SelfKVCache = struct {
    n_layers: usize,
    max_ctx: usize,
    d_model: usize,
    len: usize = 0,
    k: []f32,
    v: []f32,

    pub fn init(allocator: std.mem.Allocator, n_layers: usize, max_ctx: usize, d_model: usize) !SelfKVCache {
        const total = n_layers * max_ctx * d_model;
        const k = try allocator.alloc(f32, total);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, total);
        // Only the projected prefix is readable. Unused capacity is never cleared.
        return .{
            .n_layers = n_layers,
            .max_ctx = max_ctx,
            .d_model = d_model,
            .k = k,
            .v = v,
        };
    }

    pub fn deinit(self: *SelfKVCache, allocator: std.mem.Allocator) void {
        allocator.free(self.k);
        allocator.free(self.v);
        self.* = undefined;
    }

    pub fn reset(self: *SelfKVCache) void {
        self.len = 0;
    }

    /// Instant O(1) rollback for speculative decoding draft rejection!
    pub fn truncate(self: *SelfKVCache, new_len: usize) void {
        self.len = @min(self.len, new_len);
    }

    /// Copy active prefix `[0..src.len)` into `self` for beam search branching.
    pub fn copyPrefixFrom(self: *SelfKVCache, src: *const SelfKVCache) void {
        std.debug.assert(self.n_layers == src.n_layers and self.d_model == src.d_model and src.len <= self.max_ctx);
        const active_floats = src.len * self.d_model;
        const dst_stride = self.max_ctx * self.d_model;
        const src_stride = src.max_ctx * src.d_model;
        for (0..self.n_layers) |l| {
            @memcpy(self.k[l * dst_stride .. l * dst_stride + active_floats], src.k[l * src_stride .. l * src_stride + active_floats]);
            @memcpy(self.v[l * dst_stride .. l * dst_stride + active_floats], src.v[l * src_stride .. l * src_stride + active_floats]);
        }
        self.len = src.len;
    }

    pub fn slotK(self: *SelfKVCache, layer: usize, pos: usize) []f32 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.k[off .. off + self.d_model];
    }

    pub fn slotV(self: *SelfKVCache, layer: usize, pos: usize) []f32 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.v[off .. off + self.d_model];
    }

    pub fn slotKRange(self: *SelfKVCache, layer: usize, pos: usize, count: usize) []f32 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.k[off .. off + count * self.d_model];
    }

    pub fn slotVRange(self: *SelfKVCache, layer: usize, pos: usize, count: usize) []f32 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.v[off .. off + count * self.d_model];
    }

    pub fn layerKPrefix(self: *const SelfKVCache, layer: usize, seq_len: usize) []const f32 {
        const base = layer * self.max_ctx * self.d_model;
        return self.k[base .. base + seq_len * self.d_model];
    }

    pub fn layerVPrefix(self: *const SelfKVCache, layer: usize, seq_len: usize) []const f32 {
        const base = layer * self.max_ctx * self.d_model;
        return self.v[base .. base + seq_len * self.d_model];
    }
};

test "SelfKVCache copyPrefixFrom and truncate" {
    const a = std.testing.allocator;
    var c1 = try SelfKVCache.init(a, 2, 16, 4);
    defer c1.deinit(a);
    var c2 = try SelfKVCache.init(a, 2, 16, 4);
    defer c2.deinit(a);

    c1.slotK(0, 0)[0] = 3.5;
    c1.slotV(1, 2)[3] = -2.25;
    c1.len = 3;

    c2.copyPrefixFrom(&c1);
    try std.testing.expectEqual(@as(usize, 3), c2.len);
    try std.testing.expectEqual(@as(f32, 3.5), c2.slotK(0, 0)[0]);
    try std.testing.expectEqual(@as(f32, -2.25), c2.slotV(1, 2)[3]);

    c2.truncate(1);
    try std.testing.expectEqual(@as(usize, 1), c2.len);
}
