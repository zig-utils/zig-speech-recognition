//! Unified immutable ASR model representation supporting Whisper (`tiny` → `large-v3-turbo`
//! & `distil-whisper`, 80 or 128 Mel bins, F32/F16/BF16/Q8_0/Q5_*/Q4_*/Q2_K..Q6_K) plus
//! official OpenAI Whisper cross-attention alignment-head presets for exact DTW word timestamps.
const std = @import("std");
const mel_mod = @import("../audio/mel.zig");
const tensor_mod = @import("../tensor/Tensor.zig");
const tokenizer_mod = @import("tokenizer.zig");

pub const WeightMatrix = tensor_mod.WeightMatrix;
pub const Tokenizer = tokenizer_mod.Tokenizer;

pub const Architecture = enum {
    whisper,
    moonshine,
};

pub const HParams = struct {
    n_vocab: u32 = 51_865,
    n_audio_ctx: u32 = 1500,
    n_audio_state: u32 = 384,
    n_audio_head: u32 = 6,
    n_audio_layer: u32 = 4,
    n_text_ctx: u32 = 448,
    n_text_state: u32 = 384,
    n_text_head: u32 = 6,
    n_text_layer: u32 = 4,
    n_mels: u32 = 80,
    ftype: u32 = 1,
};

pub const EncoderLayer = struct {
    attn_ln_w: []f32 = &.{},
    attn_ln_b: []f32 = &.{},
    attn_q_w: WeightMatrix = .{},
    attn_q_b: []f32 = &.{},
    attn_k_w: WeightMatrix = .{},
    attn_v_w: WeightMatrix = .{},
    attn_v_b: []f32 = &.{},
    attn_out_w: WeightMatrix = .{},
    attn_out_b: []f32 = &.{},

    mlp_ln_w: []f32 = &.{},
    mlp_ln_b: []f32 = &.{},
    mlp_0_w: WeightMatrix = .{},
    mlp_0_b: []f32 = &.{},
    mlp_2_w: WeightMatrix = .{},
    mlp_2_b: []f32 = &.{},

    pub fn deinit(self: *EncoderLayer, a: std.mem.Allocator) void {
        if (self.attn_ln_w.len > 0) a.free(self.attn_ln_w);
        if (self.attn_ln_b.len > 0) a.free(self.attn_ln_b);
        self.attn_q_w.deinit(a);
        if (self.attn_q_b.len > 0) a.free(self.attn_q_b);
        self.attn_k_w.deinit(a);
        self.attn_v_w.deinit(a);
        if (self.attn_v_b.len > 0) a.free(self.attn_v_b);
        self.attn_out_w.deinit(a);
        if (self.attn_out_b.len > 0) a.free(self.attn_out_b);
        if (self.mlp_ln_w.len > 0) a.free(self.mlp_ln_w);
        if (self.mlp_ln_b.len > 0) a.free(self.mlp_ln_b);
        self.mlp_0_w.deinit(a);
        if (self.mlp_0_b.len > 0) a.free(self.mlp_0_b);
        self.mlp_2_w.deinit(a);
        if (self.mlp_2_b.len > 0) a.free(self.mlp_2_b);
    }
};

pub const DecoderLayer = struct {
    // Self-attention
    attn_ln_w: []f32 = &.{},
    attn_ln_b: []f32 = &.{},
    attn_q_w: WeightMatrix = .{},
    attn_q_b: []f32 = &.{},
    attn_k_w: WeightMatrix = .{},
    attn_v_w: WeightMatrix = .{},
    attn_v_b: []f32 = &.{},
    attn_out_w: WeightMatrix = .{},
    attn_out_b: []f32 = &.{},

    // Cross-attention
    cross_ln_w: []f32 = &.{},
    cross_ln_b: []f32 = &.{},
    cross_q_w: WeightMatrix = .{},
    cross_q_b: []f32 = &.{},
    cross_k_w: WeightMatrix = .{},
    cross_v_w: WeightMatrix = .{},
    cross_v_b: []f32 = &.{},
    cross_out_w: WeightMatrix = .{},
    cross_out_b: []f32 = &.{},

    // MLP
    mlp_ln_w: []f32 = &.{},
    mlp_ln_b: []f32 = &.{},
    mlp_0_w: WeightMatrix = .{},
    mlp_0_b: []f32 = &.{},
    mlp_2_w: WeightMatrix = .{},
    mlp_2_b: []f32 = &.{},

    pub fn deinit(self: *DecoderLayer, a: std.mem.Allocator) void {
        if (self.attn_ln_w.len > 0) a.free(self.attn_ln_w);
        if (self.attn_ln_b.len > 0) a.free(self.attn_ln_b);
        self.attn_q_w.deinit(a);
        if (self.attn_q_b.len > 0) a.free(self.attn_q_b);
        self.attn_k_w.deinit(a);
        self.attn_v_w.deinit(a);
        if (self.attn_v_b.len > 0) a.free(self.attn_v_b);
        self.attn_out_w.deinit(a);
        if (self.attn_out_b.len > 0) a.free(self.attn_out_b);

        if (self.cross_ln_w.len > 0) a.free(self.cross_ln_w);
        if (self.cross_ln_b.len > 0) a.free(self.cross_ln_b);
        self.cross_q_w.deinit(a);
        if (self.cross_q_b.len > 0) a.free(self.cross_q_b);
        self.cross_k_w.deinit(a);
        self.cross_v_w.deinit(a);
        if (self.cross_v_b.len > 0) a.free(self.cross_v_b);
        self.cross_out_w.deinit(a);
        if (self.cross_out_b.len > 0) a.free(self.cross_out_b);

        if (self.mlp_ln_w.len > 0) a.free(self.mlp_ln_w);
        if (self.mlp_ln_b.len > 0) a.free(self.mlp_ln_b);
        self.mlp_0_w.deinit(a);
        if (self.mlp_0_b.len > 0) a.free(self.mlp_0_b);
        self.mlp_2_w.deinit(a);
        if (self.mlp_2_b.len > 0) a.free(self.mlp_2_b);
    }
};

pub const AlignmentHead = struct {
    layer: u8,
    head: u8,
};

pub const BackingMemory = union(enum) {
    none,
    heap: []u8,
    mmap: struct {
        file: std.Io.File,
        map: std.Io.File.MemoryMap,
    },

    pub fn deinit(self: *BackingMemory, a: std.mem.Allocator) void {
        switch (self.*) {
            .none => {},
            .heap => |buf| if (buf.len > 0) a.free(buf),
            .mmap => |*m| {
                const io = std.Io.Threaded.global_single_threaded.io();
                m.map.destroy(io);
                m.file.close(io);
            },
        }
        self.* = .none;
    }
};

pub const WhisperModel = struct {
    hparams: HParams,
    /// Optional zero-copy backing buffer (mmap'd model file or single heap read) borrowed by `WeightMatrix` slices.
    backing: BackingMemory = .none,
    /// Embedded Mel filterbank `[n_mels, 201]` (optional; computed natively if empty).
    mel_filters: []f32 = &.{},
    mel_ranges: []mel_mod.FilterRange = &.{},
    tokenizer: Tokenizer,

    // Encoder stem & layers
    e_conv1_w: WeightMatrix = .{},
    e_conv1_b: []f32 = &.{},
    e_conv2_w: WeightMatrix = .{},
    e_conv2_b: []f32 = &.{},
    e_pe: []f32 = &.{}, // [n_audio_ctx, n_audio_state]
    e_layers: []EncoderLayer = &.{},
    e_ln_post_w: []f32 = &.{},
    e_ln_post_b: []f32 = &.{},

    // Decoder embeddings & layers
    d_pe: []f32 = &.{}, // [n_text_ctx, n_text_state]
    d_te: WeightMatrix = .{}, // [n_vocab, n_text_state] (tied with output lm_head!)
    d_layers: []DecoderLayer = &.{},
    d_ln_w: []f32 = &.{},
    d_ln_b: []f32 = &.{},

    /// Preselected alignment heads for DTW word-level timestamps.
    alignment_heads: []AlignmentHead = &.{},

    /// Ownership of the tokenizer and filterbank moves only on success.
    pub fn initEmpty(a: std.mem.Allocator, h: HParams, tok: Tokenizer, filters: []f32) !WhisperModel {
        if (h.n_audio_head == 0 or h.n_text_head == 0 or h.n_audio_state == 0 or h.n_text_state == 0 or
            h.n_audio_state % h.n_audio_head != 0 or h.n_text_state % h.n_text_head != 0 or
            h.n_audio_layer == 0 or h.n_text_layer == 0 or h.n_audio_layer > 128 or h.n_text_layer > 128 or
            h.n_mels == 0 or h.n_audio_ctx == 0 or h.n_text_ctx == 0 or h.n_vocab == 0) return error.InvalidModel;
        if (tok.tokens.len != h.n_vocab or tok.special.eot > tok.tokens.len) return error.InvalidVocabulary;
        // Multilingual vocabularies keep GPT-2's unused <|endoftext|> just
        // below their own EOT, and official ggml files store it empty.
        const legacy_eot: ?usize = if (tok.special.is_multilingual and tok.special.eot > 0) tok.special.eot - 1 else null;
        for (tok.tokens[0..tok.special.eot], 0..) |piece, i| {
            if (piece.len == 0 and i != legacy_eot) return error.InvalidVocabulary;
        }
        const enc = try a.alloc(EncoderLayer, h.n_audio_layer);
        errdefer a.free(enc);
        @memset(enc, .{});
        const dec = try a.alloc(DecoderLayer, h.n_text_layer);
        errdefer a.free(dec);
        @memset(dec, .{});
        if (h.n_mels > 256 or (filters.len != 0 and filters.len != h.n_mels * mel_mod.N_FREQ_BINS)) return error.InvalidMelFilters;
        const ranges = try a.alloc(mel_mod.FilterRange, h.n_mels);
        errdefer a.free(ranges);
        const coeffs = if (filters.len > 0) filters else try mel_mod.computeSlaneyMelFilters(a, h.n_mels);
        errdefer if (filters.len == 0) a.free(coeffs);
        mel_mod.prepareRanges(coeffs, ranges);
        return .{ .hparams = h, .tokenizer = tok, .mel_filters = coeffs, .mel_ranges = ranges, .e_layers = enc, .d_layers = dec, .alignment_heads = try defaultAlignmentHeads(a, h) };
    }

    pub fn logMel(self: *const WhisperModel, a: std.mem.Allocator, samples: []const f32, frames: usize, threads: usize) !mel_mod.MelSpectrogram {
        if (self.mel_ranges.len == 0) return mel_mod.computeLogMelEx(a, samples, self.hparams.n_mels, self.mel_filters, frames, threads);
        return mel_mod.computePrepared(a, samples, self.mel_filters, self.mel_ranges, frames, threads);
    }

    fn checkMatrix(w: WeightMatrix, rows: usize, cols: usize) !void {
        if (cols % w.qtype.blockElements() != 0 or w.rows != rows or w.cols != cols or w.bytes.len != rows * w.rowBytes()) return error.InvalidModel;
    }

    fn checkLayer(layer: anytype, d: usize, ff: usize, enc: usize) !void {
        inline for (@typeInfo(@TypeOf(layer)).@"struct".field_names) |name| {
            const value = @field(layer, name);
            const up = comptime std.mem.startsWith(u8, name, "mlp_0");
            const rows = if (up) ff else d;
            if (@TypeOf(value) == WeightMatrix) {
                const cols = if (comptime std.mem.eql(u8, name, "mlp_2_w")) ff else if (comptime std.mem.eql(u8, name, "cross_k_w") or std.mem.eql(u8, name, "cross_v_w")) enc else d;
                try checkMatrix(value, rows, cols);
            } else if (value.len != rows) return error.InvalidModel;
        }
    }

    pub fn validate(self: *const WhisperModel) !void {
        const h = self.hparams;
        const d: usize = h.n_audio_state;
        const t: usize = h.n_text_state;
        try checkMatrix(self.e_conv1_w, d, 3 * @as(usize, h.n_mels));
        try checkMatrix(self.e_conv2_w, d, 3 * d);
        try checkMatrix(self.d_te, h.n_vocab, t);
        if (self.e_conv1_b.len != d or self.e_conv2_b.len != d or self.e_pe.len != d * h.n_audio_ctx or self.d_pe.len != t * h.n_text_ctx or
            self.e_ln_post_w.len != d or self.e_ln_post_b.len != d or self.d_ln_w.len != t or self.d_ln_b.len != t) return error.InvalidModel;
        const ef = self.e_layers[0].mlp_0_w.rows;
        const df = self.d_layers[0].mlp_0_w.rows;
        if (ef == 0 or df == 0) return error.InvalidModel;
        for (self.e_layers) |l| try checkLayer(l, d, ef, d);
        for (self.d_layers) |l| try checkLayer(l, t, df, d);
    }

    pub fn deinit(self: *WhisperModel, a: std.mem.Allocator) void {
        a.free(self.mel_ranges);
        if (self.mel_filters.len > 0) a.free(self.mel_filters);
        self.tokenizer.deinit(a);
        self.e_conv1_w.deinit(a);
        if (self.e_conv1_b.len > 0) a.free(self.e_conv1_b);
        self.e_conv2_w.deinit(a);
        if (self.e_conv2_b.len > 0) a.free(self.e_conv2_b);
        if (self.e_pe.len > 0) a.free(self.e_pe);
        for (self.e_layers) |*l| l.deinit(a);
        if (self.e_layers.len > 0) a.free(self.e_layers);
        if (self.e_ln_post_w.len > 0) a.free(self.e_ln_post_w);
        if (self.e_ln_post_b.len > 0) a.free(self.e_ln_post_b);

        if (self.d_pe.len > 0) a.free(self.d_pe);
        self.d_te.deinit(a);
        for (self.d_layers) |*l| l.deinit(a);
        if (self.d_layers.len > 0) a.free(self.d_layers);
        if (self.d_ln_w.len > 0) a.free(self.d_ln_w);
        if (self.d_ln_b.len > 0) a.free(self.d_ln_b);
        if (self.alignment_heads.len > 0) a.free(self.alignment_heads);
        self.backing.deinit(a);
    }

    /// Return bitmask of alignment heads for a given decoder layer.
    pub fn alignmentHeadMask(self: *const WhisperModel, layer_idx: usize) u64 {
        var mask: u64 = 0;
        for (self.alignment_heads) |ah| {
            if (ah.layer == layer_idx and ah.head < 64 and ah.head < self.hparams.n_text_head) {
                mask |= @as(u64, 1) << @intCast(ah.head);
            }
        }
        return mask;
    }

    pub fn modelPresetName(self: *const WhisperModel) []const u8 {
        const h = self.hparams;
        const width: u32 = switch (h.n_audio_layer) {
            4 => 384,
            6 => 512,
            12 => 768,
            24 => 1024,
            32 => 1280,
            else => return "custom",
        };
        if (h.n_audio_state != width or h.n_text_state != width or h.n_audio_head != width / 64 or h.n_text_head != width / 64 or h.n_audio_ctx != 1500 or h.n_text_ctx != 448) return "custom";
        if (h.n_audio_layer == 32) {
            if (h.n_mels == 128) {
                if (h.n_vocab != 51866) return "custom";
            } else if (h.n_mels != 80 or h.n_vocab != 51865 or h.n_text_layer == 4) return "custom";
        } else {
            if (h.n_mels != 80 or (h.n_vocab != 51864 and h.n_vocab != 51865)) return "custom";
            if (h.n_text_layer != h.n_audio_layer and h.n_vocab != 51864) return "custom";
        }
        if (h.n_audio_layer == 4 and h.n_text_layer == 4) return if (h.n_vocab == 51_864) "tiny.en" else "tiny";
        if (h.n_audio_layer == 6 and h.n_text_layer == 6) return if (h.n_vocab == 51_864) "base.en" else "base";
        if (h.n_audio_layer == 12 and h.n_text_layer == 4) return "distil-small.en";
        if (h.n_audio_layer == 12 and h.n_text_layer == 12) return if (h.n_vocab == 51_864) "small.en" else "small";
        if (h.n_audio_layer == 24 and h.n_text_layer == 2) return "distil-medium.en";
        if (h.n_audio_layer == 24 and h.n_text_layer == 24) return if (h.n_vocab == 51_864) "medium.en" else "medium";
        if (h.n_audio_layer == 32 and h.n_text_layer == 4) return "large-v3-turbo";
        if (h.n_audio_layer == 32 and h.n_text_layer == 2) return if (h.n_mels == 128) "distil-large-v3" else "distil-large-v2";
        if (h.n_audio_layer == 32 and h.n_text_layer == 32) return if (h.n_mels == 128) "large-v3" else "large-v2";
        return "custom";
    }

    pub const WeightStats = struct {
        base_params: u64 = 0,
        base_bytes: usize = 0,
        adapter_params: u64 = 0,
        adapter_bytes: usize = 0,
        matrix_counts: std.EnumArray(@FieldType(WeightMatrix, "qtype"), usize) = .initFill(0),

        fn add(self: *WeightStats, block: anytype) void {
            inline for (@typeInfo(@TypeOf(block.*)).@"struct".field_names) |name| {
                const value = @field(block, name);
                if (@TypeOf(value) == WeightMatrix) {
                    self.base_params += @as(u64, value.rows) * value.cols;
                    self.base_bytes += value.bytes.len;
                    self.matrix_counts.getPtr(value.qtype).* += 1;
                    if (value.lora) |adapter| {
                        const n = adapter.a.len + adapter.b.len;
                        self.adapter_params += n;
                        self.adapter_bytes += n * @sizeOf(f32);
                    }
                } else if (@TypeOf(value) == []f32 and comptime !std.mem.eql(u8, name, "mel_filters")) {
                    self.base_params += value.len;
                    self.base_bytes += value.len * @sizeOf(f32);
                }
            }
        }
    };

    pub fn weightStats(self: *const WhisperModel) WeightStats {
        var stats: WeightStats = .{};
        stats.add(self);
        for (self.e_layers) |*l| stats.add(l);
        for (self.d_layers) |*l| stats.add(l);
        return stats;
    }

    pub fn weightBytes(self: *const WhisperModel) usize {
        const stats = self.weightStats();
        return stats.base_bytes + stats.adapter_bytes;
    }

    pub fn paramCount(self: *const WhisperModel) u64 {
        const stats = self.weightStats();
        return stats.base_params + stats.adapter_params;
    }
};

/// Official OpenAI Whisper alignment head presets (layer, head) for DTW word timestamps.
pub fn defaultAlignmentHeads(allocator: std.mem.Allocator, h: HParams) ![]AlignmentHead {
    const preset: []const AlignmentHead = blk: {
        if (h.n_audio_layer == 4 and h.n_text_layer == 4) {
            break :blk if (h.n_vocab == 51_864)
                &.{ .{ .layer = 1, .head = 0 }, .{ .layer = 2, .head = 0 }, .{ .layer = 2, .head = 5 }, .{ .layer = 3, .head = 0 }, .{ .layer = 3, .head = 1 }, .{ .layer = 3, .head = 2 }, .{ .layer = 3, .head = 3 }, .{ .layer = 3, .head = 4 } }
            else
                &.{ .{ .layer = 2, .head = 2 }, .{ .layer = 3, .head = 0 }, .{ .layer = 3, .head = 2 }, .{ .layer = 3, .head = 3 }, .{ .layer = 3, .head = 4 }, .{ .layer = 3, .head = 5 } };
        }
        if (h.n_audio_layer == 6 and h.n_text_layer == 6) {
            break :blk if (h.n_vocab == 51_864)
                &.{ .{ .layer = 3, .head = 3 }, .{ .layer = 4, .head = 7 }, .{ .layer = 5, .head = 1 }, .{ .layer = 5, .head = 5 }, .{ .layer = 5, .head = 7 } }
            else
                &.{ .{ .layer = 3, .head = 1 }, .{ .layer = 4, .head = 2 }, .{ .layer = 4, .head = 3 }, .{ .layer = 4, .head = 7 }, .{ .layer = 5, .head = 1 }, .{ .layer = 5, .head = 2 }, .{ .layer = 5, .head = 4 }, .{ .layer = 5, .head = 6 } };
        }
        if (h.n_audio_layer == 12 and h.n_text_layer == 12) {
            break :blk &.{ .{ .layer = 5, .head = 3 }, .{ .layer = 5, .head = 9 }, .{ .layer = 8, .head = 0 }, .{ .layer = 8, .head = 4 }, .{ .layer = 8, .head = 7 }, .{ .layer = 8, .head = 8 }, .{ .layer = 9, .head = 0 }, .{ .layer = 9, .head = 7 }, .{ .layer = 9, .head = 9 }, .{ .layer = 10, .head = 5 } };
        }
        if (h.n_audio_layer == 24 and h.n_text_layer == 24) {
            break :blk &.{ .{ .layer = 13, .head = 15 }, .{ .layer = 15, .head = 4 }, .{ .layer = 15, .head = 15 }, .{ .layer = 16, .head = 1 }, .{ .layer = 20, .head = 0 }, .{ .layer = 23, .head = 4 } };
        }
        if (h.n_audio_layer == 32 and h.n_text_layer == 4) {
            // large-v3-turbo alignment heads
            break :blk &.{ .{ .layer = 2, .head = 4 }, .{ .layer = 2, .head = 11 }, .{ .layer = 3, .head = 3 }, .{ .layer = 3, .head = 6 }, .{ .layer = 3, .head = 11 }, .{ .layer = 3, .head = 14 } };
        }
        if (h.n_audio_layer == 32 and h.n_text_layer == 32) {
            break :blk if (h.n_mels == 128)
                &.{ .{ .layer = 7, .head = 0 }, .{ .layer = 10, .head = 17 }, .{ .layer = 12, .head = 18 }, .{ .layer = 13, .head = 12 }, .{ .layer = 16, .head = 1 }, .{ .layer = 17, .head = 15 }, .{ .layer = 19, .head = 11 }, .{ .layer = 21, .head = 4 }, .{ .layer = 24, .head = 1 }, .{ .layer = 25, .head = 6 } }
            else
                &.{ .{ .layer = 10, .head = 12 }, .{ .layer = 13, .head = 17 }, .{ .layer = 16, .head = 11 }, .{ .layer = 16, .head = 12 }, .{ .layer = 16, .head = 13 }, .{ .layer = 17, .head = 15 }, .{ .layer = 17, .head = 16 }, .{ .layer = 18, .head = 4 }, .{ .layer = 18, .head = 11 }, .{ .layer = 18, .head = 19 }, .{ .layer = 19, .head = 11 }, .{ .layer = 21, .head = 2 }, .{ .layer = 21, .head = 3 }, .{ .layer = 22, .head = 3 }, .{ .layer = 22, .head = 9 }, .{ .layer = 22, .head = 12 }, .{ .layer = 23, .head = 5 }, .{ .layer = 23, .head = 7 }, .{ .layer = 23, .head = 13 }, .{ .layer = 25, .head = 5 }, .{ .layer = 26, .head = 1 }, .{ .layer = 26, .head = 12 }, .{ .layer = 27, .head = 15 } };
        }
        // Fallback for custom/tiny/synthetic models: all heads of the final decoder layer
        const last_l: u8 = @intCast(if (h.n_text_layer > 0) h.n_text_layer - 1 else 0);
        const nh: usize = @min(h.n_text_head, 8);
        const out = try allocator.alloc(AlignmentHead, nh);
        for (0..nh) |hi| out[hi] = .{ .layer = last_l, .head = @intCast(hi) };
        return out;
    };
    return allocator.dupe(AlignmentHead, preset);
}

/// Allocate a tiny deterministic synthetic WhisperModel for unit, gradient, and C ABI smoke tests.
pub fn initSynthetic(allocator: std.mem.Allocator, h: HParams) !WhisperModel {
    var tok = try Tokenizer.initSynthetic(allocator, h.n_vocab);
    errdefer tok.deinit(allocator);

    const ds = h.n_audio_state;
    const dt = h.n_text_state;
    const e_ff = ds * 4;
    const d_ff = dt * 4;

    const coeffs = try mel_mod.computeSlaneyMelFilters(allocator, h.n_mels);
    errdefer allocator.free(coeffs);
    const ranges = try allocator.alloc(mel_mod.FilterRange, h.n_mels);
    errdefer allocator.free(ranges);
    mel_mod.prepareRanges(coeffs, ranges);
    var m = WhisperModel{
        .mel_filters = coeffs,
        .mel_ranges = ranges,
        .hparams = h,
        .tokenizer = tok,
        .e_conv1_w = try WeightMatrix.initEmpty(allocator, ds, h.n_mels * 3, .f32),
        .e_conv1_b = try allocator.alloc(f32, ds),
        .e_conv2_w = try WeightMatrix.initEmpty(allocator, ds, ds * 3, .f32),
        .e_conv2_b = try allocator.alloc(f32, ds),
        .e_pe = try allocator.alloc(f32, h.n_audio_ctx * ds),
        .e_layers = try allocator.alloc(EncoderLayer, h.n_audio_layer),
        .e_ln_post_w = try allocator.alloc(f32, ds),
        .e_ln_post_b = try allocator.alloc(f32, ds),
        .d_pe = try allocator.alloc(f32, h.n_text_ctx * dt),
        .d_te = try WeightMatrix.initEmpty(allocator, h.n_vocab, dt, .f32),
        .d_layers = try allocator.alloc(DecoderLayer, h.n_text_layer),
        .d_ln_w = try allocator.alloc(f32, dt),
        .d_ln_b = try allocator.alloc(f32, dt),
        .alignment_heads = try defaultAlignmentHeads(allocator, h),
    };
    @memset(m.e_conv1_b, 0);
    @memset(m.e_conv2_b, 0);
    @memset(m.e_pe, 0);
    @memset(m.e_ln_post_w, 1.0);
    @memset(m.e_ln_post_b, 0);
    @memset(m.d_pe, 0);
    @memset(m.d_ln_w, 1.0);
    @memset(m.d_ln_b, 0);

    var prng = std.Random.DefaultPrng.init(0x5eed_cafe);
    const rng = prng.random();
    const fillSmall = struct {
        fn run(r: std.Random, wm: *WeightMatrix) void {
            if (wm.qtype == .f32) {
                const dst = wm.mutableBytes();
                var off: usize = 0;
                while (off + 4 <= dst.len) : (off += 4) {
                    const val: f32 = (r.float(f32) - 0.5) * 0.05;
                    std.mem.writeInt(u32, dst[off..][0..4], @bitCast(val), .little);
                }
            }
        }
    }.run;

    fillSmall(rng, &m.e_conv1_w);
    fillSmall(rng, &m.e_conv2_w);
    fillSmall(rng, &m.d_te);

    for (m.e_layers) |*l| {
        l.* = .{
            .attn_ln_w = try allocator.alloc(f32, ds),
            .attn_ln_b = try allocator.alloc(f32, ds),
            .attn_q_w = try WeightMatrix.initEmpty(allocator, ds, ds, .f32),
            .attn_q_b = try allocator.alloc(f32, ds),
            .attn_k_w = try WeightMatrix.initEmpty(allocator, ds, ds, .f32),
            .attn_v_w = try WeightMatrix.initEmpty(allocator, ds, ds, .f32),
            .attn_v_b = try allocator.alloc(f32, ds),
            .attn_out_w = try WeightMatrix.initEmpty(allocator, ds, ds, .f32),
            .attn_out_b = try allocator.alloc(f32, ds),
            .mlp_ln_w = try allocator.alloc(f32, ds),
            .mlp_ln_b = try allocator.alloc(f32, ds),
            .mlp_0_w = try WeightMatrix.initEmpty(allocator, e_ff, ds, .f32),
            .mlp_0_b = try allocator.alloc(f32, e_ff),
            .mlp_2_w = try WeightMatrix.initEmpty(allocator, ds, e_ff, .f32),
            .mlp_2_b = try allocator.alloc(f32, ds),
        };
        @memset(l.attn_ln_w, 1.0);
        @memset(l.attn_ln_b, 0);
        @memset(l.attn_q_b, 0);
        @memset(l.attn_v_b, 0);
        @memset(l.attn_out_b, 0);
        @memset(l.mlp_ln_w, 1.0);
        @memset(l.mlp_ln_b, 0);
        @memset(l.mlp_0_b, 0);
        @memset(l.mlp_2_b, 0);
        fillSmall(rng, &l.attn_q_w);
        fillSmall(rng, &l.attn_k_w);
        fillSmall(rng, &l.attn_v_w);
        fillSmall(rng, &l.attn_out_w);
        fillSmall(rng, &l.mlp_0_w);
        fillSmall(rng, &l.mlp_2_w);
    }

    for (m.d_layers) |*l| {
        l.* = .{
            .attn_ln_w = try allocator.alloc(f32, dt),
            .attn_ln_b = try allocator.alloc(f32, dt),
            .attn_q_w = try WeightMatrix.initEmpty(allocator, dt, dt, .f32),
            .attn_q_b = try allocator.alloc(f32, dt),
            .attn_k_w = try WeightMatrix.initEmpty(allocator, dt, dt, .f32),
            .attn_v_w = try WeightMatrix.initEmpty(allocator, dt, dt, .f32),
            .attn_v_b = try allocator.alloc(f32, dt),
            .attn_out_w = try WeightMatrix.initEmpty(allocator, dt, dt, .f32),
            .attn_out_b = try allocator.alloc(f32, dt),
            .cross_ln_w = try allocator.alloc(f32, dt),
            .cross_ln_b = try allocator.alloc(f32, dt),
            .cross_q_w = try WeightMatrix.initEmpty(allocator, dt, dt, .f32),
            .cross_q_b = try allocator.alloc(f32, dt),
            .cross_k_w = try WeightMatrix.initEmpty(allocator, dt, ds, .f32),
            .cross_v_w = try WeightMatrix.initEmpty(allocator, dt, ds, .f32),
            .cross_v_b = try allocator.alloc(f32, dt),
            .cross_out_w = try WeightMatrix.initEmpty(allocator, dt, dt, .f32),
            .cross_out_b = try allocator.alloc(f32, dt),
            .mlp_ln_w = try allocator.alloc(f32, dt),
            .mlp_ln_b = try allocator.alloc(f32, dt),
            .mlp_0_w = try WeightMatrix.initEmpty(allocator, d_ff, dt, .f32),
            .mlp_0_b = try allocator.alloc(f32, d_ff),
            .mlp_2_w = try WeightMatrix.initEmpty(allocator, dt, d_ff, .f32),
            .mlp_2_b = try allocator.alloc(f32, dt),
        };
        @memset(l.attn_ln_w, 1.0);
        @memset(l.attn_ln_b, 0);
        @memset(l.attn_q_b, 0);
        @memset(l.attn_v_b, 0);
        @memset(l.attn_out_b, 0);
        @memset(l.cross_ln_w, 1.0);
        @memset(l.cross_ln_b, 0);
        @memset(l.cross_q_b, 0);
        @memset(l.cross_v_b, 0);
        @memset(l.cross_out_b, 0);
        @memset(l.mlp_ln_w, 1.0);
        @memset(l.mlp_ln_b, 0);
        @memset(l.mlp_0_b, 0);
        @memset(l.mlp_2_b, 0);
        fillSmall(rng, &l.attn_q_w);
        fillSmall(rng, &l.attn_k_w);
        fillSmall(rng, &l.attn_v_w);
        fillSmall(rng, &l.attn_out_w);
        fillSmall(rng, &l.cross_q_w);
        fillSmall(rng, &l.cross_k_w);
        fillSmall(rng, &l.cross_v_w);
        fillSmall(rng, &l.cross_out_w);
        fillSmall(rng, &l.mlp_0_w);
        fillSmall(rng, &l.mlp_2_w);
    }

    return m;
}

test "reject padded K blocks and mask heads outside the configured width" {
    const a = std.testing.allocator;
    var w = try WeightMatrix.initEmpty(a, 1, 384, .q4_k);
    defer w.deinit(a);
    try std.testing.expectError(error.InvalidModel, WhisperModel.checkMatrix(w, 1, 384));
    var m: WhisperModel = undefined;
    m.hparams = .{ .n_text_head = 2 };
    var heads = [_]AlignmentHead{ .{ .layer = 0, .head = 1 }, .{ .layer = 0, .head = 2 } };
    m.alignment_heads = &heads;
    try std.testing.expectEqual(@as(u64, 2), m.alignmentHeadMask(0));
}

/// End-to-end streaming fixtures need a decoder with a reachable stop token.
/// The random-weight fixture is still used to test exhaustion and loops.
pub fn initSyntheticTerminating(a: std.mem.Allocator, h: HParams) !WhisperModel {
    var m = try initSynthetic(a, h);
    // The tied embedding sends SOT to an opening timestamp, both
    // timestamp and no-timestamp prompts to a printable token, and that
    // token to EOT. This exercises actual delivery in streaming tests.
    const sp = m.tokenizer.special;
    const bytes = m.d_te.mutableBytes();
    const rows = [_]struct { id: u32, x: f32, y: f32 }{
        .{ .id = sp.sot, .x = 2, .y = 0 },
        .{ .id = sp.no_timestamps, .x = 2, .y = 0 },
        .{ .id = sp.timestamp_begin, .x = 2, .y = 0 },
        .{ .id = 1, .x = 5, .y = 5 },
        .{ .id = sp.eot, .x = 0, .y = 16 },
    };
    for (rows) |row| {
        const start = @as(usize, row.id) * h.n_text_state * 4;
        std.mem.writeInt(u32, bytes[start..][0..4], @bitCast(row.x), .little);
        std.mem.writeInt(u32, bytes[start + 4 ..][0..4], @bitCast(row.y), .little);
    }
    return m;
}
