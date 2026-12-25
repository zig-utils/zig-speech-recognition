//! Moonshine ASR Architecture (variable-length waveform Conv1d stem + RoPE + RMSNorm + SwiGLU
//! encoder-decoder, `.safetensors`). Unlike Whisper's fixed 30s window, Moonshine processes only
//! the exact audio duration — 5x faster on short utterances with zero 30s padding waste!
const std = @import("std");
const tensor_mod = @import("../tensor/Tensor.zig");
const gemm = @import("../tensor/gemm.zig");
const ops = @import("../tensor/ops.zig");
const kv = @import("../tensor/kv_cache.zig");
const tok_mod = @import("tokenizer.zig");
const st = @import("safetensors.zig");

pub const WeightMatrix = tensor_mod.WeightMatrix;

pub const MoonshineConfig = struct {
    d_model: usize = 288, // tiny=288, base=416
    n_heads: usize = 8,
    enc_layers: usize = 6, // tiny=6, base=8
    dec_layers: usize = 6, // tiny=6, base=8
    ff_dim: usize = 1152,
    vocab_size: usize = 32_768,
    rotary_dim: usize = 32,
    rope_theta: f64 = 10_000.0,
};

pub const MoonshineEncBlock = struct {
    norm1_w: []f32 = &.{},
    q_w: WeightMatrix = .{},
    k_w: WeightMatrix = .{},
    v_w: WeightMatrix = .{},
    o_w: WeightMatrix = .{},
    norm2_w: []f32 = &.{},
    gate_w: WeightMatrix = .{},
    up_w: WeightMatrix = .{},
    down_w: WeightMatrix = .{},

    pub fn deinit(self: *MoonshineEncBlock, a: std.mem.Allocator) void {
        if (self.norm1_w.len > 0) a.free(self.norm1_w);
        self.q_w.deinit(a);
        self.k_w.deinit(a);
        self.v_w.deinit(a);
        self.o_w.deinit(a);
        if (self.norm2_w.len > 0) a.free(self.norm2_w);
        self.gate_w.deinit(a);
        self.up_w.deinit(a);
        self.down_w.deinit(a);
    }
};

pub const MoonshineDecBlock = struct {
    norm1_w: []f32 = &.{},
    q_w: WeightMatrix = .{},
    k_w: WeightMatrix = .{},
    v_w: WeightMatrix = .{},
    o_w: WeightMatrix = .{},
    norm2_w: []f32 = &.{},
    cross_q_w: WeightMatrix = .{},
    cross_k_w: WeightMatrix = .{},
    cross_v_w: WeightMatrix = .{},
    cross_o_w: WeightMatrix = .{},
    norm3_w: []f32 = &.{},
    gate_w: WeightMatrix = .{},
    up_w: WeightMatrix = .{},
    down_w: WeightMatrix = .{},

    pub fn deinit(self: *MoonshineDecBlock, a: std.mem.Allocator) void {
        if (self.norm1_w.len > 0) a.free(self.norm1_w);
        self.q_w.deinit(a);
        self.k_w.deinit(a);
        self.v_w.deinit(a);
        self.o_w.deinit(a);
        if (self.norm2_w.len > 0) a.free(self.norm2_w);
        self.cross_q_w.deinit(a);
        self.cross_k_w.deinit(a);
        self.cross_v_w.deinit(a);
        self.cross_o_w.deinit(a);
        if (self.norm3_w.len > 0) a.free(self.norm3_w);
        self.gate_w.deinit(a);
        self.up_w.deinit(a);
        self.down_w.deinit(a);
    }
};

pub const MoonshineModel = struct {
    cfg: MoonshineConfig,
    tokenizer: tok_mod.Tokenizer,
    // 3-stage waveform Conv1d frontend: s=64 (k=127), s=3 (k=7), s=2 (k=3) => total downsample 384x (~41.67 Hz)
    conv1_w: WeightMatrix = .{},
    conv2_w: WeightMatrix = .{},
    conv3_w: WeightMatrix = .{},
    enc_blocks: []MoonshineEncBlock = &.{},
    enc_norm_w: []f32 = &.{},
    embed_tokens: WeightMatrix = .{},
    dec_blocks: []MoonshineDecBlock = &.{},
    dec_norm_w: []f32 = &.{},

    pub fn deinit(self: *MoonshineModel, a: std.mem.Allocator) void {
        self.tokenizer.deinit(a);
        self.conv1_w.deinit(a);
        self.conv2_w.deinit(a);
        self.conv3_w.deinit(a);
        for (self.enc_blocks) |*b| b.deinit(a);
        if (self.enc_blocks.len > 0) a.free(self.enc_blocks);
        if (self.enc_norm_w.len > 0) a.free(self.enc_norm_w);
        self.embed_tokens.deinit(a);
        for (self.dec_blocks) |*b| b.deinit(a);
        if (self.dec_blocks.len > 0) a.free(self.dec_blocks);
        if (self.dec_norm_w.len > 0) a.free(self.dec_norm_w);
    }

    /// Forward pass of Moonshine's variable-length waveform encoder (returns `[t_enc, d_model]`).
    pub fn encodeAudio(
        self: *const MoonshineModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        n_threads: usize,
    ) !struct { data: []f32, t_enc: usize } {
        const d = self.cfg.d_model;
        const h_dim = d / self.cfg.n_heads;

        // Stage 1: Conv1d(1 -> d, k=127, s=64) + tanh
        if (pcm_16k.len < 384) return error.AudioTooShort;
        const t1 = (pcm_16k.len - 127) / 64 + 1;
        const c1 = try allocator.alloc(f32, d * t1);
        defer allocator.free(c1);
        try ops.conv1d(allocator, pcm_16k, 1, pcm_16k.len, &self.conv1_w, null, 127, 64, 0, c1, n_threads);
        for (c1) |*v| v.* = std.math.tanh(v.*);

        // Stage 2: Conv1d(d -> 2*d or d, k=7, s=3) + GELU
        const c2_ch = self.conv2_w.rows;
        const t2 = (t1 - 7) / 3 + 1;
        const c2 = try allocator.alloc(f32, c2_ch * t2);
        defer allocator.free(c2);
        try ops.conv1d(allocator, c1, d, t1, &self.conv2_w, null, 7, 3, 0, c2, n_threads);
        ops.geluInplace(c2);

        // Stage 3: Conv1d(c2_ch -> d, k=3, s=2) + GELU
        const t_enc = (t2 - 3) / 2 + 1;
        const c3 = try allocator.alloc(f32, d * t_enc);
        defer allocator.free(c3);
        try ops.conv1d(allocator, c2, c2_ch, t2, &self.conv3_w, null, 3, 2, 0, c3, n_threads);
        ops.geluInplace(c3);

        // Transpose [d, t_enc] -> [t_enc, d]
        const x = try allocator.alloc(f32, t_enc * d);
        errdefer allocator.free(x);
        for (0..t_enc) |t| {
            for (0..d) |c| x[t * d + c] = c3[c * t_enc + t];
        }

        const norm = try allocator.alloc(f32, t_enc * d);
        defer allocator.free(norm);
        const q = try allocator.alloc(f32, t_enc * d);
        defer allocator.free(q);
        const k = try allocator.alloc(f32, t_enc * d);
        defer allocator.free(k);
        const v = try allocator.alloc(f32, t_enc * d);
        defer allocator.free(v);
        const attn_out = try allocator.alloc(f32, t_enc * d);
        defer allocator.free(attn_out);
        const proj = try allocator.alloc(f32, t_enc * d);
        defer allocator.free(proj);
        const gate = try allocator.alloc(f32, t_enc * self.cfg.ff_dim);
        defer allocator.free(gate);
        const up = try allocator.alloc(f32, t_enc * self.cfg.ff_dim);
        defer allocator.free(up);

        for (self.enc_blocks) |*blk| {
            ops.rmsNorm(x, blk.norm1_w, norm, t_enc, d, 1e-5);
            gemm.linearForward(t_enc, &blk.q_w, norm, null, q, n_threads);
            gemm.linearForward(t_enc, &blk.k_w, norm, null, k, n_threads);
            gemm.linearForward(t_enc, &blk.v_w, norm, null, v, n_threads);
            ops.applyRoPE(q, t_enc, self.cfg.n_heads, h_dim, self.cfg.rotary_dim, 0, self.cfg.rope_theta);
            ops.applyRoPE(k, t_enc, self.cfg.n_heads, h_dim, self.cfg.rotary_dim, 0, self.cfg.rope_theta);
            ops.flashAttentionMT(q, k, v, attn_out, t_enc, t_enc, self.cfg.n_heads, h_dim, false, 0, null, n_threads);
            gemm.linearForward(t_enc, &blk.o_w, attn_out, null, proj, n_threads);
            ops.addInplace(x, proj);

            ops.rmsNorm(x, blk.norm2_w, norm, t_enc, d, 1e-5);
            gemm.linearForward(t_enc, &blk.gate_w, norm, null, gate, n_threads);
            gemm.linearForward(t_enc, &blk.up_w, norm, null, up, n_threads);
            ops.swiglu(gate, up, gate);
            gemm.linearForward(t_enc, &blk.down_w, gate, null, proj, n_threads);
            ops.addInplace(x, proj);
        }

        ops.rmsNorm(x, self.enc_norm_w, x, t_enc, d, 1e-5);
        return .{ .data = x, .t_enc = t_enc };
    }

    /// Precompute Moonshine decoder cross-attention K/V projections once per utterance.
    pub fn precomputeCrossKV(
        self: *const MoonshineModel,
        enc_hidden: []const f32,
        t_enc: usize,
        cross_kv: *kv.CrossKVCache,
        n_threads: usize,
    ) void {
        cross_kv.enc_len = t_enc;
        for (self.dec_blocks, 0..) |*blk, li| {
            gemm.linearForward(t_enc, &blk.cross_k_w, enc_hidden, null, cross_kv.layerK(li), n_threads);
            gemm.linearForward(t_enc, &blk.cross_v_w, enc_hidden, null, cross_kv.layerV(li), n_threads);
        }
    }

    /// Single autoregressive KV-cached Moonshine decoder step (`token_id` -> `logits_out[vocab_size]`).
    pub fn decodeStep(
        self: *const MoonshineModel,
        allocator: std.mem.Allocator,
        token_id: u32,
        cross_kv: *const kv.CrossKVCache,
        self_kv: *kv.SelfKVCache,
        logits_out: []f32,
        n_threads: usize,
    ) !void {
        const d = self.cfg.d_model;
        const h_dim = d / self.cfg.n_heads;
        const pos = self_kv.len;
        if (pos >= self_kv.max_ctx) return error.ContextExceeded;

        const quant = @import("../tensor/quant.zig");
        const x = try allocator.alloc(f32, d);
        defer allocator.free(x);
        const norm = try allocator.alloc(f32, d);
        defer allocator.free(norm);
        const q = try allocator.alloc(f32, d);
        defer allocator.free(q);
        const k_new = try allocator.alloc(f32, d);
        defer allocator.free(k_new);
        const v_new = try allocator.alloc(f32, d);
        defer allocator.free(v_new);
        const attn_out = try allocator.alloc(f32, d);
        defer allocator.free(attn_out);
        const proj = try allocator.alloc(f32, d);
        defer allocator.free(proj);
        const gate = try allocator.alloc(f32, self.cfg.ff_dim);
        defer allocator.free(gate);
        const up = try allocator.alloc(f32, self.cfg.ff_dim);
        defer allocator.free(up);

        const safe_id = @min(@as(usize, token_id), self.embed_tokens.rows - 1);
        quant.dequantizeRow(self.embed_tokens.qtype, self.embed_tokens.rowSlice(safe_id), x);

        const new_len = pos + 1;
        for (self.dec_blocks, 0..) |*blk, li| {
            // 1. Causal Self-Attention with RoPE + KV cache
            ops.rmsNorm(x, blk.norm1_w, norm, 1, d, 1e-5);
            gemm.linearForward(1, &blk.q_w, norm, null, q, n_threads);
            gemm.linearForward(1, &blk.k_w, norm, null, k_new, n_threads);
            gemm.linearForward(1, &blk.v_w, norm, null, v_new, n_threads);
            ops.applyRoPE(q, 1, self.cfg.n_heads, h_dim, self.cfg.rotary_dim, pos, self.cfg.rope_theta);
            ops.applyRoPE(k_new, 1, self.cfg.n_heads, h_dim, self.cfg.rotary_dim, pos, self.cfg.rope_theta);
            @memcpy(self_kv.slotK(li, pos), k_new);
            @memcpy(self_kv.slotV(li, pos), v_new);
            ops.flashAttentionMT(q, self_kv.layerKPrefix(li, new_len), self_kv.layerVPrefix(li, new_len), attn_out, 1, new_len, self.cfg.n_heads, h_dim, true, pos, null, n_threads);
            gemm.linearForward(1, &blk.o_w, attn_out, null, proj, n_threads);
            ops.addInplace(x, proj);

            // 2. Cross-Attention
            ops.rmsNorm(x, blk.norm2_w, norm, 1, d, 1e-5);
            gemm.linearForward(1, &blk.cross_q_w, norm, null, q, n_threads);
            ops.flashAttentionMT(q, cross_kv.layerK(li), cross_kv.layerV(li), attn_out, 1, cross_kv.enc_len, self.cfg.n_heads, h_dim, false, 0, null, n_threads);
            gemm.linearForward(1, &blk.cross_o_w, attn_out, null, proj, n_threads);
            ops.addInplace(x, proj);

            // 3. SwiGLU MLP
            ops.rmsNorm(x, blk.norm3_w, norm, 1, d, 1e-5);
            gemm.linearForward(1, &blk.gate_w, norm, null, gate, n_threads);
            gemm.linearForward(1, &blk.up_w, norm, null, up, n_threads);
            ops.swiglu(gate, up, gate);
            gemm.linearForward(1, &blk.down_w, gate, null, proj, n_threads);
            ops.addInplace(x, proj);
        }
        self_kv.len = new_len;

        ops.rmsNorm(x, self.dec_norm_w, norm, 1, d, 1e-5);
        gemm.linearForward(1, &self.embed_tokens, norm, null, logits_out[0..self.cfg.vocab_size], n_threads);
    }

    /// End-to-end greedy Moonshine transcription for variable-length 16 kHz mono PCM.
    pub fn transcribeGreedy(
        self: *const MoonshineModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        bos_token: u32,
        eos_token: u32,
        max_tokens: usize,
        n_threads: usize,
    ) ![]u8 {
        const enc = try self.encodeAudio(allocator, pcm_16k, n_threads);
        defer allocator.free(enc.data);

        var cross_kv = try kv.CrossKVCache.init(allocator, self.dec_blocks.len, enc.t_enc, self.cfg.d_model);
        defer cross_kv.deinit(allocator);
        self.precomputeCrossKV(enc.data, enc.t_enc, &cross_kv, n_threads);

        const cap_steps = @max(@as(usize, 8), max_tokens + 2);
        var self_kv = try kv.SelfKVCache.init(allocator, self.dec_blocks.len, cap_steps, self.cfg.d_model);
        defer self_kv.deinit(allocator);

        const logits = try allocator.alloc(f32, self.cfg.vocab_size);
        defer allocator.free(logits);

        var generated: std.ArrayList(u32) = .empty;
        defer generated.deinit(allocator);

        var cur_tok = bos_token;
        for (0..max_tokens) |_| {
            try self.decodeStep(allocator, cur_tok, &cross_kv, &self_kv, logits, n_threads);
            var best_id: u32 = 0;
            var best_val: f32 = -std.math.inf(f32);
            for (logits, 0..) |v, idx| {
                if (v > best_val) {
                    best_val = v;
                    best_id = @intCast(idx);
                }
            }
            if (best_id == eos_token) break;
            try generated.append(allocator, best_id);
            cur_tok = best_id;
        }
        return self.tokenizer.decode(allocator, generated.items);
    }
};

/// Detect whether a safetensors header belongs to a Moonshine checkpoint.
pub fn isMoonshineSafetensors(parsed: *const st.ParsedSafetensors) bool {
    return parsed.entries.contains("model.encoder.conv1.weight") and
        parsed.entries.contains("model.encoder.conv3.weight");
}

test "MoonshineModel synthetic end-to-end encodeAudio + decodeStep + transcribeGreedy" {
    const a = std.testing.allocator;
    const cfg = MoonshineConfig{
        .d_model = 16,
        .n_heads = 2,
        .enc_layers = 1,
        .dec_layers = 1,
        .ff_dim = 32,
        .vocab_size = 32,
        .rotary_dim = 8,
    };
    const enc_blocks = try a.alloc(MoonshineEncBlock, 1);
    enc_blocks[0] = .{
        .norm1_w = try a.alloc(f32, cfg.d_model),
        .q_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .k_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .v_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .o_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .norm2_w = try a.alloc(f32, cfg.d_model),
        .gate_w = try WeightMatrix.initEmpty(a, cfg.ff_dim, cfg.d_model, .f32),
        .up_w = try WeightMatrix.initEmpty(a, cfg.ff_dim, cfg.d_model, .f32),
        .down_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.ff_dim, .f32),
    };
    @memset(enc_blocks[0].norm1_w, 1.0);
    @memset(enc_blocks[0].norm2_w, 1.0);

    const dec_blocks = try a.alloc(MoonshineDecBlock, 1);
    dec_blocks[0] = .{
        .norm1_w = try a.alloc(f32, cfg.d_model),
        .q_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .k_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .v_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .o_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .norm2_w = try a.alloc(f32, cfg.d_model),
        .cross_q_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .cross_k_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .cross_v_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .cross_o_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model, .f32),
        .norm3_w = try a.alloc(f32, cfg.d_model),
        .gate_w = try WeightMatrix.initEmpty(a, cfg.ff_dim, cfg.d_model, .f32),
        .up_w = try WeightMatrix.initEmpty(a, cfg.ff_dim, cfg.d_model, .f32),
        .down_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.ff_dim, .f32),
    };
    @memset(dec_blocks[0].norm1_w, 1.0);
    @memset(dec_blocks[0].norm2_w, 1.0);
    @memset(dec_blocks[0].norm3_w, 1.0);

    var m = MoonshineModel{
        .cfg = cfg,
        .tokenizer = try tok_mod.Tokenizer.initSynthetic(a, @intCast(cfg.vocab_size)),
        .conv1_w = try WeightMatrix.initEmpty(a, cfg.d_model, 127, .f32),
        .conv2_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model * 7, .f32),
        .conv3_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.d_model * 3, .f32),
        .enc_blocks = enc_blocks,
        .enc_norm_w = try a.alloc(f32, cfg.d_model),
        .embed_tokens = try WeightMatrix.initEmpty(a, cfg.vocab_size, cfg.d_model, .f32),
        .dec_blocks = dec_blocks,
        .dec_norm_w = try a.alloc(f32, cfg.d_model),
    };
    defer m.deinit(a);
    @memset(m.enc_norm_w, 1.0);
    @memset(m.dec_norm_w, 1.0);

    var pcm: [4000]f32 = @splat(0.1);
    const txt = try m.transcribeGreedy(a, &pcm, 1, 2, 4, 1);
    defer a.free(txt);
}
