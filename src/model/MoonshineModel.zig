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
const wm_mod = @import("WhisperModel.zig");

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
    backing: wm_mod.BackingMemory = .none,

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
        self.backing.deinit(a);
    }

    /// Reusable scratch workspace for zero-allocation Moonshine waveform encoding.
    pub const EncodeWorkspace = struct {
        c1: []f32 = &.{},
        c2: []f32 = &.{},
        im2col: []f32 = &.{},
        norm: []f32 = &.{},
        q: []f32 = &.{},
        k: []f32 = &.{},
        v: []f32 = &.{},
        attn_out: []f32 = &.{},
        proj: []f32 = &.{},
        gate: []f32 = &.{},
        up: []f32 = &.{},
        q8_scratch: []u8 = &.{},

        pub fn ensureCapacity(
            self: *EncodeWorkspace,
            allocator: std.mem.Allocator,
            t1: usize,
            t2: usize,
            t_enc: usize,
            d: usize,
            c2_ch: usize,
            ff_dim: usize,
        ) !void {
            const need_c1 = t1 * d;
            const need_c2 = t2 * c2_ch;
            const need_i2c = @max(t1 * 127, @max(t2 * d * 7, t_enc * c2_ch * 3));
            const need_enc = t_enc * d;
            const need_ff = t_enc * ff_dim;
            const max_q_k = @max(@max(d, ff_dim), @max(d * 7, c2_ch * 3));
            const need_q8 = @max(t1 * ((127 + 31) / 32) * 34, @max(t2, t_enc) * ((max_q_k + 31) / 32) * 34);
            if (self.c1.len >= need_c1 and self.c2.len >= need_c2 and self.im2col.len >= need_i2c and
                self.norm.len >= need_enc and self.gate.len >= need_ff and self.q8_scratch.len >= need_q8)
            {
                return;
            }
            self.deinit(allocator);
            self.c1 = try allocator.alloc(f32, need_c1);
            errdefer allocator.free(self.c1);
            self.c2 = try allocator.alloc(f32, need_c2);
            errdefer allocator.free(self.c2);
            self.im2col = try allocator.alloc(f32, need_i2c);
            errdefer allocator.free(self.im2col);
            self.norm = try allocator.alloc(f32, need_enc);
            errdefer allocator.free(self.norm);
            self.q = try allocator.alloc(f32, need_enc);
            errdefer allocator.free(self.q);
            self.k = try allocator.alloc(f32, need_enc);
            errdefer allocator.free(self.k);
            self.v = try allocator.alloc(f32, need_enc);
            errdefer allocator.free(self.v);
            self.attn_out = try allocator.alloc(f32, need_enc);
            errdefer allocator.free(self.attn_out);
            self.proj = try allocator.alloc(f32, need_enc);
            errdefer allocator.free(self.proj);
            self.gate = try allocator.alloc(f32, need_ff);
            errdefer allocator.free(self.gate);
            self.up = try allocator.alloc(f32, need_ff);
            errdefer allocator.free(self.up);
            self.q8_scratch = try allocator.alloc(u8, need_q8);
        }

        pub fn deinit(self: *EncodeWorkspace, allocator: std.mem.Allocator) void {
            if (self.c1.len > 0) allocator.free(self.c1);
            if (self.c2.len > 0) allocator.free(self.c2);
            if (self.im2col.len > 0) allocator.free(self.im2col);
            if (self.norm.len > 0) allocator.free(self.norm);
            if (self.q.len > 0) allocator.free(self.q);
            if (self.k.len > 0) allocator.free(self.k);
            if (self.v.len > 0) allocator.free(self.v);
            if (self.attn_out.len > 0) allocator.free(self.attn_out);
            if (self.proj.len > 0) allocator.free(self.proj);
            if (self.gate.len > 0) allocator.free(self.gate);
            if (self.up.len > 0) allocator.free(self.up);
            if (self.q8_scratch.len > 0) allocator.free(self.q8_scratch);
            self.* = .{};
        }
    };

    /// Forward pass of Moonshine's variable-length waveform encoder (returns `[t_enc, d_model]`).
    pub fn encodeAudio(
        self: *const MoonshineModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        n_threads: usize,
    ) !struct { data: []f32, t_enc: usize } {
        var ws: EncodeWorkspace = .{};
        defer ws.deinit(allocator);
        return self.encodeAudioWithWorkspace(allocator, &ws, pcm_16k, n_threads);
    }

    /// 100% transpose-free, zero-scratch-allocation Moonshine waveform encoder!
    pub fn encodeAudioWithWorkspace(
        self: *const MoonshineModel,
        allocator: std.mem.Allocator,
        ws: *EncodeWorkspace,
        pcm_16k: []const f32,
        n_threads: usize,
    ) !struct { data: []f32, t_enc: usize } {
        const d = self.cfg.d_model;
        const h_dim = d / self.cfg.n_heads;
        const c2_ch = self.conv2_w.rows;

        if (pcm_16k.len < 384) return error.AudioTooShort;
        const t1 = (pcm_16k.len - 127) / 64 + 1;
        if (t1 < 7) return error.AudioTooShort;
        const t2 = (t1 - 7) / 3 + 1;
        if (t2 < 3) return error.AudioTooShort;
        const t_enc = (t2 - 3) / 2 + 1;

        try ws.ensureCapacity(allocator, t1, t2, t_enc, d, c2_ch, self.cfg.ff_dim);
        const c1 = ws.c1[0 .. t1 * d];
        const c2 = ws.c2[0 .. t2 * c2_ch];
        const norm = ws.norm[0 .. t_enc * d];
        const q = ws.q[0 .. t_enc * d];
        const k = ws.k[0 .. t_enc * d];
        const v = ws.v[0 .. t_enc * d];
        const attn_out = ws.attn_out[0 .. t_enc * d];
        const proj = ws.proj[0 .. t_enc * d];
        const gate = ws.gate[0 .. t_enc * self.cfg.ff_dim];
        const up = ws.up[0 .. t_enc * self.cfg.ff_dim];

        // Stage 1: Conv1d(1 -> d, k=127, s=64) directly into seq-first `[t1, d]` + SIMD tanh!
        try ops.conv1dSeqFirstScratch(allocator, pcm_16k, 1, pcm_16k.len, &self.conv1_w, null, 127, 64, 0, c1, ws.im2col, ws.q8_scratch, n_threads);
        {
            const V4 = @Vector(4, f32);
            const lo_v: V4 = @splat(-10.0);
            const hi_v: V4 = @splat(10.0);
            const two_v: V4 = @splat(2.0);
            const one_v: V4 = @splat(1.0);
            var i: usize = 0;
            while (i + 4 <= c1.len) : (i += 4) {
                const xv = @min(hi_v, @max(lo_v, @as(V4, c1[i..][0..4].*)));
                const e2x = @exp(two_v * xv);
                c1[i..][0..4].* = (e2x - one_v) / (e2x + one_v);
            }
            while (i < c1.len) : (i += 1) c1[i] = std.math.tanh(c1[i]);
        }

        // Stage 2: Seq-to-Seq Conv1d(d -> c2_ch, k=7, s=3) + multi-threaded GELU (zero transpose!)
        try ops.conv1dSeqToSeqScratch(allocator, c1, d, t1, &self.conv2_w, null, 7, 3, 0, c2, ws.im2col, ws.q8_scratch, n_threads);
        ops.geluInplaceMT(c2, n_threads);

        // Stage 3: Seq-to-Seq Conv1d(c2_ch -> d, k=3, s=2) + multi-threaded GELU (zero transpose!)
        const x = try allocator.alloc(f32, t_enc * d);
        errdefer allocator.free(x);
        try ops.conv1dSeqToSeqScratch(allocator, c2, c2_ch, t2, &self.conv3_w, null, 3, 2, 0, x, ws.im2col, ws.q8_scratch, n_threads);
        ops.geluInplaceMT(x, n_threads);

        for (self.enc_blocks) |*blk| {
            ops.rmsNormMT(x, blk.norm1_w, norm, t_enc, d, 1e-5, n_threads);
            const qkv = [_]gemm.LinearTarget{
                .{ .w = &blk.q_w, .bias = null, .y = q },
                .{ .w = &blk.k_w, .bias = null, .y = k },
                .{ .w = &blk.v_w, .bias = null, .y = v },
            };
            gemm.linearForwardMultiEx(t_enc, norm, &qkv, ws.q8_scratch, n_threads);
            ops.applyRoPE(q, t_enc, self.cfg.n_heads, h_dim, self.cfg.rotary_dim, 0, self.cfg.rope_theta);
            ops.applyRoPE(k, t_enc, self.cfg.n_heads, h_dim, self.cfg.rotary_dim, 0, self.cfg.rope_theta);
            ops.flashAttentionMT(q, k, v, attn_out, t_enc, t_enc, self.cfg.n_heads, h_dim, false, 0, null, n_threads);
            gemm.linearForwardEx(t_enc, &blk.o_w, attn_out, null, proj, 0, blk.o_w.rows, ws.q8_scratch, n_threads);
            ops.addInplace(x, proj);

            ops.rmsNormMT(x, blk.norm2_w, norm, t_enc, d, 1e-5, n_threads);
            const gu = [_]gemm.LinearTarget{
                .{ .w = &blk.gate_w, .bias = null, .y = gate },
                .{ .w = &blk.up_w, .bias = null, .y = up },
            };
            gemm.linearForwardMultiEx(t_enc, norm, &gu, ws.q8_scratch, n_threads);
            ops.swiglu(gate, up, gate);
            gemm.linearForwardEx(t_enc, &blk.down_w, gate, null, proj, 0, blk.down_w.rows, ws.q8_scratch, n_threads);
            ops.addInplace(x, proj);
        }

        ops.rmsNormMT(x, self.enc_norm_w, x, t_enc, d, 1e-5, n_threads);
        return .{ .data = x, .t_enc = t_enc };
    }

    /// Precompute ALL Moonshine decoder layers' cross-attention K/V projections in ONE fused barrier!
    pub fn precomputeCrossKV(
        self: *const MoonshineModel,
        enc_hidden: []const f32,
        t_enc: usize,
        cross_kv: *kv.CrossKVCache,
        n_threads: usize,
    ) void {
        self.precomputeCrossKVWithScratch(enc_hidden, t_enc, cross_kv, null, n_threads);
    }

    pub fn precomputeCrossKVWithScratch(
        self: *const MoonshineModel,
        enc_hidden: []const f32,
        t_enc: usize,
        cross_kv: *kv.CrossKVCache,
        q8_scratch: ?[]u8,
        n_threads: usize,
    ) void {
        cross_kv.enc_len = t_enc;
        var targets_buf: [64]gemm.LinearTarget = undefined;
        var n_t: usize = 0;
        for (self.dec_blocks, 0..) |*blk, li| {
            if (n_t + 2 <= targets_buf.len) {
                targets_buf[n_t] = .{ .w = &blk.cross_k_w, .bias = null, .y = cross_kv.layerK(li) };
                targets_buf[n_t + 1] = .{ .w = &blk.cross_v_w, .bias = null, .y = cross_kv.layerV(li) };
                n_t += 2;
            } else {
                gemm.linearForwardEx(t_enc, &blk.cross_k_w, enc_hidden, null, cross_kv.layerK(li), 0, blk.cross_k_w.rows, q8_scratch, n_threads);
                gemm.linearForwardEx(t_enc, &blk.cross_v_w, enc_hidden, null, cross_kv.layerV(li), 0, blk.cross_v_w.rows, q8_scratch, n_threads);
            }
        }
        if (n_t > 0) {
            gemm.linearForwardMultiEx(t_enc, enc_hidden, targets_buf[0..n_t], q8_scratch, n_threads);
        }
    }

    /// Reusable scratch workspace for zero-allocation autoregressive Moonshine decoding.
    pub const DecodeWorkspace = struct {
        x: []f32 = &.{},
        norm: []f32 = &.{},
        q: []f32 = &.{},
        attn_out: []f32 = &.{},
        proj: []f32 = &.{},
        gate: []f32 = &.{},
        up: []f32 = &.{},
        q8_scratch: []u8 = &.{},

        pub fn init(allocator: std.mem.Allocator, d: usize, ff_dim: usize) !DecodeWorkspace {
            const x = try allocator.alloc(f32, d);
            errdefer allocator.free(x);
            const norm = try allocator.alloc(f32, d);
            errdefer allocator.free(norm);
            const q = try allocator.alloc(f32, d);
            errdefer allocator.free(q);
            const attn_out = try allocator.alloc(f32, d);
            errdefer allocator.free(attn_out);
            const proj = try allocator.alloc(f32, d);
            errdefer allocator.free(proj);
            const gate = try allocator.alloc(f32, ff_dim);
            errdefer allocator.free(gate);
            const up = try allocator.alloc(f32, ff_dim);
            errdefer allocator.free(up);
            const max_k = @max(d, ff_dim);
            const q8_scratch = try allocator.alloc(u8, ((max_k + 31) / 32) * 34);
            return .{ .x = x, .norm = norm, .q = q, .attn_out = attn_out, .proj = proj, .gate = gate, .up = up, .q8_scratch = q8_scratch };
        }

        pub fn deinit(self: *DecodeWorkspace, allocator: std.mem.Allocator) void {
            if (self.x.len > 0) allocator.free(self.x);
            if (self.norm.len > 0) allocator.free(self.norm);
            if (self.q.len > 0) allocator.free(self.q);
            if (self.attn_out.len > 0) allocator.free(self.attn_out);
            if (self.proj.len > 0) allocator.free(self.proj);
            if (self.gate.len > 0) allocator.free(self.gate);
            if (self.up.len > 0) allocator.free(self.up);
            if (self.q8_scratch.len > 0) allocator.free(self.q8_scratch);
            self.* = .{};
        }
    };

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
        var ws = try DecodeWorkspace.init(allocator, self.cfg.d_model, self.cfg.ff_dim);
        defer ws.deinit(allocator);
        return self.decodeStepWithWorkspace(&ws, token_id, cross_kv, self_kv, logits_out, n_threads);
    }

    /// Zero-allocation autoregressive Moonshine decoder step writing K/V directly into `self_kv`!
    pub fn decodeStepWithWorkspace(
        self: *const MoonshineModel,
        ws: *DecodeWorkspace,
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
        const safe_id = @min(@as(usize, token_id), self.embed_tokens.rows - 1);
        quant.dequantizeRow(self.embed_tokens.qtype, self.embed_tokens.rowSlice(safe_id), ws.x);

        const new_len = pos + 1;
        for (self.dec_blocks, 0..) |*blk, li| {
            // 1. Causal Self-Attention with fused QKV writing directly into self_kv + RoPE
            ops.rmsNorm(ws.x, blk.norm1_w, ws.norm, 1, d, 1e-5);
            const k_slot = self_kv.slotK(li, pos);
            const v_slot = self_kv.slotV(li, pos);
            const qkv = [_]gemm.LinearTarget{
                .{ .w = &blk.q_w, .bias = null, .y = ws.q },
                .{ .w = &blk.k_w, .bias = null, .y = k_slot },
                .{ .w = &blk.v_w, .bias = null, .y = v_slot },
            };
            gemm.linearForwardMultiEx(1, ws.norm, &qkv, ws.q8_scratch, n_threads);
            ops.applyRoPE(ws.q, 1, self.cfg.n_heads, h_dim, self.cfg.rotary_dim, pos, self.cfg.rope_theta);
            ops.applyRoPE(k_slot, 1, self.cfg.n_heads, h_dim, self.cfg.rotary_dim, pos, self.cfg.rope_theta);
            ops.flashAttentionMT(ws.q, self_kv.layerKPrefix(li, new_len), self_kv.layerVPrefix(li, new_len), ws.attn_out, 1, new_len, self.cfg.n_heads, h_dim, true, pos, null, n_threads);
            gemm.linearForwardEx(1, &blk.o_w, ws.attn_out, null, ws.proj, 0, blk.o_w.rows, ws.q8_scratch, n_threads);
            ops.addInplace(ws.x, ws.proj);

            // 2. Cross-Attention
            ops.rmsNorm(ws.x, blk.norm2_w, ws.norm, 1, d, 1e-5);
            gemm.linearForwardEx(1, &blk.cross_q_w, ws.norm, null, ws.q, 0, blk.cross_q_w.rows, ws.q8_scratch, n_threads);
            ops.flashAttentionMT(ws.q, cross_kv.layerK(li), cross_kv.layerV(li), ws.attn_out, 1, cross_kv.enc_len, self.cfg.n_heads, h_dim, false, 0, null, n_threads);
            gemm.linearForwardEx(1, &blk.cross_o_w, ws.attn_out, null, ws.proj, 0, blk.cross_o_w.rows, ws.q8_scratch, n_threads);
            ops.addInplace(ws.x, ws.proj);

            // 3. Fused Gate/Up SwiGLU MLP
            ops.rmsNorm(ws.x, blk.norm3_w, ws.norm, 1, d, 1e-5);
            const gu = [_]gemm.LinearTarget{
                .{ .w = &blk.gate_w, .bias = null, .y = ws.gate },
                .{ .w = &blk.up_w, .bias = null, .y = ws.up },
            };
            gemm.linearForwardMultiEx(1, ws.norm, &gu, ws.q8_scratch, n_threads);
            ops.swiglu(ws.gate, ws.up, ws.gate);
            gemm.linearForwardEx(1, &blk.down_w, ws.gate, null, ws.proj, 0, blk.down_w.rows, ws.q8_scratch, n_threads);
            ops.addInplace(ws.x, ws.proj);
        }
        self_kv.len = new_len;

        ops.rmsNorm(ws.x, self.dec_norm_w, ws.norm, 1, d, 1e-5);
        gemm.linearForwardEx(1, &self.embed_tokens, ws.norm, null, logits_out[0..self.cfg.vocab_size], 0, self.cfg.vocab_size, ws.q8_scratch, n_threads);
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
        var enc_ws: EncodeWorkspace = .{};
        defer enc_ws.deinit(allocator);
        const enc = try self.encodeAudioWithWorkspace(allocator, &enc_ws, pcm_16k, n_threads);
        defer allocator.free(enc.data);

        var cross_kv = try kv.CrossKVCache.init(allocator, self.dec_blocks.len, enc.t_enc, self.cfg.d_model);
        defer cross_kv.deinit(allocator);
        self.precomputeCrossKVWithScratch(enc.data, enc.t_enc, &cross_kv, enc_ws.q8_scratch, n_threads);

        const cap_steps = @max(@as(usize, 8), max_tokens + 2);
        var self_kv = try kv.SelfKVCache.init(allocator, self.dec_blocks.len, cap_steps, self.cfg.d_model);
        defer self_kv.deinit(allocator);

        const logits = try allocator.alloc(f32, self.cfg.vocab_size);
        defer allocator.free(logits);

        var generated: std.ArrayList(u32) = .empty;
        defer generated.deinit(allocator);

        var ws = try DecodeWorkspace.init(allocator, self.cfg.d_model, self.cfg.ff_dim);
        defer ws.deinit(allocator);

        const decoder_mod = @import("../decode/decoder.zig");
        var cur_tok = bos_token;
        for (0..max_tokens) |_| {
            try self.decodeStepWithWorkspace(&ws, cur_tok, &cross_kv, &self_kv, logits, n_threads);
            // SIMD max + exact argmax over 32k Moonshine vocabulary
            var mv: @Vector(4, f32) = @splat(-std.math.inf(f32));
            var li: usize = 0;
            while (li + 4 <= logits.len) : (li += 4) {
                mv = @max(mv, @as(@Vector(4, f32), logits[li..][0..4].*));
            }
            var best_val: f32 = @reduce(.Max, mv);
            while (li < logits.len) : (li += 1) {
                if (logits[li] > best_val) best_val = logits[li];
            }
            var best_id: u32 = 0;
            for (logits, 0..) |v, idx| {
                if (v == best_val) {
                    best_id = @intCast(idx);
                    break;
                }
            }
            if (best_id == eos_token) break;
            try generated.append(allocator, best_id);
            if (decoder_mod.hasRepetitionLoop(generated.items)) break;
            cur_tok = best_id;
        }
        return self.tokenizer.decode(allocator, generated.items);
    }
};

/// Detect whether a safetensors header belongs to a Moonshine checkpoint.
pub fn isMoonshineSafetensors(parsed: *const st.ParsedSafetensors) bool {
    return (parsed.entries.contains("model.encoder.conv1.weight") or parsed.entries.contains("encoder.conv1.weight")) and
        (parsed.entries.contains("model.encoder.conv3.weight") or parsed.entries.contains("encoder.conv3.weight"));
}

fn loadVecF32FromSt(allocator: std.mem.Allocator, dtype: @import("../tensor/quant.zig").QuantType, count: usize, payload: []const u8) ![]f32 {
    const quant = @import("../tensor/quant.zig");
    const out = try allocator.alloc(f32, count);
    quant.dequantizeRow(dtype, payload, out);
    return out;
}

fn loadMatFromSt(allocator: std.mem.Allocator, dtype: @import("../tensor/quant.zig").QuantType, rows: usize, cols: usize, payload: []const u8, borrow: bool) !WeightMatrix {
    if (borrow) return .{ .rows = rows, .cols = cols, .qtype = dtype, .bytes = payload, .owned = false };
    const buf = try allocator.dupe(u8, payload);
    return .{ .rows = rows, .cols = cols, .qtype = dtype, .bytes = buf, .owned = true };
}

/// Zero-copy `mmap` Moonshine `.safetensors` loader! Returns `null` if `path` is not a Moonshine
/// checkpoint (inspecting only the mapped header with zero full-file copies!).
pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !?MoonshineModel {
    const mmap_io = std.Io.Threaded.global_single_threaded.io();
    if (std.Io.Dir.cwd().openFile(mmap_io, path, .{ .mode = .read_only })) |file| {
        const stat_res = file.stat(mmap_io) catch null;
        if (stat_res) |st_info| {
            const file_len: usize = @intCast(@min(st_info.size, st.max_file_bytes));
            if (file_len >= 16 and file_len == st_info.size) {
                if (file.createMemoryMap(mmap_io, .{
                    .len = file_len,
                    .protection = .{ .read = true, .write = false },
                    .populate = false,
                })) |mm| {
                    var mapped = mm;
                    if (!st.isSafetensors(mapped.memory)) {
                        mapped.destroy(mmap_io);
                        file.close(mmap_io);
                        return null;
                    }
                    var parsed = st.parseHeader(allocator, mapped.memory) catch {
                        mapped.destroy(mmap_io);
                        file.close(mmap_io);
                        return null;
                    };
                    const is_ms = isMoonshineSafetensors(&parsed);
                    parsed.deinit(allocator);
                    if (!is_ms) {
                        mapped.destroy(mmap_io);
                        file.close(mmap_io);
                        return null;
                    }
                    var vocab_bytes: ?[]u8 = null;
                    defer if (vocab_bytes) |vb| allocator.free(vb);
                    if (std.fs.path.dirname(path)) |dir| {
                        const vp = try std.fs.path.join(allocator, &.{ dir, "vocab.json" });
                        defer allocator.free(vp);
                        vocab_bytes = std.Io.Dir.cwd().readFileAlloc(io, vp, allocator, .limited(32 * 1024 * 1024)) catch null;
                    }
                    var m = loadFromSafetensorsBorrowed(allocator, mapped.memory, vocab_bytes) catch |err| {
                        mapped.destroy(mmap_io);
                        file.close(mmap_io);
                        return err;
                    };
                    m.backing = .{ .mmap = .{ .file = file, .map = mapped } };
                    return m;
                } else |_| {}
            }
        }
        file.close(mmap_io);
    } else |_| {}

    // Fallback: single-buffer zero-copy heap load
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(st.max_file_bytes)) catch return null;
    if (!st.isSafetensors(bytes)) {
        allocator.free(bytes);
        return null;
    }
    var parsed = st.parseHeader(allocator, bytes) catch {
        allocator.free(bytes);
        return null;
    };
    const is_ms = isMoonshineSafetensors(&parsed);
    parsed.deinit(allocator);
    if (!is_ms) {
        allocator.free(bytes);
        return null;
    }
    var vocab_bytes: ?[]u8 = null;
    defer if (vocab_bytes) |vb| allocator.free(vb);
    if (std.fs.path.dirname(path)) |dir| {
        const vp = try std.fs.path.join(allocator, &.{ dir, "vocab.json" });
        defer allocator.free(vp);
        vocab_bytes = std.Io.Dir.cwd().readFileAlloc(io, vp, allocator, .limited(32 * 1024 * 1024)) catch null;
    }
    var m = loadFromSafetensorsBorrowed(allocator, bytes, vocab_bytes) catch |err| {
        allocator.free(bytes);
        return err;
    };
    m.backing = .{ .heap = bytes };
    return m;
}

/// Load a Moonshine ASR model directly from HuggingFace `.safetensors` bytes (copies weights).
pub fn loadFromSafetensors(allocator: std.mem.Allocator, bytes: []const u8, vocab_json: ?[]const u8) !MoonshineModel {
    return loadFromSafetensorsInternal(allocator, bytes, vocab_json, false);
}

/// Zero-copy Moonshine `.safetensors` loader borrowing weight slices directly from `bytes`.
pub fn loadFromSafetensorsBorrowed(allocator: std.mem.Allocator, bytes: []const u8, vocab_json: ?[]const u8) !MoonshineModel {
    return loadFromSafetensorsInternal(allocator, bytes, vocab_json, true);
}

fn loadFromSafetensorsInternal(allocator: std.mem.Allocator, bytes: []const u8, vocab_json: ?[]const u8, borrow: bool) !MoonshineModel {
    var parsed = try st.parseHeader(allocator, bytes);
    defer parsed.deinit(allocator);

    var cfg = MoonshineConfig{};
    var max_enc: usize = 0;
    var max_dec: usize = 0;
    var found_enc = false;
    var found_dec = false;

    var it = parsed.entries.valueIterator();
    while (it.next()) |e| {
        const name = if (std.mem.startsWith(u8, e.name, "model.")) e.name["model.".len..] else e.name;
        if (std.mem.eql(u8, name, "encoder.conv1.weight") and e.shape.len >= 2) {
            cfg.d_model = e.shape[0];
        } else if (std.mem.eql(u8, name, "decoder.embed_tokens.weight") and e.shape.len == 2) {
            cfg.vocab_size = e.shape[0];
            cfg.d_model = e.shape[1];
        } else if (std.mem.startsWith(u8, name, "encoder.layers.")) {
            const rest = name["encoder.layers.".len..];
            if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
                if (std.fmt.parseInt(usize, rest[0..dot], 10)) |idx| {
                    found_enc = true;
                    if (idx > max_enc) max_enc = idx;
                    const suf = rest[dot + 1 ..];
                    if ((std.mem.eql(u8, suf, "mlp.gate_proj.weight") or std.mem.eql(u8, suf, "mlp.fc1.weight")) and e.shape.len == 2) {
                        cfg.ff_dim = e.shape[0];
                    }
                } else |_| {}
            }
        } else if (std.mem.startsWith(u8, name, "decoder.layers.")) {
            const rest = name["decoder.layers.".len..];
            if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
                if (std.fmt.parseInt(usize, rest[0..dot], 10)) |idx| {
                    found_dec = true;
                    if (idx > max_dec) max_dec = idx;
                } else |_| {}
            }
        }
    }
    if (found_enc) cfg.enc_layers = max_enc + 1;
    if (found_dec) cfg.dec_layers = max_dec + 1;
    cfg.n_heads = if (cfg.d_model % 8 == 0) 8 else @max(@as(usize, 1), cfg.d_model / 32);
    cfg.rotary_dim = @min(@as(usize, 32), cfg.d_model / cfg.n_heads);

    const tokenizer = if (vocab_json) |vj|
        try st.loadVocabJson(allocator, vj, @intCast(cfg.vocab_size))
    else
        try tok_mod.Tokenizer.initSynthetic(allocator, @intCast(cfg.vocab_size));
    errdefer {
        var tk = tokenizer;
        tk.deinit(allocator);
    }

    const enc_blocks = try allocator.alloc(MoonshineEncBlock, cfg.enc_layers);
    for (enc_blocks) |*b| b.* = .{};
    const dec_blocks = try allocator.alloc(MoonshineDecBlock, cfg.dec_layers);
    for (dec_blocks) |*b| b.* = .{};

    var model = MoonshineModel{
        .cfg = cfg,
        .tokenizer = tokenizer,
        .enc_blocks = enc_blocks,
        .dec_blocks = dec_blocks,
    };
    errdefer model.deinit(allocator);

    var it2 = parsed.entries.valueIterator();
    while (it2.next()) |e| {
        const name = if (std.mem.startsWith(u8, e.name, "model.")) e.name["model.".len..] else e.name;
        const payload = bytes[e.data_start..e.data_end];
        var rows: usize = 1;
        var cols: usize = 1;
        var nelems: usize = 1;
        for (e.shape) |d| nelems *= d;
        if (e.shape.len == 1) {
            cols = e.shape[0];
        } else if (e.shape.len == 2) {
            rows = e.shape[0];
            cols = e.shape[1];
        } else if (e.shape.len == 3) {
            rows = e.shape[0];
            cols = e.shape[1] * e.shape[2];
        }

        if (std.mem.eql(u8, name, "encoder.conv1.weight")) {
            model.conv1_w.deinit(allocator);
            model.conv1_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, name, "encoder.conv2.weight")) {
            model.conv2_w.deinit(allocator);
            model.conv2_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, name, "encoder.conv3.weight")) {
            model.conv3_w.deinit(allocator);
            model.conv3_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, name, "encoder.layer_norm.weight") or std.mem.eql(u8, name, "encoder.final_norm.weight")) {
            if (model.enc_norm_w.len > 0) allocator.free(model.enc_norm_w);
            model.enc_norm_w = try loadVecF32FromSt(allocator, e.dtype, nelems, payload);
        } else if (std.mem.eql(u8, name, "decoder.embed_tokens.weight")) {
            model.embed_tokens.deinit(allocator);
            model.embed_tokens = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, name, "decoder.norm.weight") or std.mem.eql(u8, name, "decoder.final_norm.weight")) {
            if (model.dec_norm_w.len > 0) allocator.free(model.dec_norm_w);
            model.dec_norm_w = try loadVecF32FromSt(allocator, e.dtype, nelems, payload);
        } else if (std.mem.startsWith(u8, name, "encoder.layers.")) {
            const rest = name["encoder.layers.".len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
            const idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch continue;
            if (idx >= model.enc_blocks.len) continue;
            const blk = &model.enc_blocks[idx];
            const suf = rest[dot + 1 ..];
            if (std.mem.eql(u8, suf, "input_layernorm.weight")) {
                if (blk.norm1_w.len > 0) allocator.free(blk.norm1_w);
                blk.norm1_w = try loadVecF32FromSt(allocator, e.dtype, nelems, payload);
            } else if (std.mem.eql(u8, suf, "self_attn.q_proj.weight")) {
                blk.q_w.deinit(allocator);
                blk.q_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "self_attn.k_proj.weight")) {
                blk.k_w.deinit(allocator);
                blk.k_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "self_attn.v_proj.weight")) {
                blk.v_w.deinit(allocator);
                blk.v_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "self_attn.o_proj.weight")) {
                blk.o_w.deinit(allocator);
                blk.o_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "post_attention_layernorm.weight")) {
                if (blk.norm2_w.len > 0) allocator.free(blk.norm2_w);
                blk.norm2_w = try loadVecF32FromSt(allocator, e.dtype, nelems, payload);
            } else if (std.mem.eql(u8, suf, "mlp.gate_proj.weight")) {
                blk.gate_w.deinit(allocator);
                blk.gate_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "mlp.up_proj.weight")) {
                blk.up_w.deinit(allocator);
                blk.up_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "mlp.down_proj.weight")) {
                blk.down_w.deinit(allocator);
                blk.down_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            }
        } else if (std.mem.startsWith(u8, name, "decoder.layers.")) {
            const rest = name["decoder.layers.".len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
            const idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch continue;
            if (idx >= model.dec_blocks.len) continue;
            const blk = &model.dec_blocks[idx];
            const suf = rest[dot + 1 ..];
            if (std.mem.eql(u8, suf, "input_layernorm.weight")) {
                if (blk.norm1_w.len > 0) allocator.free(blk.norm1_w);
                blk.norm1_w = try loadVecF32FromSt(allocator, e.dtype, nelems, payload);
            } else if (std.mem.eql(u8, suf, "self_attn.q_proj.weight")) {
                blk.q_w.deinit(allocator);
                blk.q_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "self_attn.k_proj.weight")) {
                blk.k_w.deinit(allocator);
                blk.k_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "self_attn.v_proj.weight")) {
                blk.v_w.deinit(allocator);
                blk.v_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "self_attn.o_proj.weight")) {
                blk.o_w.deinit(allocator);
                blk.o_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "post_attention_layernorm.weight")) {
                if (blk.norm2_w.len > 0) allocator.free(blk.norm2_w);
                blk.norm2_w = try loadVecF32FromSt(allocator, e.dtype, nelems, payload);
            } else if (std.mem.eql(u8, suf, "encoder_attn.q_proj.weight")) {
                blk.cross_q_w.deinit(allocator);
                blk.cross_q_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "encoder_attn.k_proj.weight")) {
                blk.cross_k_w.deinit(allocator);
                blk.cross_k_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "encoder_attn.v_proj.weight")) {
                blk.cross_v_w.deinit(allocator);
                blk.cross_v_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "encoder_attn.o_proj.weight")) {
                blk.cross_o_w.deinit(allocator);
                blk.cross_o_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "final_layernorm.weight")) {
                if (blk.norm3_w.len > 0) allocator.free(blk.norm3_w);
                blk.norm3_w = try loadVecF32FromSt(allocator, e.dtype, nelems, payload);
            } else if (std.mem.eql(u8, suf, "mlp.gate_proj.weight")) {
                blk.gate_w.deinit(allocator);
                blk.gate_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "mlp.up_proj.weight")) {
                blk.up_w.deinit(allocator);
                blk.up_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            } else if (std.mem.eql(u8, suf, "mlp.down_proj.weight")) {
                blk.down_w.deinit(allocator);
                blk.down_w = try loadMatFromSt(allocator, e.dtype, rows, cols, payload, borrow);
            }
        }
    }
    return model;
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
