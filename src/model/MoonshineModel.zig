//! Moonshine ASR Architecture (variable-length waveform Conv1d stem + RoPE + LayerNorm + GELU/SwiGLU
//! encoder-decoder, `.safetensors`). Unlike Whisper's fixed 30s window, Moonshine processes only
//! the exact audio duration — 5x faster on short utterances with zero 30s padding waste!
const std = @import("std");
const ingest = @import("../audio/ingest.zig");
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
    bos: u32 = 1,
    eos: u32 = 2,
    max_positions: usize = 194,
};

pub const MoonshineEncBlock = struct {
    norm1_w: []f32 = &.{},
    q_w: WeightMatrix = .{},
    k_w: WeightMatrix = .{},
    v_w: WeightMatrix = .{},
    o_w: WeightMatrix = .{},
    norm2_w: []f32 = &.{},
    fc1_w: WeightMatrix = .{},
    fc2_w: WeightMatrix = .{},
    fc1_b: []f32 = &.{},
    fc2_b: []f32 = &.{},

    pub fn deinit(self: *MoonshineEncBlock, a: std.mem.Allocator) void {
        if (self.norm1_w.len > 0) a.free(self.norm1_w);
        self.q_w.deinit(a);
        self.k_w.deinit(a);
        self.v_w.deinit(a);
        self.o_w.deinit(a);
        if (self.norm2_w.len > 0) a.free(self.norm2_w);
        self.fc1_w.deinit(a);
        self.fc2_w.deinit(a);
        a.free(self.fc1_b);
        a.free(self.fc2_b);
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
    fc1_w: WeightMatrix = .{},
    fc2_w: WeightMatrix = .{},
    fc1_b: []f32 = &.{},
    fc2_b: []f32 = &.{},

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
        self.fc1_w.deinit(a);
        self.fc2_w.deinit(a);
        a.free(self.fc1_b);
        a.free(self.fc2_b);
    }
};

pub const MoonshineModel = struct {
    cfg: MoonshineConfig,
    tokenizer: tok_mod.Tokenizer,
    // 3-stage waveform Conv1d frontend: s=64 (k=127), s=3 (k=7), s=2 (k=3) => total downsample 384x (~41.67 Hz)
    group_w: []f32 = &.{},
    group_b: []f32 = &.{},
    conv2_b: []f32 = &.{},
    conv3_b: []f32 = &.{},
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
        a.free(self.group_w);
        a.free(self.group_b);
        a.free(self.conv2_b);
        a.free(self.conv3_b);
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
    const Cancel = ?*const std.atomic.Value(bool);
    fn check(flag: Cancel) !void {
        if (flag) |f| if (f.load(.acquire)) return error.Cancelled;
    }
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
            var next: EncodeWorkspace = .{};
            errdefer next.deinit(allocator);
            next.c1 = try allocator.alloc(f32, need_c1);
            next.c2 = try allocator.alloc(f32, need_c2);
            next.im2col = try allocator.alloc(f32, need_i2c);
            next.norm = try allocator.alloc(f32, need_enc);
            next.q = try allocator.alloc(f32, need_enc);
            next.k = try allocator.alloc(f32, need_enc);
            next.v = try allocator.alloc(f32, need_enc);
            next.attn_out = try allocator.alloc(f32, need_enc);
            next.proj = try allocator.alloc(f32, need_enc);
            next.gate = try allocator.alloc(f32, need_ff);
            next.q8_scratch = try allocator.alloc(u8, need_q8);
            self.deinit(allocator);
            self.* = next;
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
        return self.encodeInto(allocator, ws, pcm_16k, n_threads, null, null);
    }

    fn encodeInto(self: *const MoonshineModel, allocator: std.mem.Allocator, ws: *EncodeWorkspace, pcm_16k: []const f32, n_threads: usize, storage: ?*std.ArrayList(f32), cancel: Cancel) !struct { data: []f32, t_enc: usize } {
        try check(cancel);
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

        // GroupNorm with one group spans all channels and time positions.
        var sum: f64 = 0;
        for (c1) |v1| sum += v1;
        const count: f64 = @floatFromInt(c1.len);
        const mean = sum / count;
        var sq: f64 = 0;
        for (c1) |v1| sq += (v1 - mean) * (v1 - mean);
        const inv = 1.0 / @sqrt(sq / count + 1e-5);
        for (0..t1) |t| for (c1[t * d ..][0..d], self.group_w, self.group_b) |*v1, g, b| {
            v1.* = @floatCast((v1.* - mean) * inv * g + b);
        };

        // Stage 2: Seq-to-Seq Conv1d(d -> c2_ch, k=7, s=3) + multi-threaded GELU (zero transpose!)
        try ops.conv1dSeqToSeqScratch(allocator, c1, d, t1, &self.conv2_w, self.conv2_b, 7, 3, 0, c2, ws.im2col, ws.q8_scratch, n_threads);
        ops.geluInplaceMT(c2, n_threads);

        // Stage 3: Seq-to-Seq Conv1d(c2_ch -> d, k=3, s=2) + multi-threaded GELU (zero transpose!)
        const x = if (storage) |buf| blk: {
            try buf.resize(allocator, t_enc * d);
            break :blk buf.items;
        } else try allocator.alloc(f32, t_enc * d);
        errdefer if (storage == null) allocator.free(x);
        try ops.conv1dSeqToSeqScratch(allocator, c2, c2_ch, t2, &self.conv3_w, self.conv3_b, 3, 2, 0, x, ws.im2col, ws.q8_scratch, n_threads);
        ops.geluInplaceMT(x, n_threads);

        for (self.enc_blocks) |*blk| {
            try check(cancel);
            ops.layerNormMT(x, blk.norm1_w, &.{}, norm, t_enc, d, 1e-5, n_threads);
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

            ops.layerNormMT(x, blk.norm2_w, &.{}, norm, t_enc, d, 1e-5, n_threads);
            gemm.linearForwardEx(t_enc, &blk.fc1_w, norm, blk.fc1_b, gate, 0, blk.fc1_w.rows, ws.q8_scratch, n_threads);
            ops.geluInplaceMT(gate, n_threads);
            gemm.linearForwardEx(t_enc, &blk.fc2_w, gate, blk.fc2_b, proj, 0, blk.fc2_w.rows, ws.q8_scratch, n_threads);
            ops.addInplace(x, proj);
        }

        ops.layerNormMT(x, self.enc_norm_w, &.{}, x, t_enc, d, 1e-5, n_threads);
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
        cancelled: Cancel = null,
        x: []f32 = &.{},
        norm: []f32 = &.{},
        q: []f32 = &.{},
        attn_out: []f32 = &.{},
        proj: []f32 = &.{},
        gate: []f32 = &.{},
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
            const gate = try allocator.alloc(f32, 2 * ff_dim);
            errdefer allocator.free(gate);
            const max_k = @max(d, ff_dim);
            const q8_scratch = try allocator.alloc(u8, ((max_k + 31) / 32) * 34);
            return .{ .x = x, .norm = norm, .q = q, .attn_out = attn_out, .proj = proj, .gate = gate, .q8_scratch = q8_scratch };
        }

        pub fn deinit(self: *DecodeWorkspace, allocator: std.mem.Allocator) void {
            if (self.x.len > 0) allocator.free(self.x);
            if (self.norm.len > 0) allocator.free(self.norm);
            if (self.q.len > 0) allocator.free(self.q);
            if (self.attn_out.len > 0) allocator.free(self.attn_out);
            if (self.proj.len > 0) allocator.free(self.proj);
            if (self.gate.len > 0) allocator.free(self.gate);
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
            try check(ws.cancelled);
            // 1. Causal Self-Attention with fused QKV writing directly into self_kv + RoPE
            ops.layerNorm(ws.x, blk.norm1_w, &.{}, ws.norm, 1, d, 1e-5);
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
            ops.layerNorm(ws.x, blk.norm2_w, &.{}, ws.norm, 1, d, 1e-5);
            gemm.linearForwardEx(1, &blk.cross_q_w, ws.norm, null, ws.q, 0, blk.cross_q_w.rows, ws.q8_scratch, n_threads);
            ops.flashAttentionMT(ws.q, cross_kv.layerK(li), cross_kv.layerV(li), ws.attn_out, 1, cross_kv.enc_len, self.cfg.n_heads, h_dim, false, 0, null, n_threads);
            gemm.linearForwardEx(1, &blk.cross_o_w, ws.attn_out, null, ws.proj, 0, blk.cross_o_w.rows, ws.q8_scratch, n_threads);
            ops.addInplace(ws.x, ws.proj);

            // 3. Fused Gate/Up SwiGLU MLP
            ops.layerNorm(ws.x, blk.norm3_w, &.{}, ws.norm, 1, d, 1e-5);
            gemm.linearForwardEx(1, &blk.fc1_w, ws.norm, blk.fc1_b, ws.gate, 0, blk.fc1_w.rows, ws.q8_scratch, n_threads);
            const hidden = ws.gate[0..self.cfg.ff_dim];
            ops.swiglu(ws.gate[self.cfg.ff_dim..], hidden, hidden);
            gemm.linearForwardEx(1, &blk.fc2_w, hidden, blk.fc2_b, ws.proj, 0, blk.fc2_w.rows, ws.q8_scratch, n_threads);
            ops.addInplace(ws.x, ws.proj);
        }
        self_kv.len = new_len;

        ops.layerNorm(ws.x, self.dec_norm_w, &.{}, ws.norm, 1, d, 1e-5);
        gemm.linearForwardEx(1, &self.embed_tokens, ws.norm, null, logits_out[0..self.cfg.vocab_size], 0, self.cfg.vocab_size, ws.q8_scratch, n_threads);
    }

    const transcriber = @import("../decode/Transcriber.zig");
    const Segment = transcriber.Segment;
    pub const Window = struct {
        text: []u8,
        stop: enum { eos, limit, repetition },
        token_count: usize = 0,
        log_sum: f64 = 0,

        fn append(a: std.mem.Allocator, first: Window, second: Window, budget: usize) !?Window {
            if (first.token_count + second.token_count > budget) return null;
            return .{
                .text = try std.mem.join(a, " ", &.{ std.mem.trim(u8, first.text, " "), std.mem.trim(u8, second.text, " ") }),
                .stop = .eos,
                .token_count = first.token_count + second.token_count,
                .log_sum = first.log_sum + second.log_sum,
            };
        }
    };
    const max_samples = 160000;
    const min_samples = 895;

    // Prefer a quiet 40 ms interval in the last quarter of the window,
    // leaving enough samples for the convolutional stem on the next pass.
    fn boundary(samples: []const f32, limit: usize) usize {
        if (samples.len <= limit) return samples.len;
        const last = @min(limit, samples.len - min_samples);
        var best = last;
        var energy = std.math.inf(f64);
        var i = last;
        while (i >= @max(min_samples, last * 3 / 4)) : (i -= 160) {
            var e: f64 = 0;
            for (samples[i - 320 .. i + 320]) |x| e += @as(f64, x) * x;
            if (e < energy) {
                best = i;
                energy = e;
            }
        }
        return best;
    }

    pub fn transcribeSegments(self: *const MoonshineModel, a: std.mem.Allocator, samples: []const f32, bos: u32, eos: u32, budget: usize, threads: usize) ![]Segment {
        const result = try self.transcribeSource(a, .{ .mono = samples }, .{ .remove_dc = false }, bos, eos, budget, threads, .{});
        return result.segments;
    }

    const Recording = struct { segments: []Segment, duration_ms: u32, segment_count: u32, inference_ms: f64, stats: transcriber.WindowStats, low_confidence_windows: u32 };

    pub fn transcribeSource(self: *const MoonshineModel, a: std.mem.Allocator, source: ingest.Source, pre: ingest.PreprocessOptions, bos: u32, eos: u32, budget: usize, threads: usize, output: transcriber.SegmentOutput) !Recording {
        if (output.callback_only and output.callback == null) return error.InvalidArgument;
        if (budget == 0 or bos >= self.cfg.vocab_size or eos >= self.cfg.vocab_size) return error.InvalidArgument;
        var stream = WindowDecoder{ .output = output, .a = a, .model = self, .bos = bos, .eos = eos, .budget = budget, .threads = threads };
        defer stream.pending.deinit(a);
        defer stream.scratch.deinit(a);
        errdefer {
            for (stream.segments.items) |seg| seg.deinit(a);
            stream.segments.deinit(a);
        }
        try source.conditioned(a, pre, .{ .ctx = &stream, .write = WindowDecoder.write, .cancelled = output.cancelled });
        while (stream.pending.items.len != 0) try stream.advance();
        _ = try transcriber.publishSegments(a, &stream.segments, stream.published, true, output);
        stream.stats.activity_without_text = stream.next_id == 0 and (stream.stats.short_samples > 0 or stream.stats.empty_samples > 0);
        return .{ .segment_count = stream.next_id, .stats = stream.stats, .low_confidence_windows = stream.warnings, .inference_ms = @as(f64, @floatFromInt(stream.inference_ns)) / 1e6, .duration_ms = @intCast(stream.cursor / 16), .segments = try stream.segments.toOwnedSlice(a) };
    }

    const WindowScratch = struct {
        encoder: EncodeWorkspace = .{},
        hidden: std.ArrayList(f32) = .empty,
        decoder: ?DecodeWorkspace = null,
        cross: ?kv.CrossKVCache = null,
        causal: ?kv.SelfKVCache = null,
        logits: std.ArrayList(f32) = .empty,
        generated: std.ArrayList(u32) = .empty,

        fn deinit(self: *WindowScratch, a: std.mem.Allocator) void {
            self.encoder.deinit(a);
            self.hidden.deinit(a);
            if (self.decoder) |*d| d.deinit(a);
            if (self.cross) |*c| c.deinit(a);
            if (self.causal) |*c| c.deinit(a);
            self.logits.deinit(a);
            self.generated.deinit(a);
        }
    };

    const WindowDecoder = struct {
        scratch: WindowScratch = .{},
        output: transcriber.SegmentOutput,
        published: usize = 0,
        next_id: u32 = 0,
        warnings: u32 = 0,
        last_warning: ?u32 = null,
        stats: transcriber.WindowStats = .{},
        inference_ns: u64 = 0,
        a: std.mem.Allocator,
        model: *const MoonshineModel,
        bos: u32,
        eos: u32,
        budget: usize,
        threads: usize,
        cursor: usize = 0,
        pending: std.ArrayList(f32) = .empty,
        segments: std.ArrayList(Segment) = .empty,

        fn write(ctx: *anyopaque, block: []const f32) !void {
            const self: *WindowDecoder = @ptrCast(@alignCast(ctx));
            var rest = block;
            // Keep the convolution stem's minimum suffix as lookahead, so
            // boundary() sees the same search interval as an owned slice.
            const capacity = max_samples + min_samples;
            while (rest.len != 0) {
                const n = @min(capacity - self.pending.items.len, rest.len);
                try self.pending.appendSlice(self.a, rest[0..n]);
                rest = rest[n..];
                if (self.pending.items.len == capacity) try self.advance();
            }
        }

        fn consume(self: *WindowDecoder, size: usize, end: usize) void {
            self.cursor = end;
            const tail = self.pending.items[size..];
            std.mem.copyForwards(f32, self.pending.items[0..tail.len], tail);
            self.pending.items.len = tail.len;
        }

        // Reject sustained stationary tones or broadband noise. Ignore edge
        // frames, which may contain a DC-removal transient.
        fn stationary(pcm: []const f32) bool {
            if (pcm.len < 3200) return false;
            // Reject sparse electrical clicks with almost no sustained
            // signal. Actual voiced or musical frames contain many samples.
            const peak = @max(std.mem.max(f32, pcm), -std.mem.min(f32, pcm));
            var occupied: usize = 0;
            for (pcm) |v| {
                if (@abs(v) > peak * 0.2) occupied += 1;
            }
            if (occupied < pcm.len / 500) return true;
            // When a stream is quiet between impulses, measure the occupied
            // frames as well. Resampling can spread a click over many samples.
            var occupied_frames: usize = 0;
            var index: usize = 0;
            while (index + 160 <= pcm.len) : (index += 160) {
                const frame = pcm[index..][0..160];
                if (std.mem.max(f32, frame) - std.mem.min(f32, frame) > peak * 0.02) occupied_frames += 1;
            }
            if (occupied_frames * 10 < pcm.len / 160) return true;
            // Reject a single decaying impulse with no sustained release.
            // Require four complete energy blocks before testing stationarity.
            if (occupied_frames <= 6 and occupied * 24 < pcm.len) return true;
            if (pcm.len < 8000) return false;
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = 0;
            var at: usize = 1600;
            while (at + 1600 <= pcm.len) : (at += 1600) {
                var energy: f32 = 0;
                for (pcm[at..][0..1600]) |v| energy += v * v;
                lo = @min(energy, lo);
                hi = @max(energy, hi);
            }
            return hi <= lo * (if (pcm.len < 16000) @as(f32, 1.03) else 1.45);
        }

        test "a click, pop or steady chord cannot become a short command" {
            var pcm: [8000]f32 = @splat(0);
            pcm[100] = 0.5;
            try std.testing.expect(stationary(&pcm));
            for (&pcm, 0..) |*x, i| {
                const t: f32 = @floatFromInt(i);
                x.* = @sin(0.08 * t) * @exp(-t / 130);
            }
            try std.testing.expect(stationary(&pcm));
            for (&pcm, 0..) |*x, i| {
                const t: f32 = @as(f32, @floatFromInt(i)) * std.math.pi / 8000;
                x.* = (@sin(220 * t) + @sin(277 * t) + @sin(330 * t)) * 0.1;
            }
            try std.testing.expect(stationary(&pcm));
            @memset(pcm[3200..], 0);
            try std.testing.expect(!stationary(&pcm));
        }
        fn matchesClause(first: []const u8, rest: []const u8, count: usize) bool {
            const delimiters = " .,?!\r\n\t";
            var head = std.mem.tokenizeAny(u8, first, delimiters);
            const word = head.next() orelse return false;
            if (head.next() != null) return false;
            var tail = std.mem.tokenizeAny(u8, rest, delimiters);
            // The last onset starts a longer clause with the same word.
            for (1..count) |_| if (!std.ascii.eqlIgnoreCase(word, tail.next() orelse return false)) return false;
            return !std.ascii.eqlIgnoreCase(word, tail.next() orelse return false);
        }

        // A split at the end of a pause can leave the next word with too
        // little left context. Decode the two sides with their own margins,
        // keeping only words the model actually emitted on each side.
        fn recoverClause(self: *WindowDecoder, pcm: []const f32, starts: []const usize) !?Window {
            const a = self.a;
            var buf: std.ArrayList(f32) = .empty;
            defer buf.deinit(a);
            try buf.appendNTimes(a, 0, 160 -| starts[0]);
            try buf.appendSlice(a, pcm[0..starts[1]]);
            const first = try self.attempt(buf.items, true);
            defer a.free(first.text);
            if (first.stop != .eos) return null;
            buf.clearRetainingCapacity();
            try buf.appendNTimes(a, 0, 1600);
            const rest = pcm[starts[1]..];
            try buf.appendSlice(a, rest[0..transcriber.speechEnd(rest, false)]);
            const second = try self.attempt(buf.items, true);
            defer a.free(second.text);
            if (second.stop != .eos or !matchesClause(first.text, second.text, starts.len)) return null;
            return Window.append(a, first, second, self.budget);
        }

        // A failed long regular opening can lose its first attack at a
        // window split. Compare the first run with the last beat followed
        // by its own clause. Accept only agreement on all measured beats.
        // Only reuse the opening of a loop if it contains one complete
        // copy per measured attack. At most one copy can overlap the
        // independently decoded closing request. Never invent missing words.
        fn verifiedPrefix(text: []const u8, tail: []const u8, attacks: usize) ?[]const u8 {
            const delims = " .,?!\r\n\t";
            var suffix = std.mem.tokenizeAny(u8, tail, delims);
            const word = suffix.next() orelse return null;
            const next = suffix.next() orelse return null;
            if (std.ascii.eqlIgnoreCase(next, word)) return null;
            var it = std.mem.tokenizeAny(u8, text, delims);
            for (0..attacks) |_| if (!std.ascii.eqlIgnoreCase(it.next() orelse return null, word)) return null;
            const end = it.index;
            if (it.next()) |extra| {
                if (!std.ascii.eqlIgnoreCase(extra, word) or it.next() != null) return null;
            }
            return text[0..end];
        }

        fn recoverOpening(self: *WindowDecoder, pcm: []const f32, loop: Window) !?Window {
            if (!transcriber.rhythmicPhrase(pcm)) return null;
            const a = self.a;
            var starts: [10]usize = undefined;
            var ends: [10]usize = undefined;
            var n: usize = 0;
            var i: usize = 0;
            while (i + 160 <= pcm.len) : (i += 160) {
                const frame = pcm[i..][0..160];
                if (std.mem.max(f32, frame) - std.mem.min(f32, frame) < 0.0012) continue;
                if (n == 0 or i - ends[n - 1] >= 1600) {
                    if (n == starts.len) return null;
                    starts[n] = i;
                    n += 1;
                }
                ends[n - 1] = i + 160;
            }
            if (n < 5 or n > 6) return null;
            if (ends[n - 1] - starts[n - 1] > ends[0] - starts[0]) {
                const cut = (starts[n - 1] + ends[n - 2]) / 2;
                const tail = try self.attempt(pcm[cut..], true);
                defer a.free(tail.text);
                if (tail.stop == .eos and loop.token_count + tail.token_count <= self.budget) {
                    if (verifiedPrefix(loop.text, tail.text, n - 1)) |prefix| {
                        // The loop's scores include an unpublished token.
                        return .{ .stop = .eos, .text = try std.mem.concat(a, u8, &.{ prefix, ". ", std.mem.trim(u8, tail.text, " ") }) };
                    }
                }
            }
            if (n == 6 or ends[0] - starts[0] < 7680) return self.recoverClause(pcm, starts[0..n]);
            var buf: std.ArrayList(f32) = .empty;
            defer buf.deinit(a);
            // Use half of a gap-compressed window to avoid conditioning on
            // the next command. Reject any cut outside the third release.
            var release: usize = 0;
            for (0..n) |k| {
                if (k != 0) try buf.appendNTimes(a, 0, if (k + 1 == n) 640 else 320);
                try buf.appendSlice(a, pcm[starts[k]..ends[k]]);
                if (k == 2) release = buf.items.len;
            }
            const cut = buf.items.len / 2;
            if (cut > release or release - cut > 2560) return null;
            const first = try self.attempt(buf.items[0..cut], true);
            defer a.free(first.text);
            if (first.stop != .eos) return null;
            const delimiters = " .,?!\r\n\t";
            var it = std.mem.tokenizeAny(u8, first.text, delimiters);
            const word = it.next() orelse return null;
            for (0..2) |_| if (!std.ascii.eqlIgnoreCase(word, it.next() orelse return null)) return null;
            if (it.next() != null) return null;
            buf.clearRetainingCapacity();
            try buf.appendNTimes(a, 0, 2400);
            try buf.appendSlice(a, pcm[starts[3]..ends[3]]);
            try buf.appendNTimes(a, 0, 1280);
            try buf.appendSlice(a, pcm[starts[4]..ends[4]]);
            const second = try self.attempt(buf.items, true);
            defer a.free(second.text);
            if (second.stop != .eos) return null;
            var tail = std.mem.tokenizeAny(u8, second.text, delimiters);
            if (!std.ascii.eqlIgnoreCase(word, tail.next() orelse return null) or std.ascii.eqlIgnoreCase(word, tail.next() orelse return null)) return null;
            return Window.append(a, first, second, self.budget);
        }

        test "complete rhythmic phrase is not split at its first internal gap" {
            var samples: [72000]f32 = @splat(0);
            for ([_]usize{ 0, 9000, 18000, 27000, 36000, 62000 }, 0..) |start, i| {
                for (samples[start..][0..if (i == 4) @as(usize, 13000) else 5400], 0..) |*x, j| x.* = if (j % 2 == 0) 0.04 else -0.04;
            }
            try std.testing.expectEqual(null, openingEnd(samples[0..54000]));
            const cut = openingEnd(&samples).?;
            try std.testing.expect(cut > 49000 and cut < 62000);
        }

        fn attempt(self: *WindowDecoder, samples: []const f32, retry: bool) !Window {
            self.stats.decoded_samples += samples.len;
            self.stats.retry_count +|= @intFromBool(retry);
            return self.model.decodeInto(self.a, samples, self.bos, self.eos, self.budget, self.threads, &self.scratch, self.output.cancelled);
        }
        // Look for a *complete* repeated phrase followed by a separate
        // answer. Analysing both turns as one destroys the pulse pattern.
        // Keep the original clock, including all but 10 ms of the gap.
        fn openingEnd(samples: []const f32) ?usize {
            if (samples.len < 22000 + 6400 + min_samples) return null;
            const threshold = @max(0.00015, @min(0.0012, (std.mem.max(f32, samples) - std.mem.min(f32, samples)) * 0.01));
            var last: usize = 0;
            var i: usize = 0;
            while (i + 160 <= samples.len) : (i += 160) {
                const b = samples[i..][0..160];
                if (std.mem.max(f32, b) - std.mem.min(f32, b) < threshold) continue;
                if (last >= 18000 and i - last >= 6400 and samples.len - i >= min_samples and transcriber.rhythmicPhrase(samples[0..last])) return i - 160;
                last = i + 160;
            }
            return null;
        }

        fn transient(pcm: []const f32) bool {
            const start = pcm[0..1600];
            const rest = pcm[1600..6400];
            if (std.mem.max(f32, start) - std.mem.min(f32, start) <= 0.12 or std.mem.max(f32, rest) - std.mem.min(f32, rest) >= 0.0012) return false;
            var busy: usize = 0;
            for (0..10) |i| {
                const block = start[i * 160 ..][0..160];
                if (std.mem.max(f32, block) - std.mem.min(f32, block) >= 0.0012) busy += 1;
            }
            return busy <= 3;
        }
        test "an isolated impulse cannot erase a sustained onset or a second syllable" {
            var pcm: [6400]f32 = @splat(0);
            pcm[100] = 0.8;
            try std.testing.expect(transient(&pcm));
            pcm[1700] = 0.05;
            try std.testing.expect(!transient(&pcm));
            pcm[1700] = 0;
            for (1..7) |i| pcm[i * 160] = 0.1;
            try std.testing.expect(!transient(&pcm));
        }
        fn advance(self: *WindowDecoder) !void {
            if (self.output.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
            var limit: usize = max_samples;
            var retried = false;
            // Preserve the original onset context when a loop forces a
            // narrower first window that no longer includes the full run.
            const opening_end = openingEnd(self.pending.items);
            const pulsed = opening_end != null or transcriber.hasPulsedOpening(self.pending.items);
            while (true) {
                const candidate = if (opening_end) |cut| if (cut <= limit) cut else boundary(self.pending.items, limit) else boundary(self.pending.items, limit);
                const pending = self.pending.items[0..candidate];
                // Separate a short isolated transient from sustained speech. A
                // click must not set the occupancy threshold for the next phrase.
                if (candidate > 12800) {
                    if (transient(pending)) {
                        self.stats.discard(.transient, self.cursor, 6400);
                        return self.consume(6400, try std.math.add(usize, self.cursor, 6400));
                    }
                }
                const turn = if (transcriber.isolatedTurnWithPad(pending, 160)) |cut| (if (self.cursor == 0 and cut < 12800 and pending.len - cut > 24000) @as(?usize, null) else cut) else null;
                const size = if (transcriber.rhythmicPhrase(pending)) candidate else turn orelse transcriber.acousticTurn(pending) orelse candidate;
                const end = try std.math.add(usize, self.cursor, size);
                if (end / 16 > std.math.maxInt(u32)) return error.StreamTooLong;
                // The acoustic window may be shorter than the input span.
                // Consume its silence on the recording clock without asking
                // the language model to invent a transcript for padding.
                var active = transcriber.speechEnd(self.pending.items[0..size], self.cursor != 0);
                // Long added silence changes the final convolution frame
                // and the tail used for recovery. Keep 190 ms of release.
                if (pulsed and active < size and active >= 3840) active -= 800;
                if (active == 0) {
                    self.stats.discard(.silent, self.cursor, size);
                    return self.consume(size, end);
                }
                if (@import("../audio/vad.zig").singleCarrier(self.pending.items[0..active]) or stationary(self.pending.items[0..active])) {
                    self.stats.discard(.stationary, self.cursor, size);
                    return self.consume(size, end);
                }
                var onset: usize = 0;
                while (onset + 160 <= active) : (onset += 160) {
                    const frame = self.pending.items[onset..][0..160];
                    if (std.mem.max(f32, frame) - std.mem.min(f32, frame) >= 0.0006) break;
                }
                const lead = onset;
                onset = if (onset == active or onset + 160 > active) 0 else onset -| 3200;
                if (active - onset < min_samples and self.cursor != 0) {
                    self.stats.discard(.short, self.cursor, size);
                    return self.consume(size, end);
                }
                const start_ns = transcriber.monotonicNs();
                // Match the 10 ms left context retained by isolatedTurnWithPad.
                // Synthetic context affects inference only, never timestamps.
                // Trim excess digital lead only. Keep real room tone and
                // recording timestamps intact for a pulsed opening.
                const opening = pulsed;
                if (opening and lead > 1600 and std.mem.allEqual(f32, pending[0 .. lead - 1600], 0)) onset = lead - 1600;
                const input = self.pending.items[onset..active];
                // Repeated attacks need more context than a single command.
                // Only supply missing silence, never shift recording time.
                const pad: usize = if (pulsed) 1600 -| lead else if (self.cursor != 0 or onset != 0) 0 else if (active <= 16800) 160 else 0;
                const anchored = if (pad != 0)
                    try std.mem.concat(self.a, f32, &.{ (@as([1600]f32, @splat(0)))[0..pad], input })
                else
                    null;
                defer if (anchored) |buf| self.a.free(buf);
                var result = try self.attempt(anchored orelse input, retried);

                if (result.stop == .repetition and pulsed) {
                    errdefer self.a.free(result.text);
                    if (try self.recoverOpening(input, result)) |recovered| {
                        self.stats.recoveries +|= 1;
                        self.a.free(result.text);
                        result = recovered;
                        // Every recovery path checks the same word on both sides of a split.
                        self.stats.confirmed_openings +|= 1;
                    } else self.stats.disputed_openings +|= 1;
                }
                const check_count = result.stop == .eos and !pulsed and transcriber.connectedRunWarning(pending[0..size], result.text);
                if (check_count and input.len + 1280 <= max_samples) {
                    errdefer self.a.free(result.text);
                    // Change inference context only. Never remove a word solely
                    // because the acoustic envelope has fewer peaks.
                    const alternate = try std.mem.concat(self.a, f32, &.{ &@as([1280]f32, @splat(0)), input });
                    defer self.a.free(alternate);
                    const vote = try self.attempt(alternate, true);
                    var adopted = false;
                    defer if (!adopted) self.a.free(vote.text);
                    self.stats.connected_checks +|= 1;
                    if (vote.stop == .eos and transcriber.supportedCorrection(pending[0..size], result.text, vote.text)) {
                        self.a.free(result.text);
                        result = vote;
                        adopted = true;
                        self.stats.connected_repairs +|= 1;
                    }
                }
                self.inference_ns += transcriber.monotonicNs() -| start_ns;
                if (result.stop != .eos) {
                    self.a.free(result.text);
                    if (size < 2 * min_samples) return if (result.stop == .limit) error.TokenLimitReached else error.RepetitionLoop;
                    retried = true;
                    limit = size / 2;
                    continue;
                }
                if (result.text.len > 0) {
                    // Count an unresolved loop once, even if several window
                    // reductions were needed before the first publication.
                    const score: f32 = if (result.token_count == 0) 0 else @floatCast(result.log_sum / @as(f64, @floatFromInt(result.token_count)));
                    var reasons: u16 = 0;
                    if (retried) reasons |= transcriber.Warning.retry;
                    if (result.token_count == 0 or score < -0.65) reasons |= transcriber.Warning.acoustic;
                    if (if (pulsed) transcriber.rhythmMismatch(pending[0..size], result.text) else transcriber.connectedRunWarning(pending[0..size], result.text)) reasons |= transcriber.Warning.rhythm;
                    if (reasons != 0) {
                        self.warnings +|= 1;
                        self.stats.warn(&self.last_warning, @intCast((self.cursor + onset) / 16), @intCast((self.cursor + active) / 16));
                    }
                    {
                        errdefer self.a.free(result.text);
                        try self.segments.append(self.a, .{ .id = self.next_id, .warning_flags = reasons, .confidence_available = result.token_count > 0, .avg_logprob = score, .start_ms = @intCast((self.cursor + onset) / 16), .end_ms = @intCast((self.cursor + active) / 16), .text = result.text });
                    }
                    self.next_id += 1;
                    self.published = try transcriber.publishSegments(self.a, &self.segments, self.published, false, self.output);
                } else {
                    self.stats.discard(.empty, self.cursor, size);
                    self.a.free(result.text);
                }
                return self.consume(size, end);
            }
        }
    };

    pub fn joinSegments(a: std.mem.Allocator, segments: []const Segment) ![]u8 {
        const unicode = @import("../unicode.zig");
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (segments) |seg| {
            const text = std.mem.trim(u8, seg.text, " ");
            if (unicode.joinAfter(unicode.lastScalar(out.items), text)) try out.append(a, ' ');
            try out.appendSlice(a, text);
        }
        return out.toOwnedSlice(a);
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
        const segments = try self.transcribeSegments(allocator, pcm_16k, bos_token, eos_token, max_tokens, n_threads);
        defer {
            for (segments) |seg| seg.deinit(allocator);
            allocator.free(segments);
        }
        return joinSegments(allocator, segments);
    }

    pub fn decodeWindow(
        self: *const MoonshineModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        bos_token: u32,
        eos_token: u32,
        max_tokens: usize,
        n_threads: usize,
    ) !Window {
        var scratch: WindowScratch = .{};
        defer scratch.deinit(allocator);
        return self.decodeInto(allocator, pcm_16k, bos_token, eos_token, max_tokens, n_threads, &scratch, null);
    }

    fn decodeInto(
        self: *const MoonshineModel,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        bos_token: u32,
        eos_token: u32,
        max_tokens: usize,
        n_threads: usize,
        scratch: *WindowScratch,
        cancel: Cancel,
    ) !Window {
        if (pcm_16k.len > max_samples or max_tokens == 0 or bos_token >= self.cfg.vocab_size or eos_token >= self.cfg.vocab_size) return error.InvalidArgument;
        const budget = @min(self.cfg.max_positions, max_tokens);
        var stop: @FieldType(Window, "stop") = .limit;
        const enc = try self.encodeInto(allocator, &scratch.encoder, pcm_16k, n_threads, &scratch.hidden, cancel);
        try check(cancel);
        if (scratch.cross == null or scratch.cross.?.max_enc_len < enc.t_enc) {
            const next = try kv.CrossKVCache.init(allocator, self.dec_blocks.len, enc.t_enc, self.cfg.d_model);
            if (scratch.cross) |*old| old.deinit(allocator);
            scratch.cross = next;
        }
        self.precomputeCrossKVWithScratch(enc.data, enc.t_enc, &scratch.cross.?, scratch.encoder.q8_scratch, n_threads);
        const cap_steps = @max(@as(usize, 8), budget + 2);
        if (scratch.causal == null) scratch.causal = try kv.SelfKVCache.init(allocator, self.dec_blocks.len, cap_steps, self.cfg.d_model);
        scratch.causal.?.reset();
        try scratch.logits.resize(allocator, self.cfg.vocab_size);
        const logits = scratch.logits.items;
        const generated = &scratch.generated;
        generated.clearRetainingCapacity();
        if (scratch.decoder == null) scratch.decoder = try DecodeWorkspace.init(allocator, self.cfg.d_model, self.cfg.ff_dim);
        scratch.decoder.?.cancelled = cancel;
        const decoder_mod = @import("../decode/decoder.zig");
        var cur_tok = bos_token;
        var log_sum: f64 = 0;
        for (0..budget) |_| {
            try check(cancel);
            try self.decodeStepWithWorkspace(&scratch.decoder.?, cur_tok, &scratch.cross.?, &scratch.causal.?, logits, n_threads);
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
            if (best_id == eos_token) {
                stop = .eos;
                break;
            }
            // Log probability of the selected token. Center on the maximum
            // before exponentiation and omit the unprinted EOS token.
            if (!std.math.isFinite(best_val)) return error.NonFiniteLogits;
            var denom: f64 = 0;
            for (logits) |logit| denom += @exp(logit - best_val);
            if (!std.math.isFinite(denom) or denom < 1) return error.NonFiniteLogits;
            log_sum -= @log(denom);
            try generated.append(allocator, best_id);
            if (decoder_mod.hasRepetitionLoop(generated.items)) {
                stop = .repetition;
                break;
            }
            cur_tok = best_id;
        }
        try check(cancel);
        return .{ .text = try self.tokenizer.decode(allocator, generated.items), .stop = stop, .token_count = generated.items.len, .log_sum = log_sum };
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
                    errdefer {
                        mapped.destroy(mmap_io);
                        file.close(mmap_io);
                    }
                    var m = try loadWithSidecars(allocator, io, path, mapped.memory);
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
    errdefer allocator.free(bytes);
    var m = try loadWithSidecars(allocator, io, path, bytes);
    m.backing = .{ .heap = bytes };
    return m;
}

/// Load a Moonshine ASR model directly from HuggingFace `.safetensors` bytes (copies weights).
pub fn loadFromSafetensors(allocator: std.mem.Allocator, bytes: []const u8, vocab_json: ?[]const u8) !MoonshineModel {
    return loadFromSafetensorsInternal(allocator, bytes, vocab_json, false, null);
}

/// Zero-copy Moonshine `.safetensors` loader borrowing weight slices directly from `bytes`.
pub fn loadFromSafetensorsBorrowed(allocator: std.mem.Allocator, bytes: []const u8, vocab_json: ?[]const u8) !MoonshineModel {
    return loadFromSafetensorsInternal(allocator, bytes, vocab_json, true, null);
}

const Reader = struct {
    a: std.mem.Allocator,
    header: *const st.ParsedSafetensors,
    bytes: []const u8,
    borrow: bool,
    prefix: []const u8,

    fn entry(self: Reader, name: []const u8) !st.TensorEntry {
        var buf: [192]u8 = undefined;
        const key = try std.fmt.bufPrint(&buf, "{s}{s}", .{ self.prefix, name });
        return self.header.entries.get(key) orelse error.InvalidModel;
    }
    fn matrix(self: Reader, name: []const u8, shape: []const usize) !WeightMatrix {
        const e = try self.entry(name);
        if (!std.mem.eql(usize, e.shape, shape)) return error.InvalidModel;
        return loadMatFromSt(self.a, e.dtype, shape[0], shape[1] * (if (shape.len == 3) shape[2] else 1), self.bytes[e.data_start..e.data_end], self.borrow);
    }
    fn vector(self: Reader, name: []const u8, count: usize) ![]f32 {
        const e = try self.entry(name);
        if (!std.mem.eql(usize, e.shape, &.{count})) return error.InvalidModel;
        return loadVecF32FromSt(self.a, e.dtype, count, self.bytes[e.data_start..e.data_end]);
    }
    fn layers(self: Reader, blocks: anytype, d: usize, ff: usize, comptime decoder: bool) !void {
        for (blocks, 0..) |*b, i| {
            var buf: [80]u8 = undefined;
            var r = self;
            r.prefix = try std.fmt.bufPrint(&buf, "{s}{s}.layers.{d}.", .{ self.prefix, if (decoder) "decoder" else "encoder", i });
            b.norm1_w = try r.vector("input_layernorm.weight", d);
            b.norm2_w = try r.vector("post_attention_layernorm.weight", d);
            inline for (.{ "q", "k", "v", "o" }) |key| {
                @field(b, key ++ "_w") = try r.matrix("self_attn." ++ key ++ "_proj.weight", &.{ d, d });
                if (decoder) @field(b, "cross_" ++ key ++ "_w") = try r.matrix("encoder_attn." ++ key ++ "_proj.weight", &.{ d, d });
            }
            if (decoder) b.norm3_w = try r.vector("final_layernorm.weight", d);
            const out = if (decoder) 2 * ff else ff;
            b.fc1_w = try r.matrix("mlp.fc1.weight", &.{ out, d });
            b.fc1_b = try r.vector("mlp.fc1.bias", out);
            b.fc2_w = try r.matrix("mlp.fc2.weight", &.{ d, ff });
            b.fc2_b = try r.vector("mlp.fc2.bias", d);
        }
    }
};

fn readSidecar(a: std.mem.Allocator, io: std.Io, path: []const u8, name: []const u8) !?[]u8 {
    const file = try std.fs.path.join(a, &.{ std.fs.path.dirname(path) orelse ".", name });
    defer a.free(file);
    return std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(32 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => err,
    };
}

fn loadWithSidecars(a: std.mem.Allocator, io: std.Io, path: []const u8, bytes: []const u8) !MoonshineModel {
    const vocab = try readSidecar(a, io, path, "tokenizer.json") orelse try st.readVocabulary(a, io, path);
    defer a.free(vocab);
    const config = try readSidecar(a, io, path, "config.json");
    defer if (config) |c| a.free(c);
    return loadFromSafetensorsInternal(a, bytes, vocab, true, config);
}

const ConfigFile = struct {
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    encoder_num_hidden_layers: usize,
    decoder_num_hidden_layers: usize,
    encoder_num_attention_heads: usize,
    decoder_num_attention_heads: usize,
    encoder_num_key_value_heads: ?usize = null,
    decoder_num_key_value_heads: ?usize = null,
    partial_rotary_factor: f64,
    rope_theta: f64 = 10000,
    decoder_start_token_id: u32 = 1,
    eos_token_id: u32 = 2,
    max_position_embeddings: usize = 194,
    encoder_hidden_act: []const u8 = "gelu",
    decoder_hidden_act: []const u8 = "silu",
    attention_bias: bool = false,

    fn resolve(c: ConfigFile) !MoonshineConfig {
        const heads = c.encoder_num_attention_heads;
        if (heads == 0 or heads != c.decoder_num_attention_heads or (c.encoder_num_key_value_heads orelse heads) != heads or
            (c.decoder_num_key_value_heads orelse heads) != heads or c.hidden_size % heads != 0 or c.hidden_size == 0 or c.hidden_size > 8192 or
            c.intermediate_size == 0 or c.intermediate_size > 65536 or c.vocab_size > 200000 or c.vocab_size < 3 or c.max_position_embeddings < 2 or c.max_position_embeddings > 8192 or
            c.encoder_num_hidden_layers == 0 or c.decoder_num_hidden_layers == 0 or c.encoder_num_hidden_layers > 128 or c.decoder_num_hidden_layers > 128 or
            c.attention_bias or !std.mem.eql(u8, c.encoder_hidden_act, "gelu") or !std.mem.eql(u8, c.decoder_hidden_act, "silu") or
            !(c.partial_rotary_factor > 0 and c.partial_rotary_factor <= 1) or !(c.rope_theta > 0 and std.math.isFinite(c.rope_theta))) return error.InvalidModel;
        const rotary: usize = @intFromFloat(c.partial_rotary_factor * @as(f64, @floatFromInt(c.hidden_size / heads)));
        if (rotary == 0 or rotary % 2 != 0) return error.InvalidModel;
        return .{ .d_model = c.hidden_size, .ff_dim = c.intermediate_size, .vocab_size = c.vocab_size, .n_heads = heads, .rotary_dim = rotary, .rope_theta = c.rope_theta, .enc_layers = c.encoder_num_hidden_layers, .dec_layers = c.decoder_num_hidden_layers, .bos = c.decoder_start_token_id, .eos = c.eos_token_id, .max_positions = c.max_position_embeddings };
    }
};

fn loadFromSafetensorsInternal(a: std.mem.Allocator, bytes: []const u8, vocab_json: ?[]const u8, borrow: bool, config: ?[]const u8) !MoonshineModel {
    var parsed = try st.parseHeader(a, bytes);
    defer parsed.deinit(a);
    const r = Reader{ .a = a, .header = &parsed, .bytes = bytes, .borrow = borrow, .prefix = if (parsed.entries.contains("model.encoder.conv1.weight")) "model." else "" };
    const cfg: MoonshineConfig = if (config) |json| blk: {
        const doc = try std.json.parseFromSlice(ConfigFile, a, json, .{ .ignore_unknown_fields = true });
        defer doc.deinit();
        break :blk try doc.value.resolve();
    } else blk: {
        // Exact published architectures for the byte-only loading API.
        const emb = try r.entry("decoder.embed_tokens.weight");
        if (emb.shape.len != 2 or emb.shape[0] != 32768) return error.MissingConfiguration;
        break :blk switch (emb.shape[1]) {
            288 => .{},
            416 => .{ .d_model = 416, .enc_layers = 8, .dec_layers = 8, .ff_dim = 1664 },
            else => return error.MissingConfiguration,
        };
    };
    const d = cfg.d_model;
    var model = MoonshineModel{ .cfg = cfg, .tokenizer = try tok_mod.Tokenizer.initSentencePiece(a, vocab_json orelse return error.MissingVocabulary, cfg.vocab_size, cfg.bos, cfg.eos) };
    errdefer model.deinit(a);
    model.conv1_w = try r.matrix("encoder.conv1.weight", &.{ d, 1, 127 });
    model.group_w = try r.vector("encoder.groupnorm.weight", d);
    model.group_b = try r.vector("encoder.groupnorm.bias", d);
    model.conv2_w = try r.matrix("encoder.conv2.weight", &.{ 2 * d, d, 7 });
    model.conv2_b = try r.vector("encoder.conv2.bias", 2 * d);
    model.conv3_w = try r.matrix("encoder.conv3.weight", &.{ d, 2 * d, 3 });
    model.conv3_b = try r.vector("encoder.conv3.bias", d);
    model.enc_norm_w = try r.vector("encoder.layer_norm.weight", d);
    model.dec_norm_w = try r.vector("decoder.norm.weight", d);
    model.embed_tokens = try r.matrix("decoder.embed_tokens.weight", &.{ cfg.vocab_size, d });
    model.enc_blocks = try a.alloc(MoonshineEncBlock, cfg.enc_layers);
    @memset(model.enc_blocks, .{});
    model.dec_blocks = try a.alloc(MoonshineDecBlock, cfg.dec_layers);
    @memset(model.dec_blocks, .{});
    try r.layers(model.enc_blocks, d, cfg.ff_dim, false);
    try r.layers(model.dec_blocks, d, cfg.ff_dim, true);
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
        .fc1_b = try a.alloc(f32, cfg.ff_dim),
        .fc2_b = try a.alloc(f32, cfg.d_model),
        .fc1_w = try WeightMatrix.initEmpty(a, cfg.ff_dim, cfg.d_model, .f32),
        .fc2_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.ff_dim, .f32),
    };
    @memset(enc_blocks[0].fc1_b, 0);
    @memset(enc_blocks[0].fc2_b, 0);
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
        .fc1_b = try a.alloc(f32, 2 * cfg.ff_dim),
        .fc2_b = try a.alloc(f32, cfg.d_model),
        .fc1_w = try WeightMatrix.initEmpty(a, 2 * cfg.ff_dim, cfg.d_model, .f32),
        .fc2_w = try WeightMatrix.initEmpty(a, cfg.d_model, cfg.ff_dim, .f32),
    };
    @memset(dec_blocks[0].fc1_b, 0);
    @memset(dec_blocks[0].fc2_b, 0);
    @memset(dec_blocks[0].norm1_w, 1.0);
    @memset(dec_blocks[0].norm2_w, 1.0);
    @memset(dec_blocks[0].norm3_w, 1.0);

    var m = MoonshineModel{
        .cfg = cfg,
        .tokenizer = try tok_mod.Tokenizer.initSynthetic(a, @intCast(cfg.vocab_size)),
        .group_w = try a.alloc(f32, cfg.d_model),
        .group_b = try a.alloc(f32, cfg.d_model),
        .conv2_b = try a.alloc(f32, cfg.d_model),
        .conv3_b = try a.alloc(f32, cfg.d_model),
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
    @memset(m.group_w, 1);
    @memset(m.group_b, 0);
    @memset(m.conv2_b, 0);
    @memset(m.conv3_b, 0);
    @memset(m.enc_norm_w, 1.0);
    @memset(m.dec_norm_w, 1.0);

    var pcm: [4000]f32 = @splat(0.1);
    const result = try m.decodeWindow(a, &pcm, 1, 2, 1, 1);
    defer a.free(result.text);
    try std.testing.expectEqual(.limit, result.stop);
    const txt = try m.transcribeGreedy(a, &pcm, 1, 0, 4, 1);
    defer a.free(txt);

    // This model would exhaust its budget on every attempted window.
    // Silent full windows and the short EOF tail should never reach it.
    const silence = try a.alloc(f32, 160000 + 1600);
    defer a.free(silence);
    @memset(silence, 0);
    const source = ingest.Source{ .mono = silence };
    const silent = try m.transcribeSource(a, source, .{}, 1, 2, 1, 1, .{});
    defer a.free(silent.segments);
    try std.testing.expectEqual(10100, silent.duration_ms);
    try std.testing.expectEqual(0, silent.segments.len);
    try std.testing.expectError(error.InvalidArgument, m.transcribeSource(a, source, .{}, 1, 2, 0, 1, .{}));
}

test "Moonshine workspace growth is transactional on allocation failure" {
    const Case = struct {
        fn run(a: std.mem.Allocator) !void {
            var ws: MoonshineModel.EncodeWorkspace = .{};
            defer ws.deinit(a);
            try ws.ensureCapacity(a, 4, 2, 1, 4, 8, 16);
            const old = ws.c1.ptr;
            ws.ensureCapacity(a, 8, 4, 2, 4, 8, 16) catch |err| {
                try std.testing.expect(ws.c1.ptr == old);
                return err;
            };
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Case.run, .{});
}

test "Moonshine requires configured projection shapes and compatible heads" {
    const a = std.testing.allocator;
    const bytes = try st.writeSafetensors(a, &.{.{ .name = "mlp.fc1.weight", .dtype = "F32", .shape = &.{ 2, 1 }, .bytes = &.{ 0, 0, 0, 0, 0, 0, 0, 0 } }}, &.{});
    defer a.free(bytes);
    var parsed = try st.parseHeader(a, bytes);
    defer parsed.deinit(a);
    const r = Reader{ .a = a, .header = &parsed, .bytes = bytes, .borrow = true, .prefix = "" };
    try std.testing.expectError(error.InvalidModel, r.matrix("mlp.fc1.weight", &.{ 1, 2 }));
    try std.testing.expectError(error.InvalidModel, r.vector("mlp.fc1.bias", 2));
    var c = ConfigFile{ .hidden_size = 416, .intermediate_size = 1664, .vocab_size = 32768, .encoder_num_hidden_layers = 8, .decoder_num_hidden_layers = 8, .encoder_num_attention_heads = 8, .decoder_num_attention_heads = 8, .partial_rotary_factor = 0.62 };
    try std.testing.expectEqual(32, (try c.resolve()).rotary_dim);
    c.decoder_num_attention_heads = 7;
    try std.testing.expectError(error.InvalidModel, c.resolve());
}

test "sparse impulses are distinct from quiet modulated audio" {
    var signal: [32000]f32 = @splat(0);
    for (0..10) |i| {
        signal[i * 3200] = 0.3;
        signal[i * 3200 + 1] = -0.3;
    }
    try std.testing.expect(MoonshineModel.WindowDecoder.stationary(&signal));
    for (&signal, 0..) |*sample, i| {
        const level: f32 = if (i / 1600 % 2 == 0) 0.0008 else 0.002;
        sample.* = if (i % 80 < 40) level else -level;
    }
    try std.testing.expect(!MoonshineModel.WindowDecoder.stationary(&signal));
}

test "recovered clause requires the same word on each onset and a distinct continuation" {
    const match = MoonshineModel.WindowDecoder.matchesClause;
    try std.testing.expect(match("Go.", "Go, go, go. Go home.", 5));
    try std.testing.expect(!match("No.", "Go, go, go. Go home.", 5));
    try std.testing.expect(!match("Go.", "Go, go, go. Go go home.", 5));
    try std.testing.expect(!match("Go.", "Go, go. Go home.", 5));
    try std.testing.expect(!match("Go.", "Go, go, go, go.", 5));
    try std.testing.expect(!match("Go. Go.", "Go, go, go. Go home.", 5));
}

test "a loop cannot manufacture an opening or change a closing command" {
    const prefix = MoonshineModel.WindowDecoder.verifiedPrefix;
    try std.testing.expectEqualStrings("Go, go, go, go", prefix("Go, go, go, go, go", "Go home.", 4).?);
    try std.testing.expectEqual(null, prefix("Go go go", "Go home.", 4));
    try std.testing.expectEqual(null, prefix("Go go go go go go", "Go home.", 4));
    try std.testing.expectEqual(null, prefix("Go go go go", "Don't go.", 4));
    try std.testing.expectEqual(null, prefix("Go go go go", "Go go home.", 4));
}
