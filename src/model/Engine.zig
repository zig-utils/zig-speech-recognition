//! Stateless, thread-safe Whisper inference engine:
//! - `encodeMel`: Conv1d x2 + GELU + Sinusoidal PosEmbed + N Transformer blocks (Flash-Style Attn)
//!   with optional **Dynamic `audio_ctx`** (trims wasted 30s padding on short segments!)
//! - `precomputeCrossKV`: projects encoder states into decoder cross-attention K/V once per chunk
//! - `decodeTokens`: supports both single-token O(1) KV-cached step AND multi-token prompt/speculative
//!   batched verification with optional alignment-head probability capture for DTW word timestamps
//! - `detectLanguage`: exact 99/100-language softmax distribution over `<|startoftranscript|>`
const std = @import("std");
const wm_mod = @import("WhisperModel.zig");
const quant = @import("../tensor/quant.zig");
const gemm = @import("../tensor/gemm.zig");
const ops = @import("../tensor/ops.zig");
const kv_mod = @import("../tensor/kv_cache.zig");
const tok_mod = @import("tokenizer.zig");

pub const WhisperModel = wm_mod.WhisperModel;
pub const CrossKVCache = kv_mod.CrossKVCache;
pub const SelfKVCache = kv_mod.SelfKVCache;

pub const LanguageProb = struct {
    code: []const u8,
    token_id: u32,
    prob: f32,
};

pub const EncodeResult = struct {
    borrowed: bool = false,
    /// `[enc_len, n_audio_state]`
    hidden: []f32,
    enc_len: usize,
    d_model: usize,

    pub fn deinit(self: *const EncodeResult, allocator: std.mem.Allocator) void {
        if (!self.borrowed) allocator.free(self.hidden);
    }
};

/// Reusable scratch workspace for zero-allocation Whisper audio encoding across VAD chunks
/// and real-time streaming steps (eliminates 10+ multi-MB alloc/free pairs per chunk!).
pub const EncodeWorkspace = struct {
    /// Reuse output for sequential inference. Borrowed until the next encode.
    reuse_output: bool = false,
    output: std.ArrayList(f32) = .empty,
    cancelled: ?*const std.atomic.Value(bool) = null,
    c1: []f32 = &.{},
    im2col: []f32 = &.{},
    norm: []f32 = &.{},
    q: []f32 = &.{},
    k: []f32 = &.{},
    v: []f32 = &.{},
    attn_out: []f32 = &.{},
    proj: []f32 = &.{},
    mlp_h: []f32 = &.{},
    q8_scratch: []u8 = &.{},
    cap_mel_frames: usize = 0,
    cap_enc_len: usize = 0,
    d_model: usize = 0,
    ff_dim: usize = 0,

    pub fn ensureCapacity(
        self: *EncodeWorkspace,
        allocator: std.mem.Allocator,
        mel_frames: usize,
        enc_len: usize,
        n_mels: usize,
        d_model: usize,
        ff_dim: usize,
    ) !void {
        const q8_conv1_bytes = mel_frames * ((n_mels * 3 + 31) / 32) * 34;
        const q8_layer_bytes = enc_len * ((@max(@max(d_model * 3, d_model), ff_dim) + 31) / 32) * 34;
        const q8_need = @max(q8_conv1_bytes, q8_layer_bytes);
        const im2col_need = @max(mel_frames * n_mels * 3, enc_len * d_model * 3);
        if (self.cap_mel_frames >= mel_frames and self.cap_enc_len >= enc_len and
            self.d_model == d_model and self.ff_dim == ff_dim and
            self.q8_scratch.len >= q8_need and self.im2col.len >= im2col_need)
        {
            return;
        }
        var next: EncodeWorkspace = .{ .reuse_output = self.reuse_output, .cancelled = self.cancelled };
        errdefer next.deinit(allocator);
        next.c1 = try allocator.alloc(f32, mel_frames * d_model);
        next.im2col = try allocator.alloc(f32, im2col_need);
        next.norm = try allocator.alloc(f32, enc_len * d_model);
        next.q = try allocator.alloc(f32, enc_len * d_model);
        next.k = try allocator.alloc(f32, enc_len * d_model);
        next.v = try allocator.alloc(f32, enc_len * d_model);
        next.attn_out = try allocator.alloc(f32, enc_len * d_model);
        next.proj = try allocator.alloc(f32, enc_len * d_model);
        next.mlp_h = try allocator.alloc(f32, enc_len * ff_dim);
        next.q8_scratch = try allocator.alloc(u8, q8_need);
        next.cap_mel_frames = mel_frames;
        next.cap_enc_len = enc_len;
        next.d_model = d_model;
        next.ff_dim = ff_dim;
        self.deinit(allocator);
        self.* = next;
    }

    pub fn deinit(self: *EncodeWorkspace, allocator: std.mem.Allocator) void {
        self.output.deinit(allocator);
        if (self.c1.len > 0) allocator.free(self.c1);
        if (self.im2col.len > 0) allocator.free(self.im2col);
        if (self.norm.len > 0) allocator.free(self.norm);
        if (self.q.len > 0) allocator.free(self.q);
        if (self.k.len > 0) allocator.free(self.k);
        if (self.v.len > 0) allocator.free(self.v);
        if (self.attn_out.len > 0) allocator.free(self.attn_out);
        if (self.proj.len > 0) allocator.free(self.proj);
        if (self.mlp_h.len > 0) allocator.free(self.mlp_h);
        if (self.q8_scratch.len > 0) allocator.free(self.q8_scratch);
        self.* = .{};
    }
};

/// Run Whisper audio encoder on a log-mel spectrogram `[n_mels, n_mel_frames]`.
/// `audio_ctx_override`: if > 0 and `< n_audio_ctx`, runs dynamic `audio_ctx` (up to 9x faster on short clips!).
pub fn encodeMel(
    allocator: std.mem.Allocator,
    model: *const WhisperModel,
    mel: []const f32,
    n_mel_frames: usize,
    audio_ctx_override: usize,
    n_threads: usize,
) !EncodeResult {
    var ws: EncodeWorkspace = .{};
    defer ws.deinit(allocator);
    return encodeMelWithWorkspace(allocator, &ws, model, mel, n_mel_frames, audio_ctx_override, n_threads);
}

/// Zero-scratch-allocation Whisper audio encoder using a caller-owned reusable `EncodeWorkspace`.
pub fn encodeMelWithWorkspace(
    allocator: std.mem.Allocator,
    ws: *EncodeWorkspace,
    model: *const WhisperModel,
    mel: []const f32,
    n_mel_frames: usize,
    audio_ctx_override: usize,
    n_threads: usize,
) !EncodeResult {
    const h = model.hparams;
    const n_mels: usize = h.n_mels;
    const d_model: usize = h.n_audio_state;
    const n_heads: usize = h.n_audio_head;
    const head_dim: usize = d_model / n_heads;
    const max_ctx: usize = h.n_audio_ctx;

    // Conv2 has stride=2 so target mel frames = 2 * target_ctx
    const target_ctx: usize = if (audio_ctx_override > 0 and audio_ctx_override < max_ctx)
        audio_ctx_override
    else
        max_ctx;
    const use_mel_frames = @min(n_mel_frames, target_ctx * 2);
    if (use_mel_frames < 2) return error.AudioTooShort;

    // Zero-copy mel slice when `use_mel_frames == n_mel_frames` (100% of dynamic_ctx calls!)
    var owned_mel_in: ?[]f32 = null;
    defer if (owned_mel_in) |mi| allocator.free(mi);
    const mel_in: []const f32 = if (use_mel_frames == n_mel_frames)
        mel[0 .. n_mels * use_mel_frames]
    else blk: {
        const buf = try allocator.alloc(f32, n_mels * use_mel_frames);
        owned_mel_in = buf;
        for (0..n_mels) |m_i| {
            const src_row = mel[m_i * n_mel_frames .. m_i * n_mel_frames + use_mel_frames];
            @memcpy(buf[m_i * use_mel_frames .. (m_i + 1) * use_mel_frames], src_row);
        }
        break :blk buf;
    };

    const enc_len = (use_mel_frames + 2 - 3) / 2 + 1;
    const ff_dim = if (model.e_layers.len > 0) model.e_layers[0].mlp_0_w.rows else d_model * 4;
    const bucket = @min(max_ctx, std.math.ceilPowerOfTwo(usize, enc_len) catch max_ctx);
    try ws.ensureCapacity(allocator, bucket * 2, bucket, n_mels, d_model, ff_dim);

    const c1 = ws.c1[0 .. use_mel_frames * d_model];
    const norm = ws.norm[0 .. enc_len * d_model];
    const q = ws.q[0 .. enc_len * d_model];
    const k = ws.k[0 .. enc_len * d_model];
    const v = ws.v[0 .. enc_len * d_model];
    const attn_out = ws.attn_out[0 .. enc_len * d_model];
    const proj = ws.proj[0 .. enc_len * d_model];
    const mlp_h = ws.mlp_h[0 .. enc_len * ff_dim];
    const q8_scratch = ws.q8_scratch;

    // Zero-transpose, zero-scratch-alloc seq-first Conv1 -> GELU -> Conv2 stem:
    try ops.conv1dSeqFirstScratch(allocator, mel_in, n_mels, use_mel_frames, &model.e_conv1_w, model.e_conv1_b, 3, 1, 1, c1, ws.im2col, q8_scratch, n_threads);
    ops.geluInplaceMT(c1, n_threads);

    const x = if (ws.reuse_output) blk: {
        try ws.output.resize(allocator, enc_len * d_model);
        break :blk ws.output.items;
    } else try allocator.alloc(f32, enc_len * d_model);
    errdefer if (!ws.reuse_output) allocator.free(x);
    try ops.conv1dSeqToSeqScratch(allocator, c1, d_model, use_mel_frames, &model.e_conv2_w, model.e_conv2_b, 3, 2, 1, x, ws.im2col, q8_scratch, n_threads);
    ops.geluInplaceMT(x, n_threads);
    const pe_len = @min(x.len, model.e_pe.len);
    ops.addInplace(x[0..pe_len], model.e_pe[0..pe_len]);

    for (model.e_layers) |*layer| {
        if (ws.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
        // Pre-LN Self-Attention (fused Q/K/V: 1 activation quant + 1 thread-pool barrier!)
        ops.layerNormMT(x, layer.attn_ln_w, layer.attn_ln_b, norm, enc_len, d_model, 1e-5, n_threads);
        const qkv_targets = [_]gemm.LinearTarget{
            .{ .w = &layer.attn_q_w, .bias = layer.attn_q_b, .y = q },
            .{ .w = &layer.attn_k_w, .bias = null, .y = k },
            .{ .w = &layer.attn_v_w, .bias = layer.attn_v_b, .y = v },
        };
        gemm.linearForwardMultiEx(enc_len, norm, &qkv_targets, q8_scratch, n_threads);

        ops.flashAttentionMT(q, k, v, attn_out, enc_len, enc_len, n_heads, head_dim, false, 0, null, n_threads);
        gemm.linearForwardEx(enc_len, &layer.attn_out_w, attn_out, layer.attn_out_b, proj, 0, layer.attn_out_w.rows, q8_scratch, n_threads);
        ops.addInplace(x, proj);

        // Pre-LN MLP (Linear -> GELU -> Linear)
        ops.layerNormMT(x, layer.mlp_ln_w, layer.mlp_ln_b, norm, enc_len, d_model, 1e-5, n_threads);
        gemm.linearForwardEx(enc_len, &layer.mlp_0_w, norm, layer.mlp_0_b, mlp_h, 0, layer.mlp_0_w.rows, q8_scratch, n_threads);
        ops.geluInplaceMT(mlp_h, n_threads);
        gemm.linearForwardEx(enc_len, &layer.mlp_2_w, mlp_h, layer.mlp_2_b, proj, 0, layer.mlp_2_w.rows, q8_scratch, n_threads);
        ops.addInplace(x, proj);
    }

    ops.layerNormMT(x, model.e_ln_post_w, model.e_ln_post_b, x, enc_len, d_model, 1e-5, n_threads);
    return .{ .borrowed = ws.reuse_output, .hidden = x, .enc_len = enc_len, .d_model = d_model };
}

/// Precompute all decoder layers' cross-attention Keys and Values once per encoded chunk.
/// Fuses ALL layers' Cross-K and Cross-V projections into ONE `linearForwardMulti` call
/// (1 activation Q8_0 quantization + 1 thread-pool barrier instead of `2 * n_text_layer`!).
pub fn precomputeCrossKV(
    model: *const WhisperModel,
    enc: *const EncodeResult,
    cross_kv: *CrossKVCache,
    n_threads: usize,
) void {
    precomputeCrossKVWithScratch(model, enc, cross_kv, null, n_threads);
}

pub fn precomputeCrossKVWithScratch(
    model: *const WhisperModel,
    enc: *const EncodeResult,
    cross_kv: *CrossKVCache,
    q8_scratch: ?[]u8,
    n_threads: usize,
) void {
    cross_kv.enc_len = enc.enc_len;
    var targets_buf: [64]gemm.LinearTarget = undefined;
    var n_t: usize = 0;
    for (model.d_layers, 0..) |*layer, li| {
        if (n_t + 2 <= targets_buf.len) {
            targets_buf[n_t] = .{ .w = &layer.cross_k_w, .bias = null, .y = cross_kv.layerK(li) };
            targets_buf[n_t + 1] = .{ .w = &layer.cross_v_w, .bias = layer.cross_v_b, .y = cross_kv.layerV(li) };
            n_t += 2;
        } else {
            gemm.linearForwardEx(enc.enc_len, &layer.cross_k_w, enc.hidden, null, cross_kv.layerK(li), 0, layer.cross_k_w.rows, q8_scratch, n_threads);
            gemm.linearForwardEx(enc.enc_len, &layer.cross_v_w, enc.hidden, layer.cross_v_b, cross_kv.layerV(li), 0, layer.cross_v_w.rows, q8_scratch, n_threads);
        }
    }
    if (n_t > 0) {
        gemm.linearForwardMultiEx(enc.enc_len, enc.hidden, targets_buf[0..n_t], q8_scratch, n_threads);
    }
}

/// Optional cross-attention alignment sink across ALL decoder layers' alignment heads.
pub const MultiLayerAlignmentOut = struct {
    /// Flat `[total_align_heads, n_tokens, enc_len]` populated across all layers in order.
    probs: []f32,
    enc_len: usize,
    n_tokens: usize,
    first_row: usize = 0,
};

/// Reusable scratch workspace for zero-allocation autoregressive Whisper decoding.
/// Keeps `x`, `norm`, `q`, `attn_out`, `proj`, `mlp_h`, and `q8_scratch` allocated once across
/// every token step of a chunk (eliminating per-step & per-layer heap alloc/free pairs!).
pub const DecodeWorkspace = struct {
    cancelled: ?*const std.atomic.Value(bool) = null,
    /// Borrowed buffers for training the final cross-attention projection.
    training: ?struct { residual: []f32, pre_gelu: []f32 } = null,
    x: []f32 = &.{},
    norm: []f32 = &.{},
    q: []f32 = &.{},
    attn_out: []f32 = &.{},
    proj: []f32 = &.{},
    mlp_h: []f32 = &.{},
    q8_scratch: []u8 = &.{},
    cap_q_len: usize = 0,
    d_model: usize = 0,
    ff_dim: usize = 0,

    pub fn ensureCapacity(self: *DecodeWorkspace, allocator: std.mem.Allocator, q_len: usize, d_model: usize, ff_dim: usize) !void {
        if (self.cap_q_len >= q_len and self.d_model == d_model and self.ff_dim == ff_dim) return;
        var next: DecodeWorkspace = .{ .cancelled = self.cancelled, .training = self.training };
        errdefer next.deinit(allocator);
        const cap = try std.math.ceilPowerOfTwo(usize, @max(q_len, 16));
        next.x = try allocator.alloc(f32, cap * d_model);
        next.norm = try allocator.alloc(f32, cap * d_model);
        next.q = try allocator.alloc(f32, cap * d_model);
        next.attn_out = try allocator.alloc(f32, cap * d_model);
        next.proj = try allocator.alloc(f32, cap * d_model);
        next.mlp_h = try allocator.alloc(f32, cap * ff_dim);
        const max_q_k = @max(d_model, ff_dim);
        next.q8_scratch = try allocator.alloc(u8, cap * ((max_q_k + 31) / 32) * 34);
        next.cap_q_len = cap;
        next.d_model = d_model;
        next.ff_dim = ff_dim;
        self.deinit(allocator);
        self.* = next;
    }

    pub fn deinit(self: *DecodeWorkspace, allocator: std.mem.Allocator) void {
        if (self.x.len > 0) allocator.free(self.x);
        if (self.norm.len > 0) allocator.free(self.norm);
        if (self.q.len > 0) allocator.free(self.q);
        if (self.attn_out.len > 0) allocator.free(self.attn_out);
        if (self.proj.len > 0) allocator.free(self.proj);
        if (self.mlp_h.len > 0) allocator.free(self.mlp_h);
        if (self.q8_scratch.len > 0) allocator.free(self.q8_scratch);
        self.* = .{};
    }
};

/// Run Whisper decoder on `tokens` starting at cache position `self_kv.len` (supports both
/// `tokens.len == 1` fast autoregressive decoding and `tokens.len > 1` prompt prefill /
/// speculative decoding verification!).
/// Writes logits for the LAST token (or ALL tokens if `logits_all` has length `tokens.len * n_vocab`)
/// into `logits_out`.
pub fn decodeTokens(
    allocator: std.mem.Allocator,
    model: *const WhisperModel,
    tokens: []const u32,
    cross_kv: *const CrossKVCache,
    self_kv: *SelfKVCache,
    logits_out: []f32,
    compute_all_logits: bool,
    align_out: ?*MultiLayerAlignmentOut,
    n_threads: usize,
) !void {
    var ws: DecodeWorkspace = .{};
    defer ws.deinit(allocator);
    return decodeTokensWithWorkspace(allocator, &ws, model, tokens, cross_kv, self_kv, logits_out, compute_all_logits, align_out, n_threads);
}

/// Zero-allocation Whisper decoder step using a caller-owned reusable `DecodeWorkspace`.
pub fn decodeTokensWithWorkspace(
    allocator: std.mem.Allocator,
    ws: *DecodeWorkspace,
    model: *const WhisperModel,
    tokens: []const u32,
    cross_kv: *const CrossKVCache,
    self_kv: *SelfKVCache,
    logits_out: []f32,
    compute_all_logits: bool,
    align_out: ?*MultiLayerAlignmentOut,
    n_threads: usize,
) !void {
    return decodeTokensRangeWithWorkspace(
        allocator,
        ws,
        model,
        tokens,
        cross_kv,
        self_kv,
        logits_out,
        compute_all_logits,
        0,
        model.hparams.n_vocab,
        align_out,
        n_threads,
    );
}

/// Zero-allocation Whisper decoder step with exact output-vocabulary range pruning `[vocab_start, vocab_end)`.
/// Skips suppressed rows of the 51,865-row `d_te` head (up to 32x faster on timestamp-only steps!).
pub fn decodeTokensRangeWithWorkspace(
    allocator: std.mem.Allocator,
    ws: *DecodeWorkspace,
    model: *const WhisperModel,
    tokens: []const u32,
    cross_kv: *const CrossKVCache,
    self_kv: *SelfKVCache,
    logits_out: []f32,
    compute_all_logits: bool,
    vocab_start: usize,
    vocab_end: usize,
    align_out: ?*MultiLayerAlignmentOut,
    n_threads: usize,
) !void {
    return decodeRows(allocator, ws, model, tokens, cross_kv, self_kv, logits_out, compute_all_logits, vocab_start, vocab_end, align_out, n_threads, null);
}

/// Each row belongs to an independent hypothesis. The prompt cache is
/// immutable up to its length. Its spare space stages one suffix at a time.
pub const BeamRows = struct {
    suffixes: []const *SelfKVCache,
    kv_rows: []f32,
};
pub fn decodeBeams(a: std.mem.Allocator, ws: *DecodeWorkspace, model: *const WhisperModel, ids: []const u32, cross: *const CrossKVCache, prompt: *SelfKVCache, scores: []f32, start: usize, end: usize, threads: usize, rows: BeamRows) !void {
    return decodeRows(a, ws, model, ids, cross, prompt, scores, true, start, end, null, threads, rows);
}

fn decodeRows(
    allocator: std.mem.Allocator,
    ws: *DecodeWorkspace,
    model: *const WhisperModel,
    tokens: []const u32,
    cross_kv: *const CrossKVCache,
    self_kv: *SelfKVCache,
    logits_out: []f32,
    compute_all_logits: bool,
    vocab_start: usize,
    vocab_end: usize,
    align_out: ?*MultiLayerAlignmentOut,
    n_threads: usize,
    batch: ?BeamRows,
) !void {
    const h = model.hparams;
    const d_model: usize = h.n_text_state;
    const n_heads: usize = h.n_text_head;
    const head_dim: usize = d_model / n_heads;
    const n_vocab: usize = h.n_vocab;
    const q_len = tokens.len;
    const pos_offset = self_kv.len;
    if (q_len == 0) return error.ContextExceeded;
    if (batch) |b| {
        if (b.suffixes.len != q_len or b.kv_rows.len < 2 * q_len * d_model) return error.InvalidBeamBatch;
        for (b.suffixes) |suffix| if (suffix.len >= suffix.max_ctx or pos_offset + suffix.len >= self_kv.max_ctx or pos_offset + suffix.len >= h.n_text_ctx) return error.ContextExceeded;
    } else if (pos_offset + q_len > h.n_text_ctx) return error.ContextExceeded;

    const ff_dim = if (model.d_layers.len > 0) model.d_layers[0].mlp_0_w.rows else d_model * 4;
    try ws.ensureCapacity(allocator, q_len, d_model, ff_dim);

    const x = ws.x[0 .. q_len * d_model];
    const norm = ws.norm[0 .. q_len * d_model];
    const q = ws.q[0 .. q_len * d_model];
    const attn_out = ws.attn_out[0 .. q_len * d_model];
    const proj = ws.proj[0 .. q_len * d_model];
    const mlp_h = ws.mlp_h[0 .. q_len * ff_dim];

    // 1. Token embedding lookup (dequantizes only the requested rows!) + SIMD decoder positional embedding
    for (tokens, 0..) |tok_id, ti| {
        const row_dst = x[ti * d_model .. (ti + 1) * d_model];
        const safe_id = @min(@as(usize, tok_id), model.d_te.rows - 1);
        quant.dequantizeRow(model.d_te.qtype, model.d_te.rowSlice(safe_id), row_dst);
        const pos = pos_offset + if (batch) |b| b.suffixes[ti].len else ti;
        ops.addInplace(row_dst, model.d_pe[pos * d_model .. (pos + 1) * d_model]);
    }

    const new_kv_len = pos_offset + q_len;
    var align_head_cursor: usize = 0;

    for (model.d_layers, 0..) |*layer, li| {
        if (ws.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
        // 1. Causal Self-Attention with KV-Cache: write K & V DIRECTLY into self_kv (zero copy!)
        ops.layerNorm(x, layer.attn_ln_w, layer.attn_ln_b, norm, q_len, d_model, 1e-5);
        const self_qkv = [_]gemm.LinearTarget{
            .{ .w = &layer.attn_q_w, .bias = layer.attn_q_b, .y = q },
            .{ .w = &layer.attn_k_w, .bias = null, .y = if (batch) |b| b.kv_rows[0..x.len] else self_kv.slotKRange(li, pos_offset, q_len) },
            .{ .w = &layer.attn_v_w, .bias = layer.attn_v_b, .y = if (batch) |b| b.kv_rows[x.len..][0..x.len] else self_kv.slotVRange(li, pos_offset, q_len) },
        };
        gemm.linearForwardMultiEx(q_len, norm, &self_qkv, ws.q8_scratch, n_threads);

        if (batch) |b| {
            for (b.suffixes, 0..) |suffix, row| {
                const offset = row * d_model;
                @memcpy(suffix.slotK(li, suffix.len), b.kv_rows[offset..][0..d_model]);
                @memcpy(suffix.slotV(li, suffix.len), b.kv_rows[x.len + offset ..][0..d_model]);
                const count = suffix.len + 1;
                @memcpy(self_kv.slotKRange(li, pos_offset, count), suffix.layerKPrefix(li, count));
                @memcpy(self_kv.slotVRange(li, pos_offset, count), suffix.layerVPrefix(li, count));
                const active = pos_offset + count;
                ops.flashAttentionMT(q[offset..][0..d_model], self_kv.layerKPrefix(li, active), self_kv.layerVPrefix(li, active), attn_out[offset..][0..d_model], 1, active, n_heads, head_dim, true, active - 1, null, n_threads);
            }
        } else ops.flashAttentionMT(
            q,
            self_kv.layerKPrefix(li, new_kv_len),
            self_kv.layerVPrefix(li, new_kv_len),
            attn_out,
            q_len,
            new_kv_len,
            n_heads,
            head_dim,
            true,
            pos_offset,
            null,
            n_threads,
        );
        gemm.linearForwardEx(q_len, &layer.attn_out_w, attn_out, layer.attn_out_b, proj, 0, layer.attn_out_w.rows, ws.q8_scratch, n_threads);
        ops.addInplace(x, proj);

        // 2. Cross-Attention (using precomputed CrossKVCache + optional DTW alignment capture!)
        ops.layerNorm(x, layer.cross_ln_w, layer.cross_ln_b, norm, q_len, d_model, 1e-5);
        gemm.linearForwardEx(q_len, &layer.cross_q_w, norm, layer.cross_q_b, q, 0, layer.cross_q_w.rows, ws.q8_scratch, n_threads);

        var cap_opt: ?ops.AlignmentCapture = null;
        if (align_out) |ao| {
            const mask = model.alignmentHeadMask(li);
            const n_cap = @popCount(mask);
            if (n_cap > 0) {
                const start_idx = align_head_cursor * ao.n_tokens * ao.enc_len;
                const end_idx = (align_head_cursor + n_cap) * ao.n_tokens * ao.enc_len;
                if (end_idx <= ao.probs.len) {
                    cap_opt = .{ .head_mask = mask, .first_row = ao.first_row, .row_count = ao.n_tokens, .probs_out = ao.probs[start_idx..end_idx] };
                }
                align_head_cursor += n_cap;
            }
        }

        ops.flashAttentionMT(
            q,
            cross_kv.layerK(li),
            cross_kv.layerV(li),
            attn_out,
            q_len,
            cross_kv.enc_len,
            n_heads,
            head_dim,
            false,
            0,
            cap_opt,
            n_threads,
        );
        gemm.linearForwardEx(q_len, &layer.cross_out_w, attn_out, layer.cross_out_b, proj, 0, layer.cross_out_w.rows, ws.q8_scratch, n_threads);
        ops.addInplace(x, proj);

        // 3. MLP
        ops.layerNorm(x, layer.mlp_ln_w, layer.mlp_ln_b, norm, q_len, d_model, 1e-5);
        gemm.linearForwardEx(q_len, &layer.mlp_0_w, norm, layer.mlp_0_b, mlp_h, 0, layer.mlp_0_w.rows, ws.q8_scratch, n_threads);
        if (li + 1 == model.d_layers.len) {
            if (ws.training) |t| {
                @memcpy(t.residual[0..x.len], x);
                @memcpy(t.pre_gelu[0..mlp_h.len], mlp_h);
            }
        }
        ops.geluInplaceMT(mlp_h, n_threads);
        gemm.linearForwardEx(q_len, &layer.mlp_2_w, mlp_h, layer.mlp_2_b, proj, 0, layer.mlp_2_w.rows, ws.q8_scratch, n_threads);
        ops.addInplace(x, proj);
    }

    if (batch) |b| {
        for (b.suffixes) |kv| kv.len += 1;
    } else self_kv.len = new_kv_len;

    // 4. Final LayerNorm + tied token embedding projection (`logits = norm(x) @ d_te^T`)
    // Passing empty `logits_out` skips the 51,865-row vocab projection (huge speedup for DTW alignment!)
    if (logits_out.len == 0) return;

    const vs = @min(vocab_start, n_vocab);
    const ve = @min(vocab_end, n_vocab);
    if (compute_all_logits) {
        ops.layerNorm(x, model.d_ln_w, model.d_ln_b, norm, q_len, d_model, 1e-5);
        for (0..q_len) |ti| {
            const row = logits_out[ti * n_vocab .. (ti + 1) * n_vocab];
            if (vs > 0) @memset(row[0..vs], -std.math.inf(f32));
            if (ve < n_vocab) @memset(row[ve..n_vocab], -std.math.inf(f32));
        }
        gemm.linearForwardEx(q_len, &model.d_te, norm, null, logits_out[0 .. q_len * n_vocab], vs, ve, ws.q8_scratch, n_threads);
    } else {
        const last_x = x[(q_len - 1) * d_model .. q_len * d_model];
        ops.layerNorm(last_x, model.d_ln_w, model.d_ln_b, norm[0..d_model], 1, d_model, 1e-5);
        if (vs > 0) @memset(logits_out[0..vs], -std.math.inf(f32));
        if (ve < n_vocab) @memset(logits_out[ve..n_vocab], -std.math.inf(f32));
        gemm.linearForwardEx(1, &model.d_te, norm[0..d_model], null, logits_out[0..n_vocab], vs, ve, ws.q8_scratch, n_threads);
    }
}

/// Detect spoken language probabilities from an encoded audio chunk via `<|startoftranscript|>` softmax.
/// Computes ONLY the 99/100 language token rows of `d_te` (500x fewer MACs than full 51,865-row vocab!).
fn englishOnly(a: std.mem.Allocator, sot: u32) ![]LanguageProb {
    return a.dupe(LanguageProb, &.{.{ .code = "en", .token_id = sot, .prob = 1 }});
}

/// Shared by the CLI, HTTP and C interfaces after decoding audio to 16 kHz.
pub fn detectLanguagePcm(a: std.mem.Allocator, model: *const WhisperModel, pcm: []const f32, threads: usize) ![]LanguageProb {
    if (pcm.len == 0) return error.AudioTooShort;
    return detectSpeech(a, model, pcm, threads, null);
}
pub fn detectSpeech(a: std.mem.Allocator, model: *const WhisperModel, pcm: []const f32, threads: usize, cancelled: ?*const std.atomic.Value(bool)) ![]LanguageProb {
    if (cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
    if (pcm.len == 0) return a.dupe(LanguageProb, &.{.{ .code = "und", .prob = 0, .token_id = 0 }});
    const sp = model.tokenizer.special;
    if (!sp.is_multilingual or sp.n_langs == 0) return englishOnly(a, sp.sot);
    const h = model.hparams;
    const n = @min(pcm.len, 30 * 16000);
    const ctx = if (n < 26 * 16000) @min(@as(usize, h.n_audio_ctx), @max(150, n / 320 + 100)) else h.n_audio_ctx;
    const mel = try model.logMel(a, pcm[0..n], ctx * 2, threads);
    defer mel.deinit(a);
    if (cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
    var encoder = EncodeWorkspace{ .cancelled = cancelled };
    defer encoder.deinit(a);
    const enc = try encodeMelWithWorkspace(a, &encoder, model, mel.data, mel.n_frames, ctx, threads);
    defer enc.deinit(a);
    if (cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
    var kv = try CrossKVCache.init(a, h.n_text_layer, enc.enc_len, h.n_text_state);
    defer kv.deinit(a);
    if (cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
    precomputeCrossKV(model, &enc, &kv, threads);
    if (cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
    return detectWithCancellation(a, model, &kv, threads, cancelled);
}

/// Returns sorted descending `LanguageProb` list (caller frees slice).
pub fn detectLanguage(
    allocator: std.mem.Allocator,
    model: *const WhisperModel,
    cross_kv: *const CrossKVCache,
    n_threads: usize,
) ![]LanguageProb {
    return detectWithCancellation(allocator, model, cross_kv, n_threads, null);
}

fn detectWithCancellation(allocator: std.mem.Allocator, model: *const WhisperModel, cross_kv: *const CrossKVCache, n_threads: usize, cancelled: ?*const std.atomic.Value(bool)) ![]LanguageProb {
    const sp = model.tokenizer.special;
    if (!sp.is_multilingual or sp.n_langs == 0) {
        return englishOnly(allocator, sp.sot);
    }

    const d_model: usize = model.hparams.n_text_state;
    var self_kv = try SelfKVCache.init(allocator, model.hparams.n_text_layer, 4, d_model);
    defer self_kv.deinit(allocator);
    var ws: DecodeWorkspace = .{ .cancelled = cancelled };
    defer ws.deinit(allocator);

    const sot_tok = [_]u32{sp.sot};
    // Skip full 51,865-row vocab projection! Only compute final LayerNorm + the 99/100 language rows!
    try decodeTokensWithWorkspace(allocator, &ws, model, &sot_tok, cross_kv, &self_kv, &.{}, false, null, n_threads);

    ops.layerNorm(ws.x[0..d_model], model.d_ln_w, model.d_ln_b, ws.norm[0..d_model], 1, d_model, 1e-5);
    const hidden = ws.norm[0..d_model];

    const n_langs: usize = @min(@as(usize, sp.n_langs), tok_mod.languages.len);
    const lang_logits = try allocator.alloc(f32, n_langs);
    defer allocator.free(lang_logits);

    // Pre-quantize hidden once if d_te is Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K
    var stack_q8: [(8192 / 32) * 34]u8 = undefined;
    const use_q8 = switch (model.d_te.qtype) {
        .q8_0, .q4_0, .q4_1, .q5_0, .q5_1 => (d_model % 32 == 0) and (d_model <= 8192),
        .q4_k, .q5_k, .q6_k => (d_model % 256 == 0) and (d_model <= 8192),
        else => false,
    };
    const h_q8: ?[]const u8 = if (use_q8) blk: {
        const dst = stack_q8[0 .. (d_model / 32) * 34];
        quant.quantizeRowQ8_0(hidden, dst);
        break :blk dst;
    } else null;

    for (0..n_langs) |i| {
        const tid: usize = @intCast(sp.lang_start + @as(u32, @intCast(i)));
        lang_logits[i] = if (tid < model.d_te.rows)
            quant.vecDot(model.d_te.qtype, model.d_te.rowSlice(tid), hidden, h_q8)
        else
            -std.math.inf(f32);
    }
    ops.softmaxInplace(lang_logits);

    const out = try allocator.alloc(LanguageProb, n_langs);
    for (0..n_langs) |i| {
        out[i] = .{
            .code = tok_mod.languages[i].code,
            .token_id = sp.lang_start + @as(u32, @intCast(i)),
            .prob = lang_logits[i],
        };
    }
    std.mem.sort(LanguageProb, out, {}, struct {
        fn cmp(_: void, a: LanguageProb, b: LanguageProb) bool {
            return a.prob > b.prob;
        }
    }.cmp);
    return out;
}

test "WhisperEngine KV-cached step-by-step decode matches batched decode to 1e-4" {
    const a = std.testing.allocator;
    var model = try wm_mod.initSynthetic(a, .{
        .n_vocab = 64,
        .n_audio_ctx = 8,
        .n_audio_state = 16,
        .n_audio_head = 2,
        .n_audio_layer = 1,
        .n_text_ctx = 16,
        .n_text_state = 16,
        .n_text_head = 2,
        .n_text_layer = 1,
        .n_mels = 80,
    });
    defer model.deinit(a);

    const mel = try a.alloc(f32, 80 * 16);
    defer a.free(mel);
    @memset(mel, 0.1);

    const enc = try encodeMel(a, &model, mel, 16, 8, 1);
    defer enc.deinit(a);
    try std.testing.expectEqual(@as(usize, 8), enc.enc_len);

    var cross_kv = try CrossKVCache.init(a, 1, 8, 16);
    defer cross_kv.deinit(a);
    precomputeCrossKV(&model, &enc, &cross_kv, 1);

    const prompt = [_]u32{ 5, 12, 23, 7 };

    // Batched decode (all 4 tokens at once)
    var kv_batch = try SelfKVCache.init(a, 1, 16, 16);
    defer kv_batch.deinit(a);
    const logits_batch = try a.alloc(f32, 64);
    defer a.free(logits_batch);
    try decodeTokens(a, &model, &prompt, &cross_kv, &kv_batch, logits_batch, false, null, 1);

    // Step-by-step KV-cached decode (1 token at a time)
    var kv_step = try SelfKVCache.init(a, 1, 16, 16);
    defer kv_step.deinit(a);
    const logits_step = try a.alloc(f32, 64);
    defer a.free(logits_step);
    for (prompt) |tok| {
        try decodeTokens(a, &model, &.{tok}, &cross_kv, &kv_step, logits_step, false, null, 1);
    }

    for (logits_batch, logits_step) |b, s| {
        try std.testing.expectApproxEqAbs(b, s, 1e-4);
    }
    var ws: DecodeWorkspace = .{};
    defer ws.deinit(a);
    var caches: [8]SelfKVCache = undefined;
    var ptrs: [8]*SelfKVCache = undefined;
    var init_count: usize = 0;
    defer for (caches[0..init_count]) |*cache| cache.deinit(a);
    for (&caches, 0..) |*cache, i| {
        cache.* = try SelfKVCache.init(a, 1, 4, 16);
        init_count += 1;
        ptrs[i] = cache;
    }
    var buf: [2 * 8 * 16]f32 = undefined;
    var scores: [8 * 64]f32 = undefined;
    const ids = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 9 };
    for ([_]usize{ 2, 4, 8 }) |width| {
        try decodeBeams(a, &ws, &model, ids[0..width], &cross_kv, &kv_batch, &scores, 0, 64, 1, .{ .suffixes = ptrs[0..width], .kv_rows = &buf });
        for (ids[0..width], 0..) |id, i| {
            kv_step.copyPrefixFrom(&kv_batch);
            for (0..caches[i].len) |_| try decodeTokens(a, &model, &.{id}, &cross_kv, &kv_step, logits_step, false, null, 1);
            for (scores[i * 64 ..][0..64], logits_step) |actual, expected| try std.testing.expectApproxEqAbs(expected, actual, 1e-4);
        }
    }
}

test "workspace growth is transactional on every allocation failure" {
    const Case = struct {
        fn run(a: std.mem.Allocator) !void {
            var enc: EncodeWorkspace = .{};
            defer enc.deinit(a);
            var dec: DecodeWorkspace = .{};
            defer dec.deinit(a);
            try enc.ensureCapacity(a, 4, 2, 8, 8, 32);
            try dec.ensureCapacity(a, 2, 8, 32);
            enc.q[0] = 12;
            dec.q[0] = 34;
            enc.ensureCapacity(a, 64, 32, 8, 8, 32) catch |err| {
                try std.testing.expectEqual(@as(f32, 12), enc.q[0]);
                return err;
            };
            dec.ensureCapacity(a, 32, 8, 32) catch |err| {
                try std.testing.expectEqual(@as(f32, 34), dec.q[0]);
                return err;
            };
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Case.run, .{});
}

test "English detection validates audio then allocates only the answer" {
    var model: WhisperModel = undefined;
    model.tokenizer.special = tok_mod.SpecialTokens.fromVocabSize(51864);
    var buf: [@sizeOf(LanguageProb)]u8 align(@alignOf(LanguageProb)) = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&buf);
    try std.testing.expectError(error.AudioTooShort, detectLanguagePcm(fixed.allocator(), &model, &.{}, 1));
    const probs = try detectLanguagePcm(fixed.allocator(), &model, &.{0.1}, 1);
    try std.testing.expectEqualStrings("en", probs[0].code);
}
