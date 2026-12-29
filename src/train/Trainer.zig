//! Native Pure-Zig LoRA Fine-Tuning (`asr train`) for Whisper Models!
//! Attaches low-rank adapters (`W_eff = W + (alpha / r) * B @ A`) to the final decoder cross-attention
//! output projection while keeping frozen base weights resident in FP16/Q8_0 (QLoRA-style!), trains
//! with analytical reverse-mode backprop through cross-entropy token loss, AdamW optimizer,
//! warmup/cosine LR schedule, gradient clipping, and SpecAugment, and saves `.safetensors`
//! LoRA adapters loadable at inference via `--lora`.
const std = @import("std");
const builtin = @import("builtin");
const math = std.math;
const wm_mod = @import("../model/WhisperModel.zig");
const engine = @import("../model/Engine.zig");
const tensor_mod = @import("../tensor/Tensor.zig");
const gemm = @import("../tensor/gemm.zig");
const ops = @import("../tensor/ops.zig");
const kv_mod = @import("../tensor/kv_cache.zig");
const mel_mod = @import("../audio/mel.zig");
const ingest = @import("../audio/ingest.zig");
const st = @import("../model/safetensors.zig");
const Transcriber = @import("../decode/Transcriber.zig");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const TrainOptions = struct {
    rank: usize = 8,
    alpha: f32 = 16.0,
    learning_rate: f32 = 1e-3,
    weight_decay: f32 = 0.01,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    grad_clip: f32 = 1.0,
    epochs: usize = 5,
    spec_augment: bool = true,
    /// Encode the same trimmed window inference uses (speech plus 2 s, at
    /// least 8 s, on 12+ layer decoders), so the adapter learns from the
    /// encoder output it will see. Off encodes the full 30 s window.
    dynamic_audio_ctx: bool = true,
    encoder_cache_bytes: usize = 128 * 1024 * 1024,
    n_threads: usize = 2,
};

pub const TrainSample = struct {
    source: ?struct { io: std.Io, path: []const u8 } = null,
    mel: []const f32 = &.{},
    n_mel_frames: usize,
    active_frames: ?usize = null,
    /// Full decoder token sequence `[prompt..., text_tokens..., EOT]`
    tokens: []const u32,
    /// Index where target loss computation begins (after prompt tokens)
    loss_start_idx: usize,
};

pub const TrainMetrics = struct {
    epoch: usize,
    /// Example mean and token mean for the final epoch.
    avg_loss: f32,
    token_loss: f32,
    supervised_tokens: usize,
    encoder_cache_hits: usize,
    samples_seen: usize,
};

/// Apply SpecAugment time and frequency masking in-place onto a copy of a log-mel spectrogram.
pub fn applySpecAugment(mel: []f32, n_mels: usize, n_frames: usize, rng: std.Random) void {
    maskActive(mel, n_mels, n_frames, n_frames, rng);
}

fn maskActive(mel: []f32, n_mels: usize, stride: usize, n_frames: usize, rng: std.Random) void {
    if (n_frames == 0 or n_mels == 0) return;
    // 2 frequency masks (up to 12 bins each)
    for (0..2) |_| {
        const f = 1 + rng.uintLessThan(usize, @min(12, n_mels));
        const f0 = rng.uintLessThan(usize, n_mels -| f + 1);
        for (f0..@min(n_mels, f0 + f)) |m| {
            @memset(mel[m * stride .. m * stride + n_frames], 0.0);
        }
    }
    // 2 time masks (up to 40 frames each)
    if (n_frames > 16) {
        for (0..2) |_| {
            const t = 1 + rng.uintLessThan(usize, @min(40, n_frames / 4));
            const t0 = rng.uintLessThan(usize, n_frames -| t + 1);
            for (0..n_mels) |m| {
                @memset(mel[m * stride + t0 .. m * stride + @min(n_frames, t0 + t)], 0.0);
            }
        }
    }
}

/// Analytical forward + reverse-mode backward pass for a single LoRA-augmented linear head:
/// `y = x @ W^T + scale * (x @ A^T) @ B^T`
/// Given `dL/dy [M, N]`, accumulates exact `dL/dA [R, K]` and `dL/dB [N, R]` and computes `dL/dx [M, K]`.
pub fn loraLinearBackward(
    allocator: std.mem.Allocator,
    m: usize,
    n: usize,
    k: usize,
    r: usize,
    scale: f32,
    x: []const f32, // [M, K]
    lora_a: []const f32, // [R, K]
    lora_b: []const f32, // [N, R]
    d_y: []const f32, // [M, N]
    d_a: []f32, // [R, K] (accumulated)
    d_b: []f32, // [N, R] (accumulated)
    d_x_out: ?[]f32, // optional [M, K] (accumulated LoRA branch only)
) !void {
    const h = try allocator.alloc(f32, m * r);
    defer allocator.free(h);
    const d_h = try allocator.alloc(f32, m * r);
    defer allocator.free(d_h);
    loraLinearBackwardScratch(m, n, k, r, scale, x, lora_a, lora_b, d_y, d_a, d_b, d_x_out, h, d_h);
}

/// Zero-allocation LoRA backward pass using caller-owned `h_buf` and `d_h_buf` (`>= m * r`).
pub fn loraLinearBackwardScratch(
    m: usize,
    n: usize,
    k: usize,
    r: usize,
    scale: f32,
    x: []const f32, // [M, K]
    lora_a: []const f32, // [R, K]
    lora_b: []const f32, // [N, R]
    d_y: []const f32, // [M, N]
    d_a: []f32, // [R, K] (accumulated)
    d_b: []f32, // [N, R] (accumulated)
    d_x_out: ?[]f32, // optional [M, K] (accumulated LoRA branch only)
    h_buf: []f32,
    d_h_buf: []f32,
) void {
    const h = h_buf[0 .. m * r];
    const d_h = d_h_buf[0 .. m * r];
    // 1. Recompute intermediate h[M, R] = scale * (x @ A^T)
    gemm.sgemm(false, true, m, r, k, scale, x, k, lora_a, k, 0.0, h, r);

    // 2. dB[N, R] += dY^T[N, M] @ h[M, R]
    gemm.sgemm(true, false, n, r, m, 1.0, d_y, n, h, r, 1.0, d_b, r);

    // 3. dh[M, R] = dY[M, N] @ B[N, R]
    gemm.sgemm(false, false, m, r, n, 1.0, d_y, n, lora_b, r, 0.0, d_h, r);

    // 4. dA[R, K] += scale * dh^T[R, M] @ x[M, K]
    gemm.sgemm(true, false, r, k, m, scale, d_h, r, x, k, 1.0, d_a, k);

    // 5. Optional dX[M, K] += scale * dh[M, R] @ A[R, K]
    if (d_x_out) |dx| {
        gemm.sgemm(false, false, m, k, r, scale, d_h, r, lora_a, k, 1.0, dx, k);
    }
}

/// Cross-entropy loss & exact analytical gradient `dL/dlogits = (softmax(logits) - one_hot(target)) / count`.
pub fn crossEntropyLossAndGrad(
    logits: []const f32, // [seq_len, n_vocab]
    targets: []const u32, // [seq_len]
    loss_start: usize,
    n_vocab: usize,
    d_logits: []f32, // [seq_len, n_vocab]
) f32 {
    @memset(d_logits, 0.0);
    const seq_len = targets.len;
    if (loss_start >= seq_len) return 0.0;
    const active = seq_len - loss_start;
    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(active));
    var total_loss: f64 = 0.0;

    for (loss_start..seq_len) |t| {
        const lrow = logits[t * n_vocab .. (t + 1) * n_vocab];
        const drow = d_logits[t * n_vocab .. (t + 1) * n_vocab];
        var mv: Vec = @splat(-math.inf(f32));
        var i: usize = 0;
        while (i + VecLen <= n_vocab) : (i += VecLen) {
            mv = @max(mv, @as(Vec, lrow[i..][0..VecLen].*));
        }
        var m: f32 = @reduce(.Max, mv);
        while (i < n_vocab) : (i += 1) {
            if (lrow[i] > m) m = lrow[i];
        }
        var sum: f64 = 0;
        for (lrow, drow) |logit, *g| {
            const e = @exp(@as(f64, logit) - m);
            g.* = @floatCast(e);
            sum += e;
        }
        const inv_sum = 1.0 / sum;
        const tgt = targets[t];
        total_loss += @log(sum) + (@as(f64, m) - lrow[tgt]);

        const scale_v: Vec = @splat(@floatCast(inv_sum * @as(f64, inv_n)));
        i = 0;
        while (i + VecLen <= n_vocab) : (i += VecLen) {
            drow[i..][0..VecLen].* = @as(Vec, drow[i..][0..VecLen].*) * scale_v;
        }
        while (i < n_vocab) : (i += 1) {
            drow[i] = @floatCast(@as(f64, drow[i]) * inv_sum * @as(f64, inv_n));
        }
        drow[tgt] -= inv_n;
    }
    return @floatCast(total_loss / @as(f64, @floatFromInt(active)));
}

const Partition = struct {
    peak: f64 = -math.inf(f64),
    sum: f64 = 0,
    target: f64 = 0,
};

// Accumulate both the partition function and its derivative with the
// same running maximum. Each vocabulary row is unpacked only once.
fn tiledLoss(head: *const tensor_mod.WeightMatrix, x: []const f32, targets: []const u32, gradient: []f32, weights: []f32, scores: []f32, stats: []Partition) f32 {
    const quant = @import("../tensor/quant.zig");
    const d = head.cols;
    const tile = weights.len / d;
    const n = targets.len;
    @memset(stats[0..n], .{});
    @memset(gradient, 0);
    var start: usize = 0;
    while (start < head.rows) : (start += tile) {
        const rows = @min(tile, head.rows - start);
        for (0..rows) |r| quant.dequantizeRow(head.qtype, head.rowSlice(start + r), weights[r * d ..][0..d]);
        gemm.sgemm(false, true, n, rows, d, 1, x, d, weights, d, 0, scores, rows);
        for (targets, stats[0..n], 0..) |id, *stat, t| {
            const row = scores[t * rows ..][0..rows];
            const peak = @max(stat.peak, std.mem.max(f32, row));
            const scale = @exp(stat.peak - peak);
            stat.sum *= scale;
            for (gradient[t * d ..][0..d]) |*g| g.* *= @floatCast(scale);
            stat.peak = peak;
            if (id >= start and id < start + rows) stat.target = row[id - start];
            for (row) |*v| {
                const e = @exp(@as(f64, v.*) - peak);
                stat.sum += e;
                v.* = @floatCast(e);
            }
        }
        gemm.sgemm(false, false, n, d, rows, 1, scores, rows, weights, d, 1, gradient, d);
    }
    var loss: f64 = 0;
    const count: f64 = @floatFromInt(n);
    for (targets, stats[0..n], 0..) |id, stat, t| {
        loss += @log(stat.sum) + (stat.peak - stat.target);
        quant.dequantizeRow(head.qtype, head.rowSlice(id), weights[0..d]);
        for (gradient[t * d ..][0..d], weights[0..d]) |*g, target| g.* = @floatCast((@as(f64, g.*) / stat.sum - target) / count);
    }
    return @floatCast(loss / count);
}

const AdamState = struct {
    m: []f32,
    v: []f32,
    grad: []f32,

    fn init(a: std.mem.Allocator, len: usize) !AdamState {
        const m = try a.alloc(f32, len);
        errdefer a.free(m);
        const v = try a.alloc(f32, len);
        errdefer a.free(v);
        const g = try a.alloc(f32, len);
        @memset(m, 0);
        @memset(v, 0);
        @memset(g, 0);
        return .{ .m = m, .v = v, .grad = g };
    }

    fn deinit(self: *AdamState, a: std.mem.Allocator) void {
        a.free(self.m);
        a.free(self.v);
        a.free(self.grad);
    }

    fn step(self: *AdamState, params: []f32, lr: f32, opts: TrainOptions, step_t: usize, clip_self: bool) void {
        const t_f: f32 = @floatFromInt(@max(step_t, 1));
        const bc1 = 1.0 - math.pow(f32, opts.beta1, t_f);
        const bc2 = 1.0 - math.pow(f32, opts.beta2, t_f);

        // Native VecLen SIMD L2 gradient norm clipping (when not already globally clipped across adapters)
        var clip_scale: f32 = 1.0;
        if (clip_self and opts.grad_clip > 0.0) {
            var sq_v: Vec = @splat(0.0);
            var i: usize = 0;
            while (i + VecLen <= self.grad.len) : (i += VecLen) {
                const gv: Vec = self.grad[i..][0..VecLen].*;
                sq_v = @mulAdd(Vec, gv, gv, sq_v);
            }
            var sq_norm: f64 = @reduce(.Add, sq_v);
            while (i < self.grad.len) : (i += 1) sq_norm += @as(f64, self.grad[i]) * @as(f64, self.grad[i]);
            const norm: f32 = @floatCast(@sqrt(sq_norm));
            if (norm > opts.grad_clip) clip_scale = opts.grad_clip / norm;
        }

        const cs_v: Vec = @splat(clip_scale);
        const b1_v: Vec = @splat(opts.beta1);
        const ob1_v: Vec = @splat(1.0 - opts.beta1);
        const b2_v: Vec = @splat(opts.beta2);
        const ob2_v: Vec = @splat(1.0 - opts.beta2);
        const ibc1_v: Vec = @splat(1.0 / bc1);
        const ibc2_v: Vec = @splat(1.0 / bc2);
        const lr_v: Vec = @splat(lr);
        const eps_v: Vec = @splat(opts.eps);
        const wd_v: Vec = @splat(opts.weight_decay);
        const zero_v: Vec = @splat(0.0);

        var i: usize = 0;
        while (i + VecLen <= params.len) : (i += VecLen) {
            const gv = @as(Vec, self.grad[i..][0..VecLen].*) * cs_v;
            const mv = @mulAdd(Vec, b1_v, self.m[i..][0..VecLen].*, ob1_v * gv);
            const vv = @mulAdd(Vec, b2_v, self.v[i..][0..VecLen].*, ob2_v * gv * gv);
            self.m[i..][0..VecLen].* = mv;
            self.v[i..][0..VecLen].* = vv;
            const pv: Vec = params[i..][0..VecLen].*;
            const upd = (mv * ibc1_v) / (@sqrt(vv * ibc2_v) + eps_v) + wd_v * pv;
            params[i..][0..VecLen].* = pv - lr_v * upd;
            self.grad[i..][0..VecLen].* = zero_v;
        }
        while (i < params.len) : (i += 1) {
            const g = self.grad[i] * clip_scale;
            self.m[i] = opts.beta1 * self.m[i] + (1.0 - opts.beta1) * g;
            self.v[i] = opts.beta2 * self.v[i] + (1.0 - opts.beta2) * g * g;
            const m_hat = self.m[i] / bc1;
            const v_hat = self.v[i] / bc2;
            params[i] -= lr * (m_hat / (@sqrt(v_hat) + opts.eps) + opts.weight_decay * params[i]);
            self.grad[i] = 0.0;
        }
    }
};

fn normBackward(x: []const f32, gamma: []const f32, grad: []f32) void {
    const d = gamma.len;
    const n: f64 = @floatFromInt(d);
    for (0..grad.len / d) |row| {
        const xs = x[row * d ..][0..d];
        const gs = grad[row * d ..][0..d];
        var mean: f64 = 0;
        for (xs) |v| mean += v;
        mean /= n;
        var variance: f64 = 0;
        var sum: f64 = 0;
        var dot: f64 = 0;
        for (xs, gs, gamma) |v, *g, w| {
            const delta = v - mean;
            variance += delta * delta;
            g.* *= w;
            sum += g.*;
            dot += g.* * delta;
        }
        const inv = 1.0 / @sqrt(variance / n + 1e-5);
        for (xs, gs) |v, *g| g.* = @floatCast(inv * (g.* - sum / n - (v - mean) * inv * inv * dot / n));
    }
}

/// Reverse the final normalization and both paths through the residual MLP.
/// After this pass grad is dL/d(cross_attn.out), with ws.attn_out still intact.
fn backwardTail(model: *const wm_mod.WhisperModel, ws: *engine.DecodeWorkspace, grad: []f32, w0: []const f32, w2: []const f32) void {
    const layer = &model.d_layers[model.d_layers.len - 1];
    const d = model.d_ln_w.len;
    const ff = layer.mlp_0_w.rows;
    const m = grad.len / d;
    const t = ws.training.?;
    normBackward(ws.x, model.d_ln_w, grad);
    const hidden = ws.mlp_h[0 .. m * ff];
    gemm.sgemm(false, false, m, ff, d, 1, grad, d, w2, ff, 0, hidden, ff);
    for (hidden, t.pre_gelu[0..hidden.len]) |*g, x| {
        const v: f64 = x;
        g.* *= @floatCast(0.5 * (1 + ops.erfApprox(v / @sqrt(2.0))) + v * @exp(-0.5 * v * v) / @sqrt(2.0 * math.pi));
    }
    const branch = ws.proj[0..grad.len];
    gemm.sgemm(false, false, m, d, ff, 1, hidden, ff, w0, d, 0, branch, d);
    normBackward(t.residual, layer.mlp_ln_w, branch);
    ops.addInplace(grad, branch);
}

fn learningRate(base: f32, step: usize, total: usize) f32 {
    const warmup = total / 10;
    if (step <= warmup) return base * @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(warmup));
    const peak = @max(1, warmup);
    const progress = @as(f32, @floatFromInt(step - peak)) / @as(f32, @floatFromInt(@max(1, total - peak)));
    return base * (0.1 + 0.45 * (1 + @cos(math.pi * progress)));
}

/// Train the final decoder cross-attention output adapter.
pub fn trainLora(
    allocator: std.mem.Allocator,
    model: *wm_mod.WhisperModel,
    samples: []const TrainSample,
    opts: TrainOptions,
) !TrainMetrics {
    try tensor_mod.LoraAdapter.validate(opts.rank, opts.alpha);
    if (samples.len == 0 or model.d_layers.len == 0 or opts.epochs == 0) return error.NoTrainingSteps;
    if (!math.isFinite(opts.learning_rate) or opts.learning_rate < 0) return error.InvalidLearningRate;
    for ([_]f32{ opts.beta1, opts.beta2, opts.eps, opts.weight_decay, opts.grad_clip }) |v| if (!math.isFinite(v) or v < 0) return error.InvalidOptimizer;
    if (opts.beta1 >= 1 or opts.beta2 >= 1 or opts.eps == 0 or !math.isFinite(opts.learning_rate * opts.weight_decay)) return error.InvalidOptimizer;
    const total_steps = try math.mul(usize, opts.epochs, samples.len);
    var supervised: usize = 0;
    const h = model.hparams;
    for (samples) |samp| {
        if (samp.tokens.len < 2 or samp.loss_start_idx >= samp.tokens.len - 1) return error.NoTrainingTargets;
        supervised = try math.add(usize, supervised, samp.tokens.len - 1 - samp.loss_start_idx);
        if (samp.tokens.len - 1 > h.n_text_ctx) return error.TextTooLong;
        for (samp.tokens) |id| if (id >= h.n_vocab) return error.InvalidToken;
        if (samp.n_mel_frames < 2 or samp.n_mel_frames > 2 * @as(usize, h.n_audio_ctx)) return error.InvalidAudioLength;
        if (samp.active_frames) |active| if (active == 0 or active > samp.n_mel_frames) return error.InvalidAudioLength;
        if (samp.source == null and samp.mel.len != samp.n_mel_frames * h.n_mels) return error.InvalidMelShape;
    }

    const last = &model.d_layers[model.d_layers.len - 1];
    const target_w = &last.cross_out_w;
    if (last.mlp_0_w.lora != null or last.mlp_2_w.lora != null or model.d_te.lora != null) return error.UnsupportedAdapterTarget;
    const w0 = try last.mlp_0_w.toF32Alloc(allocator);
    defer allocator.free(w0);
    const w2 = try last.mlp_2_w.toF32Alloc(allocator);
    defer allocator.free(w2);
    if (target_w.lora == null) {
        target_w.lora = try tensor_mod.LoraAdapter.init(allocator, target_w.rows, target_w.cols, opts.rank, opts.alpha);
    }
    const lora = &target_w.lora.?;
    if (lora.rank != opts.rank or lora.scale != opts.alpha / @as(f32, @floatFromInt(opts.rank))) return error.AdapterConfigMismatch;

    var adam_a = try AdamState.init(allocator, lora.a.len);
    defer adam_a.deinit(allocator);
    var adam_b = try AdamState.init(allocator, lora.b.len);
    defer adam_b.deinit(allocator);

    const d_model: usize = h.n_text_state;
    const n_vocab: usize = h.n_vocab;

    var prng = std.Random.DefaultPrng.init(0x7472_6169_6e31);
    var global_step: usize = 0;
    var token_loss: f32 = 0;
    var last_avg_loss: f32 = 0.0;

    // Pre-allocate & reuse decoder/gradient scratch buffers across all samples & epochs!
    var max_seq_len: usize = 1;
    var max_mel_len: usize = 1;
    for (samples) |samp| {
        max_seq_len = @max(max_seq_len, samp.tokens.len - 1);
        max_mel_len = @max(max_mel_len, samp.mel.len);
    }
    const mel_copy_buf = try allocator.alloc(f32, max_mel_len);
    defer allocator.free(mel_copy_buf);
    var cross_kv = try kv_mod.CrossKVCache.init(allocator, h.n_text_layer, h.n_audio_ctx, d_model);
    defer cross_kv.deinit(allocator);
    var self_kv = try kv_mod.SelfKVCache.init(allocator, h.n_text_layer, h.n_text_ctx, d_model);
    defer self_kv.deinit(allocator);
    const tile = @min(n_vocab, 512);
    const weights = try allocator.alloc(f32, tile * d_model);
    defer allocator.free(weights);
    const scores = try allocator.alloc(f32, tile * max_seq_len);
    defer allocator.free(scores);
    const partitions = try allocator.alloc(Partition, max_seq_len);
    defer allocator.free(partitions);
    const d_hidden_buf = try allocator.alloc(f32, max_seq_len * d_model);
    defer allocator.free(d_hidden_buf);
    const residual = try allocator.alloc(f32, max_seq_len * d_model);
    defer allocator.free(residual);
    const pre_gelu = try allocator.alloc(f32, max_seq_len * last.mlp_0_w.rows);
    defer allocator.free(pre_gelu);
    const lora_h_buf = try allocator.alloc(f32, max_seq_len * lora.rank);
    defer allocator.free(lora_h_buf);
    const lora_dh_buf = try allocator.alloc(f32, max_seq_len * lora.rank);
    defer allocator.free(lora_dh_buf);
    var enc_ws: engine.EncodeWorkspace = .{};
    defer enc_ws.deinit(allocator);
    var dec_ws: engine.DecodeWorkspace = .{};
    defer dec_ws.deinit(allocator);
    try dec_ws.ensureCapacity(allocator, max_seq_len, d_model, last.mlp_0_w.rows);
    dec_ws.training = .{ .residual = residual, .pre_gelu = pre_gelu };

    var remaining = if (!opts.spec_augment and opts.epochs > 1) opts.encoder_cache_bytes else 0;
    const cache = try allocator.alloc(?engine.EncodeResult, if (remaining == 0) 0 else samples.len);
    @memset(cache, null);
    defer {
        for (cache) |entry| if (entry) |value| value.deinit(allocator);
        allocator.free(cache);
    }
    var hits: usize = 0;
    for (0..opts.epochs) |epoch| {
        var weighted: f64 = 0;
        var epoch_loss: f64 = 0.0;

        for (samples, 0..) |samp, index| {
            const in_toks = samp.tokens[0 .. samp.tokens.len - 1];
            const tgt_toks = samp.tokens[1..samp.tokens.len];
            const seq_len = in_toks.len;

            const cached = if (cache.len == 0) null else cache[index];
            const enc = if (cached) |entry| blk: {
                hits += 1;
                break :blk entry;
            } else fresh: {
                var active = samp.active_frames orelse samp.n_mel_frames;
                const mel_copy = if (samp.source) |source| blk: {
                    const mono = try ingest.loadMono16kFromFile(allocator, source.io, source.path, .{});
                    defer mono.deinit(allocator);
                    if (mono.samples.len == 0 or mono.samples.len > samp.n_mel_frames * mel_mod.HOP_LENGTH) return error.InvalidAudioLength;
                    active = (mono.samples.len + mel_mod.HOP_LENGTH - 1) / mel_mod.HOP_LENGTH;
                    const mel = try model.logMel(allocator, mono.samples, samp.n_mel_frames, opts.n_threads);
                    break :blk mel.data;
                } else blk: {
                    const dest = mel_copy_buf[0..samp.mel.len];
                    @memcpy(dest, samp.mel);
                    break :blk dest;
                };
                defer if (samp.source != null) allocator.free(mel_copy);
                if (opts.spec_augment) {
                    maskActive(mel_copy, h.n_mels, samp.n_mel_frames, active, prng.random());
                }

                // Encode audio using reusable EncodeWorkspace (zero per-sample multi-MB scratch allocs!)
                const audio_ctx = Transcriber.encoderContext(h, active * mel_mod.HOP_LENGTH, opts.dynamic_audio_ctx);
                const value = try engine.encodeMelWithWorkspace(allocator, &enc_ws, model, mel_copy, samp.n_mel_frames, audio_ctx, opts.n_threads);
                const cost = value.hidden.len * @sizeOf(f32);
                if (cache.len > 0 and cost <= remaining) {
                    cache[index] = value;
                    remaining -= cost;
                }
                break :fresh value;
            };
            defer if (cache.len == 0 or cache[index] == null) enc.deinit(allocator);
            engine.precomputeCrossKVWithScratch(model, &enc, &cross_kv, enc_ws.q8_scratch, opts.n_threads);

            // Forward decoder using reusable SelfKVCache & DecodeWorkspace
            self_kv.reset();
            try engine.decodeTokensWithWorkspace(allocator, &dec_ws, model, in_toks, &cross_kv, &self_kv, &.{}, false, null, opts.n_threads);
            const d_hidden = d_hidden_buf[0 .. seq_len * d_model];
            const off = samp.loss_start_idx * d_model;
            @memset(d_hidden[0..off], 0);
            const norm = dec_ws.norm[0 .. d_hidden.len - off];
            ops.layerNorm(dec_ws.x[off..d_hidden.len], model.d_ln_w, model.d_ln_b, norm, seq_len - samp.loss_start_idx, d_model, 1e-5);
            const loss = tiledLoss(&model.d_te, norm, tgt_toks[samp.loss_start_idx..], d_hidden[off..], weights, scores, partitions);
            epoch_loss += loss;
            weighted += @as(f64, loss) * @as(f64, @floatFromInt(seq_len - samp.loss_start_idx));

            backwardTail(model, &dec_ws, d_hidden, w0, w2);
            const x_in = dec_ws.attn_out[0 .. seq_len * d_model];
            loraLinearBackwardScratch(
                seq_len,
                target_w.rows,
                target_w.cols,
                lora.rank,
                lora.scale,
                x_in,
                lora.a,
                lora.b,
                d_hidden,
                adam_a.grad,
                adam_b.grad,
                null,
                lora_h_buf,
                lora_dh_buf,
            );

            // Joint global SIMD L2 gradient clipping across (A, B)
            clipGradNorm(adam_a.grad, adam_b.grad, opts.grad_clip);

            global_step += 1;
            const lr = learningRate(opts.learning_rate, global_step, total_steps);
            adam_a.step(lora.a, lr, opts, global_step, false);
            adam_b.step(lora.b, lr, opts, global_step, false);
        }

        token_loss = @floatCast(weighted / @as(f64, @floatFromInt(supervised)));
        last_avg_loss = @floatCast(epoch_loss / @as(f64, @floatFromInt(samples.len)));
        _ = epoch;
    }

    return .{
        .epoch = opts.epochs,
        .avg_loss = last_avg_loss,
        .token_loss = token_loss,
        .supervised_tokens = supervised,
        .samples_seen = global_step,
        .encoder_cache_hits = hits,
    };
}

fn clipGradNorm(ga: []f32, gb: []f32, max_norm: f32) void {
    if (max_norm <= 0.0) return;
    var sq_v: Vec = @splat(0.0);
    var sq: f64 = 0.0;
    inline for (.{ ga, gb }) |g| {
        var i: usize = 0;
        while (i + VecLen <= g.len) : (i += VecLen) {
            const gv: Vec = g[i..][0..VecLen].*;
            sq_v = @mulAdd(Vec, gv, gv, sq_v);
        }
        while (i < g.len) : (i += 1) sq += @as(f64, g[i]) * @as(f64, g[i]);
    }
    sq += @reduce(.Add, sq_v);
    const norm: f32 = @floatCast(@sqrt(sq));
    if (norm > max_norm and norm > 1e-8) {
        const s = max_norm / norm;
        const sv: Vec = @splat(s);
        inline for (.{ ga, gb }) |g| {
            var i: usize = 0;
            while (i + VecLen <= g.len) : (i += VecLen) {
                g[i..][0..VecLen].* = @as(Vec, g[i..][0..VecLen].*) * sv;
            }
            while (i < g.len) : (i += 1) g[i] *= s;
        }
    }
}

/// Export all attached LoRA adapters from `model` into a native zsr-lora-v1 `.safetensors` buffer.
pub fn saveLoraSafetensors(allocator: std.mem.Allocator, model: *const wm_mod.WhisperModel, alpha: f32) ![]u8 {
    var tensors: std.ArrayList(st.WriterTensor) = .empty;
    defer {
        for (tensors.items) |t| {
            allocator.free(t.name);
            allocator.free(t.shape);
        }
        tensors.deinit(allocator);
    }

    const addIfPresent = struct {
        fn add(a: std.mem.Allocator, list: *std.ArrayList(st.WriterTensor), prefix: []const u8, w: *const tensor_mod.WeightMatrix) !void {
            const lora = w.lora orelse return;
            try list.ensureUnusedCapacity(a, 2);
            const name_a = try std.fmt.allocPrint(a, "{s}.lora_a", .{prefix});
            errdefer a.free(name_a);
            const shape_a = try a.dupe(usize, &.{ lora.rank, w.cols });
            errdefer a.free(shape_a);

            const name_b = try std.fmt.allocPrint(a, "{s}.lora_b", .{prefix});
            errdefer a.free(name_b);
            const shape_b = try a.dupe(usize, &.{ w.rows, lora.rank });
            list.appendAssumeCapacity(.{ .name = name_a, .dtype = "F32", .shape = shape_a, .bytes = std.mem.sliceAsBytes(lora.a) });
            list.appendAssumeCapacity(.{ .name = name_b, .dtype = "F32", .shape = shape_b, .bytes = std.mem.sliceAsBytes(lora.b) });
        }
    }.add;

    var buf: [96]u8 = undefined;
    for (model.d_layers, 0..) |*l, i| {
        try addIfPresent(allocator, &tensors, std.fmt.bufPrint(&buf, "decoder.blocks.{d}.attn.query", .{i}) catch unreachable, &l.attn_q_w);
        try addIfPresent(allocator, &tensors, std.fmt.bufPrint(&buf, "decoder.blocks.{d}.attn.value", .{i}) catch unreachable, &l.attn_v_w);
        try addIfPresent(allocator, &tensors, std.fmt.bufPrint(&buf, "decoder.blocks.{d}.attn.out", .{i}) catch unreachable, &l.attn_out_w);
        try addIfPresent(allocator, &tensors, std.fmt.bufPrint(&buf, "decoder.blocks.{d}.cross_attn.query", .{i}) catch unreachable, &l.cross_q_w);
        try addIfPresent(allocator, &tensors, std.fmt.bufPrint(&buf, "decoder.blocks.{d}.cross_attn.value", .{i}) catch unreachable, &l.cross_v_w);
        try addIfPresent(allocator, &tensors, std.fmt.bufPrint(&buf, "decoder.blocks.{d}.cross_attn.out", .{i}) catch unreachable, &l.cross_out_w);
    }

    var alpha_buf: [32]u8 = undefined;
    const alpha_str = std.fmt.bufPrint(&alpha_buf, "{e}", .{alpha}) catch return error.InvalidLoraAlpha;
    return st.writeSafetensors(allocator, tensors.items, &.{
        .{ .k = "format", .v = "zsr-lora-v1" },
        .{ .k = "lora_alpha", .v = alpha_str },
    });
}

test "loraLinearBackward matches central finite-difference numerical gradients to 1e-3" {
    const a = std.testing.allocator;
    const M = 3;
    const N = 4;
    const K = 5;
    const R = 2;
    const scale: f32 = 1.5;

    var prng = std.Random.DefaultPrng.init(123);
    const rng = prng.random();
    var x: [M * K]f32 = undefined;
    var la: [R * K]f32 = undefined;
    var lb: [N * R]f32 = undefined;
    var dy: [M * N]f32 = undefined;
    for (&x) |*v| v.* = rng.float(f32) - 0.5;
    for (&la) |*v| v.* = rng.float(f32) - 0.5;
    for (&lb) |*v| v.* = rng.float(f32) - 0.5;
    for (&dy) |*v| v.* = rng.float(f32) - 0.5;

    var da: [R * K]f32 = @splat(0.0);
    var db: [N * R]f32 = @splat(0.0);
    try loraLinearBackward(a, M, N, K, R, scale, &x, &la, &lb, &dy, &da, &db, null);

    const evalLoss = struct {
        fn run(xv: []const f32, av: []const f32, bv: []const f32, dyv: []const f32) f32 {
            var h: [M * R]f32 = @splat(0.0);
            var y: [M * N]f32 = @splat(0.0);
            gemm.sgemm(false, true, M, R, K, scale, xv, K, av, K, 0.0, &h, R);
            gemm.sgemm(false, true, M, N, R, 1.0, &h, R, bv, R, 0.0, &y, N);
            var s: f32 = 0.0;
            for (y, dyv) |yi, gi| s += yi * gi;
            return s;
        }
    }.run;

    const eps: f32 = 1e-3;
    for (0..la.len) |i| {
        const orig = la[i];
        la[i] = orig + eps;
        const lp = evalLoss(&x, &la, &lb, &dy);
        la[i] = orig - eps;
        const lm = evalLoss(&x, &la, &lb, &dy);
        la[i] = orig;
        const num = (lp - lm) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(num, da[i], 2e-3);
    }
    for (0..lb.len) |i| {
        const orig = lb[i];
        lb[i] = orig + eps;
        const lp = evalLoss(&x, &la, &lb, &dy);
        lb[i] = orig - eps;
        const lm = evalLoss(&x, &la, &lb, &dy);
        lb[i] = orig;
        const num = (lp - lm) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(num, db[i], 2e-3);
    }
}

test "LoRA full decoder loss matches finite differences for both factors" {
    const a = std.testing.allocator;
    var model = try wm_mod.initSynthetic(a, .{ .n_vocab = 64, .n_audio_ctx = 8, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer model.deinit(a);
    try std.testing.expectError(error.NoTrainingTargets, trainLora(a, &model, &.{.{ .tokens = &.{1}, .loss_start_idx = 0, .n_mel_frames = 16 }}, .{}));
    try std.testing.expectError(error.InvalidAudioLength, trainLora(a, &model, &.{.{ .tokens = &.{ 1, 2 }, .loss_start_idx = 0, .n_mel_frames = 17 }}, .{}));
    for ([_]TrainOptions{ .{ .beta1 = 1 }, .{ .beta2 = -0.1 }, .{ .eps = 0 }, .{ .weight_decay = math.nan(f32) }, .{ .grad_clip = math.inf(f32) } }) |bad| try std.testing.expectError(error.InvalidOptimizer, trainLora(a, &model, &.{.{ .tokens = &.{ 1, 2 }, .loss_start_idx = 0, .n_mel_frames = 16 }}, bad));
    try std.testing.expect(model.d_layers[0].cross_out_w.lora == null);
    const w = &model.d_layers[0].cross_out_w;
    w.lora = try tensor_mod.LoraAdapter.init(a, 16, 16, 2, 8);
    const l = &w.lora.?;
    for (l.b, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i))) * 0.4;
    const saved = try saveLoraSafetensors(a, &model, 8);
    defer a.free(saved);
    try std.testing.expectEqual(@as(usize, 1), try st.loadLoraAdapter(a, &model, saved));
    for ([_]usize{ 0, 65 }) |rank| try std.testing.expectError(error.InvalidLoraRank, tensor_mod.LoraAdapter.init(a, 16, 16, rank, 8));
    const mel: [80 * 16]f32 = @splat(0.1);
    const samples = [_]TrainSample{.{ .mel = &mel, .n_mel_frames = 16, .tokens = &.{ 1, 2, 3, 4 }, .loss_start_idx = 1 }};
    var opts = TrainOptions{ .epochs = 1, .spec_augment = false, .n_threads = 1, .rank = 2, .alpha = 8, .grad_clip = 0, .weight_decay = 0, .learning_rate = 0, .eps = 1 };
    // Test the largest derivative in each factor to avoid rounding noise.
    var numeric: [2]f32 = @splat(0);
    var indices: [2]usize = @splat(0);
    var initial: [2]f32 = undefined;
    const factors = [_][]f32{ l.a, l.b };
    for (factors, 0..) |params, f| {
        for (params, 0..) |*v, i| {
            const original = v.*;
            const eps = 0.005;
            v.* = original + eps;
            const plus = (try trainLora(a, &model, &samples, opts)).avg_loss;
            v.* = original - eps;
            const minus = (try trainLora(a, &model, &samples, opts)).avg_loss;
            v.* = original;
            const diff = (plus - minus) / (2 * eps);
            if (@abs(diff) > @abs(numeric[f])) {
                numeric[f] = diff;
                indices[f] = i;
                initial[f] = original;
            }
        }
        try std.testing.expect(@abs(numeric[f]) > 0.0001);
    }
    var short = samples[0];
    short.loss_start_idx = 2;
    const long_loss = (try trainLora(a, &model, &samples, opts)).avg_loss;
    const short_loss = (try trainLora(a, &model, &.{short}, opts)).avg_loss;
    const pair = try trainLora(a, &model, &.{ samples[0], short }, opts);
    try std.testing.expectEqual(3, pair.supervised_tokens);
    try std.testing.expectApproxEqAbs((long_loss * 2 + short_loss) / 3, pair.token_loss, 1e-6);
    opts.epochs = 2;
    const cached = try trainLora(a, &model, &samples, opts);
    try std.testing.expectEqual(1, cached.encoder_cache_hits);
    opts.encoder_cache_bytes = 0;
    const uncached = try trainLora(a, &model, &samples, opts);
    try std.testing.expectEqual(cached.token_loss, uncached.token_loss);
    opts.encoder_cache_bytes = 4096;
    opts.spec_augment = true;
    try std.testing.expectEqual(0, (try trainLora(a, &model, &samples, opts)).encoder_cache_hits);
    opts.epochs = 1;
    opts.spec_augment = false;
    // The first step uses the configured learning rate.
    opts.learning_rate = 1;
    _ = try trainLora(a, &model, &samples, opts);
    for (factors, 0..) |params, f| {
        const expected = numeric[f] / (1 + @abs(numeric[f]));
        try std.testing.expectApproxEqAbs(expected, initial[f] - params[indices[f]], 0.00015);
    }
}

test "Adam first update reaches base rate on short schedules" {
    const a = std.testing.allocator;
    for ([_]usize{ 1, 2, 9, 10 }) |n| {
        var adam = try AdamState.init(a, 1);
        defer adam.deinit(a);
        adam.grad[0] = 1;
        var param = [_]f32{0};
        adam.step(&param, learningRate(0.2, 1, n), .{ .weight_decay = 0 }, 1, false);
        try std.testing.expectApproxEqAbs(@as(f32, -0.2), param[0], 1e-6);
        if (n > 1) try std.testing.expectApproxEqAbs(@as(f32, 0.02), learningRate(0.2, n, n), 1e-6);
    }
}

test "SpecAugment masks only active frames of padded input" {
    var mel: [80 * 3000]f32 = @splat(1);
    var rng = std.Random.DefaultPrng.init(2);
    maskActive(&mel, 80, 3000, 200, rng.random());
    for (0..80) |m| {
        try std.testing.expect(std.mem.indexOfScalar(f32, mel[m * 3000 ..][0..200], 0) != null);
        try std.testing.expect(std.mem.allEqual(f32, mel[m * 3000 + 200 ..][0..2800], 1));
    }
}

test "tiled vocabulary with changing peak matches dense loss and hidden gradient" {
    const a = std.testing.allocator;
    var w: [37 * 8]f32 = undefined;
    for (&w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) / 64;
    var head = try tensor_mod.WeightMatrix.fromF32(a, 37, 8, &w);
    defer head.deinit(a);
    var scores: [2 * 37]f32 = undefined;
    var grads: [2 * 37]f32 = undefined;
    var ref: [16]f32 = undefined;
    const x = @as([8]f32, @splat(1)) ++ @as([8]f32, @splat(-1));
    const ids = [_]u32{ 3, 36 };
    gemm.sgemm(false, true, 2, 37, 8, 1, &x, 8, &w, 8, 0, &scores, 37);
    const loss = crossEntropyLossAndGrad(&scores, &ids, 0, 37, &grads);
    gemm.sgemm(false, false, 2, 8, 37, 1, &grads, 37, &w, 8, 0, &ref, 8);
    var scratch: [5 * 8]f32 = undefined;
    var stats: [2]Partition = undefined;
    var grad: [16]f32 = undefined;
    const actual = tiledLoss(&head, &x, &ids, &grad, &scratch, &scores, &stats);
    try std.testing.expectApproxEqAbs(loss, actual, 1e-5);
    for (grad, ref) |g, v| try std.testing.expectApproxEqAbs(v, g, 1e-5);
}
