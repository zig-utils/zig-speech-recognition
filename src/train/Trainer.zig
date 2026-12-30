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
    shuffle_seed: ?u64 = null,
    checkpoint: ?struct { io: std.Io, path: []const u8 } = null,
    resume_bytes: ?[]const u8 = null,
    strict_resume: bool = false,
    /// Planned total controls the schedule even for an interrupted run.
    stop_after_epoch: ?usize = null,
    evaluate_only: bool = false,
    dataset_id: u64 = 0,
    spec_augment: bool = true,
    /// Encode the same trimmed window inference uses (`encoderContext`), so
    /// the adapter learns from the encoder output it will see. Off encodes the full 30 s window.
    dynamic_audio_ctx: bool = true,
    encoder_cache_bytes: usize = 128 * 1024 * 1024,
    n_threads: usize = 2,
};

pub const TrainSample = struct {
    /// Identity of the canonical PCM before feature caching.
    pcm_id: ?u64 = null,
    /// Set by the file preprocessor only. A changed cached tensor must not
    /// inherit the source identity when resuming a snapshot.
    canonical_mel_digest: ?u64 = null,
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
    cumulative_tokens: usize,
    tokens_this_run: usize,
    encoder_cache_hits: usize,
    encoder_cache_used: usize = 0,
    encoder_cache_capacity: usize = 0,
    encoder_plan_bytes: usize = 0,
    unverified_settings: []const []const u8 = &.{},
    rollback_bytes: usize = 0,
    source_reads: usize = 0,
    samples_seen: usize,
    processed_this_run: usize = 0,
    resume_epoch: usize = 0,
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
            if (gradient.len != 0) for (gradient[t * d ..][0..d]) |*g| {
                g.* *= @floatCast(scale);
            };
            stat.peak = peak;
            if (id >= start and id < start + rows) stat.target = row[id - start];
            for (row) |*v| {
                const e = @exp(@as(f64, v.*) - peak);
                stat.sum += e;
                v.* = @floatCast(e);
            }
        }
        if (gradient.len != 0) gemm.sgemm(false, false, n, d, rows, 1, scores, rows, weights, d, 1, gradient, d);
    }
    var loss: f64 = 0;
    const count: f64 = @floatFromInt(n);
    for (targets, stats[0..n], 0..) |id, stat, t| {
        loss += @log(stat.sum) + (stat.peak - stat.target);
        if (gradient.len == 0) continue;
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

    fn step(self: *AdamState, params: []f32, lr: f32, opts: TrainOptions, step_t: usize) !void {
        const t_f: f32 = @floatFromInt(@max(step_t, 1));
        const bc1 = 1.0 - math.pow(f32, opts.beta1, t_f);
        const bc2 = 1.0 - math.pow(f32, opts.beta2, t_f);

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
            const gv = @as(Vec, self.grad[i..][0..VecLen].*);
            const mv = @mulAdd(Vec, b1_v, self.m[i..][0..VecLen].*, ob1_v * gv);
            const vv = @mulAdd(Vec, b2_v, self.v[i..][0..VecLen].*, ob2_v * gv * gv);
            self.m[i..][0..VecLen].* = mv;
            self.v[i..][0..VecLen].* = vv;
            const pv: Vec = params[i..][0..VecLen].*;
            const upd = (mv * ibc1_v) / (@sqrt(vv * ibc2_v) + eps_v) + wd_v * pv;
            const next = pv - lr_v * upd;
            const max: Vec = @splat(math.floatMax(f32));
            if (!@reduce(.And, @abs(next) <= max) or !@reduce(.And, @abs(mv) <= max) or !@reduce(.And, @abs(vv) <= max)) return error.NonFiniteUpdate;
            params[i..][0..VecLen].* = next;
            self.grad[i..][0..VecLen].* = zero_v;
        }
        while (i < params.len) : (i += 1) {
            const g = self.grad[i];
            self.m[i] = opts.beta1 * self.m[i] + (1.0 - opts.beta1) * g;
            self.v[i] = opts.beta2 * self.v[i] + (1.0 - opts.beta2) * g * g;
            const m_hat = self.m[i] / bc1;
            const v_hat = self.v[i] / bc2;
            params[i] -= lr * (m_hat / (@sqrt(v_hat) + opts.eps) + opts.weight_decay * params[i]);
            if (!math.isFinite(params[i]) or !math.isFinite(self.m[i]) or !math.isFinite(self.v[i])) return error.NonFiniteUpdate;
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

/// Checkpoints are epoch-boundary snapshots. Reconstruct independent
/// shuffle and augmentation streams from the absolute epoch on resume.
pub fn fileIdentity(io: std.Io, path: []const u8) !u64 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var buf: [32768]u8 = undefined;
    var hash = std.hash.Wyhash.init(0);
    while (true) {
        const n = file.readStreaming(io, &.{&buf}) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) break;
        hash.update(buf[0..n]);
    }
    return hash.final();
}

pub fn baseIdentity(model: *const wm_mod.WhisperModel) u64 {
    var hash = std.hash.Wyhash.init(0);
    hashWeights(&hash, model);
    return hash.final();
}
fn hashWeights(hash: *std.hash.Wyhash, object: anytype) void {
    inline for (comptime std.meta.fieldNames(@TypeOf(object.*))) |field| {
        const value = @field(object.*, field);
        if (@TypeOf(value) == tensor_mod.WeightMatrix) {
            hash.update(std.mem.asBytes(&value.qtype));
            hash.update(value.bytes);
        } else if (@TypeOf(value) == []f32) {
            hashSamples(hash, value);
        } else if (@TypeOf(value) == []wm_mod.EncoderLayer or @TypeOf(value) == []wm_mod.DecoderLayer) {
            for (value) |*layer| hashWeights(hash, layer);
        }
    }
}
// ZSRTRAIN5 uses little-endian fixed widths, retaining the original
// 64-bit little-endian signature for existing checkpoints.
fn signatureScalar(hash: *std.hash.Wyhash, v: anytype) void {
    const T = @TypeOf(v);
    const U = if (T == usize) u64 else if (T == bool) u8 else if (T == f32) u32 else T;
    const value: U = if (T == bool) @intFromBool(v) else if (T == f32) @bitCast(v) else v;
    var bytes: [@sizeOf(U)]u8 = undefined;
    std.mem.writeInt(U, &bytes, value, .little);
    hash.update(&bytes);
}
fn hashSamples(hash: *std.hash.Wyhash, samples: []const f32) void {
    if (comptime builtin.cpu.arch.endian() == .little) hash.update(std.mem.sliceAsBytes(samples)) else for (samples) |v| signatureScalar(hash, v);
}
pub fn recordingIdentity(samples: []const f32) u64 {
    var hash = std.hash.Wyhash.init(0);
    hashSamples(&hash, samples);
    return hash.final();
}
pub fn updateDatasetId(hash: *std.hash.Wyhash, id: u64, tokens: []const u32) void {
    signatureScalar(hash, id);
    signatureScalar(hash, tokens.len);
    for (tokens) |tok| signatureScalar(hash, tok);
}
fn epochSeed(seed: u64, epoch: usize, stream: u64) u64 {
    var bytes: [16]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], epoch, .little);
    std.mem.writeInt(u64, bytes[8..16], stream, .little);
    return std.hash.Wyhash.hash(seed, &bytes);
}

fn worse(counts: []const usize, l: usize, r: usize) bool {
    return counts[l] < counts[r] or (counts[l] == counts[r] and l > r);
}
fn selectCache(counts: []const usize, heap: []usize) void {
    std.debug.assert(heap.len != 0 and heap.len <= counts.len);
    for (0..counts.len) |index| {
        if (index < heap.len) {
            var child = index;
            while (child != 0) {
                const parent = (child - 1) / 2;
                if (!worse(counts, index, heap[parent])) break;
                heap[child] = heap[parent];
                child = parent;
            }
            heap[child] = index;
        } else if (worse(counts, heap[0], index)) {
            var parent: usize = 0;
            while (parent * 2 + 1 < heap.len) {
                var child = parent * 2 + 1;
                if (child + 1 < heap.len and worse(counts, heap[child + 1], heap[child])) child += 1;
                if (!worse(counts, heap[child], index)) break;
                heap[parent] = heap[child];
                parent = child;
            }
            heap[parent] = index;
        }
    }
}
test "bounded encoder plan chooses early ties and hot recordings" {
    var selected: [3]usize = undefined;
    selectCache(&.{ 2, 3, 3, 8, 3, 5 }, &selected);
    std.mem.sort(usize, &selected, {}, std.sort.asc(usize));
    try std.testing.expectEqualSlices(usize, &.{ 1, 3, 5 }, &selected);
}
const Snapshot = struct {
    const magic = "ZSRTRAIN5";
    const fields = [_][]const u8{ "rank", "alpha", "learning_rate", "epochs", "spec_augment", "shuffle_seed", "shuffle_enabled", "weight_decay", "beta1", "beta2", "eps", "grad_clip" };
    const Config = [fields.len * 8]u8;
    fn configBytes(opts: TrainOptions) Config {
        var b: Config = undefined;
        inline for (fields, 0..) |key, i| {
            const v: u64 = if (comptime std.mem.eql(u8, key, "shuffle_enabled")) @intFromBool(opts.shuffle_seed != null) else switch (@TypeOf(@field(opts, key))) {
                f32 => @as(u32, @bitCast(@field(opts, key))),
                bool => @intFromBool(@field(opts, key)),
                ?u64 => @field(opts, key) orelse 0,
                usize => @field(opts, key),
                else => @compileError("Unsupported checkpoint field " ++ key),
            };
            std.mem.writeInt(u64, b[i * 8 ..][0..8], v, .little);
        }
        return b;
    }
    fn checked(hash: *std.hash.Wyhash, value: f32, positive: bool) !void {
        if (!math.isFinite(value) or (positive and value < 0)) return error.InvalidCheckpoint;
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, @bitCast(value), .little);
        hash.update(&bytes);
    }
    signature: u64,
    config: Config,
    arrays: [6][]f32,
    const State = struct { epoch: usize, avg_loss: f32, token_loss: f32 };
    const Validated = struct { bytes: []const u8, offset: usize, unverified: []const []const u8 };
    fn validate(opts: TrainOptions, bytes: []const u8) !Validated {
        const count: usize = if (std.mem.startsWith(u8, bytes, magic)) fields.len else if (std.mem.startsWith(u8, bytes, "ZSRTRAIN4")) 7 else if (std.mem.startsWith(u8, bytes, "ZSRTRAIN3")) 0 else return error.IncompatibleCheckpoint;
        const offset = magic.len + count * 8;
        if (bytes.len < offset + 32) return error.InvalidCheckpoint;
        const payload = bytes[0 .. bytes.len - 8];
        if (std.hash.Wyhash.hash(0, payload) != std.mem.readInt(u64, bytes[payload.len..][0..8], .little)) return error.InvalidCheckpoint;
        const config = configBytes(opts);
        inline for (fields, 0..) |key, i| {
            if (i < count and !std.mem.eql(u8, bytes[magic.len + i * 8 ..][0..8], config[i * 8 ..][0..8])) return @field(anyerror, "CheckpointMismatch_" ++ key);
        }
        if (opts.strict_resume and count < fields.len) return error.IncompleteCheckpointSettings;
        return .{ .bytes = bytes, .offset = offset, .unverified = fields[count..] };
    }
    fn restore(self: Snapshot, checked_snapshot: Validated, stop: usize, total: usize) !State {
        const bytes = checked_snapshot.bytes;
        const offset = checked_snapshot.offset;
        const header = offset + 24;
        if (std.mem.readInt(u64, bytes[offset..][0..8], .little) != self.signature) return error.IncompatibleCheckpoint;
        const epoch = math.cast(usize, std.mem.readInt(u64, bytes[offset + 8 ..][0..8], .little)) orelse return error.InvalidCheckpoint;
        if (epoch == 0 or epoch > stop or (epoch == stop and epoch != total)) return error.InvalidEpoch;
        var size: usize = header;
        for (self.arrays) |data| size += 4 * data.len;
        if (size + 8 != bytes.len) return error.InvalidCheckpoint;
        // Complete validation before mutating the adapter or optimizer.
        var pos: usize = header - 8;
        var nonnegative_end = header;
        for (self.arrays, 0..) |data, i| {
            nonnegative_end += 4 * data.len;
            while (pos < nonnegative_end) : (pos += 4) {
                const value: f32 = @bitCast(std.mem.readInt(u32, bytes[pos..][0..4], .little));
                if (!math.isFinite(value) or ((pos < header or i == 3 or i == 5) and value < 0)) return error.InvalidCheckpoint;
            }
        }
        pos = header;
        for (self.arrays) |data| for (data) |*x| {
            x.* = @bitCast(std.mem.readInt(u32, bytes[pos..][0..4], .little));
            pos += 4;
        };
        return .{ .epoch = epoch, .avg_loss = @bitCast(std.mem.readInt(u32, bytes[header - 8 ..][0..4], .little)), .token_loss = @bitCast(std.mem.readInt(u32, bytes[header - 4 ..][0..4], .little)) };
    }
    fn save(self: Snapshot, io: std.Io, path: []const u8, state: State) !void {
        var tmp = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
        defer tmp.deinit(io);
        var buffer: [32768]u8 = undefined;
        var w = tmp.file.writer(io, &buffer);
        const offset = magic.len + @sizeOf(Config);
        var prefix: [offset + 16]u8 = undefined;
        @memcpy(prefix[magic.len..offset], &self.config);
        @memcpy(prefix[0..magic.len], magic);
        std.mem.writeInt(u64, prefix[offset..][0..8], self.signature, .little);
        std.mem.writeInt(u64, prefix[offset + 8 ..][0..8], state.epoch, .little);
        var hash = std.hash.Wyhash.init(0);
        hash.update(&prefix);
        try w.interface.writeAll(&prefix);
        for ([_]f32{ state.avg_loss, state.token_loss }) |loss| {
            try checked(&hash, loss, true);
            try w.interface.writeInt(u32, @bitCast(loss), .little);
        }
        for (self.arrays, 0..) |data, i| for (data) |x| {
            try checked(&hash, x, i == 3 or i == 5);
            try w.interface.writeInt(u32, @bitCast(x), .little);
        };
        try w.interface.writeInt(u64, hash.final(), .little);
        try w.interface.flush();
        try tmp.file.sync(io);
        try tmp.replace(io);
    }
};

pub fn trainingPcm(a: std.mem.Allocator, io: std.Io, path: []const u8, frames: usize) ![]f32 {
    return readTrainingPcm(a, io, path, frames, null);
}

pub const Recording = struct { trimmed: u64, quiet_trimmed: u64, sparse: bool, silent: bool, varying_frames: usize = 0 };
pub fn readTrainingPcm(a: std.mem.Allocator, io: std.Io, path: []const u8, frames: usize, record: ?*Recording) ![]f32 {
    const src = ingest.Source{ .file = .{ .path = path, .io = io } };
    const limit = frames * mel_mod.HOP_LENGTH;
    const pcm = try src.rawPrefix(a, limit + 1);
    errdefer a.free(pcm);
    if (pcm.len == 0 or pcm.len > limit) return error.InvalidAudioLength;
    if (record) |info| {
        var begin: usize = 0;
        var end = pcm.len;
        while (begin < end and pcm[begin] == 0) begin += 1;
        while (end > begin and pcm[end - 1] == 0) end -= 1;
        const trimmed = recordingIdentity(pcm[begin..end]);
        while (begin < end and @abs(pcm[begin]) <= 0.0001) begin += 1;
        while (end > begin and @abs(pcm[end - 1]) <= 0.0001) end -= 1;
        var changes: usize = 0;
        for (pcm[1..], pcm[0 .. pcm.len - 1]) |v, prior| {
            if (v != prior) changes += 1;
        }
        info.* = .{ .trimmed = trimmed, .quiet_trimmed = recordingIdentity(pcm[begin..end]), .silent = changes == 0, .sparse = changes < 16 };
    }
    ingest.applyPreprocess(pcm, .{});
    if (record) |info| {
        for (pcm) |x| {
            if (x != 0) break;
        } else info.silent = true;
        // Count activity in 10 ms bins without classifying a DC offset as speech.
        var bins = std.mem.window(f32, pcm, mel_mod.HOP_LENGTH, mel_mod.HOP_LENGTH);
        while (bins.next()) |bin| {
            if (std.mem.max(f32, bin) - std.mem.min(f32, bin) > 0.0002) info.varying_frames += 1;
        }
    }
    return pcm;
}

/// Train the final decoder cross-attention output adapter.
pub fn trainLora(
    allocator: std.mem.Allocator,
    model: *wm_mod.WhisperModel,
    samples: []const TrainSample,
    requested: TrainOptions,
) !TrainMetrics {
    var opts = requested;
    // Evaluation is one clean pass, independent of the optimizer schedule.
    if (opts.evaluate_only) {
        opts.spec_augment = false;
        opts.shuffle_seed = null;
        opts.epochs = 1;
        opts.stop_after_epoch = null;
    }
    try tensor_mod.LoraAdapter.validate(opts.rank, opts.alpha);
    if (samples.len == 0 or model.d_layers.len == 0 or opts.epochs == 0) return error.NoTrainingSteps;
    if (!opts.evaluate_only) {
        if (!math.isFinite(opts.learning_rate) or opts.learning_rate < 0) return error.InvalidLearningRate;
        for ([_]f32{ opts.beta1, opts.beta2, opts.eps, opts.weight_decay, opts.grad_clip }) |v| if (!math.isFinite(v) or v < 0) return error.InvalidOptimizer;
        if (opts.beta1 >= 1 or opts.beta2 >= 1 or opts.eps == 0 or !math.isFinite(opts.learning_rate * opts.weight_decay)) return error.InvalidOptimizer;
    }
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
        if (samp.source == null) {
            if (samp.mel.len != samp.n_mel_frames * h.n_mels) return error.InvalidMelShape;
            for (samp.mel) |v| if (!math.isFinite(v)) return error.NonFiniteFeatures;
        }
    }

    const last = &model.d_layers[model.d_layers.len - 1];
    const target_w = &last.cross_out_w;
    if (last.mlp_0_w.lora != null or last.mlp_2_w.lora != null or model.d_te.lora != null) return error.UnsupportedAdapterTarget;
    const stop = opts.stop_after_epoch orelse opts.epochs;
    if (stop == 0 or stop > opts.epochs) return error.InvalidEpoch;
    if (opts.evaluate_only and (opts.checkpoint != null or opts.resume_bytes != null or target_w.lora == null)) return error.InvalidArgument;
    const validated = if (opts.resume_bytes) |bytes| try Snapshot.validate(opts, bytes) else null;
    if (target_w.lora) |existing| if (existing.rank != opts.rank or existing.scale != opts.alpha / @as(f32, @floatFromInt(opts.rank))) return error.AdapterConfigMismatch;
    const cumulative = try math.mul(usize, supervised, stop);
    const w0: []const f32 = if (opts.evaluate_only) &.{} else try last.mlp_0_w.toF32Alloc(allocator);
    defer allocator.free(w0);
    const w2: []const f32 = if (opts.evaluate_only) &.{} else try last.mlp_2_w.toF32Alloc(allocator);
    defer allocator.free(w2);
    const created = target_w.lora == null;
    if (created) {
        target_w.lora = try tensor_mod.LoraAdapter.init(allocator, target_w.rows, target_w.cols, opts.rank, opts.alpha);
    }
    errdefer if (created) {
        target_w.lora.?.deinit(allocator);
        target_w.lora = null;
    };
    const lora = &target_w.lora.?;
    // If an update fails, callers retaining a previously attached adapter
    // must not observe partially updated or nonfinite parameters.
    const preserve = !created and !opts.evaluate_only;
    const prior_a = if (preserve) try allocator.dupe(f32, lora.a) else &.{};
    defer allocator.free(prior_a);
    const prior_b = if (preserve) try allocator.dupe(f32, lora.b) else &.{};
    defer allocator.free(prior_b);
    errdefer if (preserve) {
        @memcpy(lora.a, prior_a);
        @memcpy(lora.b, prior_b);
    };

    var adam_a = try AdamState.init(allocator, if (opts.evaluate_only) 0 else lora.a.len);
    defer adam_a.deinit(allocator);
    var adam_b = try AdamState.init(allocator, if (opts.evaluate_only) 0 else lora.b.len);
    defer adam_b.deinit(allocator);

    const d_model: usize = h.n_text_state;
    const n_vocab: usize = h.n_vocab;

    // Bind file-backed samples to their decoded content. Use the same
    // signature for a precomputed mel and an equivalent re-read recording.
    var source_reads: usize = 0;
    const snapshotting = opts.checkpoint != null or opts.resume_bytes != null;
    const identities = try allocator.alloc(?u64, if (snapshotting or opts.epochs > 1) samples.len else 0);
    defer allocator.free(identities);
    @memset(identities, null);
    var signature = std.hash.Wyhash.init(opts.dataset_id);
    inline for (.{ opts.rank, opts.alpha, opts.learning_rate, opts.weight_decay, opts.beta1, opts.beta2, opts.eps, opts.grad_clip, opts.epochs, opts.spec_augment, opts.shuffle_seed != null, opts.shuffle_seed orelse @as(u64, 0), h.n_vocab, h.n_text_state, samples.len }) |value| signatureScalar(&signature, value);
    if (snapshotting) {
        inline for (comptime std.meta.fieldNames(wm_mod.HParams)) |f| signatureScalar(&signature, @field(h, f));
        hashWeights(&signature, model);
        for (samples, 0..) |samp, idx| {
            signatureScalar(&signature, samp.loss_start_idx);
            signatureScalar(&signature, samp.n_mel_frames);
            signatureScalar(&signature, samp.tokens.len);
            for (samp.tokens) |token| signatureScalar(&signature, token);
            var active = samp.active_frames orelse samp.n_mel_frames;
            if (samp.source) |source| {
                if (samp.pcm_id != null and samp.active_frames != null and opts.resume_bytes == null) {
                    identities[idx] = samp.pcm_id;
                    signatureScalar(&signature, samp.pcm_id.?);
                } else {
                    source_reads += 1;
                    const pcm = try trainingPcm(allocator, source.io, source.path, samp.n_mel_frames);
                    defer allocator.free(pcm);
                    const id = recordingIdentity(pcm);
                    if (samp.pcm_id) |expected| if (expected != id) return error.ChangedRecording;
                    identities[idx] = id;
                    signatureScalar(&signature, id);
                    active = (pcm.len + mel_mod.HOP_LENGTH - 1) / mel_mod.HOP_LENGTH;
                }
            } else if (samp.pcm_id) |id| {
                signatureScalar(&signature, id);
                const digest = recordingIdentity(samp.mel);
                if (samp.canonical_mel_digest != digest) signatureScalar(&signature, digest);
            } else hashSamples(&signature, samp.mel);
            if (opts.spec_augment) signatureScalar(&signature, active);
        }
    }
    const snap = Snapshot{ .config = Snapshot.configBytes(opts), .signature = signature.final(), .arrays = .{ lora.a, lora.b, adam_a.m, adam_a.v, adam_b.m, adam_b.v } };
    const saved = if (validated) |snapshot| try snap.restore(snapshot, stop, opts.epochs) else Snapshot.State{ .epoch = 0, .avg_loss = 0, .token_loss = 0 };
    const start_epoch = saved.epoch;
    if (start_epoch == opts.epochs) {
        if (opts.checkpoint) |file| try snap.save(file.io, file.path, saved);
        return .{ .resume_epoch = start_epoch, .unverified_settings = if (validated) |v| v.unverified else &.{}, .epoch = start_epoch, .avg_loss = saved.avg_loss, .token_loss = saved.token_loss, .supervised_tokens = supervised, .cumulative_tokens = cumulative, .tokens_this_run = cumulative - start_epoch * supervised, .samples_seen = total_steps, .encoder_cache_hits = 0, .rollback_bytes = (prior_a.len + prior_b.len) * @sizeOf(f32), .source_reads = source_reads };
    }
    var global_step = start_epoch * samples.len;
    const order = try allocator.alloc(usize, samples.len);
    defer allocator.free(order);
    var token_loss: f32 = 0;
    var last_avg_loss: f32 = 0.0;

    // Pre-allocate & reuse decoder/gradient scratch buffers across all samples & epochs!
    var max_seq_len: usize = 1;
    var max_mel_len: usize = 1;
    for (samples) |samp| {
        max_seq_len = @max(max_seq_len, samp.tokens.len - 1);
        max_mel_len = @max(max_mel_len, samp.mel.len);
    }
    const mel_copy_buf = try allocator.alloc(f32, if (opts.spec_augment) max_mel_len else 0);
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
    const d_hidden_buf = try allocator.alloc(f32, if (opts.evaluate_only) 0 else max_seq_len * d_model);
    defer allocator.free(d_hidden_buf);
    const residual = try allocator.alloc(f32, if (opts.evaluate_only) 0 else max_seq_len * d_model);
    defer allocator.free(residual);
    const pre_gelu = try allocator.alloc(f32, if (opts.evaluate_only) 0 else max_seq_len * last.mlp_0_w.rows);
    defer allocator.free(pre_gelu);
    const lora_h_buf = try allocator.alloc(f32, if (opts.evaluate_only) 0 else max_seq_len * lora.rank);
    defer allocator.free(lora_h_buf);
    const lora_dh_buf = try allocator.alloc(f32, if (opts.evaluate_only) 0 else max_seq_len * lora.rank);
    defer allocator.free(lora_dh_buf);
    var enc_ws: engine.EncodeWorkspace = .{};
    defer enc_ws.deinit(allocator);
    var dec_ws: engine.DecodeWorkspace = .{};
    defer dec_ws.deinit(allocator);
    try dec_ws.ensureCapacity(allocator, max_seq_len, d_model, last.mlp_0_w.rows);
    if (!opts.evaluate_only) dec_ws.training = .{ .residual = residual, .pre_gelu = pre_gelu };

    // Share identical encoder inputs. File-backed samples still undergo
    // the per-source identity check on their first read.
    const slots = try allocator.alloc(usize, samples.len);
    defer allocator.free(slots);
    var unique: usize = 0;
    const reusable = stop > start_epoch + 1;
    {
        const Key = struct { digest: u64, frames: usize, file: bool };
        var first: std.AutoHashMapUnmanaged(Key, usize) = .empty;
        defer first.deinit(allocator);
        for (samples, 0..) |sample, i| {
            slots[i] = std.math.maxInt(usize);
            if (opts.spec_augment or opts.encoder_cache_bytes == 0) continue;
            if (sample.source == null or sample.pcm_id != null) {
                const entry = try first.getOrPut(allocator, .{ .file = sample.source != null, .digest = if (sample.source != null) sample.pcm_id.? else recordingIdentity(sample.mel), .frames = sample.n_mel_frames });
                if (!entry.found_existing) entry.value_ptr.* = i else {
                    const prev = entry.value_ptr.*;
                    if (std.mem.eql(f32, sample.mel, samples[prev].mel)) {
                        if (slots[prev] == std.math.maxInt(usize)) {
                            slots[prev] = unique;
                            unique += 1;
                        }
                        slots[i] = slots[prev];
                        continue;
                    }
                }
            }
            if (reusable) {
                slots[i] = unique;
                unique += 1;
            }
        }
    }
    var remaining = if (!opts.spec_augment) opts.encoder_cache_bytes else 0;
    const budget = remaining;
    const entry_cost = @sizeOf(?engine.EncodeResult) + @as(usize, h.n_audio_ctx) * h.n_audio_state * @sizeOf(f32);
    const capacity = @min(unique, remaining / entry_cost);
    // Count in a single table, then reuse it for the selected slot indices.
    // The heap root is the least useful selected entry, latest on equal counts.
    var plan_bytes = slots.len * @sizeOf(usize);
    if (capacity > 0 and capacity < unique) {
        const counts = try allocator.alloc(usize, unique);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (slots) |k| {
            if (k < unique) counts[k] += 1;
        }
        const heap = try allocator.alloc(usize, capacity);
        defer allocator.free(heap);
        plan_bytes += (counts.len + heap.len) * @sizeOf(usize);
        selectCache(counts, heap);
        @memset(counts, std.math.maxInt(usize));
        for (heap, 0..) |k, i| counts[k] = i;
        for (slots) |*k| {
            if (k.* < unique) k.* = counts[k.*];
        }
    }
    const cache = try allocator.alloc(?engine.EncodeResult, capacity);
    remaining -= cache.len * @sizeOf(?engine.EncodeResult);
    @memset(cache, null);
    defer {
        for (cache) |entry| if (entry) |value| value.deinit(allocator);
        allocator.free(cache);
    }
    var hits: usize = 0;
    for (start_epoch..stop) |epoch| {
        for (order, 0..) |*idx, i| idx.* = i;
        if (opts.shuffle_seed) |seed| {
            var shuffle = std.Random.DefaultPrng.init(epochSeed(seed, epoch, 0));
            shuffle.random().shuffleWithIndex(usize, order, usize);
        }
        var prng = std.Random.DefaultPrng.init(epochSeed(opts.shuffle_seed orelse 0x7472_6169_6e31, epoch, 1));
        var weighted: f64 = 0;
        var epoch_loss: f64 = 0.0;

        for (order) |index| {
            const samp = samples[index];
            const in_toks = samp.tokens[0 .. samp.tokens.len - 1];
            const tgt_toks = samp.tokens[1..samp.tokens.len];
            const seq_len = in_toks.len;

            const slot = slots[index];
            const cached = if (slot >= cache.len) null else cache[slot];
            const enc = if (cached) |entry| blk: {
                if (samp.source != null and (samp.pcm_id != null or identities.len != 0)) {
                    const source = samp.source.?;
                    const pcm = try trainingPcm(allocator, source.io, source.path, samp.n_mel_frames);
                    defer allocator.free(pcm);
                    source_reads += 1;
                    const expected_id = samp.pcm_id orelse identities[index] orelse return error.ChangedRecording;
                    if (recordingIdentity(pcm) != expected_id) return error.ChangedRecording;
                }
                hits += 1;
                break :blk entry;
            } else fresh: {
                var active = samp.active_frames orelse samp.n_mel_frames;
                const mel_copy: []const f32 = if (samp.source) |source| blk: {
                    source_reads += 1;
                    const pcm = try trainingPcm(allocator, source.io, source.path, samp.n_mel_frames);
                    defer allocator.free(pcm);
                    if (samp.pcm_id != null or identities.len != 0) {
                        const actual = recordingIdentity(pcm);
                        const expected = samp.pcm_id orelse identities[index] orelse actual;
                        if (expected != actual) return error.ChangedRecording;
                        if (identities.len != 0) identities[index] = actual;
                    }
                    active = (pcm.len + mel_mod.HOP_LENGTH - 1) / mel_mod.HOP_LENGTH;
                    const mel = try model.logMel(allocator, pcm, samp.n_mel_frames, opts.n_threads);
                    break :blk mel.data;
                } else blk: {
                    if (!opts.spec_augment) break :blk samp.mel;
                    const dest = mel_copy_buf[0..samp.mel.len];
                    @memcpy(dest, samp.mel);
                    break :blk dest;
                };
                defer if (samp.source != null) allocator.free(mel_copy);
                if (opts.spec_augment) {
                    // The augmented path owns either a fresh matrix or mutable scratch.
                    maskActive(@constCast(mel_copy), h.n_mels, samp.n_mel_frames, active, prng.random());
                }

                // Encode audio using reusable EncodeWorkspace (zero per-sample multi-MB scratch allocs!)
                const audio_ctx = Transcriber.encoderContext(h, active * mel_mod.HOP_LENGTH, opts.dynamic_audio_ctx);
                const value = try engine.encodeMelWithWorkspace(allocator, &enc_ws, model, mel_copy, samp.n_mel_frames, audio_ctx, opts.n_threads);
                const cost = value.hidden.len * @sizeOf(f32);
                if (slot < cache.len and cost <= remaining) {
                    cache[slot] = value;
                    remaining -= cost;
                }
                break :fresh value;
            };
            defer if (slot >= cache.len or cache[slot] == null) enc.deinit(allocator);
            engine.precomputeCrossKVWithScratch(model, &enc, &cross_kv, enc_ws.q8_scratch, opts.n_threads);

            // Forward decoder using reusable SelfKVCache & DecodeWorkspace
            self_kv.reset();
            try engine.decodeTokensWithWorkspace(allocator, &dec_ws, model, in_toks, &cross_kv, &self_kv, &.{}, false, null, opts.n_threads);
            const count = seq_len * d_model;
            const off = samp.loss_start_idx * d_model;
            const d_hidden = d_hidden_buf[0..if (opts.evaluate_only) 0 else count];
            if (!opts.evaluate_only) @memset(d_hidden[0..off], 0);
            const norm = dec_ws.norm[0 .. count - off];
            ops.layerNorm(dec_ws.x[off..count], model.d_ln_w, model.d_ln_b, norm, seq_len - samp.loss_start_idx, d_model, 1e-5);
            const loss = tiledLoss(&model.d_te, norm, tgt_toks[samp.loss_start_idx..], if (opts.evaluate_only) d_hidden else d_hidden[off..], weights, scores, partitions);
            if (!math.isFinite(loss)) return error.NonFiniteLoss;
            epoch_loss += loss;
            weighted += @as(f64, loss) * @as(f64, @floatFromInt(seq_len - samp.loss_start_idx));

            if (opts.evaluate_only) {
                global_step += 1;
                continue;
            }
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
            try adam_a.step(lora.a, lr, opts, global_step);
            try adam_b.step(lora.b, lr, opts, global_step);
        }

        token_loss = @floatCast(weighted / @as(f64, @floatFromInt(supervised)));
        last_avg_loss = @floatCast(epoch_loss / @as(f64, @floatFromInt(samples.len)));
        if (!math.isFinite(token_loss) or !math.isFinite(last_avg_loss)) return error.NonFiniteLoss;
        if (opts.checkpoint) |file| try snap.save(file.io, file.path, .{ .epoch = epoch + 1, .avg_loss = last_avg_loss, .token_loss = token_loss });
    }

    return .{
        .epoch = stop,
        .avg_loss = last_avg_loss,
        .token_loss = token_loss,
        .supervised_tokens = supervised,
        .cumulative_tokens = cumulative,
        .tokens_this_run = cumulative - start_epoch * supervised,
        .samples_seen = global_step,
        .resume_epoch = start_epoch,
        .unverified_settings = if (validated) |v| v.unverified else &.{},
        .processed_this_run = global_step - start_epoch * samples.len,
        .encoder_cache_hits = hits,
        .encoder_cache_used = budget - remaining,
        .encoder_cache_capacity = capacity,
        .encoder_plan_bytes = plan_bytes,
        .rollback_bytes = (prior_a.len + prior_b.len) * @sizeOf(f32),
        .source_reads = source_reads,
    };
}

fn clipGradNorm(ga: []f32, gb: []f32, max_norm: f32) void {
    if (max_norm <= 0.0) return;
    // Squaring a finite f32 is always representable in f64. Keep the
    // scale wide too, even when a single component approaches floatMax.
    var sq: f64 = 0;
    for ([2][]f32{ ga, gb }) |gradient| for (gradient) |v| {
        sq += @as(f64, v) * v;
    };
    const norm = @sqrt(sq);
    if (norm > max_norm) {
        const scale = @as(f64, max_norm) / norm;
        for ([2][]f32{ ga, gb }) |gradient| for (gradient) |*v| {
            v.* = @floatCast(@as(f64, v.*) * scale);
        };
    }
}
test "global clipping retains direction for extreme and tiny gradients" {
    var g: [VecLen + 1]f32 = @splat(0);
    g[0] = 1e20;
    g[VecLen] = 1e20;
    clipGradNorm(&g, &.{}, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.70710678), g[0], 1e-6);
    try std.testing.expectEqual(g[0], g[VecLen]);
    var tiny = [_]f32{5e-9};
    clipGradNorm(&tiny, &.{}, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-9), tiny[0], 1e-15);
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
    var bad_features = mel;
    bad_features[17] = math.inf(f32);
    var invalid = samples[0];
    invalid.mel = &bad_features;
    for ([_]bool{ true, false }) |evaluate| {
        var bad_opts = opts;
        bad_opts.evaluate_only = evaluate;
        try std.testing.expectError(error.NonFiniteFeatures, trainLora(a, &model, &.{invalid}, bad_opts));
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
    try std.testing.expectEqual(2 * cached.supervised_tokens, cached.cumulative_tokens);
    try std.testing.expectEqual(cached.cumulative_tokens, cached.tokens_this_run);
    // With one slot the only duplicated recording must win, independent
    // of shuffle order. Compare the exact loss to a zero-budget run.
    var clips: [12]@TypeOf(mel) = @splat(mel);
    var many: [14]TrainSample = @splat(samples[0]);
    for (&clips, 0..) |*clip, i| {
        clip[0] = @as(f32, @floatFromInt(i)) / 12;
        many[i].mel = clip;
    }
    many[12] = many[8];
    many[13] = many[8];
    var bounded = opts;
    bounded.shuffle_seed = 37;
    bounded.encoder_cache_bytes = @sizeOf(?engine.EncodeResult) + 8 * 16 * @sizeOf(f32);
    const partial = try trainLora(a, &model, &many, bounded);
    try std.testing.expectEqual(1, partial.encoder_cache_capacity);
    try std.testing.expectEqual(5, partial.encoder_cache_hits);
    try std.testing.expectEqual((many.len + clips.len + 1) * @sizeOf(usize), partial.encoder_plan_bytes);
    bounded.encoder_cache_bytes = 0;
    const baseline = try trainLora(a, &model, &many, bounded);
    try std.testing.expectEqual(baseline.token_loss, partial.token_loss);
    var evaluation = opts;
    evaluation.evaluate_only = true;
    evaluation.spec_augment = true;
    evaluation.shuffle_seed = 44;
    const clean = try trainLora(a, &model, &samples, evaluation);
    try std.testing.expectEqual(1, clean.epoch);
    try std.testing.expectEqual(clean.supervised_tokens, clean.tokens_this_run);
    try std.testing.expectEqual(long_loss, clean.avg_loss);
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

test "Adam rejects nonfinite parameters and moments in vector and scalar lanes" {
    const a = std.testing.allocator;
    for ([_]usize{ 0, VecLen }) |index| for (0..3) |field| {
        var adam = try AdamState.init(a, VecLen + 1);
        defer adam.deinit(a);
        var params: [VecLen + 1]f32 = @splat(0);
        const array: []f32 = switch (field) {
            0 => &params,
            1 => adam.m,
            else => adam.v,
        };
        array[index] = math.inf(f32);
        try std.testing.expectError(error.NonFiniteUpdate, adam.step(&params, 0.1, .{}, 1));
    };
}

test "Adam first update reaches base rate on short schedules" {
    const a = std.testing.allocator;
    for ([_]usize{ 1, 2, 9, 10 }) |n| {
        var adam = try AdamState.init(a, 1);
        defer adam.deinit(a);
        adam.grad[0] = 1;
        var param = [_]f32{0};
        try adam.step(&param, learningRate(0.2, 1, n), .{ .weight_decay = 0 }, 1);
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

test "epoch checkpoint resumes with identical optimizer, shuffle and augmentation" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const base = try dir.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const path = try std.fs.path.join(a, &.{ base, "epoch.zsr" });
    defer a.free(path);
    const hp = @FieldType(wm_mod.WhisperModel, "hparams"){ .n_vocab = 64, .n_audio_ctx = 8, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 };
    var model = try wm_mod.initSynthetic(a, hp);
    defer model.deinit(a);
    const mel: [80 * 16]f32 = @splat(0.1);
    const rows = [_]TrainSample{ .{ .pcm_id = 42, .mel = &mel, .n_mel_frames = 16, .tokens = &.{ 1, 2, 3, 4 }, .loss_start_idx = 1 }, .{ .mel = &mel, .n_mel_frames = 16, .tokens = &.{ 1, 4, 5, 2 }, .loss_start_idx = 1 } };
    var opts = TrainOptions{ .epochs = 3, .rank = 2, .shuffle_seed = 91, .checkpoint = .{ .io = io, .path = path }, .stop_after_epoch = 1 };
    _ = try trainLora(a, &model, &rows, opts);
    const checkpoint = try dir.dir.readFileAlloc(io, "epoch.zsr", a, .limited(16384));
    defer a.free(checkpoint);
    opts.checkpoint = null;
    opts.stop_after_epoch = null;
    for ([_]usize{ 0, 7 }) |count| {
        const legacy = try std.mem.concat(a, u8, &.{ if (count == 0) @as([]const u8, "ZSRTRAIN3") else "ZSRTRAIN4", checkpoint[9 .. 9 + count * 8], checkpoint[9 + Snapshot.fields.len * 8 ..] });
        defer a.free(legacy);
        const body = legacy.len - 8;
        std.mem.writeInt(u64, legacy[body..][0..8], std.hash.Wyhash.hash(0, legacy[0..body]), .little);
        opts.resume_bytes = legacy;
        opts.strict_resume = true;
        try std.testing.expectError(error.IncompleteCheckpointSettings, trainLora(a, &model, &rows, opts));
        opts.strict_resume = false;
        const resumed = try trainLora(a, &model, &rows, opts);
        try std.testing.expectEqual(Snapshot.fields.len - count, resumed.unverified_settings.len);
    }
    opts.resume_bytes = checkpoint;
    inline for (Snapshot.fields, 0..) |key, i| {
        const changed = try a.dupe(u8, checkpoint);
        defer a.free(changed);
        changed[9 + 8 * i] ^= 1;
        const body = changed.len - 8;
        std.mem.writeInt(u64, changed[body..][0..8], std.hash.Wyhash.hash(0, changed[0..body]), .little);
        try std.testing.expectError(@field(anyerror, "CheckpointMismatch_" ++ key), Snapshot.validate(opts, changed));
    }
    if (opts.spec_augment) {
        var shorter = rows;
        shorter[0].active_frames = 8;
        try std.testing.expectError(error.IncompatibleCheckpoint, trainLora(a, &model, &shorter, opts));
    }
    var changed_rows = rows;
    var changed_mel = mel;
    changed_mel[3] += 0.01;
    changed_rows[0].mel = &changed_mel;
    try std.testing.expectError(error.IncompatibleCheckpoint, trainLora(a, &model, &changed_rows, opts));
    var different = opts;
    different.beta1 = 0.45;
    try std.testing.expectError(error.CheckpointMismatch_beta1, trainLora(a, &model, &rows, different));
    different = opts;
    different.rank += 1;
    try std.testing.expectError(error.CheckpointMismatch_rank, trainLora(a, &model, &rows, different));
    const before = try saveLoraSafetensors(a, &model, 16);
    defer a.free(before);
    const damaged = try a.dupe(u8, checkpoint);
    defer a.free(damaged);
    std.mem.writeInt(u32, damaged[damaged.len - 4 ..][0..4], 0x7f800000, .little);
    opts.resume_bytes = damaged;
    try std.testing.expectError(error.InvalidCheckpoint, trainLora(a, &model, &rows, opts));
    @memcpy(damaged, checkpoint);
    damaged[33] ^= 1;
    try std.testing.expectError(error.InvalidCheckpoint, trainLora(a, &model, &rows, opts));
    const payload = damaged[0 .. damaged.len - 8];
    for ([_]usize{ 25 + @sizeOf(Snapshot.Config), payload.len - 4 }) |pos| {
        @memcpy(damaged, checkpoint);
        std.mem.writeInt(u32, damaged[pos..][0..4], @bitCast(@as(f32, -1)), .little);
        std.mem.writeInt(u64, damaged[payload.len..][0..8], std.hash.Wyhash.hash(0, payload), .little);
        try std.testing.expectError(error.InvalidCheckpoint, trainLora(a, &model, &rows, opts));
    }
    const unchanged = try saveLoraSafetensors(a, &model, 16);
    defer a.free(unchanged);
    try std.testing.expectEqualSlices(u8, before, unchanged);
    try std.testing.expect(epochSeed(90, 1, 0) != epochSeed(91, 0, 0));
    opts.resume_bytes = checkpoint;
    const resumed = try trainLora(a, &model, &rows, opts);
    try std.testing.expectEqual(1, resumed.resume_epoch);
    try std.testing.expectEqual(resumed.supervised_tokens * 3, resumed.cumulative_tokens);
    try std.testing.expectEqual(resumed.supervised_tokens * 2, resumed.tokens_this_run);
    const after = try saveLoraSafetensors(a, &model, 16);
    defer a.free(after);
    var baseline = try wm_mod.initSynthetic(a, hp);
    defer baseline.deinit(a);
    opts.resume_bytes = null;
    const continuous = try trainLora(a, &baseline, &rows, opts);
    const expected = try saveLoraSafetensors(a, &baseline, 16);
    defer a.free(expected);
    try std.testing.expectEqual(continuous.token_loss, resumed.token_loss);
    try std.testing.expectEqualSlices(u8, expected, after);
}
