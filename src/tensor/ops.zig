//! Neural primitives for Whisper, Distil-Whisper, Moonshine, and Silero VAD v5:
//! Conv1d, exact erf-GELU, SiLU/SwiGLU, LayerNorm, RMSNorm, RoPE, Sinusoidal PosEmbed,
//! and Flash-Style Online-Softmax Tiled Multi-Head Attention (with selective alignment capture).
const std = @import("std");
const math = std.math;
const builtin = @import("builtin");
const gemm = @import("gemm.zig");
const tensor_mod = @import("Tensor.zig");
const thread_pool = @import("thread_pool.zig");

const WeightMatrix = tensor_mod.WeightMatrix;
const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

inline fn simdDot(a: []const f32, b: []const f32) f32 {
    var acc: Vec = @splat(0.0);
    var i: usize = 0;
    while (i + VecLen <= a.len) : (i += VecLen) {
        acc = @mulAdd(Vec, a[i..][0..VecLen].*, b[i..][0..VecLen].*, acc);
    }
    var sum = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

inline fn simdAxpy(dst: []f32, scale: f32, src: []const f32) void {
    const sv: Vec = @splat(scale);
    var i: usize = 0;
    while (i + VecLen <= dst.len) : (i += VecLen) {
        const cur: Vec = dst[i..][0..VecLen].*;
        dst[i..][0..VecLen].* = @mulAdd(Vec, sv, src[i..][0..VecLen].*, cur);
    }
    while (i < dst.len) : (i += 1) dst[i] += scale * src[i];
}

inline fn simdScale(dst: []f32, scale: f32) void {
    const sv: Vec = @splat(scale);
    var i: usize = 0;
    while (i + VecLen <= dst.len) : (i += VecLen) {
        const cur: Vec = dst[i..][0..VecLen].*;
        dst[i..][0..VecLen].* = cur * sv;
    }
    while (i < dst.len) : (i += 1) dst[i] *= scale;
}

/// Fast SIMD Gaussian Error Linear Unit: `0.5 * x * (1 + erf(x / sqrt(2)))` (max error < 1.5e-6).
/// Uses `@Vector(VecLen, f32)` Abramowitz & Stegun 7.1.26 and parallelizes across the worker pool
/// on large encoder MLP activations.
pub fn geluInplace(x: []f32) void {
    geluInplaceMT(x, 1);
}

pub fn geluInplaceMT(x: []f32, n_threads: usize) void {
    geluMT(x, x, n_threads);
}

/// Source and destination may be identical or disjoint.
pub fn geluMT(src: []const f32, x: []f32, n_threads: usize) void {
    std.debug.assert(src.len == x.len);
    if (x.len == 0) return;
    const workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    if (workers > 1 and x.len >= 32_768) {
        const tile: usize = 4096;
        const n_tiles = (x.len + tile - 1) / tile;
        const Ctx = struct { src: []const f32, data: []f32 };
        var ctx = Ctx{ .src = src, .data = x };
        thread_pool.parallelFor(n_tiles, 1, workers, @ptrCast(&ctx), struct {
            fn run(raw: *anyopaque, ti: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const s = ti * tile;
                const e = @min(c.data.len, s + tile);
                geluSliceSimd(c.src[s..e], c.data[s..e]);
            }
        }.run);
        return;
    }
    geluSliceSimd(src, x);
}

fn geluSliceSimd(src: []const f32, x: []f32) void {
    const inv_sqrt2: Vec = @splat(0.7071067811865475);
    const half_v: Vec = @splat(0.5);
    const one_v: Vec = @splat(1.0);
    const neg_one_v: Vec = @splat(-1.0);
    const zero_v: Vec = @splat(0.0);
    const p_v: Vec = @splat(0.3275911);
    const a1: Vec = @splat(0.254829592);
    const a2: Vec = @splat(-0.284496736);
    const a3: Vec = @splat(1.421413741);
    const a4: Vec = @splat(-1.453152027);
    const a5: Vec = @splat(1.061405429);

    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        const xv: Vec = src[i..][0..VecLen].*;
        const z = xv * inv_sqrt2;
        const az = @abs(z);
        const t = one_v / @mulAdd(Vec, p_v, az, one_v);
        var poly = @mulAdd(Vec, a5, t, a4);
        poly = @mulAdd(Vec, poly, t, a3);
        poly = @mulAdd(Vec, poly, t, a2);
        poly = @mulAdd(Vec, poly, t, a1);
        const y = one_v - poly * t * @exp(-(az * az));
        const sign = @select(f32, z < zero_v, neg_one_v, one_v);
        x[i..][0..VecLen].* = half_v * xv * (one_v + sign * y);
    }
    while (i < x.len) : (i += 1) {
        const xf: f64 = src[i];
        x[i] = @floatCast(0.5 * xf * (1.0 + erfApprox(xf * 0.70710678118654752440)));
    }
}

/// SIMD residual addition: `dst[i] += src[i]`.
pub fn addInplace(dst: []f32, src: []const f32) void {
    var i: usize = 0;
    while (i + VecLen <= dst.len) : (i += VecLen) {
        const a: Vec = dst[i..][0..VecLen].*;
        const b: Vec = src[i..][0..VecLen].*;
        dst[i..][0..VecLen].* = a + b;
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i];
}

/// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7).
pub inline fn erfApprox(x: f64) f64 {
    const sign: f64 = if (x < 0.0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * @exp(-ax * ax);
    return sign * y;
}

pub fn siluInplace(x: []f32) void {
    const one_v: Vec = @splat(1.0);
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        const xv: Vec = x[i..][0..VecLen].*;
        x[i..][0..VecLen].* = xv / (one_v + @exp(-xv));
    }
    while (i < x.len) : (i += 1) {
        x[i] = x[i] / (1.0 + @exp(-x[i]));
    }
}

/// SwiGLU gated activation: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu(gate: []const f32, up: []const f32, out: []f32) void {
    const one_v: Vec = @splat(1.0);
    var i: usize = 0;
    while (i + VecLen <= out.len) : (i += VecLen) {
        const gv: Vec = gate[i..][0..VecLen].*;
        const uv: Vec = up[i..][0..VecLen].*;
        out[i..][0..VecLen].* = (gv / (one_v + @exp(-gv))) * uv;
    }
    while (i < out.len) : (i += 1) {
        const g = gate[i];
        out[i] = (g / (1.0 + @exp(-g))) * up[i];
    }
}

/// SIMD row-wise LayerNorm over `[rows, d]`: `y = (x - mean) / sqrt(var + eps) * gamma + beta`.
pub fn layerNorm(
    x: []const f32,
    gamma: []const f32,
    beta: []const f32,
    y: []f32,
    rows: usize,
    d: usize,
    eps: f32,
) void {
    layerNormMT(x, gamma, beta, y, rows, d, eps, 1);
}

pub fn layerNormMT(
    x: []const f32,
    gamma: []const f32,
    beta: []const f32,
    y: []f32,
    rows: usize,
    d: usize,
    eps: f32,
    n_threads: usize,
) void {
    const Ctx = struct {
        x: []const f32,
        gamma: []const f32,
        beta: []const f32,
        y: []f32,
        d: usize,
        eps: f32,
    };
    const runRow = struct {
        fn exec(raw: *anyopaque, r: usize) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            const d_val = c.d;
            const xrow = c.x[r * d_val .. (r + 1) * d_val];
            const yrow = c.y[r * d_val .. (r + 1) * d_val];

            var sum_v: Vec = @splat(0.0);
            var sq_v: Vec = @splat(0.0);
            var j: usize = 0;
            while (j + VecLen <= d_val) : (j += VecLen) {
                const xv: Vec = xrow[j..][0..VecLen].*;
                sum_v += xv;
                sq_v = @mulAdd(Vec, xv, xv, sq_v);
            }
            var sum: f64 = @reduce(.Add, sum_v);
            var sq: f64 = @reduce(.Add, sq_v);
            while (j < d_val) : (j += 1) {
                const v: f64 = xrow[j];
                sum += v;
                sq += v * v;
            }
            const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(d_val));
            const mean_f64 = sum * inv_d;
            const var_f64 = @max(0.0, sq * inv_d - mean_f64 * mean_f64);
            const mean: f32 = @floatCast(mean_f64);
            const inv_std: f32 = @floatCast(1.0 / @sqrt(var_f64 + @as(f64, c.eps)));

            const mean_v: Vec = @splat(mean);
            const istd_v: Vec = @splat(inv_std);
            j = 0;
            while (j + VecLen <= d_val) : (j += VecLen) {
                const xv: Vec = xrow[j..][0..VecLen].*;
                const gv: Vec = c.gamma[j..][0..VecLen].*;
                const bv: Vec = if (c.beta.len == 0) @splat(0) else c.beta[j..][0..VecLen].*;
                const norm_v = (xv - mean_v) * istd_v;
                yrow[j..][0..VecLen].* = @mulAdd(Vec, norm_v, gv, bv);
            }
            while (j < d_val) : (j += 1) {
                yrow[j] = (xrow[j] - mean) * inv_std * c.gamma[j] + (if (c.beta.len == 0) 0 else c.beta[j]);
            }
        }
    }.exec;

    var ctx = Ctx{ .x = x, .gamma = gamma, .beta = beta, .y = y, .d = d, .eps = eps };
    const workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    if (workers > 1 and rows >= 32 and rows * d >= 16_384) {
        thread_pool.parallelFor(rows, 8, workers, @ptrCast(&ctx), runRow);
    } else {
        for (0..rows) |r| runRow(@ptrCast(&ctx), r);
    }
}

/// SIMD row-wise RMSNorm over `[rows, d]` (used by Moonshine): `y = x / sqrt(mean(x^2) + eps) * gamma`.
pub fn rmsNorm(
    x: []const f32,
    gamma: []const f32,
    y: []f32,
    rows: usize,
    d: usize,
    eps: f32,
) void {
    rmsNormMT(x, gamma, y, rows, d, eps, 1);
}

pub fn rmsNormMT(
    x: []const f32,
    gamma: []const f32,
    y: []f32,
    rows: usize,
    d: usize,
    eps: f32,
    n_threads: usize,
) void {
    const Ctx = struct {
        x: []const f32,
        gamma: []const f32,
        y: []f32,
        d: usize,
        eps: f32,
    };
    const runRow = struct {
        fn exec(raw: *anyopaque, r: usize) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            const d_val = c.d;
            const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(d_val));
            const xrow = c.x[r * d_val .. (r + 1) * d_val];
            const yrow = c.y[r * d_val .. (r + 1) * d_val];
            var sq_v: Vec = @splat(0.0);
            var j: usize = 0;
            while (j + VecLen <= d_val) : (j += VecLen) {
                const xv: Vec = xrow[j..][0..VecLen].*;
                sq_v = @mulAdd(Vec, xv, xv, sq_v);
            }
            var sq: f64 = @reduce(.Add, sq_v);
            while (j < d_val) : (j += 1) sq += @as(f64, xrow[j]) * @as(f64, xrow[j]);
            const inv_rms: f32 = @floatCast(1.0 / @sqrt(sq * inv_d + @as(f64, c.eps)));
            const ir_v: Vec = @splat(inv_rms);
            j = 0;
            while (j + VecLen <= d_val) : (j += VecLen) {
                const xv: Vec = xrow[j..][0..VecLen].*;
                const gv: Vec = c.gamma[j..][0..VecLen].*;
                yrow[j..][0..VecLen].* = xv * ir_v * gv;
            }
            while (j < d_val) : (j += 1) {
                yrow[j] = xrow[j] * inv_rms * c.gamma[j];
            }
        }
    }.exec;
    var ctx = Ctx{ .x = x, .gamma = gamma, .y = y, .d = d, .eps = eps };
    const workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    if (workers > 1 and rows >= 32 and rows * d >= 16_384) {
        thread_pool.parallelFor(rows, 8, workers, @ptrCast(&ctx), runRow);
    } else {
        for (0..rows) |r| runRow(@ptrCast(&ctx), r);
    }
}

/// Apply Rotary Position Embedding (RoPE) in-place to `[seq_len, n_heads, head_dim]`
/// (interleaved rotary pairs up to `rotary_dim`, used by Moonshine).
/// Precomputes inverse frequencies ONCE and hoists `(cos, sin)` across all heads!
pub fn applyRoPE(
    x: []f32,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_offset: usize,
    theta: f64,
) void {
    const half = rotary_dim / 2;
    if (half == 0 or seq_len == 0 or n_heads == 0) return;
    const d_model = n_heads * head_dim;

    var inv_freq_buf: [256]f64 = undefined;
    const use_cache = half <= inv_freq_buf.len;
    if (use_cache) {
        const inv_rd = 1.0 / @as(f64, @floatFromInt(rotary_dim));
        for (0..half) |i| {
            inv_freq_buf[i] = 1.0 / math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) * inv_rd);
        }
    }

    var cos_buf: [256]f32 = undefined;
    var sin_buf: [256]f32 = undefined;
    for (0..seq_len) |t| {
        const pos: f64 = @floatFromInt(pos_offset + t);
        if (use_cache) {
            for (0..half) |i| {
                const angle = pos * inv_freq_buf[i];
                cos_buf[i] = @floatCast(@cos(angle));
                sin_buf[i] = @floatCast(@sin(angle));
            }
            for (0..n_heads) |h| {
                const base = t * d_model + h * head_dim;
                var i: usize = 0;
                const V4 = @Vector(4, f32);
                while (i + 4 <= half) : (i += 4) {
                    const p0: V4 = x[base + 2 * i ..][0..4].*;
                    const p1: V4 = x[base + 2 * i + 4 ..][0..4].*;
                    const x0 = @shuffle(f32, p0, p1, [4]i32{ 0, 2, -1, -3 });
                    const x1 = @shuffle(f32, p0, p1, [4]i32{ 1, 3, -2, -4 });
                    const cv: V4 = cos_buf[i..][0..4].*;
                    const sv: V4 = sin_buf[i..][0..4].*;
                    const y0 = @mulAdd(V4, x0, cv, -(x1 * sv));
                    const y1 = @mulAdd(V4, x0, sv, x1 * cv);
                    x[base + 2 * i ..][0..4].* = @shuffle(f32, y0, y1, [4]i32{ 0, -1, 1, -2 });
                    x[base + 2 * i + 4 ..][0..4].* = @shuffle(f32, y0, y1, [4]i32{ 2, -3, 3, -4 });
                }
                while (i < half) : (i += 1) {
                    const c = cos_buf[i];
                    const s = sin_buf[i];
                    const x0 = x[base + 2 * i];
                    const x1 = x[base + 2 * i + 1];
                    x[base + 2 * i] = x0 * c - x1 * s;
                    x[base + 2 * i + 1] = x0 * s + x1 * c;
                }
            }
        } else {
            const inv_rd = 1.0 / @as(f64, @floatFromInt(rotary_dim));
            for (0..half) |i| {
                const freq = 1.0 / math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) * inv_rd);
                const angle = pos * freq;
                const c: f32 = @floatCast(@cos(angle));
                const s: f32 = @floatCast(@sin(angle));
                for (0..n_heads) |h| {
                    const base = t * d_model + h * head_dim;
                    const x0 = x[base + 2 * i];
                    const x1 = x[base + 2 * i + 1];
                    x[base + 2 * i] = x0 * c - x1 * s;
                    x[base + 2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

/// 1D Convolution writing directly into sequence-first `[out_len, out_channels]` layout!
/// Eliminates the double transpose + extra buffer allocation on Whisper's Conv1/Conv2 stem!
pub fn conv1dSeqFirst(
    allocator: std.mem.Allocator,
    input: []const f32,
    in_channels: usize,
    in_len: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output_seq_first: []f32,
    n_threads: usize,
) !void {
    return conv1dSeqFirstEx(allocator, input, in_channels, in_len, weight, bias, kernel_size, stride, padding, output_seq_first, null, n_threads);
}

pub fn conv1dSeqFirstEx(
    allocator: std.mem.Allocator,
    input: []const f32,
    in_channels: usize,
    in_len: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output_seq_first: []f32,
    q8_scratch: ?[]u8,
    n_threads: usize,
) !void {
    return conv1dSeqFirstScratch(allocator, input, in_channels, in_len, weight, bias, kernel_size, stride, padding, output_seq_first, null, q8_scratch, n_threads);
}

pub fn conv1dSeqFirstScratch(
    allocator: std.mem.Allocator,
    input: []const f32,
    in_channels: usize,
    in_len: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output_seq_first: []f32,
    im2col_scratch: ?[]f32,
    q8_scratch: ?[]u8,
    n_threads: usize,
) !void {
    const out_len = (in_len + 2 * padding - kernel_size) / stride + 1;
    const col_k = in_channels * kernel_size;
    const need = out_len * col_k;
    var owned_cols: ?[]f32 = null;
    defer if (owned_cols) |c| allocator.free(c);
    const cols: []f32 = if (im2col_scratch != null and im2col_scratch.?.len >= need)
        im2col_scratch.?[0..need]
    else blk: {
        const buf = try allocator.alloc(f32, need);
        owned_cols = buf;
        break :blk buf;
    };

    const workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    const Im2ColCtx = struct {
        input: []const f32,
        cols: []f32,
        in_channels: usize,
        in_len: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        col_k: usize,
    };
    const runIm2Col = struct {
        fn exec(raw: *anyopaque, t: usize) void {
            const c: *const Im2ColCtx = @ptrCast(@alignCast(raw));
            const dst_row = c.cols[t * c.col_k .. (t + 1) * c.col_k];
            const center: isize = @as(isize, @intCast(t * c.stride)) - @as(isize, @intCast(c.padding));
            for (0..c.in_channels) |ch| {
                const in_c = c.input[ch * c.in_len .. (ch + 1) * c.in_len];
                for (0..c.kernel_size) |ki| {
                    const pos = center + @as(isize, @intCast(ki));
                    dst_row[ch * c.kernel_size + ki] = if (pos >= 0 and pos < @as(isize, @intCast(c.in_len)))
                        in_c[@intCast(pos)]
                    else
                        0.0;
                }
            }
        }
    }.exec;
    var i2c_ctx = Im2ColCtx{
        .input = input,
        .cols = cols,
        .in_channels = in_channels,
        .in_len = in_len,
        .kernel_size = kernel_size,
        .stride = stride,
        .padding = padding,
        .col_k = col_k,
    };
    if (workers > 1 and out_len >= 64) {
        thread_pool.parallelFor(out_len, 16, workers, @ptrCast(&i2c_ctx), runIm2Col);
    } else {
        for (0..out_len) |t| runIm2Col(@ptrCast(&i2c_ctx), t);
    }
    gemm.linearForwardEx(out_len, weight, cols, bias, output_seq_first, 0, weight.rows, q8_scratch, n_threads);
}

/// 1D Convolution reading sequence-first `[in_len, in_channels]` AND writing sequence-first
/// `[out_len, out_channels]`! Keeps Whisper's Conv1 -> GELU -> Conv2 stem 100% transpose-free
/// and L1-cache resident (each output frame reads only `kernel_size` contiguous rows!).
pub fn conv1dSeqToSeqEx(
    allocator: std.mem.Allocator,
    input_seq_first: []const f32,
    in_channels: usize,
    in_len: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output_seq_first: []f32,
    q8_scratch: ?[]u8,
    n_threads: usize,
) !void {
    return conv1dSeqToSeqScratch(allocator, input_seq_first, in_channels, in_len, weight, bias, kernel_size, stride, padding, output_seq_first, null, q8_scratch, n_threads);
}

pub fn conv1dSeqToSeqScratch(
    allocator: std.mem.Allocator,
    input_seq_first: []const f32,
    in_channels: usize,
    in_len: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output_seq_first: []f32,
    im2col_scratch: ?[]f32,
    q8_scratch: ?[]u8,
    n_threads: usize,
) !void {
    const out_len = (in_len + 2 * padding - kernel_size) / stride + 1;
    const col_k = in_channels * kernel_size;
    const need = out_len * col_k;
    var owned_cols: ?[]f32 = null;
    defer if (owned_cols) |c| allocator.free(c);
    const cols: []f32 = if (im2col_scratch != null and im2col_scratch.?.len >= need)
        im2col_scratch.?[0..need]
    else blk: {
        const buf = try allocator.alloc(f32, need);
        owned_cols = buf;
        break :blk buf;
    };

    const workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    const Im2ColCtx = struct {
        input: []const f32,
        cols: []f32,
        in_channels: usize,
        in_len: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        col_k: usize,
    };
    const runIm2Col = struct {
        fn exec(raw: *anyopaque, t: usize) void {
            const c: *const Im2ColCtx = @ptrCast(@alignCast(raw));
            const dst_row = c.cols[t * c.col_k .. (t + 1) * c.col_k];
            const center: isize = @as(isize, @intCast(t * c.stride)) - @as(isize, @intCast(c.padding));
            const in_len_i: isize = @intCast(c.in_len);
            if (c.kernel_size == 3) {
                const p0 = center;
                const p1 = center + 1;
                const p2 = center + 2;
                const r0: ?[]const f32 = if (p0 >= 0 and p0 < in_len_i) c.input[@as(usize, @intCast(p0)) * c.in_channels ..][0..c.in_channels] else null;
                const r1: ?[]const f32 = if (p1 >= 0 and p1 < in_len_i) c.input[@as(usize, @intCast(p1)) * c.in_channels ..][0..c.in_channels] else null;
                const r2: ?[]const f32 = if (p2 >= 0 and p2 < in_len_i) c.input[@as(usize, @intCast(p2)) * c.in_channels ..][0..c.in_channels] else null;
                if (r0 != null and r1 != null and r2 != null) {
                    const s0 = r0.?;
                    const s1 = r1.?;
                    const s2 = r2.?;
                    var ch: usize = 0;
                    while (ch + 4 <= c.in_channels) : (ch += 4) {
                        const base = ch * 3;
                        dst_row[base + 0] = s0[ch + 0];
                        dst_row[base + 1] = s1[ch + 0];
                        dst_row[base + 2] = s2[ch + 0];
                        dst_row[base + 3] = s0[ch + 1];
                        dst_row[base + 4] = s1[ch + 1];
                        dst_row[base + 5] = s2[ch + 1];
                        dst_row[base + 6] = s0[ch + 2];
                        dst_row[base + 7] = s1[ch + 2];
                        dst_row[base + 8] = s2[ch + 2];
                        dst_row[base + 9] = s0[ch + 3];
                        dst_row[base + 10] = s1[ch + 3];
                        dst_row[base + 11] = s2[ch + 3];
                    }
                    while (ch < c.in_channels) : (ch += 1) {
                        dst_row[ch * 3 + 0] = s0[ch];
                        dst_row[ch * 3 + 1] = s1[ch];
                        dst_row[ch * 3 + 2] = s2[ch];
                    }
                } else {
                    for (0..c.in_channels) |ch| {
                        dst_row[ch * 3 + 0] = if (r0) |s| s[ch] else 0.0;
                        dst_row[ch * 3 + 1] = if (r1) |s| s[ch] else 0.0;
                        dst_row[ch * 3 + 2] = if (r2) |s| s[ch] else 0.0;
                    }
                }
                return;
            }
            for (0..c.kernel_size) |ki| {
                const pos = center + @as(isize, @intCast(ki));
                if (pos >= 0 and pos < in_len_i) {
                    const src_row = c.input[@as(usize, @intCast(pos)) * c.in_channels ..][0..c.in_channels];
                    for (0..c.in_channels) |ch| dst_row[ch * c.kernel_size + ki] = src_row[ch];
                } else {
                    for (0..c.in_channels) |ch| dst_row[ch * c.kernel_size + ki] = 0.0;
                }
            }
        }
    }.exec;
    var i2c_ctx = Im2ColCtx{
        .input = input_seq_first,
        .cols = cols,
        .in_channels = in_channels,
        .in_len = in_len,
        .kernel_size = kernel_size,
        .stride = stride,
        .padding = padding,
        .col_k = col_k,
    };
    if (workers > 1 and out_len >= 64) {
        thread_pool.parallelFor(out_len, 16, workers, @ptrCast(&i2c_ctx), runIm2Col);
    } else {
        for (0..out_len) |t| runIm2Col(@ptrCast(&i2c_ctx), t);
    }
    gemm.linearForwardEx(out_len, weight, cols, bias, output_seq_first, 0, weight.rows, q8_scratch, n_threads);
}

/// 1D Convolution for Whisper's frontend stem and Silero VAD v5.
/// - `input`: `[in_channels, in_len]` (channels-first, standard Whisper mel layout!)
/// - `weight`: `[out_channels, in_channels * kernel_size]` (row-major FP32/quantized)
/// - `bias`: optional `[out_channels]`
/// - `output`: `[out_channels, out_len]` where `out_len = (in_len + 2*pad - kernel) / stride + 1`
pub fn conv1d(
    allocator: std.mem.Allocator,
    input: []const f32,
    in_channels: usize,
    in_len: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    output: []f32,
    n_threads: usize,
) !void {
    const out_channels = weight.rows;
    const out_len = (in_len + 2 * padding - kernel_size) / stride + 1;
    const col_k = in_channels * kernel_size;

    // Build im2col matrix [out_len, in_channels * kernel_size] (parallelized across worker pool!)
    const cols = try allocator.alloc(f32, out_len * col_k);
    defer allocator.free(cols);

    const workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    const Im2ColCtx = struct {
        input: []const f32,
        cols: []f32,
        in_channels: usize,
        in_len: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        col_k: usize,
    };
    const runIm2Col = struct {
        fn exec(raw: *anyopaque, t: usize) void {
            const c: *const Im2ColCtx = @ptrCast(@alignCast(raw));
            const dst_row = c.cols[t * c.col_k .. (t + 1) * c.col_k];
            const center: isize = @as(isize, @intCast(t * c.stride)) - @as(isize, @intCast(c.padding));
            for (0..c.in_channels) |ch| {
                const in_c = c.input[ch * c.in_len .. (ch + 1) * c.in_len];
                for (0..c.kernel_size) |ki| {
                    const pos = center + @as(isize, @intCast(ki));
                    dst_row[ch * c.kernel_size + ki] = if (pos >= 0 and pos < @as(isize, @intCast(c.in_len)))
                        in_c[@intCast(pos)]
                    else
                        0.0;
                }
            }
        }
    }.exec;
    var i2c_ctx = Im2ColCtx{
        .input = input,
        .cols = cols,
        .in_channels = in_channels,
        .in_len = in_len,
        .kernel_size = kernel_size,
        .stride = stride,
        .padding = padding,
        .col_k = col_k,
    };
    if (workers > 1 and out_len >= 64) {
        thread_pool.parallelFor(out_len, 16, workers, @ptrCast(&i2c_ctx), runIm2Col);
    } else {
        for (0..out_len) |t| runIm2Col(@ptrCast(&i2c_ctx), t);
    }

    // Compute Y_t[out_len, out_channels] = cols @ W^T + bias
    const yt = try allocator.alloc(f32, out_len * out_channels);
    defer allocator.free(yt);
    gemm.linearForward(out_len, weight, cols, bias, yt, n_threads);

    // Parallel transpose [out_len, out_channels] -> [out_channels, out_len]
    const TrCtx = struct { yt: []const f32, output: []f32, out_channels: usize, out_len: usize };
    const runTr = struct {
        fn exec(raw: *anyopaque, oc: usize) void {
            const c: *const TrCtx = @ptrCast(@alignCast(raw));
            const out_c = c.output[oc * c.out_len .. (oc + 1) * c.out_len];
            for (0..c.out_len) |t| out_c[t] = c.yt[t * c.out_channels + oc];
        }
    }.exec;
    var tr_ctx = TrCtx{ .yt = yt, .output = output, .out_channels = out_channels, .out_len = out_len };
    if (workers > 1 and out_channels >= 64 and out_len >= 64) {
        thread_pool.parallelFor(out_channels, 16, workers, @ptrCast(&tr_ctx), runTr);
    } else {
        for (0..out_channels) |oc| runTr(@ptrCast(&tr_ctx), oc);
    }
}

/// Exact Whisper sinusoidal positional embeddings `[max_len, d_model]`.
/// Precomputes inverse timescales ONCE (eliminates `max_len` redundant `@exp` calls!).
pub fn fillSinusoidalPosEmbed(out: []f32, max_len: usize, d_model: usize) void {
    const half = d_model / 2;
    if (half == 0) return;
    const log_timescale: f64 = if (half > 1) @log(10000.0) / @as(f64, @floatFromInt(half - 1)) else 0.0;
    var inv_ts_buf: [2048]f64 = undefined;
    const use_cache = half <= inv_ts_buf.len;
    if (use_cache) {
        for (0..half) |i| inv_ts_buf[i] = @exp(-log_timescale * @as(f64, @floatFromInt(i)));
    }
    for (0..max_len) |pos| {
        const p: f64 = @floatFromInt(pos);
        for (0..half) |i| {
            const inv_timescale = if (use_cache) inv_ts_buf[i] else @exp(-log_timescale * @as(f64, @floatFromInt(i)));
            const angle = p * inv_timescale;
            out[pos * d_model + i] = @floatCast(@sin(angle));
            out[pos * d_model + half + i] = @floatCast(@cos(angle));
        }
    }
}

/// Optional capture sink for specific cross-attention alignment heads used in DTW word timestamps.
pub const AlignmentCapture = struct {
    /// Bitmask of heads in this layer to capture (head h captured iff `(head_mask >> h) & 1 != 0`).
    head_mask: u64 = 0,
    /// Output buffer `[captured_heads, q_len, k_len]`, populated in head order.
    probs_out: ?[]f32 = null,
    first_row: usize = 0,
    row_count: ?usize = null,
};

/// Flash-Style Online-Softmax Tiled Multi-Head Attention!
/// Never materializes the full `[q_len, k_len]` score matrix in RAM — tiles over `Bc = 64` key
/// blocks with exact numerically-stable online softmax rescaling (`m_i`, `l_i`).
///
/// Layouts (packed `[seq, d_model]` where `d_model = n_heads * head_dim`):
/// - `q`: `[q_len, d_model]`
/// - `k`: `[k_len, d_model]`
/// - `v`: `[k_len, d_model]`
/// - `out`: `[q_len, d_model]`
/// - `causal`: if true, masks positions `k_pos > q_offset + q_pos`
pub fn flashAttention(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
    q_len: usize,
    k_len: usize,
    n_heads: usize,
    head_dim: usize,
    causal: bool,
    q_offset: usize,
    align_capture: ?AlignmentCapture,
) void {
    flashAttentionMT(q, k, v, out, q_len, k_len, n_heads, head_dim, causal, q_offset, align_capture, 1);
}

/// Multi-threaded, SIMD-vectorized Flash-Style Online-Softmax Tiled Multi-Head Attention.
/// Parallelizes across 2D `(head, q_tile)` blocks via the persistent spin-park worker pool so
/// ALL cores stay 100% balanced even when `n_heads < n_threads` (e.g. `tiny.en` 6 heads on 8 cores)!
pub fn flashAttentionMT(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
    q_len: usize,
    k_len: usize,
    n_heads: usize,
    head_dim: usize,
    causal: bool,
    q_offset: usize,
    align_capture: ?AlignmentCapture,
    n_threads: usize,
) void {
    const q_tile: usize = if (q_len >= 64) 32 else q_len;
    const n_q_tiles: usize = (q_len + q_tile - 1) / @max(q_tile, 1);

    const Ctx = struct {
        q: []const f32,
        k: []const f32,
        v: []const f32,
        out: []f32,
        q_len: usize,
        k_len: usize,
        n_heads: usize,
        head_dim: usize,
        q_tile: usize,
        n_q_tiles: usize,
        causal: bool,
        q_offset: usize,
        align_capture: ?AlignmentCapture,
    };

    const runTile = struct {
        fn exec(raw: *anyopaque, task_idx: usize) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            const h = task_idx / c.n_q_tiles;
            const qt = task_idx % c.n_q_tiles;
            const qi_start = qt * c.q_tile;
            const qi_end = @min(c.q_len, qi_start + c.q_tile);

            const d_model = c.n_heads * c.head_dim;
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
            const BC: usize = 64;
            const h_off = h * c.head_dim;

            const capture_this = if (c.align_capture) |ac|
                (ac.probs_out != null and h < 64 and ((ac.head_mask >> @intCast(h)) & 1) != 0)
            else
                false;

            // Compute deterministic capture index = popcount of lower bits of head_mask
            const captured_idx: usize = if (capture_this) blk: {
                const lower_mask: u64 = if (h == 0) 0 else (@as(u64, 1) << @intCast(h)) - 1;
                break :blk @popCount(c.align_capture.?.head_mask & lower_mask);
            } else 0;

            // Fast 4-query-row unrolled Flash-Attention path (both bidirectional encoder AND
            // causal multi-token prefill / speculative verification / DTW alignment!):
            // Shares each loaded K and V vector across 4 query rows simultaneously (4x less KV bandwidth!)
            // and vectorizes `@exp` across `VecLen` lanes!
            var qi = qi_start;
            if (!capture_this) {
                while (qi + 4 <= qi_end) : (qi += 4) {
                    const q0 = c.q[(qi + 0) * d_model + h_off ..][0..c.head_dim];
                    const q1 = c.q[(qi + 1) * d_model + h_off ..][0..c.head_dim];
                    const q2 = c.q[(qi + 2) * d_model + h_off ..][0..c.head_dim];
                    const q3 = c.q[(qi + 3) * d_model + h_off ..][0..c.head_dim];
                    const o0 = c.out[(qi + 0) * d_model + h_off ..][0..c.head_dim];
                    const o1 = c.out[(qi + 1) * d_model + h_off ..][0..c.head_dim];
                    const o2 = c.out[(qi + 2) * d_model + h_off ..][0..c.head_dim];
                    const o3 = c.out[(qi + 3) * d_model + h_off ..][0..c.head_dim];
                    @memset(o0, 0.0);
                    @memset(o1, 0.0);
                    @memset(o2, 0.0);
                    @memset(o3, 0.0);
                    const max_k_group = if (c.causal) @min(c.k_len, c.q_offset + qi + 4) else c.k_len;
                    if (max_k_group == 0) continue;

                    var m_i: [4]f32 = @splat(-math.inf(f32));
                    var l_i: [4]f32 = @splat(0.0);
                    var scores: [4][BC]f32 = undefined;
                    var probs_blk: [4][BC]f32 = undefined;

                    var k0: usize = 0;
                    while (k0 < max_k_group) : (k0 += BC) {
                        const k_end = @min(max_k_group, k0 + BC);
                        const blk_len = k_end - k0;
                        const need_mask = c.causal and (k_end > c.q_offset + qi + 1);

                        var m_blk: [4]f32 = @splat(-math.inf(f32));
                        for (0..blk_len) |bi| {
                            const k_pos = k0 + bi;
                            const k_vec = c.k[k_pos * d_model + h_off ..][0..c.head_dim];
                            // 4-way shared K-vector dot product!
                            var a0: Vec = @splat(0.0);
                            var a1: Vec = @splat(0.0);
                            var a2: Vec = @splat(0.0);
                            var a3: Vec = @splat(0.0);
                            var d: usize = 0;
                            while (d + VecLen <= c.head_dim) : (d += VecLen) {
                                const kv: Vec = k_vec[d..][0..VecLen].*;
                                a0 = @mulAdd(Vec, q0[d..][0..VecLen].*, kv, a0);
                                a1 = @mulAdd(Vec, q1[d..][0..VecLen].*, kv, a1);
                                a2 = @mulAdd(Vec, q2[d..][0..VecLen].*, kv, a2);
                                a3 = @mulAdd(Vec, q3[d..][0..VecLen].*, kv, a3);
                            }
                            var s0 = @reduce(.Add, a0);
                            var s1 = @reduce(.Add, a1);
                            var s2 = @reduce(.Add, a2);
                            var s3 = @reduce(.Add, a3);
                            while (d < c.head_dim) : (d += 1) {
                                const kv = k_vec[d];
                                s0 += q0[d] * kv;
                                s1 += q1[d] * kv;
                                s2 += q2[d] * kv;
                                s3 += q3[d] * kv;
                            }
                            s0 *= scale;
                            s1 *= scale;
                            s2 *= scale;
                            s3 *= scale;
                            if (need_mask) {
                                const q_base = c.q_offset + qi;
                                if (k_pos > q_base + 0) s0 = -math.inf(f32);
                                if (k_pos > q_base + 1) s1 = -math.inf(f32);
                                if (k_pos > q_base + 2) s2 = -math.inf(f32);
                                if (k_pos > q_base + 3) s3 = -math.inf(f32);
                            }
                            scores[0][bi] = s0;
                            scores[1][bi] = s1;
                            scores[2][bi] = s2;
                            scores[3][bi] = s3;
                            if (s0 > m_blk[0]) m_blk[0] = s0;
                            if (s1 > m_blk[1]) m_blk[1] = s1;
                            if (s2 > m_blk[2]) m_blk[2] = s2;
                            if (s3 > m_blk[3]) m_blk[3] = s3;
                        }

                        const outs = [4][]f32{ o0, o1, o2, o3 };
                        inline for (0..4) |r| {
                            const m_new = @max(m_i[r], m_blk[r]);
                            if (m_new == -math.inf(f32)) {
                                @memset(probs_blk[r][0..blk_len], 0.0);
                            } else {
                                const alpha = if (m_i[r] == -math.inf(f32)) @as(f32, 0.0) else @exp(m_i[r] - m_new);
                                if (alpha != 1.0) {
                                    simdScale(outs[r], alpha);
                                    l_i[r] *= alpha;
                                }
                                // SIMD vectorized exp over BC tile!
                                const mv: Vec = @splat(m_new);
                                var l_acc: Vec = @splat(0.0);
                                var bi: usize = 0;
                                while (bi + VecLen <= blk_len) : (bi += VecLen) {
                                    const pv = @exp(@as(Vec, scores[r][bi..][0..VecLen].*) - mv);
                                    probs_blk[r][bi..][0..VecLen].* = pv;
                                    l_acc += pv;
                                }
                                var l_blk = @reduce(.Add, l_acc);
                                while (bi < blk_len) : (bi += 1) {
                                    const p = @exp(scores[r][bi] - m_new);
                                    probs_blk[r][bi] = p;
                                    l_blk += p;
                                }
                                m_i[r] = m_new;
                                l_i[r] += l_blk;
                            }
                        }

                        // 4-way shared V-vector weighted accumulation!
                        for (0..blk_len) |bi| {
                            const v_vec = c.v[(k0 + bi) * d_model + h_off ..][0..c.head_dim];
                            const p0: Vec = @splat(probs_blk[0][bi]);
                            const p1: Vec = @splat(probs_blk[1][bi]);
                            const p2: Vec = @splat(probs_blk[2][bi]);
                            const p3: Vec = @splat(probs_blk[3][bi]);
                            var d: usize = 0;
                            while (d + VecLen <= c.head_dim) : (d += VecLen) {
                                const vv: Vec = v_vec[d..][0..VecLen].*;
                                o0[d..][0..VecLen].* = @mulAdd(Vec, p0, vv, o0[d..][0..VecLen].*);
                                o1[d..][0..VecLen].* = @mulAdd(Vec, p1, vv, o1[d..][0..VecLen].*);
                                o2[d..][0..VecLen].* = @mulAdd(Vec, p2, vv, o2[d..][0..VecLen].*);
                                o3[d..][0..VecLen].* = @mulAdd(Vec, p3, vv, o3[d..][0..VecLen].*);
                            }
                            while (d < c.head_dim) : (d += 1) {
                                const vv = v_vec[d];
                                o0[d] += probs_blk[0][bi] * vv;
                                o1[d] += probs_blk[1][bi] * vv;
                                o2[d] += probs_blk[2][bi] * vv;
                                o3[d] += probs_blk[3][bi] * vv;
                            }
                        }
                    }

                    if (l_i[0] > 0.0) simdScale(o0, 1.0 / l_i[0]);
                    if (l_i[1] > 0.0) simdScale(o1, 1.0 / l_i[1]);
                    if (l_i[2] > 0.0) simdScale(o2, 1.0 / l_i[2]);
                    if (l_i[3] > 0.0) simdScale(o3, 1.0 / l_i[3]);
                }
            }

            while (qi < qi_end) : (qi += 1) {
                const q_vec = c.q[qi * d_model + h_off ..][0..c.head_dim];
                const out_vec = c.out[qi * d_model + h_off ..][0..c.head_dim];
                @memset(out_vec, 0.0);

                const max_k = if (c.causal) @min(c.k_len, c.q_offset + qi + 1) else c.k_len;
                if (max_k == 0) continue;

                if (capture_this and qi >= c.align_capture.?.first_row and qi - c.align_capture.?.first_row < (c.align_capture.?.row_count orelse c.q_len)) {
                    const probs_base = (captured_idx * (c.align_capture.?.row_count orelse c.q_len) + (qi - c.align_capture.?.first_row)) * c.k_len;
                    const probs = c.align_capture.?.probs_out.?[probs_base .. probs_base + c.k_len];
                    var m_val: f32 = -math.inf(f32);
                    // 4-key unrolled Q·K dot cuts Q loads by 4x on every DTW alignment head!
                    var ki: usize = 0;
                    while (ki + 4 <= max_k) : (ki += 4) {
                        const kv0 = c.k[(ki + 0) * d_model + h_off ..][0..c.head_dim];
                        const kv1 = c.k[(ki + 1) * d_model + h_off ..][0..c.head_dim];
                        const kv2 = c.k[(ki + 2) * d_model + h_off ..][0..c.head_dim];
                        const kv3 = c.k[(ki + 3) * d_model + h_off ..][0..c.head_dim];
                        var a0: Vec = @splat(0.0);
                        var a1: Vec = @splat(0.0);
                        var a2: Vec = @splat(0.0);
                        var a3: Vec = @splat(0.0);
                        var d: usize = 0;
                        while (d + VecLen <= c.head_dim) : (d += VecLen) {
                            const qv: Vec = q_vec[d..][0..VecLen].*;
                            a0 = @mulAdd(Vec, qv, kv0[d..][0..VecLen].*, a0);
                            a1 = @mulAdd(Vec, qv, kv1[d..][0..VecLen].*, a1);
                            a2 = @mulAdd(Vec, qv, kv2[d..][0..VecLen].*, a2);
                            a3 = @mulAdd(Vec, qv, kv3[d..][0..VecLen].*, a3);
                        }
                        var s0 = @reduce(.Add, a0);
                        var s1 = @reduce(.Add, a1);
                        var s2 = @reduce(.Add, a2);
                        var s3 = @reduce(.Add, a3);
                        while (d < c.head_dim) : (d += 1) {
                            const qv = q_vec[d];
                            s0 += qv * kv0[d];
                            s1 += qv * kv1[d];
                            s2 += qv * kv2[d];
                            s3 += qv * kv3[d];
                        }
                        s0 *= scale;
                        s1 *= scale;
                        s2 *= scale;
                        s3 *= scale;
                        probs[ki + 0] = s0;
                        probs[ki + 1] = s1;
                        probs[ki + 2] = s2;
                        probs[ki + 3] = s3;
                        m_val = @max(m_val, @max(@max(s0, s1), @max(s2, s3)));
                    }
                    while (ki < max_k) : (ki += 1) {
                        const k_vec = c.k[ki * d_model + h_off ..][0..c.head_dim];
                        const s = simdDot(q_vec, k_vec) * scale;
                        probs[ki] = s;
                        if (s > m_val) m_val = s;
                    }
                    if (max_k < c.k_len) @memset(probs[max_k..c.k_len], 0.0);
                    const mv: Vec = @splat(m_val);
                    var l_acc: Vec = @splat(0.0);
                    ki = 0;
                    while (ki + VecLen <= max_k) : (ki += VecLen) {
                        const pv = @exp(@as(Vec, probs[ki..][0..VecLen].*) - mv);
                        probs[ki..][0..VecLen].* = pv;
                        l_acc += pv;
                    }
                    var l_val: f32 = @reduce(.Add, l_acc);
                    while (ki < max_k) : (ki += 1) {
                        const p = @exp(probs[ki] - m_val);
                        probs[ki] = p;
                        l_val += p;
                    }
                    const inv_l = 1.0 / l_val;
                    simdScale(probs[0..max_k], inv_l);
                    // 4-key unrolled P·V accumulation cuts out_vec load-store traffic by 4x!
                    var k_idx: usize = 0;
                    while (k_idx + 4 <= max_k) : (k_idx += 4) {
                        const v0 = c.v[(k_idx + 0) * d_model + h_off ..][0..c.head_dim];
                        const v1 = c.v[(k_idx + 1) * d_model + h_off ..][0..c.head_dim];
                        const v2 = c.v[(k_idx + 2) * d_model + h_off ..][0..c.head_dim];
                        const v3 = c.v[(k_idx + 3) * d_model + h_off ..][0..c.head_dim];
                        const p0: Vec = @splat(probs[k_idx + 0]);
                        const p1: Vec = @splat(probs[k_idx + 1]);
                        const p2: Vec = @splat(probs[k_idx + 2]);
                        const p3: Vec = @splat(probs[k_idx + 3]);
                        var d: usize = 0;
                        while (d + VecLen <= c.head_dim) : (d += VecLen) {
                            var ov: Vec = out_vec[d..][0..VecLen].*;
                            ov = @mulAdd(Vec, p0, v0[d..][0..VecLen].*, ov);
                            ov = @mulAdd(Vec, p1, v1[d..][0..VecLen].*, ov);
                            ov = @mulAdd(Vec, p2, v2[d..][0..VecLen].*, ov);
                            ov = @mulAdd(Vec, p3, v3[d..][0..VecLen].*, ov);
                            out_vec[d..][0..VecLen].* = ov;
                        }
                        while (d < c.head_dim) : (d += 1) {
                            out_vec[d] += probs[k_idx + 0] * v0[d] + probs[k_idx + 1] * v1[d] +
                                probs[k_idx + 2] * v2[d] + probs[k_idx + 3] * v3[d];
                        }
                    }
                    while (k_idx < max_k) : (k_idx += 1) {
                        simdAxpy(out_vec, probs[k_idx], c.v[k_idx * d_model + h_off ..][0..c.head_dim]);
                    }
                    continue;
                }

                // SIMD Flash-Style online softmax over BC=64 key tiles (L1-resident, zero alloc!)
                // 4-key unrolled Q·K and P·V loops cut Q loads and out_vec load-stores by 4x on M=1 decode!
                var m_i: f32 = -math.inf(f32);
                var l_i: f32 = 0.0;
                var scores: [BC]f32 = undefined;
                var probs_blk: [BC]f32 = undefined;

                var k0: usize = 0;
                while (k0 < max_k) : (k0 += BC) {
                    const k_end = @min(max_k, k0 + BC);
                    const blk_len = k_end - k0;

                    var m_blk: f32 = -math.inf(f32);
                    var bi: usize = 0;
                    while (bi + 4 <= blk_len) : (bi += 4) {
                        const kv0 = c.k[(k0 + bi + 0) * d_model + h_off ..][0..c.head_dim];
                        const kv1 = c.k[(k0 + bi + 1) * d_model + h_off ..][0..c.head_dim];
                        const kv2 = c.k[(k0 + bi + 2) * d_model + h_off ..][0..c.head_dim];
                        const kv3 = c.k[(k0 + bi + 3) * d_model + h_off ..][0..c.head_dim];
                        var a0: Vec = @splat(0.0);
                        var a1: Vec = @splat(0.0);
                        var a2: Vec = @splat(0.0);
                        var a3: Vec = @splat(0.0);
                        var d: usize = 0;
                        while (d + VecLen <= c.head_dim) : (d += VecLen) {
                            const qv: Vec = q_vec[d..][0..VecLen].*;
                            a0 = @mulAdd(Vec, qv, kv0[d..][0..VecLen].*, a0);
                            a1 = @mulAdd(Vec, qv, kv1[d..][0..VecLen].*, a1);
                            a2 = @mulAdd(Vec, qv, kv2[d..][0..VecLen].*, a2);
                            a3 = @mulAdd(Vec, qv, kv3[d..][0..VecLen].*, a3);
                        }
                        var s0 = @reduce(.Add, a0);
                        var s1 = @reduce(.Add, a1);
                        var s2 = @reduce(.Add, a2);
                        var s3 = @reduce(.Add, a3);
                        while (d < c.head_dim) : (d += 1) {
                            const qv = q_vec[d];
                            s0 += qv * kv0[d];
                            s1 += qv * kv1[d];
                            s2 += qv * kv2[d];
                            s3 += qv * kv3[d];
                        }
                        s0 *= scale;
                        s1 *= scale;
                        s2 *= scale;
                        s3 *= scale;
                        scores[bi + 0] = s0;
                        scores[bi + 1] = s1;
                        scores[bi + 2] = s2;
                        scores[bi + 3] = s3;
                        m_blk = @max(m_blk, @max(@max(s0, s1), @max(s2, s3)));
                    }
                    while (bi < blk_len) : (bi += 1) {
                        const k_vec = c.k[(k0 + bi) * d_model + h_off ..][0..c.head_dim];
                        const s = simdDot(q_vec, k_vec) * scale;
                        scores[bi] = s;
                        if (s > m_blk) m_blk = s;
                    }

                    const m_new = @max(m_i, m_blk);
                    const alpha = if (m_i == -math.inf(f32)) @as(f32, 0.0) else @exp(m_i - m_new);
                    if (alpha != 1.0) {
                        simdScale(out_vec, alpha);
                        l_i *= alpha;
                    }

                    const mv: Vec = @splat(m_new);
                    var l_acc: Vec = @splat(0.0);
                    bi = 0;
                    while (bi + VecLen <= blk_len) : (bi += VecLen) {
                        const pv = @exp(@as(Vec, scores[bi..][0..VecLen].*) - mv);
                        probs_blk[bi..][0..VecLen].* = pv;
                        l_acc += pv;
                    }
                    var l_blk: f32 = @reduce(.Add, l_acc);
                    while (bi < blk_len) : (bi += 1) {
                        const p = @exp(scores[bi] - m_new);
                        probs_blk[bi] = p;
                        l_blk += p;
                    }
                    var b_idx: usize = 0;
                    while (b_idx + 4 <= blk_len) : (b_idx += 4) {
                        const v0 = c.v[(k0 + b_idx + 0) * d_model + h_off ..][0..c.head_dim];
                        const v1 = c.v[(k0 + b_idx + 1) * d_model + h_off ..][0..c.head_dim];
                        const v2 = c.v[(k0 + b_idx + 2) * d_model + h_off ..][0..c.head_dim];
                        const v3 = c.v[(k0 + b_idx + 3) * d_model + h_off ..][0..c.head_dim];
                        const p0: Vec = @splat(probs_blk[b_idx + 0]);
                        const p1: Vec = @splat(probs_blk[b_idx + 1]);
                        const p2: Vec = @splat(probs_blk[b_idx + 2]);
                        const p3: Vec = @splat(probs_blk[b_idx + 3]);
                        var d: usize = 0;
                        while (d + VecLen <= c.head_dim) : (d += VecLen) {
                            var ov: Vec = out_vec[d..][0..VecLen].*;
                            ov = @mulAdd(Vec, p0, v0[d..][0..VecLen].*, ov);
                            ov = @mulAdd(Vec, p1, v1[d..][0..VecLen].*, ov);
                            ov = @mulAdd(Vec, p2, v2[d..][0..VecLen].*, ov);
                            ov = @mulAdd(Vec, p3, v3[d..][0..VecLen].*, ov);
                            out_vec[d..][0..VecLen].* = ov;
                        }
                        while (d < c.head_dim) : (d += 1) {
                            out_vec[d] += probs_blk[b_idx + 0] * v0[d] + probs_blk[b_idx + 1] * v1[d] +
                                probs_blk[b_idx + 2] * v2[d] + probs_blk[b_idx + 3] * v3[d];
                        }
                    }
                    while (b_idx < blk_len) : (b_idx += 1) {
                        simdAxpy(out_vec, probs_blk[b_idx], c.v[(k0 + b_idx) * d_model + h_off ..][0..c.head_dim]);
                    }
                    m_i = m_new;
                    l_i += l_blk;
                }

                if (l_i > 0.0) {
                    simdScale(out_vec, 1.0 / l_i);
                }
            }
        }
    }.exec;

    const total_tasks = n_heads * n_q_tiles;
    var ctx = Ctx{
        .q = q,
        .k = k,
        .v = v,
        .out = out,
        .q_len = q_len,
        .k_len = k_len,
        .n_heads = n_heads,
        .head_dim = head_dim,
        .q_tile = q_tile,
        .n_q_tiles = n_q_tiles,
        .causal = causal,
        .q_offset = q_offset,
        .align_capture = align_capture,
    };

    const attn_work = q_len * k_len * head_dim * n_heads;
    const eff_workers = @min(@max(n_threads, 1), attn_work / 262_144 + 1);
    if (eff_workers > 1 and total_tasks > 1) {
        thread_pool.parallelFor(total_tasks, 1, eff_workers, @ptrCast(&ctx), runTile);
    } else {
        for (0..total_tasks) |ti| runTile(@ptrCast(&ctx), ti);
    }
}

pub fn softmaxInplace(logits: []f32) void {
    if (logits.len == 0) return;
    var mv: Vec = @splat(-math.inf(f32));
    var i: usize = 0;
    while (i + VecLen <= logits.len) : (i += VecLen) {
        mv = @max(mv, @as(Vec, logits[i..][0..VecLen].*));
    }
    var m: f32 = @reduce(.Max, mv);
    while (i < logits.len) : (i += 1) {
        if (logits[i] > m) m = logits[i];
    }
    const m_splat: Vec = @splat(m);
    var sum_v: Vec = @splat(0.0);
    i = 0;
    while (i + VecLen <= logits.len) : (i += VecLen) {
        const ev = @exp(@as(Vec, logits[i..][0..VecLen].*) - m_splat);
        logits[i..][0..VecLen].* = ev;
        sum_v += ev;
    }
    var sum: f64 = @reduce(.Add, sum_v);
    while (i < logits.len) : (i += 1) {
        const e = @exp(logits[i] - m);
        logits[i] = e;
        sum += e;
    }
    const inv: f32 = @floatCast(1.0 / sum);
    simdScale(logits, inv);
}

pub fn logSoftmaxInplace(logits: []f32) void {
    if (logits.len == 0) return;
    var mv: Vec = @splat(-math.inf(f32));
    var i: usize = 0;
    while (i + VecLen <= logits.len) : (i += VecLen) {
        mv = @max(mv, @as(Vec, logits[i..][0..VecLen].*));
    }
    var m: f32 = @reduce(.Max, mv);
    while (i < logits.len) : (i += 1) {
        if (logits[i] > m) m = logits[i];
    }
    // SIMD-block cutoff skip (`v < m - 22.0` contributes < 2.8e-10) for 10x+ faster 51k-vocab logSoftmax!
    const cutoff = m - 22.0;
    const cut_v: Vec = @splat(cutoff);
    var sum: f64 = 0.0;
    i = 0;
    while (i + VecLen <= logits.len) : (i += VecLen) {
        const v: Vec = logits[i..][0..VecLen].*;
        if (@reduce(.Or, v > cut_v)) {
            const arr: [VecLen]f32 = v;
            inline for (0..VecLen) |lane| {
                if (arr[lane] > cutoff) sum += @exp(@as(f64, arr[lane] - m));
            }
        }
    }
    while (i < logits.len) : (i += 1) {
        if (logits[i] > cutoff) sum += @exp(@as(f64, logits[i] - m));
    }
    const log_z: f32 = m + @as(f32, @floatCast(@log(sum)));
    const lz_v: Vec = @splat(log_z);
    i = 0;
    while (i + VecLen <= logits.len) : (i += VecLen) {
        logits[i..][0..VecLen].* = @as(Vec, logits[i..][0..VecLen].*) - lz_v;
    }
    while (i < logits.len) : (i += 1) logits[i] -= log_z;
}

test "flashAttention matches naive dense attention to 1e-5 (bidirectional and causal)" {
    const a = std.testing.allocator;
    const QLen = 19;
    const KLen = 73;
    const Heads = 3;
    const HDim = 16;
    const D = Heads * HDim;

    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();
    const q = try a.alloc(f32, QLen * D);
    defer a.free(q);
    const k = try a.alloc(f32, KLen * D);
    defer a.free(k);
    const v = try a.alloc(f32, KLen * D);
    defer a.free(v);
    const out_flash = try a.alloc(f32, QLen * D);
    defer a.free(out_flash);
    const out_ref = try a.alloc(f32, QLen * D);
    defer a.free(out_ref);

    for (q) |*x| x.* = rng.float(f32) * 2.0 - 1.0;
    for (k) |*x| x.* = rng.float(f32) * 2.0 - 1.0;
    for (v) |*x| x.* = rng.float(f32) * 2.0 - 1.0;

    // Bidirectional
    flashAttention(q, k, v, out_flash, QLen, KLen, Heads, HDim, false, 0, null);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HDim)));
    const scores = try a.alloc(f32, KLen);
    defer a.free(scores);
    for (0..Heads) |h| {
        const hoff = h * HDim;
        for (0..QLen) |qi| {
            for (0..KLen) |ki| {
                var s: f32 = 0;
                for (0..HDim) |d| s += q[qi * D + hoff + d] * k[ki * D + hoff + d];
                scores[ki] = s * scale;
            }
            softmaxInplace(scores);
            for (0..HDim) |d| {
                var acc: f32 = 0;
                for (0..KLen) |ki| acc += scores[ki] * v[ki * D + hoff + d];
                out_ref[qi * D + hoff + d] = acc;
            }
        }
    }
    for (out_ref, out_flash) |r, f| try std.testing.expectApproxEqAbs(r, f, 1e-5);

    // Causal WITHOUT capture (exercises 4-query-row tiled causal fast path!) vs naive causal dense reference
    flashAttention(q, k, v, out_flash, QLen, KLen, Heads, HDim, true, 5, null);
    for (0..Heads) |h| {
        const hoff = h * HDim;
        for (0..QLen) |qi| {
            const max_k = @min(KLen, 5 + qi + 1);
            for (0..max_k) |ki| {
                var s: f32 = 0;
                for (0..HDim) |d| s += q[qi * D + hoff + d] * k[ki * D + hoff + d];
                scores[ki] = s * scale;
            }
            softmaxInplace(scores[0..max_k]);
            for (0..HDim) |d| {
                var acc: f32 = 0;
                for (0..max_k) |ki| acc += scores[ki] * v[ki * D + hoff + d];
                out_ref[qi * D + hoff + d] = acc;
            }
        }
    }
    for (out_ref, out_flash) |r, f| try std.testing.expectApproxEqAbs(r, f, 1e-5);

    // Causal with alignment capture
    const cap_probs = try a.alloc(f32, QLen * KLen);
    defer a.free(cap_probs);
    flashAttention(q, k, v, out_flash, QLen, KLen, Heads, HDim, true, 5, .{ .head_mask = 1 << 1, .probs_out = cap_probs });
    // Head 1 row 0 probability sum must equal 1.0 and positions > 5 must be 0.0
    var psum: f32 = 0;
    for (0..6) |ki| psum += cap_probs[ki];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), psum, 1e-5);
    for (6..KLen) |ki| try std.testing.expectEqual(@as(f32, 0.0), cap_probs[ki]);

    // Verify conv1dSeqToSeqEx matches conv1dSeqFirst on transposed input to 1e-5!
    const InCh = 8;
    const OutCh = 6;
    const InLen = 10;
    const OutLen = (InLen + 2 - 3) / 2 + 1;
    var in_cf: [InCh * InLen]f32 = undefined;
    var in_sf: [InLen * InCh]f32 = undefined;
    for (0..InCh) |ch| {
        for (0..InLen) |t| {
            const val = rng.float(f32) * 2.0 - 1.0;
            in_cf[ch * InLen + t] = val;
            in_sf[t * InCh + ch] = val;
        }
    }
    var w_f32: [OutCh * InCh * 3]f32 = undefined;
    for (&w_f32) |*x| x.* = rng.float(f32) - 0.5;
    var wm = try WeightMatrix.fromF32(a, OutCh, InCh * 3, &w_f32);
    defer wm.deinit(a);
    var y_ref: [OutLen * OutCh]f32 = undefined;
    var y_s2s: [OutLen * OutCh]f32 = undefined;
    try conv1dSeqFirst(a, &in_cf, InCh, InLen, &wm, null, 3, 2, 1, &y_ref, 1);
    try conv1dSeqToSeqEx(a, &in_sf, InCh, InLen, &wm, null, 3, 2, 1, &y_s2s, null, 1);
    for (y_ref, y_s2s) |r, s| try std.testing.expectApproxEqAbs(r, s, 1e-5);
}
