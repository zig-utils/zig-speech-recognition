//! 3-tier compute kernels: cache-blocked SIMD SGEMM (AVX2/FMA 8-wide & NEON 4-wide),
//! optional Apple Accelerate AMX BLAS (`-Daccelerate=true`), optional Apple Metal GPU
//! (`-Dmetal=true`), multi-threaded quantized linear projection (`linearForward`) with
//! Q8_0 activation pre-quantization, and fused LoRA residual application!
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const quant = @import("quant.zig");
const tensor_mod = @import("Tensor.zig");
const metal = @import("metal.zig");
const thread_pool = @import("thread_pool.zig");

// Bounded conversion lanes for transient weights and cache misses. Scratch
// never aliases another request and is released before adapter application.
const ConversionLane = struct {
    var pool: [4]ConversionLane = @splat(.{});
    var next: std.atomic.Value(usize) = .init(0);
    lock: std.Io.Mutex = .init,
    data: [256 * 1024]f32 = undefined,
};

const WeightMatrix = tensor_mod.WeightMatrix;

const CblasRowMajor: c_int = 101;
const CblasNoTrans: c_int = 111;
const CblasTrans: c_int = 112;

extern "c" fn cblas_sgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

const VecLen = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

/// General matrix multiply: `C = alpha * op(A) * op(B) + beta * C` (row-major).
pub fn sgemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: []const f32,
    lda: usize,
    b: []const f32,
    ldb: usize,
    beta: f32,
    c: []f32,
    ldc: usize,
) void {
    if (m == 0 or n == 0) return;

    if (comptime build_options.use_accelerate and builtin.os.tag == .macos) {
        if (m * n * k >= 16_384) {
            cblas_sgemm(
                CblasRowMajor,
                if (trans_a) CblasTrans else CblasNoTrans,
                if (trans_b) CblasTrans else CblasNoTrans,
                @intCast(m),
                @intCast(n),
                @intCast(k),
                alpha,
                a.ptr,
                @intCast(lda),
                b.ptr,
                @intCast(ldb),
                beta,
                c.ptr,
                @intCast(ldc),
            );
            return;
        }
    }

    if (beta == 0.0) {
        for (0..m) |i| @memset(c[i * ldc .. i * ldc + n], 0.0);
    } else if (beta != 1.0) {
        for (0..m) |i| {
            for (c[i * ldc .. i * ldc + n]) |*v| v.* *= beta;
        }
    }
    if (k == 0 or alpha == 0.0) return;

    if (!trans_a and !trans_b) {
        sgemmNN(m, n, k, alpha, a, lda, b, ldb, c, ldc);
    } else if (!trans_a and trans_b) {
        sgemmNT(m, n, k, alpha, a, lda, b, ldb, c, ldc);
    } else if (trans_a and !trans_b) {
        sgemmTN(m, n, k, alpha, a, lda, b, ldb, c, ldc);
    } else {
        sgemmTT(m, n, k, alpha, a, lda, b, ldb, c, ldc);
    }
}

fn sgemmNN(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    const BM: usize = 64;
    const BK: usize = 128;
    const BN: usize = 128;

    var row0: usize = 0;
    while (row0 < m) : (row0 += BM) {
        const i_end = @min(m, row0 + BM);
        var p0: usize = 0;
        while (p0 < k) : (p0 += BK) {
            const p_end = @min(k, p0 + BK);
            var j0: usize = 0;
            while (j0 < n) : (j0 += BN) {
                const j_end = @min(n, j0 + BN);
                var i = row0;
                while (i + 4 <= i_end) : (i += 4) {
                    var j = j0;
                    while (j + VecLen <= j_end) : (j += VecLen) {
                        var c0: Vec = c[(i + 0) * ldc + j ..][0..VecLen].*;
                        var c1: Vec = c[(i + 1) * ldc + j ..][0..VecLen].*;
                        var c2: Vec = c[(i + 2) * ldc + j ..][0..VecLen].*;
                        var c3: Vec = c[(i + 3) * ldc + j ..][0..VecLen].*;
                        for (p0..p_end) |p| {
                            const bv: Vec = b[p * ldb + j ..][0..VecLen].*;
                            c0 = @mulAdd(Vec, @splat(alpha * a[(i + 0) * lda + p]), bv, c0);
                            c1 = @mulAdd(Vec, @splat(alpha * a[(i + 1) * lda + p]), bv, c1);
                            c2 = @mulAdd(Vec, @splat(alpha * a[(i + 2) * lda + p]), bv, c2);
                            c3 = @mulAdd(Vec, @splat(alpha * a[(i + 3) * lda + p]), bv, c3);
                        }
                        c[(i + 0) * ldc + j ..][0..VecLen].* = c0;
                        c[(i + 1) * ldc + j ..][0..VecLen].* = c1;
                        c[(i + 2) * ldc + j ..][0..VecLen].* = c2;
                        c[(i + 3) * ldc + j ..][0..VecLen].* = c3;
                    }
                    while (j < j_end) : (j += 1) {
                        var s0 = c[(i + 0) * ldc + j];
                        var s1 = c[(i + 1) * ldc + j];
                        var s2 = c[(i + 2) * ldc + j];
                        var s3 = c[(i + 3) * ldc + j];
                        for (p0..p_end) |p| {
                            const bv = alpha * b[p * ldb + j];
                            s0 += a[(i + 0) * lda + p] * bv;
                            s1 += a[(i + 1) * lda + p] * bv;
                            s2 += a[(i + 2) * lda + p] * bv;
                            s3 += a[(i + 3) * lda + p] * bv;
                        }
                        c[(i + 0) * ldc + j] = s0;
                        c[(i + 1) * ldc + j] = s1;
                        c[(i + 2) * ldc + j] = s2;
                        c[(i + 3) * ldc + j] = s3;
                    }
                }
                while (i < i_end) : (i += 1) {
                    var j = j0;
                    while (j + VecLen <= j_end) : (j += VecLen) {
                        var cv: Vec = c[i * ldc + j ..][0..VecLen].*;
                        for (p0..p_end) |p| {
                            cv = @mulAdd(Vec, @splat(alpha * a[i * lda + p]), b[p * ldb + j ..][0..VecLen].*, cv);
                        }
                        c[i * ldc + j ..][0..VecLen].* = cv;
                    }
                    while (j < j_end) : (j += 1) {
                        var acc = c[i * ldc + j];
                        for (p0..p_end) |p| acc += alpha * a[i * lda + p] * b[p * ldb + j];
                        c[i * ldc + j] = acc;
                    }
                }
            }
        }
    }
}

fn sgemmNT(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    sgemmNTRows(0, m, n, k, alpha, a, lda, b, ldb, c, ldc);
}

/// 4x4 register-blocked SIMD `C[row_start..row_end, 0..n] += alpha * A @ B^T`:
/// Shares each loaded B row across 4 A rows AND each A row across 4 B rows (4x lower memory traffic!).
fn sgemmNTRows(row_start: usize, row_end: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    var i = row_start;
    while (i + 4 <= row_end) : (i += 4) {
        const a0 = a[(i + 0) * lda .. (i + 0) * lda + k];
        const a1 = a[(i + 1) * lda .. (i + 1) * lda + k];
        const a2 = a[(i + 2) * lda .. (i + 2) * lda + k];
        const a3 = a[(i + 3) * lda .. (i + 3) * lda + k];
        var j: usize = 0;
        while (j + 4 <= n) : (j += 4) {
            const b0 = b[(j + 0) * ldb .. (j + 0) * ldb + k];
            const b1 = b[(j + 1) * ldb .. (j + 1) * ldb + k];
            const b2 = b[(j + 2) * ldb .. (j + 2) * ldb + k];
            const b3 = b[(j + 3) * ldb .. (j + 3) * ldb + k];
            var v: [4][4]Vec = @splat(@splat(@as(Vec, @splat(0.0))));
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                const av = [4]Vec{ a0[p..][0..VecLen].*, a1[p..][0..VecLen].*, a2[p..][0..VecLen].*, a3[p..][0..VecLen].* };
                const bv = [4]Vec{ b0[p..][0..VecLen].*, b1[p..][0..VecLen].*, b2[p..][0..VecLen].*, b3[p..][0..VecLen].* };
                inline for (0..4) |mi| {
                    inline for (0..4) |ni| {
                        v[mi][ni] = @mulAdd(Vec, av[mi], bv[ni], v[mi][ni]);
                    }
                }
            }
            var s: [4][4]f32 = undefined;
            inline for (0..4) |mi| {
                inline for (0..4) |ni| s[mi][ni] = @reduce(.Add, v[mi][ni]);
            }
            while (p < k) : (p += 1) {
                const as_s = [4]f32{ a0[p], a1[p], a2[p], a3[p] };
                const bs_s = [4]f32{ b0[p], b1[p], b2[p], b3[p] };
                inline for (0..4) |mi| {
                    inline for (0..4) |ni| s[mi][ni] += as_s[mi] * bs_s[ni];
                }
            }
            inline for (0..4) |mi| {
                const crow = c[(i + mi) * ldc + j ..][0..4];
                inline for (0..4) |ni| crow[ni] += alpha * s[mi][ni];
            }
        }
        while (j < n) : (j += 1) {
            const brow = b[j * ldb .. j * ldb + k];
            var v0: Vec = @splat(0.0);
            var v1: Vec = @splat(0.0);
            var v2: Vec = @splat(0.0);
            var v3: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                const bv: Vec = brow[p..][0..VecLen].*;
                v0 = @mulAdd(Vec, a0[p..][0..VecLen].*, bv, v0);
                v1 = @mulAdd(Vec, a1[p..][0..VecLen].*, bv, v1);
                v2 = @mulAdd(Vec, a2[p..][0..VecLen].*, bv, v2);
                v3 = @mulAdd(Vec, a3[p..][0..VecLen].*, bv, v3);
            }
            var s0 = @reduce(.Add, v0);
            var s1 = @reduce(.Add, v1);
            var s2 = @reduce(.Add, v2);
            var s3 = @reduce(.Add, v3);
            while (p < k) : (p += 1) {
                const bv = brow[p];
                s0 += a0[p] * bv;
                s1 += a1[p] * bv;
                s2 += a2[p] * bv;
                s3 += a3[p] * bv;
            }
            c[(i + 0) * ldc + j] += alpha * s0;
            c[(i + 1) * ldc + j] += alpha * s1;
            c[(i + 2) * ldc + j] += alpha * s2;
            c[(i + 3) * ldc + j] += alpha * s3;
        }
    }
    while (i < row_end) : (i += 1) {
        const arow = a[i * lda .. i * lda + k];
        var j: usize = 0;
        while (j + 4 <= n) : (j += 4) {
            const b0 = b[(j + 0) * ldb .. (j + 0) * ldb + k];
            const b1 = b[(j + 1) * ldb .. (j + 1) * ldb + k];
            const b2 = b[(j + 2) * ldb .. (j + 2) * ldb + k];
            const b3 = b[(j + 3) * ldb .. (j + 3) * ldb + k];
            var v0: Vec = @splat(0.0);
            var v1: Vec = @splat(0.0);
            var v2: Vec = @splat(0.0);
            var v3: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                const av: Vec = arow[p..][0..VecLen].*;
                v0 = @mulAdd(Vec, av, b0[p..][0..VecLen].*, v0);
                v1 = @mulAdd(Vec, av, b1[p..][0..VecLen].*, v1);
                v2 = @mulAdd(Vec, av, b2[p..][0..VecLen].*, v2);
                v3 = @mulAdd(Vec, av, b3[p..][0..VecLen].*, v3);
            }
            var s0 = @reduce(.Add, v0);
            var s1 = @reduce(.Add, v1);
            var s2 = @reduce(.Add, v2);
            var s3 = @reduce(.Add, v3);
            while (p < k) : (p += 1) {
                const av = arow[p];
                s0 += av * b0[p];
                s1 += av * b1[p];
                s2 += av * b2[p];
                s3 += av * b3[p];
            }
            c[i * ldc + j + 0] += alpha * s0;
            c[i * ldc + j + 1] += alpha * s1;
            c[i * ldc + j + 2] += alpha * s2;
            c[i * ldc + j + 3] += alpha * s3;
        }
        while (j < n) : (j += 1) {
            const brow = b[j * ldb .. j * ldb + k];
            var v: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                v = @mulAdd(Vec, arow[p..][0..VecLen].*, brow[p..][0..VecLen].*, v);
            }
            var s = @reduce(.Add, v);
            while (p < k) : (p += 1) s += arow[p] * brow[p];
            c[i * ldc + j] += alpha * s;
        }
    }
}

fn sgemmTN(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    for (0..k) |p| {
        const brow = b[p * ldb .. p * ldb + n];
        for (0..m) |i| {
            const a_val = alpha * a[p * lda + i];
            const av: Vec = @splat(a_val);
            const crow = c[i * ldc .. i * ldc + n];
            var j: usize = 0;
            while (j + VecLen <= n) : (j += VecLen) {
                crow[j..][0..VecLen].* = @mulAdd(Vec, av, brow[j..][0..VecLen].*, crow[j..][0..VecLen].*);
            }
            while (j < n) : (j += 1) crow[j] += a_val * brow[j];
        }
    }
}

fn sgemmTT(m: usize, n: usize, k: usize, alpha: f32, a: []const f32, lda: usize, b: []const f32, ldb: usize, c: []f32, ldc: usize) void {
    for (0..m) |i| {
        for (0..n) |j| {
            var s: f32 = 0.0;
            for (0..k) |p| s += a[p * lda + i] * b[j * ldb + p];
            c[i * ldc + j] += alpha * s;
        }
    }
}

/// Linear projection: `Y[m, n] = X[m, k] @ W[n, k]^T + bias[n] (+ LoRA residual if attached)`.
/// Automatically dispatches across Metal GPU → Apple Accelerate AMX (including tiled quantized/F16!)
/// → multi-threaded 4×4 cache-tiled SIMD/Quant kernels!
pub fn linearForward(
    m: usize,
    w: *const WeightMatrix,
    x: []const f32,
    bias: ?[]const f32,
    y: []f32,
    n_threads: usize,
) void {
    linearForwardEx(m, w, x, bias, y, 0, w.rows, null, n_threads);
}

/// Linear projection over a caller-owned reusable `q8_scratch` buffer and optional output row range
/// `[row_start, row_end)`. Eliminates per-layer `smp_allocator` alloc/free syscalls in Whisper's
/// encoder AND allows skipping 50,256 suppressed rows on timestamp-only decoder steps!
pub fn linearForwardEx(
    m: usize,
    w: *const WeightMatrix,
    x: []const f32,
    bias: ?[]const f32,
    y: []f32,
    row_start: usize,
    row_end_raw: usize,
    q8_scratch: ?[]u8,
    n_threads: usize,
) void {
    const n = w.rows;
    const k = w.cols;
    const row_end = @min(n, row_end_raw);
    if (m == 0 or n == 0 or k == 0 or row_start >= row_end) return;
    const full_range = (row_start == 0 and row_end == n);

    // Tier 3: Optional Apple Metal GPU dispatch (full matrix only)
    if (full_range and metal.matmulStored(w.gpu, w.qtype, m, n, k, x, w.bytes, bias, y)) {
        applyLoraResidual(m, w, x, y);
        return;
    }

    // Tier 2: FP32 fast path (uses Apple Accelerate AMX when enabled, else multi-threaded 4x4 SIMD SGEMM!)
    if (full_range and w.qtype == .f32) {
        const wf = w.asF32().?;
        const f32_workers: usize = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
        const use_amx = (comptime build_options.use_accelerate and builtin.os.tag == .macos) and (m * n * k >= 16_384);
        if (!use_amx and f32_workers > 1 and m >= 8 and m * n * k >= 262_144) {
            const tile_m: usize = 8;
            const n_tiles = (m + tile_m - 1) / tile_m;
            const F32Ctx = struct { m: usize, n: usize, k: usize, x: []const f32, wf: []const f32, bias: ?[]const f32, y: []f32 };
            var fctx = F32Ctx{ .m = m, .n = n, .k = k, .x = x, .wf = wf, .bias = bias, .y = y };
            thread_pool.parallelFor(n_tiles, 1, f32_workers, @ptrCast(&fctx), struct {
                fn run(raw: *anyopaque, ti: usize) void {
                    const c: *const F32Ctx = @ptrCast(@alignCast(raw));
                    const r0 = ti * tile_m;
                    const r1 = @min(c.m, r0 + tile_m);
                    @memset(c.y[r0 * c.n .. r1 * c.n], 0.0);
                    sgemmNTRows(r0, r1, c.n, c.k, 1.0, c.x, c.k, c.wf, c.k, c.y, c.n);
                    if (c.bias) |b| addBiasSimd(r1 - r0, c.n, b, c.y[r0 * c.n .. r1 * c.n]);
                }
            }.run);
        } else if (!use_amx and f32_workers > 1 and m < 8 and m * n * k >= 262_144) {
            // M=1..7 wide-N (e.g. 51,865-row FP32 vocab head!): shard N across cores!
            const tile_n: usize = 32;
            const n_tiles = (n + tile_n - 1) / tile_n;
            const steal_chunk = @min(@as(usize, 16), @max(@as(usize, 1), n_tiles / (f32_workers * 8)));
            const F32NCtx = struct { m: usize, n: usize, k: usize, x: []const f32, wf: []const f32, bias: ?[]const f32, y: []f32 };
            var fctx = F32NCtx{ .m = m, .n = n, .k = k, .x = x, .wf = wf, .bias = bias, .y = y };
            thread_pool.parallelFor(n_tiles, steal_chunk, f32_workers, @ptrCast(&fctx), struct {
                fn run(raw: *anyopaque, ti: usize) void {
                    const c: *const F32NCtx = @ptrCast(@alignCast(raw));
                    const j0 = ti * tile_n;
                    const j1 = @min(c.n, j0 + tile_n);
                    const cols = j1 - j0;
                    for (0..c.m) |ri| @memset(c.y[ri * c.n + j0 .. ri * c.n + j1], 0.0);
                    sgemmNTRows(0, c.m, cols, c.k, 1.0, c.x, c.k, c.wf[j0 * c.k .. j1 * c.k], c.k, c.y[j0..], c.n);
                    if (c.bias) |b| {
                        for (0..c.m) |ri| {
                            const yrow = c.y[ri * c.n + j0 .. ri * c.n + j1];
                            for (0..cols) |o| yrow[o] += b[j0 + o];
                        }
                    }
                }
            }.run);
        } else {
            sgemm(false, true, m, n, k, 1.0, x, k, wf, k, 0.0, y, n);
            addBiasSimd(m, n, bias, y);
        }
        applyLoraResidual(m, w, x, y);
        return;
    }

    // Tier 2b: Apple Accelerate AMX tiled dequant-SGEMM for large-M encoder/prefill projections!
    // Parallel-dequantizes 256 weight rows at a time into L2 scratch and fires Apple AMX (~2 TFLOPS).
    if (comptime build_options.use_accelerate and builtin.os.tag == .macos) {
        if (full_range and m >= 32 and m * n * k >= 262_144) {
            if (w.pack) |p| if (p.get(w)) |wf| {
                sgemm(false, true, m, n, k, 1, x, k, wf, k, 0, y, n);
                addBiasSimd(m, n, bias, y);
                applyLoraResidual(m, w, x, y);
                return;
            };
            const lane = &ConversionLane.pool[ConversionLane.next.fetchAdd(1, .monotonic) % ConversionLane.pool.len];
            const tile_n = @min(n, 256, lane.data.len / k);
            if (tile_n > 0) {
                {
                    const io = std.Io.Threaded.global_single_threaded.io();
                    lane.lock.lockUncancelable(io);
                    defer lane.lock.unlock(io);
                    const w_tile = lane.data[0 .. tile_n * k];
                    const DeqCtx = struct { w: *const WeightMatrix, j0: usize, k: usize, dst: []f32 };
                    const amx_workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
                    var j0: usize = 0;
                    while (j0 < n) : (j0 += tile_n) {
                        const rows = @min(tile_n, n - j0);
                        if (amx_workers > 1 and rows >= 32) {
                            var dctx = DeqCtx{ .w = w, .j0 = j0, .k = k, .dst = w_tile };
                            thread_pool.parallelFor(rows, 16, amx_workers, @ptrCast(&dctx), struct {
                                fn run(raw: *anyopaque, r: usize) void {
                                    const c: *const DeqCtx = @ptrCast(@alignCast(raw));
                                    quant.dequantizeRow(c.w.qtype, c.w.rowSlice(c.j0 + r), c.dst[r * c.k .. (r + 1) * c.k]);
                                }
                            }.run);
                        } else {
                            for (0..rows) |r| {
                                quant.dequantizeRow(w.qtype, w.rowSlice(j0 + r), w_tile[r * k .. (r + 1) * k]);
                            }
                        }
                        cblas_sgemm(
                            CblasRowMajor,
                            CblasNoTrans,
                            CblasTrans,
                            @intCast(m),
                            @intCast(rows),
                            @intCast(k),
                            1.0,
                            x.ptr,
                            @intCast(k),
                            w_tile.ptr,
                            @intCast(k),
                            0.0,
                            y.ptr + j0,
                            @intCast(n),
                        );
                    }
                }
                addBiasSimd(m, n, bias, y);
                applyLoraResidual(m, w, x, y);
                return;
            }
        }
    }

    // Tier 1: Quantized/F16/BF16 fused 4x4 weight-reusing SIMD linear projection via persistent worker pool!
    // Pre-quantize all M activation rows into Q8_0 ONCE (parallelized for large encoder M!).
    const use_q8_act = switch (w.qtype) {
        .q8_0, .q4_0, .q4_1, .q5_0, .q5_1 => (k % 32 == 0) and (k <= 8192),
        .q4_k, .q5_k, .q6_k => (k % 256 == 0) and (k <= 8192),
        else => false,
    };
    const q_row_bytes: usize = if (use_q8_act) (k / 32) * 34 else 0;
    const total_q_bytes = m * q_row_bytes;

    var stack_q8: [8 * (8192 / 32) * 34]u8 = undefined;
    var heap_q8: ?[]u8 = null;
    defer if (heap_q8) |hb| std.heap.smp_allocator.free(hb);

    const workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    const x_q8_all: ?[]const u8 = if (use_q8_act) blk: {
        const dst: []u8 = if (q8_scratch != null and q8_scratch.?.len >= total_q_bytes)
            q8_scratch.?[0..total_q_bytes]
        else if (total_q_bytes <= stack_q8.len)
            stack_q8[0..total_q_bytes]
        else alloc_blk: {
            const hb = std.heap.smp_allocator.alloc(u8, total_q_bytes) catch break :blk null;
            heap_q8 = hb;
            break :alloc_blk hb;
        };
        if (workers > 1 and m >= 64) {
            const QCtx = struct { x: []const f32, dst: []u8, k: usize, q_row_bytes: usize };
            var qctx = QCtx{ .x = x, .dst = dst, .k = k, .q_row_bytes = q_row_bytes };
            thread_pool.parallelFor(m, 16, workers, @ptrCast(&qctx), struct {
                fn run(raw: *anyopaque, i: usize) void {
                    const c: *const QCtx = @ptrCast(@alignCast(raw));
                    quant.quantizeRowQ8_0(c.x[i * c.k .. (i + 1) * c.k], c.dst[i * c.q_row_bytes .. (i + 1) * c.q_row_bytes]);
                }
            }.run);
        } else {
            for (0..m) |i| {
                quant.quantizeRowQ8_0(x[i * k .. (i + 1) * k], dst[i * q_row_bytes .. (i + 1) * q_row_bytes]);
            }
        }
        break :blk dst;
    } else null;

    const active_rows = row_end - row_start;
    const work_macs = m * active_rows * k;
    const max_workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    // Scale thread count proportionally to compute volume so tiny M=1 decoder projections
    // (e.g. 384x384 = 147k MACs, ~6 us on 1 core with ARM64 SDOT) run inline with ZERO
    // cross-core barrier overhead, while big encoder GEMMs & 51,865-row vocab head use all cores!
    const eff_workers: usize = @min(max_workers, work_macs / 786_432 + 1);
    if (eff_workers <= 1) {
        linearQuantSlice(row_start, row_end, m, w, x, x_q8_all, q_row_bytes, bias, y);
    } else {
        // Tile N in blocks of 16 rows (aligned to 4x4 & 8-row SIMD microkernels).
        // Cap chunk size to 16 tiles (256 rows) so slow E-cores never create tail stragglers on 51k-row vocab!
        const tile_rows: usize = 16;
        const n_tiles = (active_rows + tile_rows - 1) / tile_rows;
        const steal_chunk = @min(@as(usize, 16), @max(@as(usize, 1), n_tiles / (eff_workers * 12)));
        const Ctx = struct {
            m: usize,
            row_start: usize,
            row_end: usize,
            w: *const WeightMatrix,
            x: []const f32,
            x_q8_all: ?[]const u8,
            q_row_bytes: usize,
            bias: ?[]const f32,
            y: []f32,
        };
        var ctx = Ctx{
            .m = m,
            .row_start = row_start,
            .row_end = row_end,
            .w = w,
            .x = x,
            .x_q8_all = x_q8_all,
            .q_row_bytes = q_row_bytes,
            .bias = bias,
            .y = y,
        };
        thread_pool.parallelFor(n_tiles, steal_chunk, eff_workers, @ptrCast(&ctx), struct {
            fn run(raw: *anyopaque, tile_idx: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                const start = c.row_start + tile_idx * tile_rows;
                const end = @min(c.row_end, start + tile_rows);
                linearQuantSlice(start, end, c.m, c.w, c.x, c.x_q8_all, c.q_row_bytes, c.bias, c.y);
            }
        }.run);
    }

    if (full_range) applyLoraResidual(m, w, x, y);
}

fn addBiasSimd(m: usize, n: usize, bias: ?[]const f32, y: []f32) void {
    const b = bias orelse return;
    for (0..m) |i| {
        const yrow = y[i * n .. (i + 1) * n];
        var j: usize = 0;
        while (j + VecLen <= n) : (j += VecLen) {
            const yv: Vec = yrow[j..][0..VecLen].*;
            const bv: Vec = b[j..][0..VecLen].*;
            yrow[j..][0..VecLen].* = yv + bv;
        }
        while (j < n) : (j += 1) yrow[j] += b[j];
    }
}

/// Target output for `linearForwardMulti` (shares ONE input `x` + ONE Q8_0 activation quantization
/// + ONE thread-pool barrier across multiple projections such as Q/K/V or multi-layer Cross-K/V!).
pub const LinearTarget = struct {
    w: *const WeightMatrix,
    bias: ?[]const f32,
    y: []f32,
};

/// Fused multi-projection linear forward sharing a single input `x[m, k]`:
/// Quantizes `x` into `Q8_0` ONCE and dispatches all targets in ONE thread-pool barrier!
/// Cuts activation quantization work by 3x on Q/K/V and up to 64x on `precomputeCrossKV`!
pub fn linearForwardMulti(
    m: usize,
    x: []const f32,
    targets: []const LinearTarget,
    n_threads: usize,
) void {
    linearForwardMultiEx(m, x, targets, null, n_threads);
}

pub fn linearForwardMultiEx(
    m: usize,
    x: []const f32,
    targets: []const LinearTarget,
    q8_scratch: ?[]u8,
    n_threads: usize,
) void {
    if (m == 0 or targets.len == 0) return;
    if (targets.len == 1) {
        linearForwardEx(m, targets[0].w, x, targets[0].bias, targets[0].y, 0, targets[0].w.rows, q8_scratch, n_threads);
        return;
    }

    // Check if every target can share the quantized CPU fused path (no Metal / AMX override)
    const k = targets[0].w.cols;
    if (comptime metal.enabled) {
        var group: [64]metal.Projection = undefined;
        if (targets.len <= group.len) {
            for (targets, 0..) |t, i| {
                if (t.w.cols != k) break;
                group[i] = .{ .storage = t.w.gpu, .n = t.w.rows, .qtype = t.w.qtype, .weights = t.w.bytes, .bias = t.bias, .y = t.y };
            } else if (metal.project(m, k, x, group[0..targets.len])) return;
        }
    }
    var all_quant_same = true;
    var use_q8_act = (k % 32 == 0) and (k <= 8192);
    for (targets) |t| {
        if (metal.eligible(t.w.qtype, m, t.w.rows, t.w.cols)) all_quant_same = false;
        if (comptime build_options.use_accelerate and builtin.os.tag == .macos) {
            if (m >= 32 and m * t.w.rows * t.w.cols >= 262_144) all_quant_same = false;
        }
        if (t.w.cols != k or t.w.qtype == .f32) all_quant_same = false;
        switch (t.w.qtype) {
            .q8_0, .q4_0, .q4_1, .q5_0, .q5_1 => {},
            .q4_k, .q5_k, .q6_k => {
                if (k % 256 != 0) use_q8_act = false;
            },
            else => use_q8_act = false,
        }
    }
    if (!all_quant_same) {
        for (targets) |t| linearForwardEx(m, t.w, x, t.bias, t.y, 0, t.w.rows, q8_scratch, n_threads);
        return;
    }

    const q_row_bytes: usize = if (use_q8_act) (k / 32) * 34 else 0;
    const total_q_bytes = m * q_row_bytes;
    var stack_q8: [8 * (8192 / 32) * 34]u8 = undefined;
    var heap_q8: ?[]u8 = null;
    defer if (heap_q8) |hb| std.heap.smp_allocator.free(hb);

    const workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    const x_q8_all: ?[]const u8 = if (use_q8_act) blk: {
        const dst: []u8 = if (q8_scratch != null and q8_scratch.?.len >= total_q_bytes)
            q8_scratch.?[0..total_q_bytes]
        else if (total_q_bytes <= stack_q8.len)
            stack_q8[0..total_q_bytes]
        else alloc_blk: {
            const hb = std.heap.smp_allocator.alloc(u8, total_q_bytes) catch break :blk null;
            heap_q8 = hb;
            break :alloc_blk hb;
        };
        if (workers > 1 and m >= 64) {
            const QCtx = struct { x: []const f32, dst: []u8, k: usize, q_row_bytes: usize };
            var qctx = QCtx{ .x = x, .dst = dst, .k = k, .q_row_bytes = q_row_bytes };
            thread_pool.parallelFor(m, 16, workers, @ptrCast(&qctx), struct {
                fn run(raw: *anyopaque, i: usize) void {
                    const c: *const QCtx = @ptrCast(@alignCast(raw));
                    quant.quantizeRowQ8_0(c.x[i * c.k .. (i + 1) * c.k], c.dst[i * c.q_row_bytes .. (i + 1) * c.q_row_bytes]);
                }
            }.run);
        } else {
            for (0..m) |i| {
                quant.quantizeRowQ8_0(x[i * k .. (i + 1) * k], dst[i * q_row_bytes .. (i + 1) * q_row_bytes]);
            }
        }
        break :blk dst;
    } else null;

    // Flatten tiles across ALL targets into ONE single parallelFor dispatch!
    const tile_rows: usize = 16;
    var prefix_tiles: [65]usize = undefined;
    const n_targs = @min(targets.len, 64);
    prefix_tiles[0] = 0;
    for (0..n_targs) |ti| {
        const nt = (targets[ti].w.rows + tile_rows - 1) / tile_rows;
        prefix_tiles[ti + 1] = prefix_tiles[ti] + nt;
    }
    const total_tiles = prefix_tiles[n_targs];

    const total_macs = m * total_tiles * tile_rows * k;
    const eff_workers: usize = @min(workers, total_macs / 786_432 + 1);
    if (eff_workers <= 1) {
        for (targets[0..n_targs]) |t| {
            linearQuantSlice(0, t.w.rows, m, t.w, x, x_q8_all, q_row_bytes, t.bias, t.y);
        }
    } else {
        const steal_chunk = @min(@as(usize, 16), @max(@as(usize, 1), total_tiles / (eff_workers * 12)));
        const Ctx = struct {
            m: usize,
            x: []const f32,
            x_q8_all: ?[]const u8,
            q_row_bytes: usize,
            targets: []const LinearTarget,
            prefix_tiles: *const [65]usize,
            n_targs: usize,
        };
        var ctx = Ctx{
            .m = m,
            .x = x,
            .x_q8_all = x_q8_all,
            .q_row_bytes = q_row_bytes,
            .targets = targets[0..n_targs],
            .prefix_tiles = &prefix_tiles,
            .n_targs = n_targs,
        };
        thread_pool.parallelFor(total_tiles, steal_chunk, eff_workers, @ptrCast(&ctx), struct {
            fn run(raw: *anyopaque, global_tile: usize) void {
                const c: *const Ctx = @ptrCast(@alignCast(raw));
                var ti: usize = 0;
                var upper = c.n_targs;
                while (ti + 1 < upper) {
                    const mid = ti + (upper - ti) / 2;
                    if (global_tile < c.prefix_tiles[mid]) upper = mid else ti = mid;
                }
                const local_tile = global_tile - c.prefix_tiles[ti];
                const t = c.targets[ti];
                const start = local_tile * tile_rows;
                const end = @min(t.w.rows, start + tile_rows);
                linearQuantSlice(start, end, c.m, t.w, c.x, c.x_q8_all, c.q_row_bytes, t.bias, t.y);
            }
        }.run);
    }

    for (targets[0..n_targs]) |t| applyLoraResidual(m, t.w, x, t.y);
    if (targets.len > 64) {
        for (targets[64..]) |t| linearForward(m, t.w, x, t.bias, t.y, n_threads);
    }
}

fn linearQuantSlice(
    n_start: usize,
    n_end: usize,
    m: usize,
    w: *const WeightMatrix,
    x: []const f32,
    x_q8_all: ?[]const u8,
    q_row_bytes: usize,
    bias: ?[]const f32,
    y: []f32,
) void {
    const n = w.rows;
    const k = w.cols;

    // Fast 8-row GEMV specialization for M=1 autoregressive decoding & 51,865-row vocab head!
    if (m == 1) {
        var j = n_start;
        if (x_q8_all != null and (w.qtype == .q8_0 or w.qtype == .q4_0 or w.qtype == .q4_1 or w.qtype == .q5_0 or w.qtype == .q5_1)) {
            const rb = w.rowBytes();
            const xq = x_q8_all.?;
            const V8 = @Vector(8, f32);
            while (j + 8 <= n_end) : (j += 8) {
                const pref = j + 16 <= n_end;
                const dots = switch (w.qtype) {
                    .q8_0 => quant.vecDot8Q8_0Stride(w.bytes.ptr + j * rb, rb, xq, k, pref),
                    .q4_0 => quant.vecDot8Q4_0Stride(w.bytes.ptr + j * rb, rb, xq, k, pref),
                    .q4_1 => quant.vecDot8Q4_1Stride(w.bytes.ptr + j * rb, rb, xq, k, pref),
                    .q5_0 => quant.vecDot8Q5_0Stride(w.bytes.ptr + j * rb, rb, xq, k, pref),
                    .q5_1 => quant.vecDot8Q5_1Stride(w.bytes.ptr + j * rb, rb, xq, k, pref),
                    else => unreachable,
                };
                if (bias) |b| {
                    y[j..][0..8].* = @as(V8, dots) + @as(V8, b[j..][0..8].*);
                } else {
                    y[j..][0..8].* = dots;
                }
            }
        } else if (w.qtype == .f16 or w.qtype == .bf16) {
            const rb = w.rowBytes();
            const V8 = @Vector(8, f32);
            while (j + 8 <= n_end) : (j += 8) {
                const pref = j + 16 <= n_end;
                const dots = if (w.qtype == .f16)
                    quant.vecDot8F16Stride(w.bytes.ptr + j * rb, rb, x, pref)
                else
                    quant.vecDot8BF16Stride(w.bytes.ptr + j * rb, rb, x, pref);
                if (bias) |b| {
                    y[j..][0..8].* = @as(V8, dots) + @as(V8, b[j..][0..8].*);
                } else {
                    y[j..][0..8].* = dots;
                }
            }
        } else {
            const V8 = @Vector(8, f32);
            while (j + 8 <= n_end) : (j += 8) {
                const ws = [8][]const u8{
                    w.rowSlice(j + 0), w.rowSlice(j + 1), w.rowSlice(j + 2), w.rowSlice(j + 3),
                    w.rowSlice(j + 4), w.rowSlice(j + 5), w.rowSlice(j + 6), w.rowSlice(j + 7),
                };
                const dots = quant.vecDot8(w.qtype, ws, x, x_q8_all);
                if (bias) |b| {
                    y[j..][0..8].* = @as(V8, dots) + @as(V8, b[j..][0..8].*);
                } else {
                    y[j..][0..8].* = dots;
                }
            }
        }
        while (j + 4 <= n_end) : (j += 4) {
            const dots = quant.vecDot4(w.qtype, w.rowSlice(j), w.rowSlice(j + 1), w.rowSlice(j + 2), w.rowSlice(j + 3), x, x_q8_all);
            if (bias) |b| {
                inline for (0..4) |o| y[j + o] = dots[o] + b[j + o];
            } else {
                inline for (0..4) |o| y[j + o] = dots[o];
            }
        }
        while (j < n_end) : (j += 1) {
            y[j] = quant.vecDot(w.qtype, w.rowSlice(j), x, x_q8_all) + (if (bias) |b| b[j] else 0.0);
        }
        return;
    }

    // Outer loop over 4 weight rows so W[j..j+4] stays hot in L1 across all M activation rows!
    var j = n_start;
    while (j + 4 <= n_end) : (j += 4) {
        const w0 = w.rowSlice(j + 0);
        const w1 = w.rowSlice(j + 1);
        const w2 = w.rowSlice(j + 2);
        const w3 = w.rowSlice(j + 3);
        const b0: f32 = if (bias) |b| b[j + 0] else 0.0;
        const b1: f32 = if (bias) |b| b[j + 1] else 0.0;
        const b2: f32 = if (bias) |b| b[j + 2] else 0.0;
        const b3: f32 = if (bias) |b| b[j + 3] else 0.0;

        var i: usize = 0;
        while (i + 4 <= m) : (i += 4) {
            const x0 = x[(i + 0) * k .. (i + 1) * k];
            const x1 = x[(i + 1) * k .. (i + 2) * k];
            const x2 = x[(i + 2) * k .. (i + 3) * k];
            const x3 = x[(i + 3) * k .. (i + 4) * k];
            const xq0: ?[]const u8 = if (x_q8_all) |qa| qa[(i + 0) * q_row_bytes .. (i + 1) * q_row_bytes] else null;
            const xq1: ?[]const u8 = if (x_q8_all) |qa| qa[(i + 1) * q_row_bytes .. (i + 2) * q_row_bytes] else null;
            const xq2: ?[]const u8 = if (x_q8_all) |qa| qa[(i + 2) * q_row_bytes .. (i + 3) * q_row_bytes] else null;
            const xq3: ?[]const u8 = if (x_q8_all) |qa| qa[(i + 3) * q_row_bytes .. (i + 4) * q_row_bytes] else null;

            const block = quant.matMul4x4(w.qtype, w0, w1, w2, w3, x0, x1, x2, x3, xq0, xq1, xq2, xq3);
            inline for (0..4) |mi| {
                const yrow = y[(i + mi) * n .. (i + mi + 1) * n];
                yrow[j + 0] = block[mi][0] + b0;
                yrow[j + 1] = block[mi][1] + b1;
                yrow[j + 2] = block[mi][2] + b2;
                yrow[j + 3] = block[mi][3] + b3;
            }
        }
        while (i < m) : (i += 1) {
            const xrow = x[i * k .. (i + 1) * k];
            const yrow = y[i * n .. (i + 1) * n];
            const x_q8: ?[]const u8 = if (x_q8_all) |qa| qa[i * q_row_bytes .. (i + 1) * q_row_bytes] else null;
            const dots = quant.vecDot4(w.qtype, w0, w1, w2, w3, xrow, x_q8);
            yrow[j + 0] = dots[0] + b0;
            yrow[j + 1] = dots[1] + b1;
            yrow[j + 2] = dots[2] + b2;
            yrow[j + 3] = dots[3] + b3;
        }
    }
    while (j < n_end) : (j += 1) {
        const wrow = w.rowSlice(j);
        const bj: f32 = if (bias) |b| b[j] else 0.0;
        for (0..m) |i| {
            const xrow = x[i * k .. (i + 1) * k];
            const x_q8: ?[]const u8 = if (x_q8_all) |qa| qa[i * q_row_bytes .. (i + 1) * q_row_bytes] else null;
            y[i * n + j] = quant.vecDot(w.qtype, wrow, xrow, x_q8) + bj;
        }
    }
}

fn applyLoraResidual(m: usize, w: *const WeightMatrix, x: []const f32, y: []f32) void {
    const lora = w.lora orelse return;
    const n = w.rows;
    const k = w.cols;
    const r = lora.rank;
    var hidden: [@TypeOf(lora).max_rank]f32 = undefined;
    std.debug.assert(r > 0 and r <= hidden.len);
    for (0..m) |i| {
        const xrow = x[i * k .. (i + 1) * k];
        const yrow = y[i * n .. (i + 1) * n];
        // h = x @ A^T  (r elements, SIMD)
        for (0..r) |ri| {
            const arow = lora.a[ri * k .. (ri + 1) * k];
            var acc_v: Vec = @splat(0.0);
            var p: usize = 0;
            while (p + VecLen <= k) : (p += VecLen) {
                acc_v = @mulAdd(Vec, xrow[p..][0..VecLen].*, arow[p..][0..VecLen].*, acc_v);
            }
            var acc = @reduce(.Add, acc_v);
            while (p < k) : (p += 1) acc += xrow[p] * arow[p];
            hidden[ri] = acc * lora.scale;
        }
        // y += h @ B^T (SIMD for rank >= 4, e.g. standard LoRA rank 8/16!)
        for (0..n) |j| {
            const brow = lora.b[j * r .. (j + 1) * r];
            var acc_v: @Vector(4, f32) = @splat(0.0);
            var ri: usize = 0;
            while (ri + 4 <= r) : (ri += 4) {
                acc_v = @mulAdd(@Vector(4, f32), hidden[ri..][0..4].*, brow[ri..][0..4].*, acc_v);
            }
            var acc: f32 = @reduce(.Add, acc_v);
            while (ri < r) : (ri += 1) acc += hidden[ri] * brow[ri];
            yrow[j] += acc;
        }
    }
}

test "linearForward with F32, Q8_0, and LoRA matches exact reference" {
    const a = std.testing.allocator;
    const M = 4;
    const N = 32;
    const K = 64;

    var prng = std.Random.DefaultPrng.init(777);
    const rng = prng.random();

    const x = try a.alloc(f32, M * K);
    defer a.free(x);
    const w_data = try a.alloc(f32, N * K);
    defer a.free(w_data);
    const bias = try a.alloc(f32, N);
    defer a.free(bias);
    for (x) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    for (w_data) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
    for (bias) |*v| v.* = rng.float(f32) - 0.5;

    var wm = try WeightMatrix.fromF32(a, N, K, w_data);
    defer wm.deinit(a);

    const y_f32 = try a.alloc(f32, M * N);
    defer a.free(y_f32);
    linearForward(M, &wm, x, bias, y_f32, 2);

    // Reference
    for (0..M) |i| {
        for (0..N) |j| {
            var s = bias[j];
            for (0..K) |p| s += x[i * K + p] * w_data[j * K + p];
            try std.testing.expectApproxEqAbs(s, y_f32[i * N + j], 1e-4);
        }
    }

    // Q8_0 quantized weight parity
    var wm_q8 = try WeightMatrix.initEmpty(a, N, K, .q8_0);
    defer wm_q8.deinit(a);
    const rb = wm_q8.rowBytes();
    const q8_dst = wm_q8.mutableBytes();
    for (0..N) |j| {
        quant.quantizeRowQ8_0(w_data[j * K .. (j + 1) * K], q8_dst[j * rb .. (j + 1) * rb]);
    }
    const y_q8 = try a.alloc(f32, M * N);
    defer a.free(y_q8);
    linearForward(M, &wm_q8, x, bias, y_q8, 2);
    for (y_f32, y_q8) |r, v| try std.testing.expectApproxEqAbs(r, v, 0.25);
}

test "Apple backend parity against scalar matrix products" {
    if (comptime !build_options.use_accelerate and !metal.enabled) return error.SkipZigTest;
    const m = 64;
    const n = 128;
    const k = 64;
    var a: [m * k]f32 = undefined;
    var b: [n * k]f32 = undefined;
    var out: [m * n]f32 = undefined;
    var ref: [m * n]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(97);
    for (&a) |*v| v.* = prng.random().float(f32) - 0.5;
    for (&b) |*v| v.* = prng.random().float(f32) - 0.5;
    for (0..m) |i| for (0..n) |j| {
        var sum: f64 = 0;
        for (0..k) |t| sum += @as(f64, a[i * k + t]) * b[j * k + t];
        ref[i * n + j] = @floatCast(sum);
    };
    if (comptime build_options.use_accelerate) {
        sgemm(false, true, m, n, k, 1, &a, k, &b, k, 0, &out, n);
        for (out, ref) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-5);
        std.debug.print("Accelerate SGEMM parity passed\n", .{});
    }
    if (comptime metal.enabled) {
        if (!metal.hasDevice()) {
            std.debug.print("Metal unavailable on this runner\n", .{});
            return error.SkipZigTest;
        }
        try std.testing.expect(metal.isAvailable());
        @memset(&out, 0);
        try std.testing.expect(metal.matmul(.f32, m, n, k, &a, std.mem.sliceAsBytes(&b), null, &out));
        for (out, ref) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-5);
        var second: [m * n]f32 = undefined;
        const bias: [n]f32 = @splat(0.25);
        const projections = [_]metal.Projection{
            .{ .qtype = .f32, .n = n, .weights = std.mem.sliceAsBytes(&b), .y = &out },
            .{ .qtype = .f32, .n = n, .weights = std.mem.sliceAsBytes(&b), .bias = &bias, .y = &second },
        };
        @memset(&out, 0);
        try std.testing.expect(metal.project(m, k, &a, &projections));
        for (out, second, ref) |first, biased, want| {
            try std.testing.expectApproxEqAbs(want, first, 1e-5);
            try std.testing.expectApproxEqAbs(want + 0.25, biased, 1e-5);
        }
        std.debug.print("Metal F32 parity passed\n", .{});
    }
}

test "worker scheduling preserves full-width arithmetic for parallel projections" {
    const a = std.testing.allocator;
    const k = 256;
    const n = 256;
    const m = 48;
    const x = try a.alloc(f32, m * k);
    defer a.free(x);
    @memset(x, 1);
    const y = try a.alloc(f32, 2 * m * n);
    defer a.free(y);
    var w = try WeightMatrix.initEmpty(a, n, k, .f16);
    defer w.deinit(a);
    var dense = try WeightMatrix.initEmpty(a, n, k, .f32);
    defer dense.deinit(a);
    @memset(y, 42);
    linearForward(4, &dense, x[0 .. 4 * k], null, y[0 .. 4 * n], 4);
    for (y[0 .. 4 * n]) |v| try std.testing.expectEqual(0, v);
    linearForward(m, &w, x, null, y[0 .. m * n], 4);
    for (y[0 .. m * n]) |v| try std.testing.expectEqual(0, v);
    @memset(y, 42);
    linearForwardMulti(m, x, &.{ .{ .w = &w, .bias = null, .y = y[0 .. m * n] }, .{ .w = &w, .bias = null, .y = y[m * n ..] } }, 8);
    for (y) |v| try std.testing.expectEqual(0, v);
}

test "Accelerate packing reuses an immutable matrix and invalidates on edit" {
    if (!build_options.use_accelerate or builtin.os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    var w = try WeightMatrix.initEmpty(a, 128, 64, .f16);
    defer w.deinit(a);
    w.pack = try tensor_mod.Packed.create(a, .f16, w.rows, w.cols);
    const first = w.pack.?.get(&w).?;
    try std.testing.expect(first.ptr == w.pack.?.get(&w).?.ptr);
    std.mem.writeInt(u16, w.mutableBytes()[0..2], 0x3c00, .little);
    try std.testing.expectEqual(@as(f32, 1), w.pack.?.get(&w).?[0]);
}
