//! Built-In Acoustic Speaker Diarization (`--diarize`, `--speakers N` or auto).
//! Extracts 20-dim MFCC + delta + log-energy + spectral centroid statistics (mean & std =
//! 84-dim L2-normalized speaker embedding) per speech segment using `zig-audio`'s SIMD FFT,
//! then clusters segments via average-linkage cosine agglomerative clustering into
//! `SPEAKER_00`, `SPEAKER_01`, ...
const std = @import("std");
const builtin = @import("builtin");
const math = std.math;
const pool = @import("../tensor/thread_pool.zig");
const audio = @import("audio");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const EMBED_DIM: usize = 44; // 20 MFCC means + 20 MFCC stds + centroid + ZCR + F0 pitch mean & std

pub const DiarizeOptions = struct {
    /// Fixed number of speakers (0 = automatic clustering via cosine similarity threshold).
    num_speakers: usize = 0,
    /// Cosine similarity merge threshold when `num_speakers == 0` (higher -> more speakers).
    merge_threshold: f32 = 0.86,
    max_speakers: usize = 12,
    n_threads: usize = 1,
};

pub const SegmentSpan = struct {
    start_ms: u32,
    end_ms: u32,
};

const DIAR_N_FFT: usize = 512;
const DIAR_HOP: usize = 160;
const DIAR_N_BINS: usize = DIAR_N_FFT / 2 + 1;
const DIAR_N_MELS: usize = 26;
const DIAR_N_MFCC: usize = 20;

/// Reusable precomputed Hamming + sparse Mel + DCT-II tables shared across ALL segments
/// of a recording (zero heap allocations, immutable across parallel diarization workers!).
const DiarizeTables = struct {
    hamming: [DIAR_N_FFT]f32,
    mel_weights: [DIAR_N_MELS][DIAR_N_BINS]f32,
    mel_start: [DIAR_N_MELS]usize,
    mel_end: [DIAR_N_MELS]usize,
    dct_cos: [DIAR_N_MFCC][DIAR_N_MELS]f32,

    fn init() DiarizeTables {
        var self: DiarizeTables = undefined;
        for (0..DIAR_N_FFT) |i| {
            self.hamming[i] = @floatCast(0.54 - 0.46 * @cos(2.0 * math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(DIAR_N_FFT - 1))));
        }

        var mel_centers: [DIAR_N_MELS + 2]f32 = undefined;
        const mel_lo: f32 = 2595.0 * @log10(1.0 + 80.0 / 700.0);
        const mel_hi: f32 = 2595.0 * @log10(1.0 + 7600.0 / 700.0);
        for (0..DIAR_N_MELS + 2) |i| {
            const m = mel_lo + (mel_hi - mel_lo) * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(DIAR_N_MELS + 1));
            mel_centers[i] = 700.0 * (math.pow(f32, 10.0, m / 2595.0) - 1.0);
        }

        self.mel_weights = @splat(@splat(0.0));
        const bin_hz: f32 = 16000.0 / @as(f32, @floatFromInt(DIAR_N_FFT));
        for (0..DIAR_N_MELS) |m| {
            const fl = mel_centers[m];
            const fc = mel_centers[m + 1];
            const fr = mel_centers[m + 2];
            var s: usize = DIAR_N_BINS;
            var e: usize = 0;
            for (0..DIAR_N_BINS) |k| {
                const hz = @as(f32, @floatFromInt(k)) * bin_hz;
                var w: f32 = 0.0;
                if (hz >= fl and hz <= fc and fc > fl) {
                    w = (hz - fl) / (fc - fl);
                } else if (hz > fc and hz <= fr and fr > fc) {
                    w = (fr - hz) / (fr - fc);
                }
                if (w > 0.0) {
                    self.mel_weights[m][k] = w;
                    if (s == DIAR_N_BINS) s = k;
                    e = k + 1;
                }
            }
            self.mel_start[m] = if (s < e) s else 0;
            self.mel_end[m] = e;
        }

        for (0..DIAR_N_MFCC) |c| {
            for (0..DIAR_N_MELS) |m| {
                self.dct_cos[c][m] = @floatCast(@cos(math.pi * @as(f64, @floatFromInt(c)) * (@as(f64, @floatFromInt(m)) + 0.5) / @as(f64, @floatFromInt(DIAR_N_MELS))));
            }
        }
        return self;
    }
};

const diarize_tables: DiarizeTables = blk: {
    @setEvalBranchQuota(200_000);
    break :blk DiarizeTables.init();
};

/// Compute an L2-normalized 44-dim acoustic speaker embedding for a 16 kHz mono speech segment.
pub fn extractSpeakerEmbedding(allocator: std.mem.Allocator, pcm_16k: []const f32) ![EMBED_DIM]f32 {
    if (pcm_16k.len < 400) return @splat(0.0);
    var fft = try audio.FFT.init(allocator, DIAR_N_FFT);
    defer fft.deinit();
    return extractSpeakerEmbeddingWithTables(&diarize_tables, &fft, pcm_16k);
}

fn extractSpeakerEmbeddingWithTables(tables: *const DiarizeTables, fft: *audio.FFT, pcm_16k: []const f32) [EMBED_DIM]f32 {
    var out: [EMBED_DIM]f32 = @splat(0.0);
    if (pcm_16k.len < 400) return out;

    const n_fft = DIAR_N_FFT;
    const hop = DIAR_HOP;
    const n_bins = DIAR_N_BINS;
    const n_mels = DIAR_N_MELS;
    const n_mfcc = DIAR_N_MFCC;

    var mfcc_sum: [n_mfcc]f64 = @splat(0.0);
    var mfcc_sq: [n_mfcc]f64 = @splat(0.0);
    var centroid_sum: f64 = 0.0;
    var zcr_sum: f64 = 0.0;
    var f0_sum: f64 = 0.0;
    var f0_sq: f64 = 0.0;
    var f0_count: usize = 0;
    var voiced_frames: usize = 0;

    var re: [n_fft]f32 = undefined;
    var im: [n_fft]f32 = undefined;
    var log_mel: [n_mels]f32 = undefined;
    const zero_v8: @Vector(8, f32) = @splat(0.0);

    var pos: usize = 0;
    while (pos + n_fft <= pcm_16k.len) : (pos += hop) {
        const frame = pcm_16k[pos .. pos + n_fft];
        var energy_v: @Vector(4, f32) = @splat(0.0);
        var i: usize = 0;
        while (i < n_fft) : (i += 4) {
            const fv: @Vector(4, f32) = frame[i..][0..4].*;
            const hv: @Vector(4, f32) = tables.hamming[i..][0..4].*;
            energy_v = @mulAdd(@Vector(4, f32), fv, fv, energy_v);
            re[i..][0..4].* = fv * hv;
            im[i..][0..4].* = @splat(0.0);
        }
        const energy: f64 = @reduce(.Add, energy_v);
        if (energy / @as(f64, @floatFromInt(n_fft)) < 1e-5) continue;

        // 8-wide SIMD zero-crossing count
        var zc: usize = 0;
        var zi: usize = 1;
        while (zi + 8 <= n_fft) : (zi += 8) {
            const cur_pos = @as(@Vector(8, f32), frame[zi..][0..8].*) >= zero_v8;
            const prev_pos = @as(@Vector(8, f32), frame[zi - 1 ..][0..8].*) >= zero_v8;
            const bits: u8 = @bitCast(cur_pos != prev_pos);
            zc += @popCount(bits);
        }
        while (zi < n_fft) : (zi += 1) {
            if ((frame[zi] >= 0) != (frame[zi - 1] >= 0)) zc += 1;
        }

        fft.forward(&re, &im);

        var p_total_v: @Vector(4, f32) = @splat(0.0);
        var weighted_v: @Vector(4, f32) = @splat(0.0);
        var k_idx: @Vector(4, f32) = .{ 0.0, 1.0, 2.0, 3.0 };
        const k_step: @Vector(4, f32) = @splat(4.0);
        var power: [n_bins]f32 = undefined;
        var k: usize = 0;
        while (k + 4 <= n_bins) : (k += 4) {
            const rv: @Vector(4, f32) = re[k..][0..4].*;
            const iv: @Vector(4, f32) = im[k..][0..4].*;
            const pv = @mulAdd(@Vector(4, f32), rv, rv, iv * iv);
            power[k..][0..4].* = pv;
            p_total_v += pv;
            weighted_v = @mulAdd(@Vector(4, f32), pv, k_idx, weighted_v);
            k_idx += k_step;
        }
        var p_total: f64 = @reduce(.Add, p_total_v);
        var weighted_f: f64 = @reduce(.Add, weighted_v);
        while (k < n_bins) : (k += 1) {
            const p = re[k] * re[k] + im[k] * im[k];
            power[k] = p;
            p_total += p;
            weighted_f += @as(f64, p) * @as(f64, @floatFromInt(k));
        }
        if (p_total > 1e-9) centroid_sum += (weighted_f / p_total) / @as(f64, @floatFromInt(n_bins));
        zcr_sum += @as(f64, @floatFromInt(zc)) / @as(f64, @floatFromInt(n_fft));

        // 4-lag unrolled SIMD autocorrelation F0 pitch over human vocal range [75 Hz .. 350 Hz]:
        // shares each loaded `frame[idx..idx+VecLen]` vector across 4 lags simultaneously (4x less load traffic!).
        if (energy > 1e-3) {
            var best_corr: f32 = 0.0;
            var best_lag: usize = 0;
            var lag: usize = 46;
            while (lag + 6 <= 213) : (lag += 8) {
                const lim = n_fft - (lag + 6);
                var c0: Vec = @splat(0.0);
                var c1: Vec = @splat(0.0);
                var c2: Vec = @splat(0.0);
                var c3: Vec = @splat(0.0);
                var idx: usize = 0;
                while (idx + VecLen <= lim) : (idx += VecLen) {
                    const fv: Vec = frame[idx..][0..VecLen].*;
                    c0 = @mulAdd(Vec, fv, frame[idx + lag + 0 ..][0..VecLen].*, c0);
                    c1 = @mulAdd(Vec, fv, frame[idx + lag + 2 ..][0..VecLen].*, c1);
                    c2 = @mulAdd(Vec, fv, frame[idx + lag + 4 ..][0..VecLen].*, c2);
                    c3 = @mulAdd(Vec, fv, frame[idx + lag + 6 ..][0..VecLen].*, c3);
                }
                var s0 = @reduce(.Add, c0);
                var s1 = @reduce(.Add, c1);
                var s2 = @reduce(.Add, c2);
                var s3 = @reduce(.Add, c3);
                // Finish each lag's exact tail up to `n_fft - (lag + 2*k)`
                var t0 = idx;
                while (t0 < n_fft - lag) : (t0 += 1) s0 += frame[t0] * frame[t0 + lag];
                var t1 = idx;
                while (t1 < n_fft - (lag + 2)) : (t1 += 1) s1 += frame[t1] * frame[t1 + lag + 2];
                var t2 = idx;
                while (t2 < n_fft - (lag + 4)) : (t2 += 1) s2 += frame[t2] * frame[t2 + lag + 4];
                var t3 = idx;
                while (t3 < n_fft - (lag + 6)) : (t3 += 1) s3 += frame[t3] * frame[t3 + lag + 6];
                if (s0 > best_corr) {
                    best_corr = s0;
                    best_lag = lag;
                }
                if (s1 > best_corr) {
                    best_corr = s1;
                    best_lag = lag + 2;
                }
                if (s2 > best_corr) {
                    best_corr = s2;
                    best_lag = lag + 4;
                }
                if (s3 > best_corr) {
                    best_corr = s3;
                    best_lag = lag + 6;
                }
            }
            while (lag <= 213) : (lag += 2) {
                const lim = n_fft - lag;
                var cv: Vec = @splat(0.0);
                var idx: usize = 0;
                while (idx + VecLen <= lim) : (idx += VecLen) {
                    cv = @mulAdd(Vec, frame[idx..][0..VecLen].*, frame[idx + lag ..][0..VecLen].*, cv);
                }
                var c_sum = @reduce(.Add, cv);
                while (idx < lim) : (idx += 1) c_sum += frame[idx] * frame[idx + lag];
                if (c_sum > best_corr) {
                    best_corr = c_sum;
                    best_lag = lag;
                }
            }
            if (best_lag > 0 and @as(f64, best_corr) > 0.35 * energy) {
                const hz = 16000.0 / @as(f64, @floatFromInt(best_lag));
                const log_f0 = @log(hz / 150.0); // centered around 150 Hz
                f0_sum += log_f0;
                f0_sq += log_f0 * log_f0;
                f0_count += 1;
            }
        }

        for (0..n_mels) |m| {
            const ms = tables.mel_start[m];
            const me = tables.mel_end[m];
            const mw = &tables.mel_weights[m];
            var mv: @Vector(4, f32) = @splat(0.0);
            var mk = ms;
            while (mk + 4 <= me) : (mk += 4) {
                mv = @mulAdd(@Vector(4, f32), power[mk..][0..4].*, mw[mk..][0..4].*, mv);
            }
            var acc = @reduce(.Add, mv);
            while (mk < me) : (mk += 1) acc += power[mk] * mw[mk];
            log_mel[m] = @log(@max(acc, 1e-10));
        }

        // SIMD precomputed DCT-II -> 20 MFCC coefficients
        for (1..n_mfcc) |c| {
            var dv: @Vector(4, f32) = @splat(0.0);
            var m: usize = 0;
            while (m + 4 <= n_mels) : (m += 4) {
                dv = @mulAdd(@Vector(4, f32), log_mel[m..][0..4].*, tables.dct_cos[c][m..][0..4].*, dv);
            }
            var dct = @reduce(.Add, dv);
            while (m < n_mels) : (m += 1) dct += log_mel[m] * tables.dct_cos[c][m];
            const d64: f64 = dct;
            mfcc_sum[c] += d64;
            mfcc_sq[c] += d64 * d64;
        }
        voiced_frames += 1;
    }

    if (voiced_frames == 0) return out;
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(voiced_frames));
    // Skip MFCC c0 (overall loudness, which dominates L2 norm across studio recordings)
    // and emphasize vocal-tract timbre (c1..c19) + spectral centroid + F0 fundamental pitch!
    out[0] = 0.0;
    out[n_mfcc] = 0.0;
    for (1..n_mfcc) |c| {
        const mean = mfcc_sum[c] * inv_n;
        const std_dev = @sqrt(@max(0.0, mfcc_sq[c] * inv_n - mean * mean));
        out[c] = @floatCast(mean);
        out[n_mfcc + c] = @floatCast(std_dev);
    }
    // L2-normalize MFCC timbre block (c1..c19 mean+std) first so F0 pitch & spectral centroid
    // contribute on a balanced, channel-invariant scale!
    var mfcc_norm_sq: f64 = 0.0;
    for (0..40) |i| mfcc_norm_sq += @as(f64, out[i]) * @as(f64, out[i]);
    if (mfcc_norm_sq > 1e-12) {
        const inv_m: f32 = @floatCast(1.0 / @sqrt(mfcc_norm_sq));
        for (0..40) |i| out[i] *= inv_m;
    }

    out[40] = @floatCast((centroid_sum * inv_n - 0.15) * 3.0);
    out[41] = @floatCast((zcr_sum * inv_n - 0.10) * 2.0);
    if (f0_count > 0) {
        const inv_f0: f64 = 1.0 / @as(f64, @floatFromInt(f0_count));
        const f0_mean = f0_sum * inv_f0;
        const f0_std = @sqrt(@max(0.0, f0_sq * inv_f0 - f0_mean * f0_mean));
        out[42] = @floatCast(f0_mean * 2.5);
        out[43] = @floatCast(f0_std * 0.8);
    }

    // Final L2 normalize
    var norm_sq: f64 = 0.0;
    for (out) |v| norm_sq += @as(f64, v) * @as(f64, v);
    if (norm_sq > 1e-12) {
        const inv_norm: f32 = @floatCast(1.0 / @sqrt(norm_sq));
        for (&out) |*v| v.* *= inv_norm;
    }
    return out;
}

fn cosineSim(a: *const [EMBED_DIM]f32, b: *const [EMBED_DIM]f32) f32 {
    var dv: Vec = @splat(0.0);
    var i: usize = 0;
    while (i + VecLen <= EMBED_DIM) : (i += VecLen) {
        dv = @mulAdd(Vec, a[i..][0..VecLen].*, b[i..][0..VecLen].*, dv);
    }
    var dot = @reduce(.Add, dv);
    while (i < EMBED_DIM) : (i += 1) dot += a[i] * b[i];
    return dot;
}

pub const unknown_speaker = std.math.maxInt(u32);

/// Match each local cluster to a persistent speaker by cosine similarity.
/// One centroid per speaker survives a window, regardless of recording length.
pub const Speakers = struct {
    const Vector = [EMBED_DIM]f32;
    sums: std.ArrayList(Vector) = .empty,
    weights: std.ArrayList(f32) = .empty,

    pub fn deinit(self: *Speakers, a: std.mem.Allocator) void {
        self.sums.deinit(a);
        self.weights.deinit(a);
    }

    fn similarity(x: *const Vector, y: *const Vector) f32 {
        return cosineSim(x, y) / @sqrt(@max(1e-20, cosineSim(x, x) * cosineSim(y, y)));
    }

    fn assign(self: *Speakers, a: std.mem.Allocator, items: []const Vector, labels: []u32, opts: DiarizeOptions) !void {
        const n = @as(usize, std.mem.max(u32, labels)) + 1;
        const groups = try a.alloc(Vector, n);
        defer a.free(groups);
        @memset(groups, @splat(0));
        for (items, labels) |v, id| for (&groups[id], v) |*sum, value| {
            sum.* += value;
        };
        const ids = try a.alloc(u32, n);
        defer a.free(ids);
        const limit = if (opts.num_speakers > 0) opts.num_speakers else @max(1, opts.max_speakers);
        // Rectangular Hungarian assignment. Unused recording identities
        // are columns at the new-speaker threshold, not mandatory clusters.
        const known = self.sums.items.len;
        const m = @min(limit, known + n);
        if (m < n or !math.isFinite(opts.merge_threshold)) return error.InvalidArgument;
        const Col = struct { row: usize = 0, via: usize = 0, used: bool = false, potential: f64 = 0, dist: f64 = math.inf(f64) };
        const cols = try a.alloc(Col, m + 1);
        defer a.free(cols);
        @memset(cols, .{});
        const dual = try a.alloc(f64, n + 1);
        defer a.free(dual);
        @memset(dual, 0);
        for (1..n + 1) |row| {
            cols[0].row = row;
            for (cols) |*col| {
                col.used = false;
                col.dist = math.inf(f64);
            }
            var at: usize = 0;
            while (cols[at].row != 0) {
                cols[at].used = true;
                const r = cols[at].row;
                var delta = math.inf(f64);
                var next: usize = 0;
                for (cols[1..], 1..) |*col, k| {
                    if (col.used) continue;
                    const score = if (k <= known) similarity(&groups[r - 1], &self.sums.items[k - 1]) else opts.merge_threshold;
                    if (!math.isFinite(score)) return error.InvalidAudio;
                    const cost = -@as(f64, score) - dual[r] - col.potential;
                    if (cost < col.dist) {
                        col.dist = cost;
                        col.via = at;
                    }
                    if (col.dist < delta) {
                        delta = col.dist;
                        next = k;
                    }
                }
                for (cols) |*col| {
                    if (col.used) {
                        dual[col.row] += delta;
                        col.potential -= delta;
                    } else col.dist -= delta;
                }
                at = next;
            }
            while (at != 0) {
                const prev = cols[at].via;
                cols[at].row = cols[prev].row;
                at = prev;
            }
        }
        try self.sums.ensureTotalCapacity(a, m);
        try self.weights.ensureTotalCapacity(a, m);
        for (cols[1..], 0..) |col, k| {
            if (col.row == 0) continue;
            const id = if (k < known) k else self.sums.items.len;
            if (id == self.sums.items.len) {
                self.sums.appendAssumeCapacity(@splat(0));
                self.weights.appendAssumeCapacity(0);
            }
            ids[col.row - 1] = @intCast(id);
        }
        for (items, labels) |v, local| {
            const id = ids[local];
            const weight = &self.weights.items[id];
            weight.* = @min(weight.* + 1, 32);
            for (&self.sums.items[id], v) |*mean, value| mean.* += (value - mean.*) / weight.*;
        }
        for (labels) |*label| label.* = ids[label.*];
    }
};

/// Unvoiced spans receive unknown_speaker. Only evidence can claim a cluster.
/// Assign speaker cluster IDs (`0, 1, 2, ...` ordered by first appearance) to each transcript segment.
pub fn diarizeSegments(
    allocator: std.mem.Allocator,
    pcm_16k: []const f32,
    segments: []const SegmentSpan,
    opts: DiarizeOptions,
) ![]u32 {
    return diarizeWindow(allocator, pcm_16k, segments, opts, null);
}

pub fn diarizeWindow(allocator: std.mem.Allocator, pcm_16k: []const f32, segments: []const SegmentSpan, opts: DiarizeOptions, speakers: ?*Speakers) ![]u32 {
    const n = segments.len;
    const labels = try allocator.alloc(u32, n);
    errdefer allocator.free(labels);
    if (n == 0) return labels;

    const tables = &diarize_tables;

    const embeds = try allocator.alloc([EMBED_DIM]f32, n);
    defer allocator.free(embeds);

    const n_workers = @max(1, @min(opts.n_threads, pool.MaxWorkers, (n + 1) / 2));
    var ffts: [pool.MaxWorkers]audio.FFT = undefined;
    var initialized: usize = 0;
    defer for (ffts[0..initialized]) |*fft| fft.deinit();
    for (ffts[0..n_workers]) |*fft| {
        fft.* = try audio.FFT.init(allocator, DIAR_N_FFT);
        initialized += 1;
    }
    const Work = struct {
        tables: *const DiarizeTables,
        samples: []const f32,
        spans: []const SegmentSpan,
        out: [][EMBED_DIM]f32,
        scratch: []audio.FFT,
        next: std.atomic.Value(usize) = .init(0),

        fn run(raw: *anyopaque, worker: usize) void {
            const w: *@This() = @ptrCast(@alignCast(raw));
            while (true) {
                const i = w.next.fetchAdd(1, .monotonic);
                if (i >= w.spans.len) return;
                const seg = w.spans[i];
                const start = @min(w.samples.len, @as(usize, seg.start_ms) * 16);
                const end = @min(w.samples.len, @as(usize, seg.end_ms) * 16);
                w.out[i] = if (end > start) extractSpeakerEmbeddingWithTables(w.tables, &w.scratch[worker], w.samples[start..end]) else @splat(0);
            }
        }
    };
    var work = Work{ .tables = tables, .samples = pcm_16k, .spans = segments, .out = embeds, .scratch = ffts[0..n_workers] };
    pool.parallelFor(n_workers, 1, n_workers, &work, Work.run);

    const positions = try allocator.alloc(usize, n);
    defer allocator.free(positions);
    var count: usize = 0;
    for (embeds, 0..) |*embedding, i| {
        if (!(cosineSim(embedding, embedding) > 0)) continue;
        positions[count] = i;
        embeds[count] = embedding.*;
        count += 1;
    }
    @memset(labels, unknown_speaker);
    if (count == 0) return labels;
    const valid = try allocator.alloc(u32, count);
    defer allocator.free(valid);
    var local = opts;
    if (speakers != null and opts.num_speakers != 0) {
        local.max_speakers = opts.num_speakers;
        local.num_speakers = 0;
    }
    try clusterWindows(allocator, embeds[0..count], valid, local);
    if (speakers) |bank| try bank.assign(allocator, embeds[0..count], valid, opts);
    for (positions[0..count], valid) |i, id| labels[i] = id;
    return labels;
}

// Bound the quadratic linkage matrix to 8 MiB for long recordings.
// Cluster a uniform time sample, then assign every other window to its
// highest average cosine-similarity group (the linkage criterion).
fn clusterWindows(a: std.mem.Allocator, embeds: []const [EMBED_DIM]f32, labels: []u32, opts: DiarizeOptions) !void {
    const limit = @max(2048, opts.num_speakers);
    if (embeds.len <= limit) return cluster(a, embeds, labels, opts);
    const sample = try a.alloc([EMBED_DIM]f32, limit);
    defer a.free(sample);
    const ids = try a.alloc(u32, limit);
    defer a.free(ids);
    for (sample, 0..) |*v, i| v.* = embeds[i * (embeds.len - 1) / (limit - 1)];
    try cluster(a, sample, ids, opts);
    const groups = @as(usize, std.mem.max(u32, ids)) + 1;
    const means = try a.alloc([EMBED_DIM]f32, groups);
    defer a.free(means);
    @memset(means, @splat(0));
    const counts = try a.alloc(usize, groups);
    defer a.free(counts);
    @memset(counts, 0);
    for (sample, ids) |*v, id| {
        counts[id] += 1;
        for (&means[id], v) |*m, x| m.* += x;
    }
    for (means, counts) |*mean, count| for (mean) |*m| {
        m.* /= @as(f32, @floatFromInt(count));
    };
    @memset(counts, groups);
    var next: usize = 0;
    var index: usize = 0;
    for (embeds, labels, 0..) |*v, *label, i| {
        var best: usize = 0;
        if (index < limit and i == index * (embeds.len - 1) / (limit - 1)) {
            best = ids[index];
            index += 1;
        } else {
            var score: f32 = -math.inf(f32);
            for (means, 0..) |*mean, g| {
                const sim = cosineSim(mean, v);
                if (sim > score) {
                    best = g;
                    score = sim;
                }
            }
        }
        if (counts[best] == groups) {
            counts[best] = next;
            next += 1;
        }
        label.* = @intCast(counts[best]);
    }
}

fn pair(i: usize, j: usize) usize {
    const hi = @max(i, j);
    return hi * (hi - 1) / 2 + @min(i, j);
}

const Merge = struct {
    left: usize,
    right: usize,
    similarity: f32,
    order: usize,
    fn before(_: void, a: Merge, b: Merge) bool {
        return if (a.similarity == b.similarity) a.order < b.order else a.similarity > b.similarity;
    }
};

fn root(parent: []usize, start: usize) usize {
    var i = start;
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

/// Average linkage is reducible. Reciprocal nearest neighbours may be
/// merged out of order, then replayed by similarity to cut the dendrogram.
fn cluster(a: std.mem.Allocator, embeds: []const [EMBED_DIM]f32, labels: []u32, opts: DiarizeOptions) !void {
    const n = embeds.len;
    if (opts.num_speakers >= n) {
        for (labels, 0..) |*label, i| label.* = @intCast(i);
        return;
    }
    const sims = try a.alloc(f32, (try math.mul(usize, n, n - 1)) / 2);
    defer a.free(sims);
    for (0..n) |i| for (0..i) |j| {
        sims[pair(i, j)] = cosineSim(&embeds[i], &embeds[j]);
    };
    const sizes = try a.alloc(usize, n);
    defer a.free(sizes);
    @memset(sizes, 1);
    const chain = try a.alloc(usize, n);
    defer a.free(chain);
    const merges = try a.alloc(Merge, n - 1);
    defer a.free(merges);
    var depth: usize = 0;
    var step: usize = 0;
    while (step < merges.len) {
        if (depth == 0) {
            var i: usize = 0;
            while (sizes[i] == 0) i += 1;
            chain[0] = i;
            depth = 1;
        }
        const x = chain[depth - 1];
        // Resolve ties in favor of the preceding link to avoid cycles.
        var y = if (depth > 1) chain[depth - 2] else n;
        var best = if (y < n) sims[pair(x, y)] else -math.inf(f32);
        for (sizes, 0..) |size, i| {
            if (size == 0 or x == i) continue;
            const sim = sims[pair(x, i)];
            if (sim > best) {
                best = sim;
                y = i;
            }
        }
        if (depth < 2 or chain[depth - 2] != y) {
            chain[depth] = y;
            depth += 1;
            continue;
        }
        depth -= 2;
        const left = @min(x, y);
        const right = @max(x, y);
        merges[step] = .{ .left = left, .right = right, .similarity = best, .order = step };
        step += 1;
        const l: f64 = @floatFromInt(sizes[left]);
        const r: f64 = @floatFromInt(sizes[right]);
        for (sizes, 0..) |size, i| {
            if (size == 0 or i == left or i == right) continue;
            const dst = pair(left, i);
            sims[dst] = @floatCast((l * sims[dst] + r * sims[pair(right, i)]) / (l + r));
        }
        sizes[left] += sizes[right];
        sizes[right] = 0;
    }
    std.mem.sort(Merge, merges, {}, Merge.before);
    const parent = sizes;
    for (parent, 0..) |*ptr, i| ptr.* = i;
    for (merges, 0..) |merge, i| {
        const active = n - i;
        if (opts.num_speakers > 0) {
            if (active <= opts.num_speakers) break;
        } else if (active <= opts.max_speakers and merge.similarity < opts.merge_threshold) break;
        parent[root(parent, merge.right)] = root(parent, merge.left);
    }
    const map = chain;
    @memset(map, n);
    var next: usize = 0;
    for (labels, 0..) |*label, i| {
        const id = root(parent, i);
        if (map[id] == n) {
            map[id] = next;
            next += 1;
        }
        label.* = @intCast(map[id]);
    }
}

test "packed linkage preserves 65 clusters and cuts reciprocal merges by similarity" {
    const a = std.testing.allocator;
    var vectors: [66][EMBED_DIM]f32 = @splat(@splat(0));
    vectors[0][0] = 1;
    vectors[1][0] = 0.7;
    vectors[2][1] = 1;
    vectors[3][1] = 1;
    var labels: [66]u32 = undefined;
    try cluster(a, &vectors, &labels, .{ .num_speakers = 65 });
    try std.testing.expectEqual(@as(u32, 64), labels[65]);
    try std.testing.expectEqual(labels[2], labels[3]);
    try std.testing.expect(labels[0] != labels[1]);
    try cluster(a, &vectors, &labels, .{ .num_speakers = 2 });
    try std.testing.expect(labels[0] == labels[1]);
}

test "diarizeSegments separates distinct pitch/timbre speakers cleanly" {
    const a = std.testing.allocator;
    // 2 seconds: 0..1s = 130 Hz bass harmonic voice, 1..2s = 320 Hz soprano harmonic voice
    const pcm = try a.alloc(f32, 32_000);
    defer a.free(pcm);
    for (0..16_000) |i| {
        const t = @as(f32, @floatFromInt(i)) / 16000.0;
        pcm[i] = 0.4 * @sin(2.0 * math.pi * 130.0 * t) + 0.2 * @sin(2.0 * math.pi * 260.0 * t);
    }
    for (16_000..32_000) |i| {
        const t = @as(f32, @floatFromInt(i)) / 16000.0;
        pcm[i] = 0.4 * @sin(2.0 * math.pi * 650.0 * t) + 0.25 * @sin(2.0 * math.pi * 1950.0 * t);
    }

    const segs = [_]SegmentSpan{
        .{ .start_ms = 0, .end_ms = 500 },
        .{ .start_ms = 500, .end_ms = 1000 },
        .{ .start_ms = 1000, .end_ms = 1500 },
        .{ .start_ms = 1500, .end_ms = 2000 },
    };
    const labels = try diarizeSegments(a, pcm, &segs, .{ .num_speakers = 2 });
    defer a.free(labels);
    try std.testing.expectEqual(labels[0], labels[1]);
    try std.testing.expectEqual(labels[2], labels[3]);
    try std.testing.expect(labels[0] != labels[2]);

    // Also exercise parallel multi-worker embedding extraction path (n >= 8)
    const segs8 = [_]SegmentSpan{
        .{ .start_ms = 0, .end_ms = 250 },
        .{ .start_ms = 250, .end_ms = 500 },
        .{ .start_ms = 500, .end_ms = 750 },
        .{ .start_ms = 750, .end_ms = 1000 },
        .{ .start_ms = 1000, .end_ms = 1250 },
        .{ .start_ms = 1250, .end_ms = 1500 },
        .{ .start_ms = 1500, .end_ms = 1750 },
        .{ .start_ms = 1750, .end_ms = 2000 },
    };
    const labels8 = try diarizeSegments(a, pcm, &segs8, .{ .num_speakers = 2 });
    defer a.free(labels8);
    for (0..4) |i| try std.testing.expectEqual(labels8[0], labels8[i]);
    for (4..8) |i| try std.testing.expectEqual(labels8[4], labels8[i]);
    try std.testing.expect(labels8[0] != labels8[4]);
}

test "diarization reserves no speaker for silence or short fillers" {
    const a = std.testing.allocator;
    const pcm: [16000]f32 = @splat(0);
    const ids = try diarizeSegments(a, &pcm, &.{ .{ .start_ms = 0, .end_ms = 10 }, .{ .start_ms = 10, .end_ms = 1000 } }, .{ .num_speakers = 2 });
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ unknown_speaker, unknown_speaker }, ids);
}

test "local speaker IDs follow centroids across reversed turns" {
    const a = std.testing.allocator;
    var speakers = Speakers{};
    defer speakers.deinit(a);
    var x: [EMBED_DIM]f32 = @splat(0);
    var y: [EMBED_DIM]f32 = @splat(0);
    x[0] = 1;
    y[1] = 1;
    var ids = [_]u32{ 0, 1 };
    try speakers.assign(a, &.{ x, y }, &ids, .{ .num_speakers = 2 });
    try speakers.assign(a, &.{ y, x }, &ids, .{ .num_speakers = 2 });
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, &ids);
    try std.testing.expectEqual(2, speakers.sums.items.len);
}

test "joint assignment reserves a strong match and bounds old speaker evidence" {
    const a = std.testing.allocator;
    var bank = Speakers{};
    defer bank.deinit(a);
    var x: Speakers.Vector = @splat(0);
    x[0] = 1;
    var y: Speakers.Vector = @splat(0);
    y[1] = 1;
    const opts = DiarizeOptions{ .num_speakers = 2 };
    var labels = [_]u32{ 0, 0 };
    try bank.assign(a, &.{ x, x }, &labels, opts);
    try std.testing.expectEqual(1, bank.sums.items.len);
    try bank.assign(a, &.{ y, y }, &labels, opts);
    try std.testing.expectEqual(2, bank.sums.items.len);
    var ambiguous: Speakers.Vector = @splat(0);
    ambiguous[0] = 0.8;
    ambiguous[1] = 0.6;
    labels = .{ 0, 1 };
    try bank.assign(a, &.{ ambiguous, x }, &labels, opts);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, &labels);
    for (0..80) |_| {
        labels = .{ 0, 0 };
        try bank.assign(a, &.{ x, x }, &labels, opts);
    }
    try std.testing.expectEqual(32, bank.weights.items[0]);
}
