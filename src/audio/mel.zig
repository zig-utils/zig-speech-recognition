//! Bit-exact OpenAI Whisper Log-Mel Spectrogram (`N_FFT = 400`, `HOP_LENGTH = 160`,
//! periodic Hann window, reflect padding, 80-bin or 128-bin Slaney Mel filterbank)
//! powered by `zig-audio`'s exact 400-point mixed-radix SIMD FFT (`RealFft400`).
const std = @import("std");
const builtin = @import("builtin");
const math = std.math;
const audio = @import("audio");
const thread_pool = @import("../tensor/thread_pool.zig");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_FREQ_BINS: usize = N_FFT / 2 + 1; // 201
pub const CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE; // 480,000
pub const CHUNK_FRAMES: usize = CHUNK_SAMPLES / HOP_LENGTH; // 3,000

/// Comptime periodic Hann window matching `torch.hann_window(400, periodic=True)` (zero runtime trig!).
const hann_window_400: [N_FFT]f32 = blk: {
    @setEvalBranchQuota(20_000);
    var w: [N_FFT]f32 = undefined;
    for (0..N_FFT) |i| {
        w[i] = @floatCast(0.5 * (1.0 - @cos(2.0 * math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(N_FFT)))));
    }
    break :blk w;
};

pub const MelSpectrogram = struct {
    borrowed: bool = false,
    /// Row-major `[n_mels, n_frames]`
    data: []f32,
    n_mels: usize,
    n_frames: usize,

    pub fn deinit(self: *const MelSpectrogram, allocator: std.mem.Allocator) void {
        if (!self.borrowed) allocator.free(self.data);
    }
};

/// Slaney Hertz-to-Mel conversion matching `librosa.filters.mel(..., htk=False, norm='slaney')`
/// and OpenAI Whisper's embedded mel filterbanks.
fn hzToMelSlaney(hz: f64) f64 {
    const f_sp: f64 = 200.0 / 3.0;
    const min_log_hz: f64 = 1000.0;
    const min_log_mel: f64 = min_log_hz / f_sp;
    const logstep: f64 = @log(6.4) / 27.0;
    if (hz >= min_log_hz) return min_log_mel + @log(hz / min_log_hz) / logstep;
    return hz / f_sp;
}

fn melToHzSlaney(mel: f64) f64 {
    const f_sp: f64 = 200.0 / 3.0;
    const min_log_hz: f64 = 1000.0;
    const min_log_mel: f64 = min_log_hz / f_sp;
    const logstep: f64 = @log(6.4) / 27.0;
    if (mel >= min_log_mel) return min_log_hz * @exp(logstep * (mel - min_log_mel));
    return f_sp * mel;
}

/// Compute Slaney-normalized Whisper Mel filterbank `[n_mels, 201]` when model omits embedded filters.
pub fn computeSlaneyMelFilters(allocator: std.mem.Allocator, n_mels: usize) ![]f32 {
    const filters = try allocator.alloc(f32, n_mels * N_FREQ_BINS);
    errdefer allocator.free(filters);
    @memset(filters, 0.0);

    const mel_min = hzToMelSlaney(0.0);
    const mel_max = hzToMelSlaney(@as(f64, @floatFromInt(SAMPLE_RATE)) / 2.0);

    const mel_pts = try allocator.alloc(f64, n_mels + 2);
    defer allocator.free(mel_pts);
    for (0..n_mels + 2) |i| {
        const m = mel_min + (mel_max - mel_min) * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_mels + 1));
        mel_pts[i] = melToHzSlaney(m);
    }

    const bin_hz = @as(f64, @floatFromInt(SAMPLE_RATE)) / @as(f64, @floatFromInt(N_FFT));
    for (0..n_mels) |m| {
        const f_left = mel_pts[m];
        const f_center = mel_pts[m + 1];
        const f_right = mel_pts[m + 2];
        const enorm = 2.0 / (f_right - f_left);
        const row = filters[m * N_FREQ_BINS .. (m + 1) * N_FREQ_BINS];
        for (0..N_FREQ_BINS) |k| {
            const f = @as(f64, @floatFromInt(k)) * bin_hz;
            if (f >= f_left and f <= f_center and f_center > f_left) {
                row[k] = @floatCast(((f - f_left) / (f_center - f_left)) * enorm);
            } else if (f > f_center and f <= f_right and f_right > f_center) {
                row[k] = @floatCast(((f_right - f) / (f_right - f_center)) * enorm);
            }
        }
    }
    return filters;
}

/// Compute exact OpenAI Whisper Log-Mel Spectrogram from 16 kHz mono float32 samples.
/// - `filters`: `[n_mels, 201]` (uses model's embedded filters if provided, else computes Slaney filters)
/// - `pad_to_30s`: when true, pads output to `CHUNK_FRAMES = 3000` frames (standard Whisper 30s window);
///   when false, emits exact `samples.len / HOP_LENGTH` frames (for dynamic `audio_ctx`!).
pub fn computeLogMel(
    allocator: std.mem.Allocator,
    samples: []const f32,
    n_mels: usize,
    embedded_filters: ?[]const f32,
    pad_to_30s: bool,
) !MelSpectrogram {
    return computeLogMelEx(allocator, samples, n_mels, embedded_filters, if (pad_to_30s) CHUNK_FRAMES else 0, 4);
}

/// Fast sparse-filterbank, multi-threaded Log-Mel Spectrogram:
/// - Precomputes each Mel triangle's exact non-zero `[start_bin, end_bin)` range (12x fewer MACs!)
/// - `min_frames`: pad up to at least `min_frames` (e.g. `enc_ctx * 2` for dynamic `audio_ctx` or `3000` for full 30s)
/// - SIMD-vectorizes dynamic-range clamping & normalization.
pub fn computeLogMelEx(
    allocator: std.mem.Allocator,
    samples: []const f32,
    n_mels: usize,
    embedded_filters: ?[]const f32,
    min_frames: usize,
    n_threads: usize,
) !MelSpectrogram {
    var owned_filters: ?[]f32 = null;
    defer if (owned_filters) |f| allocator.free(f);

    const filters: []const f32 = if (embedded_filters) |ef| blk: {
        if (ef.len >= n_mels * N_FREQ_BINS) break :blk ef;
        owned_filters = try computeSlaneyMelFilters(allocator, n_mels);
        break :blk owned_filters.?;
    } else blk: {
        owned_filters = try computeSlaneyMelFilters(allocator, n_mels);
        break :blk owned_filters.?;
    };

    // Precompute exact sparse non-zero bin range per Mel filter (stack-allocated for <= 256 mels!)
    var stack_ranges: [256]FilterRange = undefined;
    var heap_ranges: ?[]FilterRange = null;
    defer if (heap_ranges) |hr| allocator.free(hr);
    const filter_ranges: []FilterRange = if (n_mels <= stack_ranges.len)
        stack_ranges[0..n_mels]
    else blk: {
        const hr = try allocator.alloc(FilterRange, n_mels);
        heap_ranges = hr;
        break :blk hr;
    };
    prepareRanges(filters, filter_ranges);
    return computePrepared(allocator, samples, filters, filter_ranges, min_frames, n_threads);
}

pub const FilterRange = struct { start: u16, end: u16 };

pub fn prepareRanges(filters: []const f32, filter_ranges: []FilterRange) void {
    const n_mels = filter_ranges.len;
    for (0..n_mels) |m| {
        const frow = filters[m * N_FREQ_BINS .. (m + 1) * N_FREQ_BINS];
        var s: u16 = N_FREQ_BINS;
        var e: u16 = 0;
        for (0..N_FREQ_BINS) |k| {
            if (frow[k] != 0.0) {
                if (s == N_FREQ_BINS) s = @intCast(k);
                e = @intCast(k + 1);
            }
        }
        filter_ranges[m] = if (s < e) .{ .start = s, .end = e } else .{ .start = 0, .end = 0 };
    }
}

/// One append-only PCM stream and filter bank. Entries contain unclamped
/// log energies followed by the frame peak. Both boundary regions are dynamic.
pub const FrameCache = struct {
    /// When enabled, spectra borrow output until the next cache operation.
    reuse_output: bool = false,
    output: std.ArrayList(f32) = .empty,
    rows: std.ArrayList(f32) = .empty,
    stride: usize = 0,

    pub fn deinit(self: *FrameCache, a: std.mem.Allocator) void {
        self.rows.deinit(a);
        self.output.deinit(a);
    }
    pub fn advance(self: *FrameCache, samples: usize) void {
        const drop = samples / HOP_LENGTH * self.stride;
        if (samples % HOP_LENGTH != 0 or drop >= self.rows.items.len) {
            self.rows.clearRetainingCapacity();
            return;
        }
        std.mem.copyForwards(f32, self.rows.items[0 .. self.rows.items.len - drop], self.rows.items[drop..]);
        self.rows.items.len -= drop;
    }
};

pub fn computePrepared(allocator: std.mem.Allocator, samples: []const f32, filters: []const f32, filter_ranges: []const FilterRange, min_frames: usize, n_threads: usize) !MelSpectrogram {
    return computeCached(allocator, samples, filters, filter_ranges, min_frames, n_threads, null);
}

pub fn computeCached(allocator: std.mem.Allocator, samples: []const f32, filters: []const f32, filter_ranges: []const FilterRange, min_frames: usize, n_threads: usize, cache: ?*FrameCache) !MelSpectrogram {
    const n_mels = filter_ranges.len;
    const raw_frames = if (samples.len == 0) 0 else samples.len / HOP_LENGTH;
    const n_frames: usize = if (min_frames > 0)
        @max(min_frames, (raw_frames + 1) & ~@as(usize, 1))
    else
        @max(2, (raw_frames + 1) & ~@as(usize, 1)); // even frame count for stride-2 Conv2

    const fft400 = comptime blk: {
        @setEvalBranchQuota(100_000);
        break :blk audio.RealFft400.init();
    };
    const borrowed = cache != null and cache.?.reuse_output;
    const mel_data = if (borrowed) blk: {
        try cache.?.output.resize(allocator, n_mels * n_frames);
        break :blk cache.?.output.items;
    } else try allocator.alloc(f32, n_mels * n_frames);
    errdefer if (!borrowed) allocator.free(mel_data);

    var stack_maxes: [4096]f32 = undefined;
    var heap_maxes: ?[]f32 = null;
    defer if (heap_maxes) |hm| allocator.free(hm);
    const frame_maxes: []f32 = if (n_frames <= stack_maxes.len)
        stack_maxes[0..n_frames]
    else blk: {
        const hm = try allocator.alloc(f32, n_frames);
        heap_maxes = hm;
        break :blk hm;
    };

    const stride = n_mels + 1;
    const stable = @min(n_frames, if (samples.len < N_FFT / 2) 0 else (samples.len - N_FFT / 2) / HOP_LENGTH + 1);
    var reused: usize = 0;
    if (cache) |c| {
        if (c.stride != stride) c.rows.clearRetainingCapacity();
        c.stride = stride;
        reused = @min(stable, c.rows.items.len / stride);
        try c.rows.ensureTotalCapacity(allocator, stable * stride);
    }
    const MelCtx = struct {
        reused: usize,
        raw: []const f32,
        samples: []const f32,
        filters: []const f32,
        filter_ranges: []const FilterRange,
        hann: *const [N_FFT]f32,
        fft400: *const audio.RealFft400,
        mel_data: []f32,
        frame_maxes: []f32,
        n_mels: usize,
        n_frames: usize,
    };
    var ctx = MelCtx{
        .reused = reused,
        .raw = if (cache) |c| c.rows.items else &.{},
        .samples = samples,
        .filters = filters,
        .filter_ranges = filter_ranges,
        .hann = &hann_window_400,
        .fft400 = &fft400,
        .mel_data = mel_data,
        .frame_maxes = frame_maxes,
        .n_mels = n_mels,
        .n_frames = n_frames,
    };

    const runFrame = struct {
        fn exec(raw: *anyopaque, t: usize) void {
            const c: *const MelCtx = @ptrCast(@alignCast(raw));
            if (t >= 2 and t < c.reused) {
                const row = c.raw[t * (c.n_mels + 1) ..];
                for (0..c.n_mels) |m| c.mel_data[m * c.n_frames + t] = row[m];
                c.frame_maxes[t] = row[c.n_mels];
                return;
            }
            const pad: isize = N_FFT / 2;
            const slen: isize = @intCast(c.samples.len);
            const center: isize = @as(isize, @intCast(t * HOP_LENGTH)) - pad;

            // Fast path: pure zero-padded tail beyond audio end skips FFT completely!
            if (slen == 0 or center >= slen) {
                const log_zero: f32 = -10.0; // log10(1e-10)
                for (0..c.n_mels) |m| c.mel_data[m * c.n_frames + t] = log_zero;
                c.frame_maxes[t] = log_zero;
                return;
            }

            var frame_buf: [N_FFT]f32 = undefined;
            var power_buf: [N_FREQ_BINS]f32 = undefined;

            if (center >= 0 and center + N_FFT <= slen) {
                // Interior frame fast path: zero branches, native VecLen SIMD window multiply!
                const src = c.samples[@intCast(center)..][0..N_FFT];
                var i: usize = 0;
                while (i + VecLen <= N_FFT) : (i += VecLen) {
                    const sv: Vec = src[i..][0..VecLen].*;
                    const hv: Vec = c.hann[i..][0..VecLen].*;
                    frame_buf[i..][0..VecLen].* = sv * hv;
                }
            } else {
                for (0..N_FFT) |i| {
                    var idx = center + @as(isize, @intCast(i));
                    var sample: f32 = 0.0;
                    if (slen > 1) {
                        if (idx < 0) idx = -idx;
                        if (idx < slen) sample = c.samples[@intCast(idx)];
                    } else if (slen == 1 and idx == 0) {
                        sample = c.samples[0];
                    }
                    frame_buf[i] = sample * c.hann[i];
                }
            }

            c.fft400.powerSpectrum(&frame_buf, &power_buf);

            var fmax: f32 = -math.inf(f32);
            for (0..c.n_mels) |m| {
                const rng = c.filter_ranges[m];
                const frow = c.filters[m * N_FREQ_BINS .. (m + 1) * N_FREQ_BINS];
                var acc_v: @Vector(4, f32) = @splat(0.0);
                var k: usize = rng.start;
                while (k + 4 <= rng.end) : (k += 4) {
                    acc_v = @mulAdd(@Vector(4, f32), frow[k..][0..4].*, power_buf[k..][0..4].*, acc_v);
                }
                var acc = @reduce(.Add, acc_v);
                while (k < rng.end) : (k += 1) acc += frow[k] * power_buf[k];
                const log_val: f32 = @log10(@max(acc, 1e-10));
                c.mel_data[m * c.n_frames + t] = log_val;
                if (log_val > fmax) fmax = log_val;
            }
            c.frame_maxes[t] = fmax;
        }
    }.exec;

    const workers = @min(@max(n_threads, 1), thread_pool.MaxWorkers);
    if (workers > 1 and n_frames >= 128) {
        thread_pool.parallelFor(n_frames, 32, workers, @ptrCast(&ctx), runFrame);
    } else {
        for (0..n_frames) |t| runFrame(@ptrCast(&ctx), t);
    }

    if (cache) |c| {
        c.rows.items.len = stable * stride;
        for (reused..stable) |t| {
            const row = c.rows.items[t * stride ..];
            for (0..n_mels) |m| row[m] = mel_data[m * n_frames + t];
            row[n_mels] = frame_maxes[t];
        }
    }
    var global_max: f32 = -math.inf(f32);
    for (frame_maxes) |fm| {
        if (fm > global_max) global_max = fm;
    }

    // Native VecLen SIMD Whisper dynamic-range clamp & normalization: (max(val, max - 8.0) + 4.0) * 0.25
    const floor_val = global_max - 8.0;
    const floor_v: Vec = @splat(floor_val);
    const four_v: Vec = @splat(4.0);
    const quarter_v: Vec = @splat(0.25);
    var idx: usize = 0;
    while (idx + VecLen <= mel_data.len) : (idx += VecLen) {
        const v: Vec = mel_data[idx..][0..VecLen].*;
        mel_data[idx..][0..VecLen].* = (@max(v, floor_v) + four_v) * quarter_v;
    }
    while (idx < mel_data.len) : (idx += 1) {
        mel_data[idx] = (@max(mel_data[idx], floor_val) + 4.0) * 0.25;
    }

    return .{
        .data = mel_data,
        .borrowed = borrowed,
        .n_mels = n_mels,
        .n_frames = n_frames,
    };
}

test "computeLogMel produces exact 80-bin and 128-bin Whisper shapes and normalized range" {
    const a = std.testing.allocator;
    var pcm: [16_000]f32 = undefined; // 1 second 440 Hz tone
    for (&pcm, 0..) |*s, i| s.* = 0.5 * @sin(2.0 * math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);

    const mel80 = try computeLogMel(a, &pcm, 80, null, false);
    defer mel80.deinit(a);
    try std.testing.expectEqual(@as(usize, 80), mel80.n_mels);
    try std.testing.expectEqual(@as(usize, 100), mel80.n_frames);
    for (mel80.data) |v| {
        try std.testing.expect(v >= -1.5 and v <= 2.5);
    }

    const mel128 = try computeLogMel(a, &pcm, 128, null, true);
    defer mel128.deinit(a);
    try std.testing.expectEqual(@as(usize, 128), mel128.n_mels);
    try std.testing.expectEqual(@as(usize, 3000), mel128.n_frames);
}

test "prepared filters match generated 80 and 128 bin features" {
    const a = std.testing.allocator;
    var pcm: [1600]f32 = undefined;
    for (&pcm, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)));
    for ([_]usize{ 80, 128 }) |n| {
        const filters = try computeSlaneyMelFilters(a, n);
        defer a.free(filters);
        var ranges: [128]FilterRange = undefined;
        prepareRanges(filters, ranges[0..n]);
        const expected = try computeLogMelEx(a, &pcm, n, null, 0, 1);
        defer expected.deinit(a);
        const actual = try computePrepared(a, &pcm, filters, ranges[0..n], 0, 1);
        defer actual.deinit(a);
        try std.testing.expectEqualSlices(f32, expected.data, actual.data);
    }
}

test "cached spectra remain exact across a loud burst and a rotated left edge" {
    const a = std.testing.allocator;
    const filters = try computeSlaneyMelFilters(a, 80);
    defer a.free(filters);
    var ranges: [80]FilterRange = undefined;
    prepareRanges(filters, &ranges);
    var cache: FrameCache = .{};
    defer cache.deinit(a);
    var samples: [8000]f32 = undefined;
    for (&samples, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.073) * (if (i < 4639) @as(f32, 0.00001) else 1);
    for ([_]usize{ 4000, 4639, 7200, 8000 }, [_]usize{ 0, 0, 0, 960 }) |end, start| {
        cache.advance(start);
        const cached = try computeCached(a, samples[start..end], filters, &ranges, 150, 2, &cache);
        defer cached.deinit(a);
        const exact = try computePrepared(a, samples[start..end], filters, &ranges, 150, 1);
        defer exact.deinit(a);
        try std.testing.expectEqualSlices(f32, exact.data, cached.data);
    }
}
