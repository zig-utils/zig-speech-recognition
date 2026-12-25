//! Zero-workaround ASR audio ingestion built directly on Pantry `zig-audio`:
//! Decodes WAV/RF64, FLAC, MP3, OGG (Vorbis & Opus), MP4/M4A (AAC-LC & ALAC), WebM/Matroska,
//! AIFF, CAF, plus raw PCM (`s16le`, `f32le`), downmixes to mono, resamples via `zig-audio`'s
//! anti-aliased 32-tap sinc `Resampler` to 16,000 Hz float32, and applies optional DC removal,
//! 80 Hz speech high-pass filtering, and RMS normalization.
const std = @import("std");
const builtin = @import("builtin");
const audio = @import("audio");

pub const max_audio_bytes: usize = 512 * 1024 * 1024; // 512 MiB cap
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

pub const PreprocessOptions = struct {
    remove_dc: bool = true,
    highpass_80hz: bool = false,
    normalize_peak: bool = false,
    /// Normalize speech loudness toward target RMS (`-20 dBFS ~= 0.10`) with soft limiter to prevent clipping.
    normalize_rms: bool = false,
};

pub const MonoAudio16k = struct {
    samples: []f32,
    original_sample_rate: u32,
    original_channels: u8,

    pub fn deinit(self: *const MonoAudio16k, allocator: std.mem.Allocator) void {
        allocator.free(self.samples);
    }

    pub fn durationMs(self: *const MonoAudio16k) u32 {
        return @intCast((self.samples.len * 1000) / TARGET_SAMPLE_RATE);
    }
};

/// Decode any audio container/codec supported by `zig-audio` into canonical 16 kHz mono float32.
pub fn loadMono16kFromBytes(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    opts: PreprocessOptions,
) !MonoAudio16k {
    if (bytes.len == 0 or bytes.len > max_audio_bytes) return error.InvalidAudio;

    var loaded = audio.Audio.loadFromMemory(allocator, bytes) catch return error.InvalidAudio;
    defer loaded.deinit();

    const total_samples: usize = @intCast(loaded.totalSamples());
    if (total_samples == 0 or loaded.sample_rate == 0 or loaded.channels == 0) return error.InvalidAudio;

    const mono_src = try allocator.alloc(f32, total_samples);
    var idx: usize = 0;
    if (loaded.channels == 1) {
        for (loaded.frames.items) |*f| {
            for (0..@as(usize, @intCast(f.num_samples))) |s| {
                mono_src[idx] = f.getSampleF32(s, 0);
                idx += 1;
            }
        }
    } else if (loaded.channels == 2) {
        for (loaded.frames.items) |*f| {
            for (0..@as(usize, @intCast(f.num_samples))) |s| {
                mono_src[idx] = 0.5 * (f.getSampleF32(s, 0) + f.getSampleF32(s, 1));
                idx += 1;
            }
        }
    } else {
        const ch_f: f32 = @floatFromInt(loaded.channels);
        const inv_ch: f32 = 1.0 / ch_f;
        for (loaded.frames.items) |*f| {
            for (0..@as(usize, @intCast(f.num_samples))) |s| {
                var acc: f32 = 0.0;
                for (0..loaded.channels) |ch| {
                    acc += f.getSampleF32(s, @intCast(ch));
                }
                mono_src[idx] = acc * inv_ch;
                idx += 1;
            }
        }
    }

    var out_samples: []f32 = undefined;
    if (loaded.sample_rate == TARGET_SAMPLE_RATE) {
        out_samples = mono_src;
    } else {
        defer allocator.free(mono_src);
        out_samples = try audio.processing.resample(
            allocator,
            mono_src,
            loaded.sample_rate,
            TARGET_SAMPLE_RATE,
            1,
            .best,
        );
    }
    errdefer allocator.free(out_samples);

    applyPreprocess(out_samples, opts);
    return .{
        .samples = out_samples,
        .original_sample_rate = loaded.sample_rate,
        .original_channels = loaded.channels,
    };
}

pub fn loadMono16kFromFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    opts: PreprocessOptions,
) !MonoAudio16k {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_audio_bytes));
    defer allocator.free(bytes);
    return loadMono16kFromBytes(allocator, bytes, opts);
}

/// Convert raw little-endian 16-bit signed PCM (`s16le`) at `sample_rate` / `channels` to 16 kHz mono f32.
pub fn fromRawS16Le(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    sample_rate: u32,
    channels: u8,
    opts: PreprocessOptions,
) !MonoAudio16k {
    if (channels == 0 or sample_rate == 0) return error.InvalidAudio;
    const frame_bytes = @as(usize, channels) * 2;
    const n_frames = bytes.len / frame_bytes;
    if (n_frames == 0) return error.InvalidAudio;

    const mono = try allocator.alloc(f32, n_frames);
    const inv: f32 = 1.0 / (32768.0 * @as(f32, @floatFromInt(channels)));
    const V8 = @Vector(8, f32);
    const inv_v: V8 = @splat(inv);
    if (channels == 1) {
        var i: usize = 0;
        if (comptime builtin.cpu.arch.endian() == .little) {
            while (i + 8 <= n_frames) : (i += 8) {
                var raw: [8]i16 = undefined;
                @memcpy(std.mem.asBytes(&raw), bytes[i * 2 ..][0..16]);
                const fv: V8 = @floatFromInt(@as(@Vector(8, i16), raw));
                mono[i..][0..8].* = fv * inv_v;
            }
        }
        while (i < n_frames) : (i += 1) {
            const s = std.mem.readInt(i16, bytes[i * 2 ..][0..2], .little);
            mono[i] = @as(f32, @floatFromInt(s)) * inv;
        }
    } else if (channels == 2) {
        var i: usize = 0;
        if (comptime builtin.cpu.arch.endian() == .little) {
            while (i + 8 <= n_frames) : (i += 8) {
                var raw0: [8]i16 = undefined;
                var raw1: [8]i16 = undefined;
                @memcpy(std.mem.asBytes(&raw0), bytes[i * 4 ..][0..16]);
                @memcpy(std.mem.asBytes(&raw1), bytes[i * 4 + 16 ..][0..16]);
                const f0: V8 = @floatFromInt(@as(@Vector(8, i16), raw0));
                const f1: V8 = @floatFromInt(@as(@Vector(8, i16), raw1));
                const left = @shuffle(f32, f0, f1, [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 });
                const right = @shuffle(f32, f0, f1, [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 });
                mono[i..][0..8].* = (left + right) * inv_v;
            }
        }
        while (i < n_frames) : (i += 1) {
            const l = std.mem.readInt(i16, bytes[i * 4 ..][0..2], .little);
            const r = std.mem.readInt(i16, bytes[i * 4 + 2 ..][0..2], .little);
            mono[i] = (@as(f32, @floatFromInt(l)) + @as(f32, @floatFromInt(r))) * inv;
        }
    } else {
        for (0..n_frames) |i| {
            var acc: f32 = 0.0;
            for (0..channels) |ch| {
                const off = (i * channels + ch) * 2;
                const s = std.mem.readInt(i16, bytes[off..][0..2], .little);
                acc += @floatFromInt(s);
            }
            mono[i] = acc * inv;
        }
    }

    var out: []f32 = undefined;
    if (sample_rate == TARGET_SAMPLE_RATE) {
        out = mono;
    } else {
        defer allocator.free(mono);
        out = try audio.processing.resample(allocator, mono, sample_rate, TARGET_SAMPLE_RATE, 1, .best);
    }
    applyPreprocess(out, opts);
    return .{ .samples = out, .original_sample_rate = sample_rate, .original_channels = channels };
}

/// Convert raw float32 PCM (`f32le`) at arbitrary sample rate to canonical 16 kHz mono f32.
pub fn fromPcmF32(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    sample_rate: u32,
    channels: u8,
    opts: PreprocessOptions,
) !MonoAudio16k {
    if (channels == 0 or sample_rate == 0 or pcm.len < channels) return error.InvalidAudio;
    const n_frames = pcm.len / channels;
    const mono = try allocator.alloc(f32, n_frames);
    if (channels == 1) {
        @memcpy(mono, pcm[0..n_frames]);
    } else if (channels == 2) {
        const V8 = @Vector(8, f32);
        const half_v: V8 = @splat(0.5);
        var i: usize = 0;
        while (i + 8 <= n_frames) : (i += 8) {
            const f0: V8 = pcm[i * 2 ..][0..8].*;
            const f1: V8 = pcm[i * 2 + 8 ..][0..8].*;
            const left = @shuffle(f32, f0, f1, [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 });
            const right = @shuffle(f32, f0, f1, [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 });
            mono[i..][0..8].* = (left + right) * half_v;
        }
        while (i < n_frames) : (i += 1) {
            mono[i] = 0.5 * (pcm[i * 2] + pcm[i * 2 + 1]);
        }
    } else {
        const inv: f32 = 1.0 / @as(f32, @floatFromInt(channels));
        for (0..n_frames) |i| {
            var acc: f32 = 0.0;
            for (0..channels) |ch| acc += pcm[i * channels + ch];
            mono[i] = acc * inv;
        }
    }

    var out: []f32 = undefined;
    if (sample_rate == TARGET_SAMPLE_RATE) {
        out = mono;
    } else {
        defer allocator.free(mono);
        out = try audio.processing.resample(allocator, mono, sample_rate, TARGET_SAMPLE_RATE, 1, .best);
    }
    applyPreprocess(out, opts);
    return .{ .samples = out, .original_sample_rate = sample_rate, .original_channels = channels };
}

pub fn applyPreprocess(samples: []f32, opts: PreprocessOptions) void {
    if (samples.len == 0) return;
    const V8 = @Vector(8, f32);

    if (opts.remove_dc) {
        var sum_v: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= samples.len) : (i += 8) {
            sum_v += @as(V8, samples[i..][0..8].*);
        }
        var mean: f64 = @reduce(.Add, sum_v);
        while (i < samples.len) : (i += 1) mean += samples[i];
        const m_f32: f32 = @floatCast(mean / @as(f64, @floatFromInt(samples.len)));
        const mv: V8 = @splat(m_f32);
        i = 0;
        while (i + 8 <= samples.len) : (i += 8) {
            samples[i..][0..8].* = @as(V8, samples[i..][0..8].*) - mv;
        }
        while (i < samples.len) : (i += 1) samples[i] -= m_f32;
    }

    if (opts.highpass_80hz) {
        // First-order 80 Hz DC/rumble high-pass at 16 kHz (RC = 1/(2*pi*80), alpha ~= 0.9695)
        const alpha: f32 = 0.9695;
        var prev_x: f32 = samples[0];
        var prev_y: f32 = 0.0;
        for (samples) |*s| {
            const x = s.*;
            const y = alpha * (prev_y + x - prev_x);
            prev_x = x;
            prev_y = y;
            s.* = y;
        }
    }

    if (opts.normalize_rms) {
        var sq_v: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= samples.len) : (i += 8) {
            const sv: V8 = samples[i..][0..8].*;
            sq_v = @mulAdd(V8, sv, sv, sq_v);
        }
        var sq: f64 = @reduce(.Add, sq_v);
        while (i < samples.len) : (i += 1) sq += @as(f64, samples[i]) * @as(f64, samples[i]);
        const rms: f32 = @floatCast(@sqrt(sq / @as(f64, @floatFromInt(samples.len))));
        if (rms > 1e-4) {
            // Target -20 dBFS (0.10 RMS), capped at 10x (+20 dB) gain with SIMD soft-clipping guard
            const gain = @min(@as(f32, 10.0), 0.10 / rms);
            const gv: V8 = @splat(gain);
            const lo_v: V8 = @splat(-0.98);
            const hi_v: V8 = @splat(0.98);
            i = 0;
            while (i + 8 <= samples.len) : (i += 8) {
                const scaled = @as(V8, samples[i..][0..8].*) * gv;
                samples[i..][0..8].* = @min(hi_v, @max(lo_v, scaled));
            }
            while (i < samples.len) : (i += 1) samples[i] = std.math.clamp(samples[i] * gain, -0.98, 0.98);
        }
    } else if (opts.normalize_peak) {
        var pk_v: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= samples.len) : (i += 8) {
            pk_v = @max(pk_v, @abs(@as(V8, samples[i..][0..8].*)));
        }
        var peak: f32 = @reduce(.Max, pk_v);
        while (i < samples.len) : (i += 1) peak = @max(peak, @abs(samples[i]));
        if (peak > 1e-4) {
            const gain = 0.95 / peak;
            const gv: V8 = @splat(gain);
            i = 0;
            while (i + 8 <= samples.len) : (i += 8) {
                samples[i..][0..8].* = @as(V8, samples[i..][0..8].*) * gv;
            }
            while (i < samples.len) : (i += 1) samples[i] *= gain;
        }
    }
}

test "SIMD fromRawS16Le and fromPcmF32 mono/stereo exact conversion" {
    const a = std.testing.allocator;
    // 19 frames (2x8 SIMD + 3 scalar tail)
    var s16_mono: [19 * 2]u8 = undefined;
    var s16_stereo: [19 * 4]u8 = undefined;
    var f32_stereo: [19 * 2]f32 = undefined;
    for (0..19) |i| {
        const l: i16 = @intCast(@as(i32, @intCast(i)) * 1000 - 9000);
        const r: i16 = @intCast(-@as(i32, @intCast(i)) * 500 + 4000);
        std.mem.writeInt(i16, s16_mono[i * 2 ..][0..2], l, .little);
        std.mem.writeInt(i16, s16_stereo[i * 4 ..][0..2], l, .little);
        std.mem.writeInt(i16, s16_stereo[i * 4 + 2 ..][0..2], r, .little);
        f32_stereo[i * 2] = @as(f32, @floatFromInt(l)) / 32768.0;
        f32_stereo[i * 2 + 1] = @as(f32, @floatFromInt(r)) / 32768.0;
    }

    const m1 = try fromRawS16Le(a, &s16_mono, TARGET_SAMPLE_RATE, 1, .{ .remove_dc = false });
    defer m1.deinit(a);
    const m2 = try fromRawS16Le(a, &s16_stereo, TARGET_SAMPLE_RATE, 2, .{ .remove_dc = false });
    defer m2.deinit(a);
    const mf = try fromPcmF32(a, &f32_stereo, TARGET_SAMPLE_RATE, 2, .{ .remove_dc = false });
    defer mf.deinit(a);

    try std.testing.expectEqual(@as(usize, 19), m1.samples.len);
    for (0..19) |i| {
        const l: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) * 1000 - 9000)) / 32768.0;
        const r: f32 = @as(f32, @floatFromInt(-@as(i32, @intCast(i)) * 500 + 4000)) / 32768.0;
        try std.testing.expectApproxEqAbs(l, m1.samples[i], 1e-6);
        try std.testing.expectApproxEqAbs(0.5 * (l + r), m2.samples[i], 1e-6);
        try std.testing.expectApproxEqAbs(0.5 * (l + r), mf.samples[i], 1e-6);
    }
}
