//! Zero-workaround ASR audio ingestion built directly on Pantry `zig-audio`:
//! Decodes WAV/RF64, FLAC, MP3, OGG (Vorbis & Opus), MP4/M4A (AAC-LC & ALAC), WebM/Matroska,
//! AIFF, CAF, plus raw PCM (`s16le`, `f32le`), downmixes to mono, resamples via `zig-audio`'s
//! anti-aliased 32-tap sinc `Resampler` to 16,000 Hz float32, and applies optional DC removal,
//! 80 Hz speech high-pass filtering, and RMS normalization.
const std = @import("std");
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
    const ch_f: f32 = @floatFromInt(loaded.channels);
    var idx: usize = 0;
    for (loaded.frames.items) |*f| {
        for (0..@as(usize, @intCast(f.num_samples))) |s| {
            var acc: f32 = 0.0;
            for (0..loaded.channels) |ch| {
                acc += f.getSampleF32(s, @intCast(ch));
            }
            mono_src[idx] = acc / ch_f;
            idx += 1;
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
    for (0..n_frames) |i| {
        var acc: f32 = 0.0;
        for (0..channels) |ch| {
            const off = (i * channels + ch) * 2;
            const s = std.mem.readInt(i16, bytes[off..][0..2], .little);
            acc += @floatFromInt(s);
        }
        mono[i] = acc * inv;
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

    if (opts.remove_dc) {
        var mean: f64 = 0.0;
        for (samples) |s| mean += s;
        mean /= @as(f64, @floatFromInt(samples.len));
        const m_f32: f32 = @floatCast(mean);
        for (samples) |*s| s.* -= m_f32;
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
        var sq: f64 = 0.0;
        for (samples) |s| sq += @as(f64, s) * @as(f64, s);
        const rms: f32 = @floatCast(@sqrt(sq / @as(f64, @floatFromInt(samples.len))));
        if (rms > 1e-4) {
            // Target -20 dBFS (0.10 RMS), capped at 10x (+20 dB) gain with soft-clipping guard
            const gain = @min(@as(f32, 10.0), 0.10 / rms);
            for (samples) |*s| s.* = std.math.clamp(s.* * gain, -0.98, 0.98);
        }
    } else if (opts.normalize_peak) {
        var peak: f32 = 0.0;
        for (samples) |s| peak = @max(peak, @abs(s));
        if (peak > 1e-4) {
            const gain = 0.95 / peak;
            for (samples) |*s| s.* *= gain;
        }
    }
}
