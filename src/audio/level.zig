//! Speech-level checks and bounded gain. Never modify the original PCM.
const std = @import("std");

pub const QuietSpeech = struct {
    scratch: std.ArrayList(f32) = .empty,
    gain: f32 = 1,

    pub fn deinit(self: *QuietSpeech, allocator: std.mem.Allocator) void {
        self.scratch.deinit(allocator);
    }

    // A single multiplier preserves relative level and sample positions.
    // Discrete steps allow a growing live window to reuse interior spectra.
    pub fn prepare(self: *QuietSpeech, allocator: std.mem.Allocator, pcm: []const f32) ![]const f32 {
        return self.apply(allocator, pcm, speechGain(pcm));
    }

    /// Run only on regions selected by the default energy detector.
    pub fn prepareDetected(self: *QuietSpeech, allocator: std.mem.Allocator, pcm: []const f32) !?[]const f32 {
        const peak = quietPeak(pcm, 0.002) orelse return try self.prepare(allocator, pcm);
        // The DC removal filter starts at the first sample. A nonzero
        // starting value can nearly double the peak for the first few
        // filter time constants. Check the settled level as well.
        if (peak >= 0.001 and (pcm.len < 16000 or quietPeak(pcm[800..], 0.001) == null))
            return try self.prepare(allocator, pcm);
        if (!hasVoicing(pcm, peak) or repeatingTone(pcm, peak)) return null;
        // A short reply may have less than one second of retained audio.
        // Use the same bounded gain once its voicing has been confirmed.
        if (peak < 0.001)
            return try self.apply(allocator, pcm, if (peak < 0.0006) 512 else 128);
        return try self.prepare(allocator, pcm);
    }

    /// Scale only the quiet opening. Keep the following sentence at its
    /// recorded level and reserve its original pre-roll for the next turn.
    pub fn prepareOpening(self: *QuietSpeech, allocator: std.mem.Allocator, pcm: []const f32, prior: ?usize) !?[]const f32 {
        // Already isolated commands have their own onset and retry logic.
        // Keep longer boundaries only when both detectors locate the same
        // pause to within two frames. The following turn must not shift.
        if (prior) |n| {
            if (n <= 16800 or n > 24000 or n >= pcm.len) return null;
        }
        const detected = quietOpening(pcm) orelse return null;
        const cut = prior orelse detected;
        if (@max(cut, detected) - @min(cut, detected) > 320) return null;
        const lead = pcm[0..cut];
        const peak = @max(std.mem.max(f32, lead), -std.mem.min(f32, lead));
        return try self.apply(allocator, lead, @min(256, 0.25 / peak));
    }

    fn apply(self: *QuietSpeech, allocator: std.mem.Allocator, pcm: []const f32, scale: f32) ![]const f32 {
        if (scale == 1) {
            self.gain = 1;
            return pcm;
        }
        try self.scratch.resize(allocator, pcm.len);
        for (pcm, self.scratch.items) |x, *out| out.* = x * scale;
        self.gain = scale;
        return self.scratch.items;
    }
};

// A faint first word can fall below a turn threshold set by a much
// louder sentence. Require a pause and pitch structure on both sides.
fn quietOpening(pcm: []const f32) ?usize {
    if (pcm.len < 24000 or pcm.len > 15 * 16000) return null;
    var peak: f32 = 0;
    var gap: usize = 0;
    var i: usize = 0;
    while (i <= @min(24000, pcm.len - 16000)) : (i += 160) {
        const b = pcm[i..][0..160];
        const hi = std.mem.max(f32, b);
        const lo = std.mem.min(f32, b);
        if (i >= 5600 and gap >= 1440 and hi - lo >= 0.0012 and peak >= 0.0006) {
            var onset = i;
            while (onset < i + 800) : (onset += 16) {
                const block = pcm[onset..][0..16];
                if (std.mem.max(f32, block) - std.mem.min(f32, block) >= 0.004) break;
            }
            if (onset == i + 800) onset = i;
            const cut = onset - 1360;
            const next = pcm[i..][0..16000];
            const attack = next[0..2400];
            const rise = std.mem.max(f32, attack) - std.mem.min(f32, attack);
            const loud = @max(std.mem.max(f32, next), -std.mem.min(f32, next));
            if (rise >= @max(0.04, peak * 16) and loud >= @max(0.06, peak * 32) and
                sustainedVoice(pcm[0..cut]) and hasVoicing(pcm[0..cut], peak) and
                !repeatingTone(pcm[0..cut], peak) and hasVoicing(next, loud)) return cut;
        }
        peak = @max(peak, hi, -lo);
        if (peak > 0.006) return null;
        gap = if (hi - lo <= 0.00015) gap + 160 else 0;
    }
    return null;
}

// Separated bell strikes can have enough pitched frames in total.
// Require 100 ms of connected sound above 30% of peak frame RMS.
fn sustainedVoice(lead: []const f32) bool {
    var energies: [150]f32 = undefined;
    const blocks = energies[0 .. lead.len / 160];
    var loudest: f32 = 0;
    for (blocks, 0..) |*energy, i| {
        energy.* = 0;
        for (lead[i * 160 ..][0..160]) |x| energy.* += x * x;
        loudest = @max(loudest, energy.*);
    }
    var run: usize = 0;
    for (blocks) |energy| {
        run = if (energy > loudest * 0.09) run + 1 else 0;
        if (run == 10) return true;
    }
    return false;
}

// Look for a quiet answer outside the last padded span. Only a
// short, separated voice can bypass the previous speaker's noise floor.
// Never move the accepted boundary or pass any sample to both regions.
pub fn quietReply(before: []const f32, tail: []const f32) bool {
    // Keep the input within the decoder's short command budget. Measure
    // the reply itself from the onset so a longer pause cannot hide it.
    if (before.len < 16000 or tail.len < 4000 or tail.len > 16800) return false;
    const prior = before[before.len - 16000 ..];
    const loud = @max(std.mem.max(f32, prior), -std.mem.min(f32, prior));
    const peak = quietPeak(tail, @min(0.04, loud * 0.125)) orelse return false;
    if (loud < 0.06 or peak < 0.002) return false;
    // A pause may extend across the edge. Measure peak-to-peak range
    // to avoid mistaking slow DC filter decay for an attack.
    const hop = 160;
    var quiet: usize = 0;
    while (quiet < 6) : (quiet += 1) {
        const end = prior.len - quiet * hop;
        const block = prior[end - hop .. end];
        if (std.mem.max(f32, block) - std.mem.min(f32, block) > 0.0004) break;
    }
    var i: usize = 0;
    while (i + hop <= @min(4800, tail.len)) : (i += hop) {
        const block = tail[i..][0..hop];
        if (std.mem.max(f32, block) - std.mem.min(f32, block) <= 0.0004) {
            quiet += 1;
            continue;
        }
        if (quiet < 6 or tail.len - i < 3200 or tail.len - i > 12800) return false;
        if (!sustainedVoice(tail) or !hasVoicing(tail, peak)) return false;
        // Reject bells and other stable harmonic signals, including
        // those with enough modulation to pass the voice test.
        var lag: usize = 40;
        while (lag <= 224) : (lag += 2) {
            if (periodicity(tail, lag, 4) > 0.93 and periodicity(tail, lag, 1) > 0.93) return false;
        }
        return true;
    }
    return false;
}

/// Only the faintest range needs support below the default activity floor.
pub fn faintSpeech(pcm: []const f32) bool {
    return boundedGain(pcm, 0.00390625) > 1;
}

fn speechGain(pcm: []const f32) f32 {
    return boundedGain(pcm, 0.0625);
}

fn boundedGain(pcm: []const f32, ceiling: f32) f32 {
    if (pcm.len < 16000) return 1;
    var peak: f32 = 0;
    for (pcm) |sample| {
        peak = @max(peak, @abs(sample));
        if (peak >= ceiling) return 1;
    }
    if (peak < 0.0006 or !varyingVoice(pcm, peak)) return 1;
    var gain: f32 = 4;
    while (gain < 128 and gain * peak < 0.25) gain *= 2;
    return gain;
}

fn quietPeak(pcm: []const f32, ceiling: f32) ?f32 {
    var peak: f32 = 0;
    for (pcm) |sample| {
        peak = @max(peak, @abs(sample));
        if (peak >= ceiling) return null;
    }
    return peak;
}

/// Check the detector's bounded history before accepting activity below
/// the usual floor. The adaptive noise and crossing tests still apply.
pub fn lowVoice(pcm: []const f32) bool {
    if (pcm.len < 16000) return false;
    const peak = quietPeak(pcm, 0.001) orelse return false;
    // Accept peaks that round to at least six signed 16-bit counts.
    if (peak < 5.5 / 32768.0) return false;
    var soft: usize = 0;
    var offset: usize = 0;
    while (offset + 320 <= pcm.len) : (offset += 320) {
        const block = pcm[offset..][0..320];
        if (std.mem.max(f32, block) - std.mem.min(f32, block) <= peak * 0.20) soft += 1;
        if (soft >= 4) return hasVoicing(pcm, peak);
    }
    return false;
}

/// Look for four voiced 40 ms frames at 20 ms spacing. Pass the
/// absolute sample peak for this slice. Require distributed energy,
/// excursions on both sides of zero and pitch structure. Raw sign
/// flips alone are unstable near the quantization floor.
pub fn hasVoicing(pcm: []const f32, peak: f32) bool {
    var voiced: usize = 0;
    var offset: usize = 0;
    while (offset + 640 <= pcm.len) : (offset += 320) {
        const block = pcm[offset..][0..640];
        const swing = std.mem.max(f32, block) - std.mem.min(f32, block);
        if (swing <= 0 or swing < peak * 0.25) continue;
        const threshold = swing * 0.10;
        var positive = block[0] > 0;
        var changes: usize = 0;
        var energy: f32 = 0;
        var difference: f32 = 0;
        for (block[1..], block[0..639]) |v, prev| {
            energy += prev * prev;
            difference += (v - prev) * (v - prev);
            if (if (positive) v < -threshold else v > threshold) {
                positive = !positive;
                changes += 1;
            }
        }
        if (changes < 4 or changes > 64 or difference > energy or energy < 6.4 * swing * swing) continue;
        if (!pitchEvidence(block)) continue;
        voiced += 1;
        if (voiced >= 4) return true;
    }
    return false;
}

// Separate strikes of a bell can have a changing envelope and harmonics
// while repeating the same waveform throughout the region. A sustained
// vowel alone must not trigger this rejection.
fn repeatingTone(pcm: []const f32, peak: f32) bool {
    if (pcm.len < 16000) return false;
    var started = false;
    var gap: usize = 0;
    var offset: usize = 0;
    while (offset + 320 <= pcm.len) : (offset += 320) {
        const block = pcm[offset..][0..320];
        const swing = std.mem.max(f32, block) - std.mem.min(f32, block);
        if (swing >= peak * 0.6) {
            if (gap >= 4) {
                // A strike can obscure the local pitch. Scan for a period
                // shared by the entire region using at most 8000 pairs per
                // lag. Confirm the strongest candidate at full resolution.
                const stride = @max(4, (pcm.len + 7999) / 8000);
                var best: f64 = 0;
                var period: usize = 0;
                var lag: usize = 40;
                while (lag <= 224) : (lag += 2) {
                    const r = periodicity(pcm, lag, stride);
                    if (r > best) {
                        best = r;
                        period = lag;
                    }
                }
                return best >= 0.88 and periodicity(pcm, period, 1) >= 0.90;
            }
            started = true;
            gap = 0;
        } else if (started and swing <= peak * 0.15) {
            gap += 1;
        } else if (gap < 4) gap = 0;
    }
    return false;
}

fn periodicity(pcm: []const f32, lag: usize, stride: usize) f64 {
    var xy: f64 = 0;
    var xx: f64 = 0;
    var yy: f64 = 0;
    var i: usize = lag;
    while (i < pcm.len) : (i += stride) {
        const x: f64 = pcm[i - lag];
        const y: f64 = pcm[i];
        xy += x * y;
        xx += x * x;
        yy += y * y;
    }
    return if (xx > 0 and yy > 0) xy / @sqrt(xx * yy) else 0;
}

// Normalized autocorrelation with a fixed 26 ms overlap. Look for an
// interior peak between 40 and 224 samples at 16 kHz. A strongly inverted
// half cycle is typical of a simple carrier, including quantized tones.
fn pitchEvidence(block: *const [640]f32) bool {
    var best: f32 = 0;
    var period: usize = 0;
    var xx: f32 = 0;
    var i: usize = 0;
    while (i < 416) : (i += 4) xx += block[i] * block[i];
    if (xx <= 0) return false;
    var lag: usize = 8;
    while (lag <= 224) : (lag += 2) {
        var xy: f32 = 0;
        var yy: f32 = 0;
        i = 0;
        while (i < 416) : (i += 4) {
            const y = block[i + lag];
            xy += block[i] * y;
            yy += y * y;
        }
        if (yy <= 0) continue;
        const corr = xy / @sqrt(xx * yy);
        if (corr < -0.78) return false;
        if (lag >= 40 and corr > best) {
            best = corr;
            period = lag;
        }
    }
    return best >= 0.65 and period > 40 and period < 224;
}

/// A full-scale RMS cutoff alone can switch normalization off in the
/// middle of a quiet phrase. Only extend it for sustained, varying speech.
/// At least half a 16-bit count RMS and four at peak leave headroom for
/// quantization noise. Short tails still need substantial voice evidence.
pub fn normalizeFaint(pcm: []const f32, rms: f32) bool {
    if (pcm.len < 8000 or !(rms >= 0.5 / 32768.0 and rms <= 1e-4)) return false;
    var peak: f32 = 0;
    for (pcm) |sample| peak = @max(peak, @abs(sample));
    return peak >= 4.0 / 32768.0 and varyingVoice(pcm, peak) and !@import("vad.zig").singleCarrier(pcm);
}

fn varyingVoice(pcm: []const f32, peak: f32) bool {
    // Require both sustained voiced activity and a varying envelope.
    // A click, a burst of hiss or a constant chord against silence
    // should not qualify solely because the absolute peak is low.
    var voiced: usize = 0;
    var softer: usize = 0;
    var i: usize = 0;
    while (i + 160 <= pcm.len) : (i += 160) {
        const block = pcm[i..][0..160];
        const swing = std.mem.max(f32, block) - std.mem.min(f32, block);
        if (swing < peak * 0.05) continue;
        var crossings: usize = 0;
        for (block[0..159], block[1..]) |x, y| crossings += @intFromBool((x < 0) != (y < 0));
        if (crossings < 1 or crossings > 40) continue;
        if (swing >= peak * 0.3) voiced += 1;
        if (swing < peak * 0.2) softer += 1;
        if (voiced >= 12 and softer >= 6) return true;
    }
    return false;
}

test "repeated harmonics require both separated attacks and a stable whole-region period" {
    var pcm: [32000]f32 = undefined;
    for (&pcm, 0..) |*v, i| {
        const phase = @as(f32, @floatFromInt(i % 100)) * (2 * std.math.pi / 100.0);
        v.* = (8 * @sin(phase) + 6 * @sin(phase * 2)) / 32768.0;
    }
    const peak = std.mem.max(f32, &pcm);
    try std.testing.expect(!repeatingTone(&pcm, peak));
    @memset(pcm[10000..14000], 0);
    try std.testing.expect(repeatingTone(&pcm, peak));
    var state = QuietSpeech{};
    defer state.deinit(std.testing.allocator);
    try std.testing.expect(try state.prepareDetected(std.testing.allocator, &pcm) == null);
    for (pcm[14000..], 0..) |*v, i| {
        const phase = @as(f32, @floatFromInt(i % 80)) * (2 * std.math.pi / 80.0);
        v.* = (8 * @sin(phase) + 6 * @sin(phase * 2)) / 32768.0;
    }
    try std.testing.expect(!repeatingTone(&pcm, peak));
    try std.testing.expect(try state.prepareDetected(std.testing.allocator, &pcm) != null);
}

test "subfloor evidence separates voiced harmonics from tones, clicks and random noise" {
    var pcm: [16000]f32 = undefined;
    const unit: f32 = 1.0 / 32768.0;
    var state = QuietSpeech{};
    defer state.deinit(std.testing.allocator);
    for (0..6) |kind| {
        var seed: u32 = 1701;
        for (&pcm, 0..) |*v, i| {
            const phase = @as(f32, @floatFromInt(i % 100)) * (2 * std.math.pi / 100.0);
            const gain: f32 = if (i < 2400 or i >= 13600) 0 else 1;
            seed = seed *% 1664525 +% 1013904223;
            const raw: f32 = switch (kind) {
                0 => 0,
                1 => if (i == 8000) 24 else 0,
                2 => 12 * @sin(phase),
                3 => if (i % 100 < 50) 10 else -10,
                4 => @as(f32, @floatFromInt(seed >> 24)) / 8 - 16,
                else => 8 * @sin(phase) + 6 * @sin(2 * phase),
            };
            v.* = @round(raw * gain) * unit;
        }
        const original = pcm;
        const voiced = kind == 5;
        try std.testing.expectEqual(voiced, lowVoice(&pcm));
        try std.testing.expect(!lowVoice(pcm[0..15999]));
        const output = try state.prepareDetected(std.testing.allocator, &pcm);
        try std.testing.expectEqual(voiced, output != null);
        if (output) |signal| {
            try std.testing.expectEqual(512, state.gain);
            for (signal, original) |sample, source| try std.testing.expectEqual(source * 512, sample);
        }
        try std.testing.expectEqualSlices(f32, &original, &pcm);
    }
    const short = pcm[2400..12000];
    const reply = (try state.prepareDetected(std.testing.allocator, short)).?;
    try std.testing.expectEqual(512, state.gain);
    try std.testing.expectEqual(short.len, reply.len);
    for (short) |*v| v.* *= 2;
    _ = (try state.prepareDetected(std.testing.allocator, short)).?;
    try std.testing.expectEqual(128, state.gain);
    for (short) |*v| v.* *= 0.5;
    const ordinary = try state.prepare(std.testing.allocator, &pcm);
    try std.testing.expect(ordinary.ptr == pcm[0..].ptr);
    for (&pcm) |*v| v.* *= 10;
    try std.testing.expect(!lowVoice(&pcm));
    _ = try state.prepareDetected(std.testing.allocator, &pcm);
    try std.testing.expect(state.gain <= 128);
}

test "quiet speech gain is bounded, reuses storage and never modifies the input" {
    var pcm: [16000]f32 = @splat(0);
    for (&pcm, 0..) |*x, i| {
        const amplitude: f32 = if (i < 8000) 0.002 else 0.00015;
        x.* = if (i % 64 < 32) amplitude else -amplitude;
    }
    const original = pcm;
    var state = QuietSpeech{};
    defer state.deinit(std.testing.allocator);
    try std.testing.expectError(error.OutOfMemory, state.prepare(std.testing.failing_allocator, &pcm));
    try std.testing.expectEqual(1, state.gain);
    const first = try state.prepare(std.testing.allocator, &pcm);
    try std.testing.expectEqual(128, state.gain);
    for (original, first) |x, lifted| try std.testing.expectEqual(x * state.gain, lifted);
    try std.testing.expectEqualSlices(f32, &original, &pcm);
    for (&pcm) |*v| v.* *= 20;
    const next = try state.prepare(std.testing.failing_allocator, &pcm);
    try std.testing.expectEqual(8, state.gain);
    try std.testing.expectEqual(first.ptr, next.ptr);
    try std.testing.expect(std.mem.max(f32, next) <= 0.5);
    pcm[pcm.len - 1] = 0.1;
    const normal = try state.prepare(std.testing.failing_allocator, &pcm);
    try std.testing.expectEqual(1, state.gain);
    try std.testing.expect(normal.ptr == pcm[0..].ptr);
}

test "quiet leveling leaves silence, transients, steady tones and hiss alone" {
    var pcm: [16000]f32 = @splat(0);
    try std.testing.expectEqual(1, speechGain(&pcm));
    pcm[129] = 0.01;
    try std.testing.expectEqual(1, speechGain(&pcm));
    for (&pcm, 0..) |*x, i| x.* = if (i % 60 < 30) 0.004 else -0.004;
    try std.testing.expectEqual(1, speechGain(&pcm));
    for (&pcm, 0..) |*x, i| {
        const amplitude: f32 = if (i < 8000) 0.002 else 0.00015;
        x.* = if (i % 2 == 0) amplitude else -amplitude;
    }
    try std.testing.expectEqual(1, speechGain(&pcm));
}

test "quiet gain requires sustained contrast inside duration and level bounds" {
    var pcm: [16000]f32 = @splat(0);
    // Exactly twelve strong and six soft 10 ms frames qualify. Removing
    // either kind must prevent the remaining frames from triggering gain.
    for ([_]f32{ 0.00059, 0.0006, 0.03125, 0.06249, 0.0625 }, [_]f32{ 1, 128, 8, 8, 1 }) |peak, expected| {
        for (pcm[0 .. 18 * 160], 0..) |*v, i| {
            const magnitude = if (i < 12 * 160) peak else peak * 0.06;
            v.* = if (i % 40 < 20) magnitude else -magnitude;
        }
        try std.testing.expectEqual(expected, speechGain(&pcm));
        try std.testing.expectEqual(1, speechGain(pcm[0 .. pcm.len - 1]));
        @memset(pcm[17 * 160 .. 18 * 160], 0);
        try std.testing.expectEqual(1, speechGain(&pcm));
        @memcpy(pcm[0..160], pcm[12 * 160 .. 13 * 160]);
        try std.testing.expectEqual(1, speechGain(&pcm));
    }
}

test "a faint first word gets its own bounded gain before a louder speaker" {
    const expect = std.testing.expect;
    var samples: [40000]f32 = @splat(0);
    const onset = 14400;
    for (&samples, 0..) |*x, i| {
        const phase = @as(f32, @floatFromInt(i % 100)) * (2 * std.math.pi / 100.0);
        const voice = 0.5 * @sin(phase) + 0.36 * @sin(phase * 2);
        if (i < 9600) x.* = voice * 0.002;
        if (i >= onset) x.* = voice * 0.2;
    }
    const original = samples;
    const cut = quietOpening(&samples) orelse return error.ExpectedOpening;
    try expect(cut >= onset - 1360 and cut < onset);
    var state = QuietSpeech{};
    defer state.deinit(std.testing.allocator);
    try expect((try state.prepareOpening(std.testing.failing_allocator, &samples, cut)) == null);
    try expect((try state.prepareOpening(std.testing.failing_allocator, &samples, samples.len)) == null);
    try std.testing.expectError(error.OutOfMemory, state.prepareOpening(std.testing.failing_allocator, &samples, null));
    const opening = (try state.prepareOpening(std.testing.allocator, &samples, null)).?;
    try expect(opening.len == cut and state.gain > 1 and state.gain <= 256);
    for (opening, samples[0..cut]) |scaled, source| {
        try expect(@abs(scaled) <= 0.250001);
        try std.testing.expectEqual(source * state.gain, scaled);
    }
    try std.testing.expectEqualSlices(f32, &original, &samples);
    for (samples[0..9600]) |*x| x.* *= 0.5;
    const next = (try state.prepareOpening(std.testing.failing_allocator, &samples, null)).?;
    try expect(next.ptr == opening.ptr and state.gain == 256);
    try expect(quietOpening(samples[0 .. onset + 15999]) == null);
    samples = original;
    @memcpy(samples[9600..onset], samples[0 .. onset - 9600]);
    try expect(quietOpening(&samples) == null);
    samples = original;
    for (samples[onset..]) |*x| x.* *= 0.1;
    try expect(quietOpening(&samples) == null);
    samples[onset] = 0.8;
    try expect(quietOpening(&samples) == null);
    samples = original;
    // A quiet syllable after a pause can precede a loud speaker.
    // A later speaker must not justify splitting that syllable off.
    @memcpy(samples[onset..][0..4800], samples[0..4800]);
    try expect(quietOpening(&samples) == null);
    samples = original;
    @memset(samples[0..onset], 0);
    try expect(quietOpening(&samples) == null);
    samples[1200] = 0.003;
    try expect(quietOpening(&samples) == null);
    samples = original;
    samples[1200] = 0.009;
    try expect(quietOpening(&samples) == null);
}

test "separate bell strikes do not form a word before speech" {
    var samples: [40000]f32 = @splat(0);
    for (&samples, 0..) |*x, i| {
        const t = @as(f32, @floatFromInt(i)) / 16000;
        if (i < 19200) {
            const ramp = 1 - @as(f32, @floatFromInt(i % 5600)) / 5600;
            const phase = t * (2 * std.math.pi * 220.0);
            x.* = 0.003 * std.math.pow(f32, ramp, 6) * (@sin(phase) + 0.6 * @sin(1.51 * phase));
        } else if (i >= 22400) {
            const phase = t * (2 * std.math.pi * 160.0);
            x.* = 0.1 * @sin(phase) + 0.075 * @sin(phase * 2);
        }
    }
    try std.testing.expect(!sustainedVoice(samples[0..19200]));
    try std.testing.expect(quietOpening(&samples) == null);
}
