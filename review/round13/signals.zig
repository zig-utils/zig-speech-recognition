//! Deterministic signal and copy accounting checks. No acoustic model.
const std = @import("std");
const audio = @import("speech").audio;
const a = std.heap.page_allocator;
const Recorder = struct {
    n: usize = 0,
    frames: usize = 0,
    digest: std.hash.Wyhash = std.hash.Wyhash.init(1),
    pub fn region(self: *@This(), samples: []const f32, base: usize) !void {
        if (samples.len == 0 or base < self.frames) return error.InvalidRegion;
        self.digest.update(std.mem.asBytes(&base));
        self.digest.update(std.mem.sliceAsBytes(samples));
        self.n += 1;
        self.frames = base + samples.len;
    }
};

pub fn main() !void {
    var signal: [32000]f32 = @splat(0);
    for (signal[0..4480], 0..) |*v, i| v.* = if (i < 2080) (if (i % 3 == 0) @as(f32, -0.2) else 0.1) else @sin(@as(f32, @floatFromInt(i)) * 0.08);
    for ([_]usize{ 16799, 16800, 16801, 32000 }) |size| {
        var flags: [198]bool = @splat(false);
        const rms: [198]f32 = @splat(0.1);
        const len = (size - 480) / 160 + 1;
        for (0..15) |dip| {
            @memset(flags[14..29], true);
            flags[14 + dip] = false;
            const spans = try audio.vad.regionsForAudio(a, signal[0..size], rms[0..len], flags[0..len], .{});
            defer a.free(spans);
            if (spans.len != 1 or flags[14 + dip]) return error.MissedVowel;
        }
        @memset(&flags, false);
        flags[15] = true;
        const spans = try audio.vad.regionsForAudio(a, signal[0..size], rms[0..len], flags[0..len], .{});
        defer a.free(spans);
        if (spans.len != 0) return error.Click;
        std.debug.print("dip\t{d}\t15\t0\n", .{size});
    }
    for ([_]u32{ 16000, 32000, 48000 }) |rate| for ([_]f32{ 1, 0.1, 0.02 }) |level| for ([_]bool{ true, false }) |voiced| {
        var bytes: [48000]u8 = undefined;
        const pcm = bytes[0..rate];
        for (0..rate / 2) |i| {
            const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(rate));
            const freq: f32 = if (t < 0.14) 5300 else if (voiced and t < 0.31) 223 else 0;
            std.mem.writeInt(i16, pcm[2 * i ..][0..2], @intFromFloat(8000 * level * @sin(2 * std.math.pi * freq * t)), .little);
        }
        var source: audio.ingest.PcmStream = .{};
        errdefer source.deinit(a);
        const chunk = try source.push(a, pcm, rate, 1);
        defer a.free(chunk);
        const tail = try source.finish(a);
        defer a.free(tail);
        const samples = try std.mem.concat(a, f32, &.{ chunk, tail });
        defer a.free(samples);
        const spans = try audio.vad.detectSpeechSpans(a, samples, .{});
        defer a.free(spans);
        std.debug.print("rate\t{d}\t{d}\t{}\t{d}\n", .{ rate, level, voiced, spans.len });
        if (!voiced and spans.len > 0) return error.Hiss;
    };
    for ([_]bool{ false, true }) |rapid| {
        var sink: Recorder = .{};
        var windows = audio.windows.Windows{ .a = a, .context = 48000, .options = .{ .max_chunk_ms = 3000, .merge_gap_ms = 50, .min_silence_ms = 120 } };
        defer windows.deinit();
        for (&signal, 0..) |*x, i| x.* = if (rapid and i % 16000 > 6200) 0 else @sin(@as(f32, @floatFromInt(i)) * 0.08);
        var head: usize = 0;
        var compacted: usize = 0;
        for (0..30) |_| for (0..4) |j| {
            const old = windows.base;
            try windows.push(signal[j * 8000 ..][0..8000], &sink);
            head += windows.base - old;
            if (head + windows.pendingSamples() + 8000 > 96000) {
                compacted += 4 * windows.pendingSamples();
                head = 0;
            }
        };
        try windows.finish(&sink);
        std.debug.print("copies\t{}\t{d}\t{d}\t{d}\n", .{ rapid, sink.n, windows.copied_bytes, compacted });
    }

    const SileroVad = audio.silero_vad.SileroVad;
    var sv = SileroVad{
        .conv_w = .{
            try a.alloc(f32, 128 * 129 * 3),
            try a.alloc(f32, 64 * 128 * 3),
            try a.alloc(f32, 64 * 64 * 3),
            try a.alloc(f32, 128 * 64 * 3),
        },
        .conv_b = .{
            try a.alloc(f32, 128),
            try a.alloc(f32, 64),
            try a.alloc(f32, 64),
            try a.alloc(f32, 128),
        },
        .conv_in = .{ 129, 128, 64, 64 },
        .conv_out = .{ 128, 64, 64, 128 },
        .conv_k = .{ 3, 3, 3, 3 },
        .conv_s = .{ 1, 2, 2, 1 },
        .lstm_w_ih = try a.alloc(f32, 512 * 128),
        .lstm_w_hh = try a.alloc(f32, 512 * 128),
        .lstm_b_ih = try a.alloc(f32, 512),
        .lstm_b_hh = try a.alloc(f32, 512),
        .head_w = try a.alloc(f32, 128),
        .head_b = 0.25,
    };
    defer sv.deinit(a);
    for (0..4) |i| {
        @memset(sv.conv_w[i], 0);
        @memset(sv.conv_b[i], 0);
    }
    @memset(sv.lstm_w_ih, 0);
    @memset(sv.lstm_w_hh, 0);
    @memset(sv.lstm_b_ih, 0);
    @memset(sv.lstm_b_hh, 0);
    @memset(sv.head_w, 0);
    // Constant synthetic scores exercise the neural hop and score path, not detection accuracy.
    for ([_]bool{ false, true }) |neural| {
        var expected: ?u64 = null;
        for ([_]usize{ 97, 997, 8000, 32000 }) |packet| {
            var sink: Recorder = .{};
            var w = audio.windows.Windows{ .a = a, .neural = if (neural) &sv else null, .context = 48000, .options = .{ .max_chunk_ms = 3000, .merge_gap_ms = 50, .min_silence_ms = 120 } };
            defer w.deinit();
            for (0..30) |_| {
                var pos: usize = 0;
                while (pos < signal.len) : (pos += packet) try w.push(signal[pos..@min(signal.len, pos + packet)], &sink);
            }
            try w.finish(&sink);
            const digest = sink.digest.final();
            if (expected != null and digest != expected.?) return error.PacketDrift;
            expected = digest;
            std.debug.print("packets\t{}\t{d}\t{d}\t{x}\t{d}\t{d}\t{d}\t{d}\t{d}\n", .{ neural, packet, sink.n, digest, w.peak_pcm_bytes, w.relocated_pcm_bytes, w.copied_bytes, w.score_copy_bytes, w.flag_copy_bytes });
        }
    }
}
