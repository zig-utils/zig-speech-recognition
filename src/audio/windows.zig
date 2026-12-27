//! Bounded, sample-clocked segmentation. Only the unresolved right edge
//! can change when another packet arrives.
const std = @import("std");
const audio = @import("audio");
const vad = @import("vad.zig");
const Silero = @import("silero_vad.zig").SileroVad;
const Allocator = std.mem.Allocator;

pub const Windows = struct {
    a: Allocator,
    context: usize,
    options: ?vad.VadOptions,
    neural: ?*const Silero = null,
    recurrent: Silero.State = .{},
    fft: ?audio.FFT = null,
    scores: std.ArrayList(f32) = .empty,
    flags: std.ArrayList(bool) = .empty,
    noise: vad.Noise = .{},
    pcm: std.ArrayList(f32) = .empty,
    base: usize = 0,
    committed: usize = 0,
    added: usize = 0,

    pub fn deinit(self: *Windows) void {
        self.pcm.deinit(self.a);
        self.scores.deinit(self.a);
        self.flags.deinit(self.a);
        if (self.fft) |*fft| fft.deinit();
    }

    pub fn position(self: *const Windows) usize {
        return self.base + self.pcm.items.len;
    }

    pub fn push(self: *Windows, samples: []const f32, receiver: anytype) !void {
        if (samples.len > std.math.maxInt(u32) * @as(u64, 16) - self.position()) return error.StreamTooLong;
        var rest = samples;
        while (rest.len != 0) {
            // A fixed cut needs one complete feature frame of lookahead
            // to avoid stranding a sub-frame tail at EOF.
            const need = if (self.options != null) @min(self.context, 8000) - self.added else self.context + 400 - self.pcm.items.len;
            const n = @min(rest.len, need);
            try self.pcm.appendSlice(self.a, rest[0..n]);
            self.added += n;
            rest = rest[n..];
            if (n == need) try self.process(false, receiver);
        }
    }

    pub fn finish(self: *Windows, receiver: anytype) !void {
        if (self.pcm.items.len != 0) try self.process(true, receiver);
    }

    fn drop(list: anytype, n: usize) void {
        const tail = list.items[n..];
        std.mem.copyForwards(@TypeOf(tail[0]), list.items[0..tail.len], tail);
        list.items.len = tail.len;
    }

    fn process(self: *Windows, final: bool, receiver: anytype) !void {
        self.added = 0;
        const pcm = self.pcm.items;
        const opts = self.options orelse {
            const first = if (!final) self.context else if (pcm.len > self.context) pcm.len - 400 else pcm.len;
            try receiver.region(pcm[0..first], self.base);
            if (final and first < pcm.len) try receiver.region(pcm[first..], self.base + first);
            const used = if (final) pcm.len else first;
            self.base += used;
            drop(&self.pcm, used);
            return;
        };
        const hop: usize = if (self.neural != null) 512 else 160;
        const len = if (!final and self.neural != null) pcm.len / 512 * 512 else pcm.len;
        if (len == 0) return;
        const spans = if (self.neural) |sv| blk: {
            if (self.fft == null) self.fft = try audio.FFT.init(self.a, 256);
            const start = self.scores.items.len;
            const fresh = try self.scores.addManyAsSlice(self.a, (len + 511) / 512 - start);
            sv.score(pcm[start * 512 .. len], fresh, &self.recurrent, &self.fft.?);
            break :blk try Silero.spansFromScores(self.a, self.scores.items, len, opts.silero_threshold, opts);
        } else if (len < 480) try vad.detectSpeechSpans(self.a, pcm[0..len], opts) else blk: {
            const start = self.scores.items.len;
            const count = (len - 480) / hop + 1;
            try self.scores.resize(self.a, count);
            try self.flags.resize(self.a, count);
            vad.score(&self.noise, pcm[start * hop .. len], self.scores.items[start..], self.flags.items[start..], opts);
            break :blk try vad.regions(self.a, len, self.scores.items, self.flags.items, opts);
        };
        defer self.a.free(spans);

        // Keep an unconfirmed onset, the VAD hangover, and padding. A last
        // turn may still merge with the next onset. Oversized turns have
        // already been split at a low-energy pause by mergeAndSplit.
        const guard_ms = @as(u64, opts.min_speech_ms) + opts.min_silence_ms + opts.merge_gap_ms + 2 * @as(u64, opts.speech_pad_ms);
        const guard: usize = @intCast(@min(self.context, guard_ms * 16 + 512));
        var keep = if (final) len else len -| guard;
        for (spans, 0..) |span, i| {
            const start = @max(self.committed - self.base, span.start_sample);
            if (span.end_sample <= start) continue;
            if (!final and i + 1 == spans.len and span.end_sample > keep) {
                keep = @min(keep, start);
                break;
            }
            try receiver.region(pcm[start..span.end_sample], self.base + start);
            self.committed = self.base + span.end_sample;
        }
        const used = if (final) len else @max(keep, self.committed - self.base) / hop * hop;
        const frames = if (final) self.scores.items.len else @min(self.scores.items.len, used / hop);
        drop(&self.scores, frames);
        if (self.neural == null) drop(&self.flags, frames);
        self.base += used;
        self.committed = @max(self.committed, self.base);
        drop(&self.pcm, used);
    }
};

test "bounded windows cover uninterrupted speech once across arbitrary packet splits" {
    const Probe = struct {
        next: usize = 0,
        calls: usize = 0,
        pub fn region(self: *@This(), pcm: []const f32, base: usize) !void {
            try std.testing.expectEqual(self.next, base);
            try std.testing.expect(pcm.len <= 16000 and pcm.len >= 400);
            self.next += pcm.len;
            self.calls += 1;
        }
    };
    const block: [701]f32 = @splat(0.25);
    for ([_]bool{ false, true }) |enabled| {
        var w = Windows{ .a = std.testing.allocator, .context = 16000, .options = if (enabled) .{ .max_chunk_ms = 1000 } else null };
        defer w.deinit();
        var probe = Probe{};
        for (0..400) |_| {
            try w.push(&block, &probe);
            try std.testing.expect(w.pcm.items.len <= 3 * 16000 + 512);
        }
        try std.testing.expect(probe.calls > 10);
        try w.finish(&probe);
        try std.testing.expectEqual(block.len * 400, probe.next);
        try std.testing.expectEqual(probe.next, w.position());
    }
}

test "onsets across VAD boundaries survive lookahead and EOF exactly once" {
    const Probe = struct {
        regions: usize = 0,
        pub fn region(self: *@This(), pcm: []const f32, start: usize) !void {
            const onset = 32000 * (self.regions + 1) - 800;
            try std.testing.expect(start <= onset and start + pcm.len >= onset + 4800);
            self.regions += 1;
        }
    };
    const a = std.testing.allocator;
    var w = Windows{ .a = a, .context = 32000, .options = .{ .max_chunk_ms = 2000, .merge_gap_ms = 200 } };
    defer w.deinit();
    const input = try a.alloc(f32, 69000);
    defer a.free(input);
    @memset(input, 0);
    for ([_]usize{ 31200, 63200 }) |start| {
        for (input[start..][0..4800], 0..) |*v, i| v.* = 0.25 * @sin(@as(f32, @floatFromInt(i)) * 0.137);
    }
    var probe = Probe{};
    try w.push(input, &probe);
    try std.testing.expectEqual(1, probe.regions);
    try w.finish(&probe);
    try std.testing.expectEqual(2, probe.regions);
}
