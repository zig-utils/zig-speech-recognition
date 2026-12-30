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
    head: usize = 0,
    base: usize = 0,
    committed: usize = 0,
    added: usize = 0,
    continuous: bool = true,
    active_frames: u64 = 0,
    preserve_faint: bool = false,
    faint_frames: u64 = 0,
    // Indexed by absolute hop so compaction cannot shift a candidate.
    weak: [history]bool = @splat(false),
    copied_bytes: u64 = 0,
    peak_pcm_bytes: u64 = 0,
    relocated_pcm_bytes: u64 = 0,
    score_copy_bytes: u64 = 0,
    flag_copy_bytes: u64 = 0,
    recovered_short: bool = false,
    // Only the final callback may see a reply beyond the detected spans.
    reply: enum { disabled, listening, decoding } = .disabled,

    const history = 200;

    pub fn deinit(self: *Windows) void {
        self.pcm.deinit(self.a);
        self.scores.deinit(self.a);
        self.flags.deinit(self.a);
        if (self.fft) |*fft| fft.deinit();
    }

    pub fn pendingSamples(self: *const Windows) usize {
        return self.pcm.items.len - self.head;
    }

    pub fn position(self: *const Windows) usize {
        return self.base + self.pendingSamples();
    }

    fn consumePcm(self: *Windows, used: usize) void {
        self.head += used;
        if (self.head == self.pcm.items.len) {
            self.pcm.clearRetainingCapacity();
            self.head = 0;
        }
    }

    pub fn push(self: *Windows, samples: []const f32, receiver: anytype) !void {
        if (samples.len > std.math.maxInt(u32) * @as(u64, 16) - self.position()) return error.StreamTooLong;
        var rest = samples;
        while (rest.len != 0) {
            // A fixed cut needs one complete feature frame of lookahead
            // to avoid stranding a sub-frame tail at EOF.
            const need = if (self.options != null) @min(self.context, 8000) - self.added else self.context + 400 - self.pendingSamples();
            const n = @min(rest.len, need);
            // Keep a contiguous slice for FFT and VAD. Reclaim the consumed
            // prefix only when appending would otherwise grow the allocation.
            const previous = @intFromPtr(self.pcm.items.ptr);
            if (self.head != 0 and need > self.pcm.capacity - self.pcm.items.len) {
                self.copied_bytes += self.pendingSamples() * @sizeOf(f32);
                drop(&self.pcm, self.head);
                self.head = 0;
                // Leave up to three seconds of runway after a compaction.
                // Grow lazily so tiny recordings pay no streaming overhead.
                const live = self.pcm.items.len;
                if (self.options != null)
                    try self.pcm.ensureTotalCapacity(self.a, live + @min(self.context, 48000));
            }
            const retained = self.pcm.items.len;
            try self.pcm.appendSlice(self.a, rest[0..n]);
            self.peak_pcm_bytes = @max(self.peak_pcm_bytes, self.pcm.capacity * @sizeOf(f32));
            if (previous != @intFromPtr(self.pcm.items.ptr)) self.relocated_pcm_bytes += retained * @sizeOf(f32);
            self.added += n;
            rest = rest[n..];
            if (n == need) try self.process(false, receiver);
        }
    }

    pub fn finish(self: *Windows, receiver: anytype) !void {
        if (self.pendingSamples() != 0) try self.process(true, receiver);
    }

    fn drop(list: anytype, n: usize) void {
        if (n == 0) return;
        const tail = list.items[n..];
        std.mem.copyForwards(@TypeOf(tail[0]), list.items[0..tail.len], tail);
        list.items.len = tail.len;
    }

    fn allVoiced(scores: []const f32, threshold: f32) bool {
        for (scores) |score| if (!(score >= threshold)) return false;
        return true;
    }

    fn scoreEnergy(self: *Windows, pcm: []const f32, start: usize, opts: vad.VadOptions) void {
        const hop = 160;
        const flags = self.flags.items;
        const rms = self.scores.items;
        var candidate = opts;
        if (self.preserve_faint) candidate.min_rms *= 0.125;
        vad.score(&self.noise, pcm[start * hop ..], rms[start..], flags[start..], candidate);
        if (!self.preserve_faint) return;

        // Keep the adaptive noise and zero-crossing tests. Defer borderline
        // frames until nearby ordinary activity establishes a speech region.
        const origin = self.base / hop;
        for (start..flags.len) |i| {
            const weak = flags[i] and rms[i] < opts.min_rms;
            self.weak[(origin + i) % history] = weak;
            if (weak) flags[i] = false;
        }
        const first = flags.len -| history;
        const tail = pcm[first * hop ..];
        const level = @import("level.zig");
        var strong: usize = 0;
        for (first..flags.len) |i| strong += @intFromBool(flags[i] and rms[i] >= opts.min_rms);
        const anchored = strong >= 8 and level.faintSpeech(tail) and !vad.singleCarrier(tail);
        const low_voice = !anchored and level.lowVoice(tail);
        if (!anchored and !low_voice) return;
        for (first..flags.len) |i| {
            if (flags[i] or !self.weak[(origin + i) % history]) continue;
            // Preserve the original quarter-floor rule without new evidence.
            if (!low_voice and rms[i] < opts.min_rms * 0.25) continue;
            flags[i] = true;
            self.faint_frames += 1;
            // The caller counts fresh frames once after this pass.
            if (i < start) self.active_frames += 1;
        }
    }

    fn process(self: *Windows, final: bool, receiver: anytype) !void {
        self.added = 0;
        const pcm = self.pcm.items[self.head..];
        const opts = self.options orelse {
            const first = if (!final) self.context else if (pcm.len > self.context) pcm.len - 400 else pcm.len;
            try receiver.region(pcm[0..first], self.base);
            if (final and first < pcm.len) try receiver.region(pcm[first..], self.base + first);
            const used = if (final) pcm.len else first;
            self.base += used;
            self.consumePcm(used);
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
            for (fresh) |p| self.active_frames += @intFromBool(p >= opts.silero_threshold);
            if (self.continuous) self.continuous = allVoiced(fresh, opts.silero_threshold);
            if (!final and self.continuous and len < @min(self.context, @as(usize, opts.max_chunk_ms) * 16)) return;
            break :blk try Silero.spansFromScores(self.a, self.scores.items, len, opts.silero_threshold, opts);
        } else if (len < 480) try vad.detectSpeechSpans(self.a, pcm[0..len], opts) else blk: {
            const start = self.scores.items.len;
            const count = (len - 480) / hop + 1;
            try self.scores.resize(self.a, count);
            try self.flags.resize(self.a, count);
            self.scoreEnergy(pcm[0..len], start, opts);
            self.active_frames += std.mem.countScalar(bool, self.flags.items[start..], true);
            self.continuous = self.continuous and std.mem.allEqual(bool, self.flags.items[start..], true);
            if (!final and self.continuous and len < @min(self.context, @as(usize, opts.max_chunk_ms) * 16)) return;
            break :blk try vad.regionsForAudio(self.a, pcm[0..len], self.scores.items, self.flags.items, opts);
        };
        defer self.a.free(spans);

        // One isolated, modulated attack at EOF. Leave the VAD's public
        // duration contract and user-selected thresholds unchanged.
        if (final and self.base == 0 and self.committed == 0 and spans.len == 0 and self.neural == null and
            opts.min_speech_ms == 250 and self.active_frames >= 9 and self.active_frames <= 22 and
            len <= self.context)
        {
            const first = std.mem.indexOfScalar(bool, self.flags.items, true).?;
            const last = std.mem.lastIndexOfScalar(bool, self.flags.items, true).?;
            const levels = self.scores.items[first .. last + 1];
            const peak = std.mem.max(f32, levels);
            // White noise can be strongly modulated too. Require a
            // sustained low-crossing core, not just an amplitude envelope.
            var voiced: usize = 0;
            for (first..last + 1) |i| {
                if (!self.flags.items[i]) continue;
                const block = pcm[i * hop ..][0..480];
                var crossings: usize = 0;
                for (block[1..], block[0..479]) |x, y| crossings += @intFromBool((x < 0) != (y < 0));
                voiced += @intFromBool(crossings * 10 < block.len * 3);
            }
            if (voiced >= 6 and levels.len <= 22 and peak >= @max(opts.min_rms * 4, 0.002) and
                peak > 3 * std.mem.min(f32, levels) and !vad.singleCarrier(pcm))
            {
                self.recovered_short = true;
                // Bound decoder input by the active range. An extra sample
                // of trailing silence cannot invalidate an accepted attack.
                const begin = @min(len -| 16800, first * hop -| 3200);
                try receiver.region(pcm[begin..@min(begin + 16800, len)], begin);
            }
        }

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
            if (final and i + 1 == spans.len and self.reply == .listening and self.preserve_faint and self.neural == null and
                std.meta.eql(opts, vad.VadOptions{}) and
                @import("level.zig").quietReply(pcm[start..span.end_sample], pcm[span.end_sample..]))
            {
                self.reply = .decoding;
                defer self.reply = .listening;
                try receiver.region(pcm[span.end_sample..], self.committed);
                self.committed = self.base + len;
            }
        }
        const used = if (final) len else @max(keep, self.committed - self.base) / hop * hop;
        const frames = if (final) self.scores.items.len else @min(self.scores.items.len, used / hop);
        if (frames > 0) self.score_copy_bytes += (self.scores.items.len - frames) * @sizeOf(f32);
        drop(&self.scores, frames);
        if (self.neural == null) {
            if (frames > 0) self.flag_copy_bytes += (self.flags.items.len - frames) * @sizeOf(bool);
            drop(&self.flags, frames);
            if (frames > 0) self.continuous = std.mem.allEqual(bool, self.flags.items, true);
        } else if (frames > 0) {
            self.continuous = allVoiced(self.scores.items, opts.silero_threshold);
        }
        self.base += used;
        self.committed = @max(self.committed, self.base);
        self.consumePcm(used);
    }
};

test "isolated attack survives padded EOF on either side of 1050 ms" {
    const Probe = struct {
        calls: usize = 0,
        pub fn region(self: *@This(), samples: []const f32, base: usize) !void {
            try std.testing.expect(samples.len <= 16800 and base == 0);
            self.calls += 1;
        }
    };
    for ([_]usize{ 16799, 16800, 16801 }) |len| {
        var pcm: [16801]f32 = @splat(0);
        for (pcm[3200..5760], 0..) |*v, i| {
            const x = @as(f32, @floatFromInt(i));
            v.* = (0.1 * @sin(0.09 * x) + 0.05 * @sin(0.18 * x)) * @sin(x * 0.0012);
        }
        var w = Windows{ .a = std.testing.allocator, .context = 32000, .options = .{} };
        defer w.deinit();
        var receiver = Probe{};
        try w.push(pcm[0..8001], &receiver);
        try w.push(pcm[8001..len], &receiver);
        try w.finish(&receiver);
        try std.testing.expectEqual(1, receiver.calls);
        try std.testing.expect(w.recovered_short);
    }
}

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
            try std.testing.expect(w.pendingSamples() <= 3 * 16000 + 512);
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

test "compacting an unresolved PCM tail preserves sample order and position" {
    var w = Windows{ .a = std.testing.allocator, .context = 16000, .options = null };
    defer w.deinit();
    var sink = struct {
        next: usize = 0,
        pub fn region(self: *@This(), samples: []const f32, start: usize) !void {
            try std.testing.expectEqual(self.next, start);
            for (samples) |v| {
                try std.testing.expectEqual(@as(f32, @floatFromInt(self.next)), v);
                self.next += 1;
            }
        }
    }{};
    var packet: [997]f32 = undefined;
    for (0..200) |i| {
        for (&packet, i * packet.len..) |*v, j| v.* = @floatFromInt(j);
        try w.push(&packet, &sink);
        try std.testing.expectEqual((i + 1) * packet.len, w.position());
        try std.testing.expectEqual(w.position() - sink.next, w.pendingSamples());
    }
    try w.finish(&sink);
    try std.testing.expectEqual(0, w.pendingSamples());
    try std.testing.expectEqual(200 * packet.len, sink.next);
    try std.testing.expect(w.copied_bytes <= 12 * 400 * @sizeOf(f32));
}

test "faint frames extend a voiced turn across input packet and compaction boundaries" {
    const Probe = struct {
        first: ?usize = null,
        last: usize = 0,
        count: usize = 0,
        pub fn region(self: *@This(), pcm: []const f32, base: usize) !void {
            if (self.first == null) self.first = base;
            try std.testing.expect(base >= self.last);
            self.count += 1;
            self.last = base + pcm.len;
        }
    };
    const a = std.testing.allocator;
    const pcm = try a.alloc(f32, 8 * 16000);
    defer a.free(pcm);
    @memset(pcm, 0);
    // The middle 400 ms clears the default floor. The surrounding
    // 600 ms on each side survives the noise test but is below that floor.
    const begin = 4 * 16000;
    for (pcm[begin .. begin + 25600], 0..) |*x, i| {
        const scale: f32 = if (i >= 9600 and i < 16000) 0.001 else 0.000065;
        x.* = if (i % 64 < 32) scale else -scale;
    }
    var reference: ?Probe = null;
    var active: u64 = 0;
    var faint: u64 = 0;
    for ([_]usize{ 0, 127, 1600, 8000, 8193, pcm.len }) |step| {
        var windows = Windows{ .a = a, .context = 480000, .options = .{}, .preserve_faint = step != 0 };
        defer windows.deinit();
        var probe = Probe{};
        const stride = if (step == 0) pcm.len else step;
        var i: usize = 0;
        while (i < pcm.len) : (i += stride) try windows.push(pcm[i..@min(i + stride, pcm.len)], &probe);
        try windows.finish(&probe);
        try std.testing.expectEqual(1, probe.count);
        if (step == 0) {
            try std.testing.expectEqual(0, windows.faint_frames);
            try std.testing.expect(probe.first.? > begin and probe.last < begin + 25600);
            active = windows.active_frames;
        } else {
            try std.testing.expect(probe.first.? <= begin and probe.last >= begin + 25600);
            try std.testing.expect(windows.faint_frames > 0);
            try std.testing.expectEqual(active + windows.faint_frames, windows.active_frames);
            if (reference) |expected| {
                try std.testing.expectEqualDeep(expected, probe);
                try std.testing.expectEqual(faint, windows.faint_frames);
            } else {
                reference = probe;
                faint = windows.faint_frames;
            }
        }
    }
}

test "voicing restores a quiet turn with too few full-level anchors across packets" {
    const Receiver = struct {
        count: usize = 0,
        start: usize = 0,
        end: usize = 0,
        pub fn region(self: *@This(), samples: []const f32, base: usize) !void {
            self.count += 1;
            self.start = base;
            self.end = base + samples.len;
        }
    };
    const a = std.testing.allocator;
    const pcm = try a.alloc(f32, 6 * 16000);
    defer a.free(pcm);
    @memset(pcm, 0);
    const begin = 3 * 16000;
    for (pcm[begin..][0..22400], 0..) |*v, i| {
        const theta = @as(f32, @floatFromInt(i % 100)) * (2 * std.math.pi / 100.0);
        const gain: f32 = if (i >= 10400 and i < 10880) 2 else 1;
        v.* = @round(gain * (3 * @sin(theta) + 2 * @sin(2 * theta))) / 32768.0;
    }
    var expected: ?Receiver = null;
    var restored: u64 = 0;
    for ([_]usize{ 0, 71, 4096, 8001, pcm.len }) |chunk| {
        var windows = Windows{ .a = a, .context = 480000, .options = .{}, .preserve_faint = chunk != 0 };
        defer windows.deinit();
        var receiver = Receiver{};
        const n = if (chunk == 0) pcm.len else chunk;
        var i: usize = 0;
        while (i < pcm.len) : (i += n) try windows.push(pcm[i..@min(i + n, pcm.len)], &receiver);
        try windows.finish(&receiver);
        try std.testing.expect(windows.active_frames - windows.faint_frames < 8);
        if (chunk == 0) {
            try std.testing.expectEqual(0, receiver.count);
            continue;
        }
        try std.testing.expectEqual(1, receiver.count);
        try std.testing.expect(receiver.start <= begin and receiver.end >= begin + 22400);
        try std.testing.expect(windows.faint_frames >= 120);
        if (expected) |prior| {
            try std.testing.expectEqualDeep(prior, receiver);
            try std.testing.expectEqual(restored, windows.faint_frames);
        } else {
            expected = receiver;
            restored = windows.faint_frames;
        }
    }
}

test "weak frames reject unmodulated or unsupported activity" {
    const a = std.testing.allocator;
    var input: [32000]f32 = undefined;
    var win = Windows{ .a = a, .context = 480000, .options = .{}, .preserve_faint = true };
    defer win.deinit();
    const count = (input.len - 480) / 160 + 1;
    try win.scores.resize(a, count);
    try win.flags.resize(a, count);
    for (0..5) |mode| {
        @memset(&input, 0);
        win.noise = .{};
        // Under the default floor, steady tone, high-frequency noise,
        // a lone spike, then normal-level speech with a quiet fragment.
        for (input[3200..28800], 0..) |*sample, i| {
            const soft = i < 9600;
            const amplitude: f32 = switch (mode) {
                0 => if (soft) 0.00004 else 0.00008,
                1 => 0.001,
                2 => if (soft) 0.000065 else 0.001,
                3 => if (i == 15000) 0.001 else 0.000065,
                else => if (soft) 0.000065 else 0.1,
            };
            const step: usize = if (mode == 2) 1 else 32;
            sample.* = if ((i / step) % 2 == 0) amplitude else -amplitude;
        }
        win.scoreEnergy(&input, 0, .{});
        try std.testing.expectEqual(0, win.faint_frames);
        var noise = vad.Noise{};
        var rms: [count]f32 = undefined;
        var flags: [count]bool = undefined;
        vad.score(&noise, &input, &rms, &flags, .{});
        try std.testing.expectEqualSlices(bool, &flags, win.flags.items);
    }
}

fn replyFixture(tail: []f32, vary: bool) void {
    var theta: f32 = 0;
    for (tail, 0..) |*x, i| {
        const t = @as(f32, @floatFromInt(i));
        theta += 0.064 + if (vary) @as(f32, 0.000008) * t else 0;
        x.* = 0.006 * (@sin(theta) + 0.7 * @sin(theta * 2));
    }
}

test "an isolated quiet reply needs a pause, sustained voicing and changing pitch" {
    const level = @import("level.zig");
    var lead: [16000]f32 = undefined;
    for (&lead, 0..) |*x, i| x.* = 0.2 * @sin(@as(f32, @floatFromInt(i)) * 0.052);
    var tail: [8000]f32 = @splat(0);
    const expect = std.testing.expect;
    try expect(!level.quietReply(&lead, &tail));
    tail[2100] = 0.01;
    try expect(!level.quietReply(&lead, &tail));
    replyFixture(tail[1600..6400], false);
    try expect(!level.quietReply(&lead, &tail));
    for (tail[1600..6400], 0..) |*x, i| x.* = 0.009 * @sin(0.16 * @as(f32, @floatFromInt(i)));
    try expect(!level.quietReply(&lead, &tail));
    var random = std.Random.DefaultPrng.init(42);
    for (tail[1600..6400]) |*x| x.* = 0.01 * (random.random().float(f32) - 0.5);
    try expect(!level.quietReply(&lead, &tail));
    replyFixture(tail[1600..6400], true);
    try expect(level.quietReply(&lead, &tail));
    try expect(!level.quietReply(&lead, tail[1600..]));
    try expect(!level.quietReply(&lead, tail[0..3999]));
    try expect(!level.quietReply(lead[1..], &tail));
    @memset(lead[lead.len - 960 ..], 0);
    try expect(level.quietReply(&lead, tail[1600..]));
    @memset(&lead, 0.02);
    try expect(!level.quietReply(&lead, &tail));
}

test "quiet reply follows a padded span once at EOF across packet sizes" {
    // The padded span ends at 40320. Both the short reply and an
    // 800 ms reply preceded by 80 ms of silence fit after that edge.
    try checkReplyPackets(48000);
    try checkReplyPackets(54400);
}

fn checkReplyPackets(length: usize) !void {
    const Probe = struct {
        count: usize = 0,
        end: usize = 0,
        pub fn region(self: *@This(), samples: []const f32, base: usize) !void {
            if (self.count != 0) try std.testing.expectEqual(self.end, base);
            self.end = base + samples.len;
            self.count += 1;
        }
    };
    const a = std.testing.allocator;
    const pcm = try a.alloc(f32, length);
    defer a.free(pcm);
    @memset(pcm, 0);
    for (pcm[0..36800], 0..) |*x, i| x.* = 0.3 * @sin(@as(f32, @floatFromInt(i)) * 0.052);
    replyFixture(pcm[41600 .. length - 1600], true);
    for ([_]usize{ 71, 4000, 8001, length }) |step| {
        for (0..4) |mode| {
            var w = Windows{ .a = a, .context = 480000, .options = .{}, .preserve_faint = mode != 1, .reply = if (mode == 2) .disabled else .listening };
            defer w.deinit();
            if (mode == 3) w.options.?.min_rms *= 2;
            var probe = Probe{};
            var pos: usize = 0;
            while (pos < pcm.len) : (pos += step) try w.push(pcm[pos..@min(pos + step, pcm.len)], &probe);
            try std.testing.expectEqual(0, probe.count);
            try w.finish(&probe);
            try w.finish(&probe);
            try std.testing.expectEqual(@as(usize, if (mode == 0) 2 else 1), probe.count);
            try std.testing.expectEqual(@as(usize, if (mode == 0) length else 40320), probe.end);
            try std.testing.expect(w.reply != .decoding);
        }
    }
}

test "pause length and reply length have separate limits" {
    const level = @import("level.zig");
    var lead: [16000]f32 = undefined;
    for (&lead, 0..) |*x, i| x.* = 0.2 * @sin(@as(f32, @floatFromInt(i)) * 0.052);
    var input: [16801]f32 = @splat(0);
    const expect = std.testing.expect;

    // The same answer fits with 60, 180 or 250 ms of silence. At 250 ms
    // the whole window reaches the command limit of 1050 ms.
    replyFixture(input[4000..16800], true);
    for ([_]usize{ 960, 2880, 4000 }) |pause| {
        const begin = 4000 - pause;
        try expect(level.quietReply(&lead, input[begin..16800]));
        try expect(!level.quietReply(&lead, input[begin..16801]));
    }
    try expect(!level.quietReply(&lead, input[3200..16800]));
    // A longer pause must still obey both the 300 ms onset limit and
    // the total command budget, even for a shorter answer.
    @memset(&input, 0);
    replyFixture(input[4640..16800], true);
    try expect(level.quietReply(&lead, input[0..16800]));
    try expect(!level.quietReply(&lead, &input));
    @memset(input[4640..4800], 0);
    try expect(!level.quietReply(&lead, input[0..16800]));
}
