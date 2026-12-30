const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
const print = std.debug.print;
const Probe = struct {
    at: usize = 0,
    calls: usize = 0,
    pub fn region(self: *@This(), pcm: []const f32, start: usize) !void {
        if (self.calls < 4) print("fed={d} span={d}..{d} ms\n", .{ self.at / 16, start / 16, (start + pcm.len) / 16 });
        self.calls += 1;
    }
    fn cb(raw: *anyopaque, _: *const s.Segment) void {
        const self: *@This() = @ptrCast(@alignCast(raw));
        self.calls += 1;
    }
};
pub fn main() !void {
    const samples = try a.alloc(f32, 960000);
    defer a.free(samples);
    for ([_]usize{ 480000, 480001, 480399, 480400, 960000 }, 0..) |length, k| {
        var w = s.audio.windows.Windows{ .a = a, .context = 480000, .options = if (k == 4) .{} else null };
        defer w.deinit();
        @memset(samples, 0);
        for (samples[0..if (k == 4) @as(usize, 468000) else length], 0..) |*v, i| v.* = 0.1 * @sin(@as(f32, @floatFromInt(i)) * 0.137);
        var p = Probe{};
        var i: usize = 0;
        while (i < length) : (i += 16000) {
            p.at = @min(length, i + 16000);
            try w.push(samples[i..p.at], &p);
        }
        print("len={d} before_finish={d}\n", .{ length, p.calls });
        try w.finish(&p);
    }
    for ([_]usize{ 400, 479, 480, 4000, 4320 }) |len| {
        const spans = try s.audio.vad.detectSpeechSpans(a, samples[0..len], .{});
        defer a.free(spans);
        print("vad n={d} regions={d}\n", .{ len, spans.len });
    }
    var r = try s.decode.redact.Redactor.init(a, &.{ .email, .url, .card, .phone });
    defer r.deinit();
    var list: std.ArrayList(s.Segment) = .empty;
    defer {
        for (list.items) |seg| seg.deinit(a);
        list.deinit(a);
    }
    var p = Probe{};
    for (1..34) |i| {
        try list.append(a, .{ .id = @intCast(i), .start_ms = 0, .end_ms = 100, .text = try a.dupe(u8, "hello") });
        _ = try s.decode.Transcriber.publishSegments(a, &list, 0, false, .{ .redactor = &r, .callback_only = true, .callback = .{ .ctx = &p, .on_segment = Probe.cb } });
        if (i >= 31) print("fed {d}, published {d}, pending {d}\n", .{ i, p.calls, list.items.len });
    }
    for ([_][]const u8{ "alice @example.com", "https:// host.test", "test@example .com", "4111 1111 1111 1111", "4111 1111 1111 111", "378282246310005", "123 45 6789", "name+tag@example.com" }) |raw| {
        const out = try r.redact(a, raw);
        defer a.free(out);
        print("mask [{s}] => [{s}]\n", .{ raw, out });
    }
    @memset(samples, 0.1);
    const raw = try a.alloc(u8, 65536);
    defer a.free(raw);
    @memset(raw, 'a');
    var tail: std.ArrayList(u8) = .empty;
    defer tail.deinit(a);
    try tail.appendSlice(a, raw);
    const out = try r.publish(a, &tail, false);
    defer a.free(out);
    print("unbroken emitted={d} pending={d}\n", .{ out.len, tail.items.len });
    for ([_]u32{ 1, 8000, 48000, 192000 }) |rate| {
        var pc: s.audio.ingest.PcmStream = .{};
        defer pc.deinit(a);
        const block = try pc.push(a, &.{ 0, 0 }, rate, 1);
        defer a.free(block);
        const t = try pc.finish(a);
        defer a.free(t);
        print("rate={d} push={d} finish={d}\n", .{ rate, block.len, t.len });
    }
}
