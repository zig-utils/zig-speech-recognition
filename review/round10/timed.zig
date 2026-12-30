const std = @import("std");
const s = @import("speech");
const R = s.decode.redact;
const a = std.heap.page_allocator;
fn run(msg: []const u8, group: bool, live: bool) !void {
    var r = try R.Redactor.init(a, &R.RedactCategory.all_default);
    defer r.deinit();
    r.verification_codes = true;
    r.group_segments = group;
    var it = std.mem.tokenizeScalar(u8, msg, ' ');
    var buf: [80]s.Segment = undefined;
    var n: usize = 0;
    var cur: usize = 0;
    while (it.next()) |tok| {
        const words = try a.alloc(s.decode.align_mod.WordTiming, 1);
        const start: u32 = @intCast(n * 100);
        words[0] = .{ .text = try a.dupe(u8, tok), .start_ms = start, .end_ms = start + 100, .probability = 0.9 };
        buf[n] = .{ .id = @intCast(n), .start_ms = start, .end_ms = start + 100, .text = try a.dupe(u8, tok), .words = words };
        n += 1;
        if (live or it.peek() == null) cur += try r.redactReady(a, buf[cur..n], it.peek() == null);
    }
    std.debug.print("{s}\tgroup={}\tlive={}\t", .{ msg, group, live });
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (buf[0..n]) |seg| {
        std.debug.print("({s}", .{seg.text});
        for (seg.words) |w| std.debug.print("/{s}", .{w.text});
        std.debug.print(")", .{});
        if (seg.text.len != 0) {
            if (text.items.len > 0) try text.append(a, ' ');
            try text.appendSlice(a, seg.text);
        }
    }
    const tr = s.Transcript{ .text = text.items, .language = @constCast("en"), .language_prob = 1, .duration_ms = @intCast(n * 100), .processing_ms = 1, .rtf = 0.001, .segments = buf[0..n] };
    for ([_]s.OutputFormat{ .srt, .vtt, .ass, .html }) |fmt| {
        const out = try s.formats.renderWithOptions(a, tr, fmt, if (fmt == .ass) .{} else .{ .max_words_per_cue = 1 });
        defer a.free(out);
        std.debug.print("\t{s}={d}", .{ @tagName(fmt), std.mem.count(u8, out, "REDACTED") });
    }
    std.debug.print("\n", .{});
    for (buf[0..n]) |seg| {
        a.free(seg.text);
        for (seg.words) |w| a.free(w.text);
        a.free(seg.words);
    }
}
pub fn main() !void {
    for ([_][]const u8{ "Card 4111 1111 1111 1111 CVV 123 thanks", "DOB 29th February 2024 thanks", "Email jane at example dot org thanks", "Call 555 0123 thanks", "Card 4111 1111 1111 1111 CVC: 1234 thanks", "DOB 1st January, 1990 thanks" }) |msg|
        for ([_]bool{ false, true }) |group| {
            try run(msg, group, false);
            try run(msg, group, true);
        };
}
