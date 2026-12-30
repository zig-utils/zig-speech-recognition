const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
pub fn main() !void {
    const R = s.decode.redact;
    var r = try R.Redactor.init(a, &R.RedactCategory.all_default);
    defer r.deinit();
    for ([_][]const u8{ "Call 212.555.0123 ext. 404", "(212) 555 0123 extension 12", "+1-212-555-0123;ext=19", "+1 212 555 0123 x 729", "+44 20 7946 0123 or +44 20 7946 0124", "+33 1 23 45 67 89", "+81 (3) 1234-5678", "+1 212 555 0123", "212–555–0123", "phone 555 0199", "212 555 0199, 2024", "2024 212 555 0199", "phone 212 555 0199 at 10:45", "my card is 4111 1111 1111 1111 01/28", "4111 1111 1111 1111 and 5555 5555 5555 4444", "2024-01-30 18:27:42", "2024-01-30T18:27:42Z", "January 31, 1990", "DOB 31.01.1990", "Born 31/01/90", "1/1/2000, 2/2/2000", "site https://example.org/a?x=12&y=(abc)#tail", "https://example.org/a,b", "https://example.org/a;v=1", "https://example.org/abc[123]/next", "https://example.org/path?key=a,b&other=c.", "www. example.org/sample", "example.org/sample", "http colon slash slash example dot org", "https://example.org/secret，please", "ftp://example.org/log", "mailto:user@example.org", "O'Reilly+demo@example.org", "josé@example.org", "第一个@例子.测试", "alice @ example . org", "alice at example.com", "alice@example dot com", "alice at example dot com.", "first dot last at example dot com", "meet us at nine dot thirty", "arrive at a dot on the map", "alice@example.org，明天", "info@sample.org—thanks", "Email:alice@example.org", "A <alice@example.org>, B <bob@example.org>", "IPv6 2001:db8:1234::42/64", "192.0.2.1:8080", "192.0.2.1.", "192.0.2.1,198.51.100.2", "Host:2001:db8::1", "https://192.0.2.1:8080/report" }) |t| {
        const x = try r.redact(a, t);
        defer a.free(x);
        std.debug.print("{s}\t=> {s}\n", .{ t, x });
    }
    var words = [_]s.decode.align_mod.WordTiming{ .{ .text = @constCast("Hello"), .start_ms = 5, .end_ms = 101, .probability = 0.9, .approximate = true }, .{ .text = @constCast(","), .start_ms = 101, .end_ms = 105, .probability = 0.5 }, .{ .text = @constCast("world"), .start_ms = 1400, .end_ms = 1649, .probability = 0.8 } };
    var segs = [_]s.Segment{ .{ .id = 0, .text = @constCast("Hello, brave world"), .speaker = 102, .start_ms = 0, .end_ms = 1650, .words = &words }, .{ .id = 1, .text = @constCast("a\nb\tc\r\nx"), .start_ms = 1650, .end_ms = 1653 }, .{ .id = 2, .confidence_available = false, .text = @constCast("€15.50 💕"), .start_ms = 1653, .end_ms = 1657 }, .{ .id = 3, .text = @constCast("[00:01.20] alpha & beta <c>gamma</c> --> four\n\n88\n00:03:04,555"), .speaker = 3, .start_ms = 1660, .end_ms = 1999 } };
    const tr = s.Transcript{ .text = @constCast("Hello, brave world a\nb\tc\r\nx €15.50 💕 [00:01.20] alpha & beta <c>gamma</c> --> four\n\n88\n00:03:04,555"), .language = @constCast("fr"), .language_prob = 1, .duration_ms = 1999, .processing_ms = 100, .rtf = 0.06, .segments = &segs };
    for ([_]s.OutputFormat{ .ass, .srt, .vtt, .jsonl, .tsv_speakers, .tsv, .csv, .md, .lrc, .html }) |fmt| {
        const out = try s.formats.renderWithOptions(a, tr, fmt, if (fmt == .vtt or fmt == .srt) .{ .max_line_width = 14 } else .{});
        defer a.free(out);
        std.debug.print("** {s} **\n{s}\n", .{ @tagName(fmt), out });
    }

    segs[0].text = @constCast("Hello, world");
    for ([_]s.OutputFormat{ .srt, .vtt }) |fmt| {
        const out = try s.formats.renderWithOptions(a, tr, fmt, .{ .max_line_width = 9, .max_words_per_cue = 1 });
        defer a.free(out);
        std.debug.print("** split {s} **\n{s}\n", .{ @tagName(fmt), out });
    }
    var tiny = [_]s.Segment{
        .{ .id = 0, .speaker = 1, .text = @constCast("A"), .start_ms = 0, .end_ms = 3 },
        .{ .id = 1, .speaker = 2, .text = @constCast("B"), .start_ms = 3, .end_ms = 6 },
        .{ .id = 2, .speaker = 1, .text = @constCast("A again"), .start_ms = 6, .end_ms = 9 },
        .{ .id = 3, .speaker = 2, .text = @constCast("Next"), .start_ms = 10, .end_ms = 25 },
    };
    var t = tr;
    t.segments = &tiny;
    t.text = @constCast("A B A again Next");
    for ([_]s.OutputFormat{ .ass, .lrc }) |fmt| {
        const out = try s.formats.renderWithOptions(a, t, fmt, .{});
        defer a.free(out);
        std.debug.print("** tiny {s} **\n{s}\n", .{ @tagName(fmt), out });
    }
}
