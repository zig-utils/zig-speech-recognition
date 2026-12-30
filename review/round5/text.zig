const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
pub fn main() !void {
    const R = s.decode.redact;
    var r = try R.Redactor.init(a, &R.RedactCategory.all_default);
    defer r.deinit();
    for ([_][]const u8{ "go at example.org", "visit us at example.org", "email anna at smith dot co dot uk", "Jane.Doe+clinic@example.com", "JANE@exämple.org", "alice@example.co.uk", "one@example.com, two@example.com", "bob@a.com and carol@example.org", "call (212) 555-0123 x99 or 212-555-7890", "tel +44 (0)20 7946 0123", "(+1) 212-555-0199", "010-1234-5678", "+49 30 123456 ext. 42", "ID 123 45 6789", "account 123456789", "123.45.6789", "111 22 3333 444 55 6666", "212-555-0199, 212-555-0198", "212 555 0199 212 555 0198", "10.10.10.10:8080", "IP:192.0.2.1", "2001:db8::1", "fe80::1%en0", "::ffff:192.0.2.128", "192.0.2.1/24", "[2001:db8::2]:443", "1/1/1995", "02/03/1995", "2/29/2000", "5/12/1986", "31/1/1988", "1995/12-25", "31.12.2000", "hTTps://one.org/x(y)z.", "https : //example.org/private", "https://example.org/a,https://example.org/b", "https://example.org. More", "www.example.com/privacy", "john.smith at mail dot school dot example dot org", "https://example.org/one(two)/private", "abc@example.com and bob@company.travel", "\"first last\"@example.com", "foo@sub.example.co.za", "alice@example.xn--p1ai", "contact 555-0199", "Alice at sign sample dot net", "(alice)@example.org" }) |t| {
        const x = try r.redact(a, t);
        defer a.free(x);
        std.debug.print("{s}\t=> {s}\n", .{ t, x });
    }
    var words = [_]s.decode.align_mod.WordTiming{ .{ .text = @constCast("Hello"), .start_ms = 5, .end_ms = 101, .probability = 0.9, .approximate = true }, .{ .text = @constCast(","), .start_ms = 101, .end_ms = 105, .probability = 0.5 }, .{ .text = @constCast("world"), .start_ms = 1400, .end_ms = 1649, .probability = 0.8 } };
    var segs = [_]s.Segment{ .{ .id = 0, .text = @constCast("Hello, world"), .speaker = 102, .start_ms = 0, .end_ms = 1650, .words = &words }, .{ .id = 1, .text = @constCast("a\nb\tc\r\nx"), .start_ms = 1650, .end_ms = 1653 }, .{ .id = 2, .confidence_available = false, .text = @constCast("€15.50 💕"), .start_ms = 1653, .end_ms = 1657 }, .{ .id = 3, .text = @constCast("alpha & beta <c>gamma</c> --> four\n\n88\n00:03:04,555"), .speaker = 3, .start_ms = 1660, .end_ms = 1999 } };
    const tr = s.Transcript{ .text = @constCast("Hello, world a\nb\tc\r\nx €15.50 💕 alpha & beta <c>gamma</c> --> four\n\n88\n00:03:04,555"), .language = @constCast("fr"), .language_prob = 1, .duration_ms = 1999, .processing_ms = 100, .rtf = 0.06, .segments = &segs };
    for ([_]s.OutputFormat{ .ass, .srt, .vtt, .jsonl, .tsv, .csv, .md, .lrc, .html }) |fmt| {
        const out = try s.formats.renderWithOptions(a, tr, fmt, .{ .max_line_width = 14 });
        defer a.free(out);
        std.debug.print("** {s} **\n{s}\n", .{ @tagName(fmt), out });
    }
}
