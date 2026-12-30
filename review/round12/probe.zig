const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
const r = s.decode.redact;

pub fn main() !void {
    var lines = std.mem.tokenizeScalar(u8, @embedFile("score.tsv"), '\n');
    while (lines.next()) |line| {
        var it = std.mem.splitScalar(u8, line, '\t');
        const lang = it.next().?;
        const ref = it.next().?;
        const hyp = it.next().?;
        const d = try s.eval.evaluateWithOptions(a, ref, hyp, .{ .language = lang });
        const c = try s.eval.evaluateWithOptions(a, ref, hyp, .{ .language = lang, .contextual = true, .join_initials = true, .ignore_sound_tags = true });
        std.debug.print("score\t{s}\t{}\t{}\t{}\t{}\n", .{ line, d.primary_zero_edits, c.primary_zero_edits, c.ref_words, c.ref_chars });
    }
    var phrases = std.mem.tokenizeScalar(u8, @embedFile("mask.tsv"), '\n');
    while (phrases.next()) |line| {
        var it = std.mem.splitScalar(u8, line, '\t');
        const category = r.RedactCategory.fromName(it.next().?).?;
        const text = it.next().?;
        std.debug.print("mask\t{s}", .{line});
        for ([_]bool{ false, true }) |all| {
            var red = try r.Redactor.init(a, if (all) &r.RedactCategory.all_default else &.{category});
            defer red.deinit();
            red.verification_codes = true;
            red.partial_card = true;
            red.partial_ssn = true;
            red.preserve_quantities = true;
            red.spoken_digits = true;
            const filtered = try red.redact(a, text);
            defer a.free(filtered);
            std.debug.print("\t{s}", .{filtered});
        }
        std.debug.print("\n", .{});
    }
    var segs = [_]s.Segment{
        .{ .id = 0, .start_ms = 1, .end_ms = 8, .speaker = 0, .text = @constCast("**bold** → <i>one</i> & two") },
        .{ .id = 1, .start_ms = 9, .end_ms = 99, .speaker = 1, .text = @constCast("a\tb\nc\n\n2\n00:01:23.456 --> 00:01:24.789") },
        .{ .id = 2, .start_ms = 100, .end_ms = 101, .display_end_ms = 500, .speaker = 1, .text = @constCast("[REDACTED:PHONE]"), .confidence_available = false },
        .{ .id = 3, .start_ms = 101, .end_ms = 500, .redaction_continuation = true, .speaker = 1, .text = @constCast(""), .confidence_available = false },
        .{ .id = 4, .start_ms = 359999999, .end_ms = 360000015, .text = @constCast("[00:02.50]   あいうえお日曜日   👩‍🔬") },
    };
    const t = s.Transcript{ .segments = &segs, .segment_count = 5, .text = @constCast("Example"), .language = @constCast("en"), .language_prob = 1, .rtf = 0, .duration_ms = 360000100, .processing_ms = 1 };
    for (std.enums.values(s.OutputFormat)) |fmt| {
        const output = try s.formats.render(a, t, fmt);
        defer a.free(output);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try s.formats.appendJsonStr(a, &buf, output);
        std.debug.print("render\t{s}\t{s}\n", .{ @tagName(fmt), buf.items });
    }
}
