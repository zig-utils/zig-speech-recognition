const std = @import("std");
const s = @import("speech");
pub fn main() !void {
    const a = std.heap.page_allocator;
    const R = s.decode.redact;
    var r = try R.Redactor.init(a, &R.RedactCategory.all_default);
    defer r.deinit();
    var lines = std.mem.tokenizeScalar(u8, @embedFile("cases.tsv"), '\n');
    while (lines.next()) |line| {
        var fields = std.mem.splitScalar(u8, line, '\t');
        const kind = fields.next().?;
        const first = fields.next().?;
        if (std.mem.eql(u8, kind, "mask")) {
            const out = try r.redact(a, first);
            defer a.free(out);
            std.debug.print("{s}\t{s}\n", .{ line, out });
        } else if (std.mem.eql(u8, kind, "split")) {
            const second = fields.next().?;
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(a);
            try buf.appendSlice(a, first);
            const early = try r.publish(a, &buf, false);
            defer a.free(early);
            try buf.appendSlice(a, second);
            const end = try r.publish(a, &buf, true);
            defer a.free(end);
            std.debug.print("{s}\t{s}|{s}\n", .{ line, early, end });
        } else {
            const second = fields.next().?;
            const sc = try s.eval.evaluateWithOptions(a, first, second, .{ .language = kind, .join_initials = true, .ignore_sound_tags = true, .contextual = true });
            std.debug.print("{s}\t{any}\t", .{ line, sc.primary_zero_edits });
            if (std.mem.eql(u8, kind, "en")) {
                const x = try s.eval.normalizeWhisperText(a, first);
                defer a.free(x);
                const y = try s.eval.normalizeWhisperText(a, second);
                defer a.free(y);
                std.debug.print("{s} | {s}", .{ x, y });
            }
            std.debug.print("\n", .{});
        }
    }
}
