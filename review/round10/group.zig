const std = @import("std");
const R = @import("speech").decode.redact;
const a = std.heap.page_allocator;
pub fn main() !void {
    var lines = std.mem.tokenizeScalar(u8, @embedFile("privacy.tsv"), '\n');
    while (lines.next()) |line| {
        var fields = std.mem.splitScalar(u8, line, '\t');
        const cat = R.RedactCategory.fromName(fields.next().?).?;
        const msg = fields.next().?;
        const text = try std.mem.concat(a, u8, &.{ msg, " and please call me next Thursday after lunch." });
        defer a.free(text);
        for ([_]bool{ false, true }) |all| {
            var r = try R.Redactor.init(a, if (all) &R.RedactCategory.all_default else &.{cat});
            defer r.deinit();
            r.verification_codes = true;
            r.spoken_digits = true;
            r.group_segments = true;
            const speech = @import("speech");
            var buf: [80]speech.Segment = undefined;
            var n: usize = 0;
            var current: usize = 0;
            var it = std.mem.tokenizeScalar(u8, text, ' ');
            var result: std.ArrayList(u8) = .empty;
            defer result.deinit(a);
            while (it.next()) |token| {
                buf[n] = .{ .id = @intCast(n), .text = try a.dupe(u8, token), .start_ms = @intCast(n * 100), .end_ms = @intCast(n * 100 + 100) };
                n += 1;
                const published = try r.redactReady(a, buf[current..n], it.peek() == null);
                for (buf[current..][0..published]) |seg| {
                    try result.appendSlice(a, seg.text);
                    try result.append(a, ' ');
                    a.free(seg.text);
                }
                current += published;
            }
            const full = try r.redact(a, text);
            defer a.free(full);
            std.debug.print("{s}\t{s}\t{s}\t{s}\n", .{ if (all) "all" else @tagName(cat), msg, full, result.items });
        }
    }
}
