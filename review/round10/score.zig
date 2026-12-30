const std = @import("std");
const s = @import("speech");
pub fn main() !void {
    const a = std.heap.page_allocator;
    var lines = std.mem.tokenizeScalar(u8, @embedFile("cases.tsv"), '\n');
    while (lines.next()) |line| {
        var fields = std.mem.splitScalar(u8, line, '\t');
        const kind = fields.next().?;
        const first = fields.next().?;
        const second = fields.next().?;
        const sc = try s.eval.evaluateWithOptions(a, first, second, .{ .language = kind, .join_initials = true, .ignore_sound_tags = true, .contextual = true });
        const base = try s.eval.evaluateWithOptions(a, first, second, .{ .language = kind });
        std.debug.print("{s}\t{any}\t{any}\n", .{ line, sc.primary_zero_edits, base.primary_zero_edits });
    }
}
