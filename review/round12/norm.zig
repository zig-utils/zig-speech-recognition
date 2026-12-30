const std = @import("std");
const e = @import("speech").eval;
pub fn main() !void {
    var it = std.mem.tokenizeScalar(u8, @embedFile("score.tsv"), '\n');
    while (it.next()) |l| {
        var f = std.mem.splitScalar(u8, l, '\t');
        const opts = e.Options{ .language = f.next().?, .contextual = true, .join_initials = true, .ignore_sound_tags = true };
        const a = std.heap.page_allocator;
        const x = try e.normalizeWithOptions(a, f.next().?, opts);
        defer a.free(x);
        const y = try e.normalizeWithOptions(a, f.next().?, opts);
        defer a.free(y);
        std.debug.print("{s}\t{s}\n", .{ x, y });
    }
}
