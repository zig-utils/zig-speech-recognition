const std = @import("std");
const R = @import("speech").decode.redact;
const a = std.heap.page_allocator;
pub fn main() !void {
    var lines = std.mem.tokenizeScalar(u8, @embedFile("mask.tsv"), '\n');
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
            r.partial_card = true;
            r.partial_ssn = true;
            r.preserve_quantities = true;
            const full = try r.redact(a, text);
            defer a.free(full);
            var bad: usize = 0;
            var first: usize = 0;
            var ex: []u8 = &.{};
            defer a.free(ex);
            for (1..text.len + 1) |width| {
                var pending: std.ArrayList(u8) = .empty;
                defer pending.deinit(a);
                var result: std.ArrayList(u8) = .empty;
                defer result.deinit(a);
                var j: usize = 0;
                while (j < text.len) : (j += width) {
                    try pending.appendSlice(a, text[j..@min(j + width, text.len)]);
                    const out = try r.publish(a, &pending, false);
                    defer a.free(out);
                    if (out.len > 0) {
                        if (result.items.len != 0) try result.append(a, ' ');
                        try result.appendSlice(a, out);
                    }
                }
                const tail = try r.publish(a, &pending, true);
                defer a.free(tail);
                if (tail.len > 0) {
                    if (result.items.len != 0) try result.append(a, ' ');
                    try result.appendSlice(a, tail);
                }
                if (!std.mem.eql(u8, result.items, full)) {
                    if (first == 0) {
                        first = width;
                        ex = try a.dupe(u8, result.items);
                    }
                    bad += 1;
                }
            }
            std.debug.print("{s}\t{s}\t{s}\t{d}/{d}\t{d}\t{s}\n", .{ if (all) "all" else @tagName(cat), msg, full, bad, text.len, first, ex });
        }
    }
}
