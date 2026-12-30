const std = @import("std");
const R = @import("speech").decode.redact;
const a = std.heap.page_allocator;
pub fn main() !void {
    const rows = [_]struct { R.RedactCategory, []const u8 }{ .{ .phone, "Call 555-1234" }, .{ .phone, "Call 555 1234" }, .{ .phone, "Call 555 1234 extension 21" }, .{ .phone, "Phone number 555 0199" }, .{ .phone, "Phone (212) 555-1212 ext 1234" }, .{ .ip, "IP address is 10 dot 0 dot 0 dot 1" }, .{ .ip, "IPv4 127 dot 0 dot 0 dot 1" }, .{ .ssn, "SSN is 1 2 3 4 5 6 7 8 9" }, .{ .ssn, "social security number is 1 2 3 4 5 6 7 8 9" }, .{ .dob, "born on 5th of April 1992" }, .{ .email, "Email j o e at example dot com" }, .{ .email, "Email jane dot smith at example dot com" }, .{ .email, "Email a@example.com" }, .{ .url, "Open HTTPS : / / example.org/a?b=c" }, .{ .card, "Card 4111 1111 1111 1111" }, .{ .phone, "Call 0044 20 7946 0018" }, .{ .ssn, "SSN 123-45-6789" } };
    for (rows) |row| {
        const text = try std.mem.concat(a, u8, &.{ row[1], " and please call me next Thursday after lunch." });
        defer a.free(text);
        for ([_]bool{ false, true }) |all| {
            var r = try R.Redactor.init(a, if (all) &R.RedactCategory.all_default else &.{row[0]});
            defer r.deinit();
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
            std.debug.print("{s}\t{s}\t{s}\t{d}/{d}\t{d}\t{s}\n", .{ if (all) "all" else @tagName(row[0]), row[1], full, bad, text.len, first, ex });
        }
    }
}
