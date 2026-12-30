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
            std.debug.print("{s}\t{s}\t{s}\t{s}\n", .{ if (all) "all" else @tagName(row[0]), row[1], full, result.items });
        }
    }
}
