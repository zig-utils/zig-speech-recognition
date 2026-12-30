const std = @import("std");
const s = @import("speech");
pub fn main() !void {
    const a = std.heap.page_allocator;
    const R = s.decode.redact;
    var r = try R.Redactor.init(a, &R.RedactCategory.all_default);
    defer r.deinit();
    var lines = std.mem.tokenizeScalar(u8, @embedFile("cases.tsv"), '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "mask\t")) continue;
        const raw = line[5..];
        const full = try r.redact(a, raw);
        defer a.free(full);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        var combined: std.ArrayList(u8) = .empty;
        defer combined.deinit(a);
        var it = (try std.unicode.Utf8View.init(raw)).iterator();
        while (it.nextCodepointSlice()) |cp| {
            try buf.appendSlice(a, cp);
            const part = try r.publish(a, &buf, false);
            defer a.free(part);
            if (part.len != 0) {
                if (combined.items.len != 0) try combined.append(a, ' ');
                try combined.appendSlice(a, part);
            }
        }
        const end = try r.publish(a, &buf, true);
        defer a.free(end);
        if (combined.items.len != 0) try combined.append(a, ' ');
        try combined.appendSlice(a, end);
        std.debug.print("{s}\t{s}\t{s}\n", .{ raw, full, combined.items });
    }
}
