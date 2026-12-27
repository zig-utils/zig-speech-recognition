//! Unicode 17 default caseless comparison with canonical ordering and NFC
//! recomposition. Regenerate unicode.dat with scripts/unicode_tables.py.
const std = @import("std");
const data = @embedFile("unicode.dat");
const index_end = 8 + read(0);
const pairs = index_end + read(4);

fn read(pos: usize) usize {
    return std.mem.readInt(u32, data[pos..][0..4], .little);
}

fn lookup(cp: u21) ?usize {
    var lo: usize = 8;
    var hi: usize = index_end;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 8 / 2 * 8;
        const key = read(mid);
        if (key == cp) return mid;
        if (key < cp) lo = mid + 8 else hi = mid;
    }
    return null;
}

fn compose(a: u21, b: u21) ?u21 {
    if (a >= 0x1100 and a < 0x1113 and b >= 0x1161 and b < 0x1176) return 0xac00 + ((a - 0x1100) * 21 + b - 0x1161) * 28;
    if (a >= 0xac00 and a <= 0xd7a3 and (a - 0xac00) % 28 == 0 and b > 0x11a7 and b < 0x11c3) return a + (b - 0x11a7);
    if (b < 128) return null;
    var lo: usize = pairs;
    var hi: usize = data.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 12 / 2 * 12;
        const left = read(mid);
        const right = read(mid + 4);
        if (left == a and right == b) return @intCast(read(mid + 8));
        if (left < a or (left == a and right < b)) lo = mid + 12 else hi = mid;
    }
    return null;
}

const Scalar = struct { cp: u21, ccc: u8 };

fn append(a: std.mem.Allocator, out: *std.ArrayList(Scalar), cp: u21, strip: bool) !void {
    const value = if (strip) @import("unicode.zig").stripDiacritic(cp) orelse return else cp;
    const ccc = if (value >= 0x300) if (lookup(value)) |i| data[i + 7] else @as(u8, 0) else 0;
    var at = out.items.len;
    if (ccc != 0) while (at != 0 and out.items[at - 1].ccc > ccc) {
        at -= 1;
    };
    try out.insert(a, at, .{ .cp = value, .ccc = ccc });
}

pub fn normalize(a: std.mem.Allocator, raw: []const u8, strip: bool) ![]u8 {
    var chars: std.ArrayList(Scalar) = .empty;
    defer chars.deinit(a);
    var i: usize = 0;
    while (i < raw.len) {
        const size = std.unicode.utf8ByteSequenceLength(raw[i]) catch {
            i += 1;
            continue;
        };
        if (i + size > raw.len) break;
        const cp = std.unicode.utf8Decode(raw[i .. i + size]) catch {
            i += 1;
            continue;
        };
        i += size;
        if (cp < 128) {
            try chars.append(a, .{ .cp = std.ascii.toLower(@intCast(cp)), .ccc = 0 });
        } else if (lookup(cp)) |row| {
            const first = index_end + @as(usize, std.mem.readInt(u16, data[row + 4 ..][0..2], .little)) * 4;
            for (0..data[row + 6]) |n| try append(a, &chars, @intCast(read(first + n * 4)), strip);
        } else try append(a, &chars, cp, strip);
    }
    var starter: ?usize = null;
    var used: usize = 0;
    var last: u8 = 0;
    for (chars.items) |item| {
        if (starter) |at| if (last == 0 or last < item.ccc) {
            if (compose(chars.items[at].cp, item.cp)) |combined| {
                chars.items[at].cp = combined;
                continue;
            }
        };
        if (item.ccc == 0) starter = used;
        last = item.ccc;
        chars.items[used] = item;
        used += 1;
    }
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(a);
    for (chars.items[0..used]) |item| {
        var buf: [4]u8 = undefined;
        const len = try std.unicode.utf8Encode(item.cp, &buf);
        try result.appendSlice(a, buf[0..len]);
    }
    return result.toOwnedSlice(a);
}
