//! Additional contextual scoring rules. Resolve case and symbols before folding.
const std = @import("std");
const Text = []const u8;
const List = std.ArrayList(u8);
const Pair = [2]Text;
const eq = std.mem.eql;
const starts = std.mem.startsWith;
fn word(s: Text, prefix: Text) bool {
    return starts(u8, s, prefix) and (s.len == prefix.len or !std.ascii.isAlphanumeric(s[prefix.len]));
}
fn prefixWord(s: Text) Text {
    const t = std.mem.trimEnd(u8, s, " \t");
    return t[if (std.mem.lastIndexOfAny(u8, t, " \t")) |i| i + 1 else 0..];
}
fn one(s: Text, set: []const Text) bool {
    for (set) |x| if (std.ascii.eqlIgnoreCase(s, x)) return true;
    return false;
}
const units = [_]Pair{
    .{ "m/s²", "meters per second squared" },
    .{ "µs", "microseconds" },
    .{ "μs", "microseconds" },
    .{ "kWh", "kilowatt hours" },
    .{ "hrs.", "hours" },
    .{ "mg", "milligrams" },
    .{ "Mg", "megagrams" },
    .{ "mHz", "millihertz" },
    .{ "MHz", "megahertz" },
    .{ "mW", "milliwatts" },
    .{ "MW", "megawatts" },
    .{ "KiB/s", "kibibytes per second" },
    .{ "KiB", "kibibytes" },
    .{ "MiB", "mebibytes" },
    .{ "Mib", "mebibits" },
    .{ "GiB", "gibibytes" },
    .{ "Gib", "gibibits" },
    .{ "TiB", "tebibytes" },
};
const abbreviations = [_]Pair{ .{ "Ph.D.", "P H D" }, .{ "i.e.", "that is" }, .{ "Drs.", "doctors" }, .{ "ext.", "extension" }, .{ "shan't", "shall not" }, .{ "ain't", "is not" }, .{ "half a", "0.5" }, .{ "a quarter past", "quarter past" } };
const supers = [_]u21{ '⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹' };
fn sci(a: std.mem.Allocator, out: *List, s: Text) !?usize {
    const k = std.mem.indexOfNone(u8, s, "0123456789") orelse return null;
    if (k == 0 or k > 12 or !starts(u8, s[k..], "×10")) return null;
    var it = (std.unicode.Utf8View.initUnchecked(s)).iterator();
    it.i = k + "×10".len;
    const d = std.mem.indexOfScalar(u21, &supers, it.nextCodepoint() orelse return null) orelse return null;
    var p = it;
    if (std.mem.indexOfScalar(u21, &supers, p.nextCodepoint() orelse 0) != null) return null;
    const v = std.fmt.parseInt(u64, s[0..k], 10) catch return null;
    const value = std.math.mul(u64, v, std.math.pow(u64, 10, @intCast(d))) catch return null;
    try out.print(a, "{d}", .{value});
    return it.i;
}
fn literal(a: std.mem.Allocator, out: *List, s: Text) !?usize {
    const n = std.mem.indexOfNone(u8, s, "0123456789.") orelse s.len;
    const dot = std.mem.indexOfScalar(u8, s[0..n], '.') orelse return null;
    if (dot == 0 or dot + 1 >= n) return null;
    for (s[0..n]) |c| if (c == '.') {
        try out.appendSlice(a, " dot ");
    } else {
        try out.append(a, c);
    };
    return n;
}
pub fn english(a: std.mem.Allocator, out: *List, text: Text, i: usize, c: u21, data: []const Pair) !?usize {
    const s = text[i..];
    const left = text[0..i];
    const boundary = i == 0 or !std.ascii.isAlphanumeric(text[i - 1]);
    const prev = if (i == 0) 0 else text[i - 1];
    const next = if (s.len < 2) 0 else s[1];
    if (boundary and std.ascii.isDigit(s[0])) {
        if (try sci(a, out, s)) |n| return n;
        if (one(prefixWord(left), &.{ "part", "release", "version", "build", "revision", "model" })) if (try literal(a, out, s)) |n| return n;
    }
    if (boundary and std.ascii.isAlphabetic(s[0])) {
        for (abbreviations) |ab| if (word(s, ab[0])) {
            if (eq(u8, ab[0], "half a") and !one(s[ab[0].len..][0 .. std.mem.indexOfScalarPos(u8, s[ab[0].len..], 1, ' ') orelse s.len - ab[0].len], &.{ " megabyte", " gigabyte", " kilobyte", " byte", " meter", " mile", " liter" })) continue;
            try out.appendSlice(a, ab[1]);
            return ab[0].len;
        };
        if (std.ascii.isUpper(s[0])) {
            var n: usize = 0;
            while (n < s.len and std.ascii.isUpper(s[n])) n += 1;
            if (n <= 5 and n + 1 < s.len and s[n] == '&' and std.ascii.isUpper(s[n + 1]) and !word(s, "R&D")) {
                for (s[0..n]) |ch| try out.print(a, "{c} ", .{ch});
                try out.appendSlice(a, "and ");
                return n + 1;
            }
        }
    }
    if (boundary or std.ascii.isDigit(prev)) {
        const p = prefixWord(left);
        const unit_context = (p.len > 0 and std.ascii.isDigit(p[p.len - 1])) or one(p, &.{ "in", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty", "hundred", "thousand", "million", "half", "a" }) or std.mem.endsWith(u8, left, " ") or std.mem.endsWith(u8, left, " ");
        if (unit_context and s[0] >= 65) {
            for ([_]([]const Pair){ &units, data }) |set| for (set) |u| if (word(s, u[0])) {
                if (s.len > u[0].len and s[u[0].len] == '/' and std.mem.indexOfScalar(u8, u[0], '/') == null) continue;
                const name = u[1];
                const singular = (one(p, &.{ "one", "1", "a", "0.5" }) and std.mem.endsWith(u8, name, "s") and !std.mem.endsWith(u8, name, "ss"));
                try out.print(a, " {s} ", .{name[0 .. name.len - @as(usize, @intFromBool(singular))]});
                return u[0].len;
            };
        }
    }
    if (c == '′' or c == '″') {
        if (one(prefixWord(std.mem.trimEnd(u8, left, "0123456789.")), &.{ "angle", "latitude", "longitude", "bearing" })) {
            try out.appendSlice(a, if (c == '′') " arc minutes " else " arc seconds ");
            return 3;
        }
    }
    if (c == '×' and !starts(u8, s, "× faster")) {
        const r = std.mem.trimStart(u8, s["×".len..], " ");
        const l = std.mem.trimEnd(u8, left, " ");
        if (r.len > 0 and l.len > 0 and std.ascii.isDigit(r[0]) and std.ascii.isDigit(l[l.len - 1])) {
            try out.appendSlice(a, " by ");
            return "×".len;
        }
    }
    if (c == '(' and next == '$' and std.mem.indexOfScalar(u8, s, ')') != null) {
        try out.appendSlice(a, " debit ");
        return 1;
    }
    const op: ?Text = switch (c) {
        ':' => if (next == '=') " assigned " else null,
        '&' => if (next == '&') " logical and " else null,
        '~' => if (std.ascii.isAlphabetic(next)) " complement " else null,
        '!' => if (std.ascii.isDigit(prev) and starts(u8, std.mem.trimStart(u8, s[1..], " "), "=")) " factorial " else null,
        '\\' => if (std.ascii.isAlphabetic(next)) " backslash " else null,
        '.' => if (boundary and std.ascii.isAlphabetic(next) and one(prefixWord(left), &.{ "open", "read", "file", "edit", "path", "write", "load" })) " dot " else if (std.ascii.isAlphabetic(prev) and (word(s, ".com") or word(s, ".org") or word(s, ".net") or word(s, ".edu") or word(s, ".io"))) " dot " else null,
        '-' => if (boundary and std.ascii.isAlphabetic(next) and one(prefixWord(left), &.{ "use", "option", "flag", "with", "pass", "run" })) " dash " else null,
        '*' => if (next == '.') " wildcard " else null,
        '#' => if (boundary and std.ascii.isAlphabetic(next)) " hashtag " else null,
        '@' => if (std.ascii.isAlphanumeric(prev) and std.ascii.isAlphanumeric(next) and std.mem.indexOfScalar(u8, s[0 .. std.mem.indexOfScalar(u8, s, ' ') orelse s.len], '.') != null) " at " else null,
        '+' => if (std.ascii.isAlphabetic(prev) and std.ascii.isAlphabetic(next) and std.mem.indexOfScalar(u8, s[0 .. std.mem.indexOfScalar(u8, s, ' ') orelse s.len], '@') != null) " plus " else null,
        else => null,
    };
    if (op) |v| {
        try out.appendSlice(a, v);
        return if (c == ':' or c == '&') 2 else 1;
    }
    return null;
}

fn digit(c: u21) ?u64 {
    const bank = [_]u21{ '零', '壹', '贰', '叁', '肆', '伍', '陆', '柒', '捌', '玖' };
    const plain = [_]u21{ '〇', '一', '二', '三', '四', '五', '六', '七', '八', '九' };
    return switch (c) {
        '兩', '两', '貳' => 2,
        '參' => 3,
        '陸' => 6,
        else => std.mem.indexOfScalar(u21, &bank, c) orelse std.mem.indexOfScalar(u21, &plain, c),
    };
}
fn magnitude(c: u21) u64 {
    return switch (c) {
        '十', '拾' => 10,
        '百', '佰' => 100,
        '千', '仟' => 1000,
        '万', '萬' => 10000,
        else => 0,
    };
}
fn han(a: std.mem.Allocator, out: *List, s: Text) !?usize {
    var it = std.unicode.Utf8View.initUnchecked(s).iterator();
    var total: u64 = 0;
    var small: u64 = 0;
    var current: ?u64 = null;
    var last: u64 = 10001;
    var seen_scale = false;
    var end: usize = 0;
    var decimal: ?usize = null;
    while (it.nextCodepoint()) |c| {
        if (digit(c)) |d| {
            if (current != null and current.? != 0) return null;
            current = d;
        } else if (c == '点' or c == '點') {
            if (end == 0) return null;
            decimal = it.i;
            break;
        } else {
            const scale = magnitude(c);
            if (scale == 0) break;
            if (scale == 10000) {
                if (total != 0 or small + (current orelse 0) == 0) return null;
                total = (small + (current orelse 0)) * 10000;
                small = 0;
            } else {
                if (scale >= last) return null;
                small += (current orelse 1) * scale;
            }
            current = null;
            last = scale;
            seen_scale = true;
        }
        end = it.i;
    }
    if (!seen_scale and decimal == null) return null;
    if (decimal != null) {
        var p = it;
        if (digit(p.nextCodepoint() orelse 0) == null) return null;
    }
    if (end == 3 and decimal == null) return null;
    try out.print(a, "{d}", .{total + small + (current orelse 0)});
    if (decimal != null) {
        try out.append(a, '.');
        while (it.nextCodepoint()) |c| {
            const d = digit(c) orelse break;
            try out.append(a, @intCast('0' + d));
            end = it.i;
        }
    }
    return end;
}
pub fn locale(a: std.mem.Allocator, out: *List, s: Text, lang: Text, c: u21, previous: u21) !?usize {
    if ((eq(u8, lang, "zh") or eq(u8, lang, "ja")) and (digit(c) != null or magnitude(c) != 0) and digit(previous) == null) return han(a, out, s);
    if (c >= 0x2776 and c <= 0x277f or c == 0x24ea or c >= 0x24eb and c <= 0x24f4) {
        const n = if (c == 0x24ea) 0 else if (c >= 0x2776) c - 0x2776 + 1 else c - 0x24eb + 11;
        try out.print(a, "{d}", .{n});
        return 3;
    }
    const cp: ?u21 = if (eq(u8, lang, "ru") and (c == 'ё' or c == 'Ё')) 'е' else if (eq(u8, lang, "fa") and (c == 'ي' or c == 'ى')) 'ی' else if (eq(u8, lang, "he") and c == '״') '"' else if (eq(u8, lang, "ja") and ((c == 'ゝ' and previous >= 0x3041 and previous <= 0x3096) or (c == 'ヽ' and previous >= 0x30a1 and previous <= 0x30fa))) previous else null;
    if (cp) |v| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(v, &buf);
        try out.appendSlice(a, buf[0..n]);
        return try std.unicode.utf8CodepointSequenceLength(c);
    }
    if (eq(u8, lang, "ta") and c >= '௰' and c <= '௲') {
        try out.print(a, "{d}", .{std.math.pow(u32, 10, @intCast(c - '௰' + 1))});
        return 3;
    }
    if (eq(u8, lang, "bn") and c == '৳') {
        var it = std.unicode.Utf8View.initUnchecked(s).iterator();
        it.i = 3;
        var end: usize = 3;
        while (it.nextCodepoint()) |v| {
            if ((v < '০' or v > '৯') and (v < '0' or v > '9')) break;
            end = it.i;
        }
        if (end > 3) {
            try out.print(a, "{s} টাকা", .{s[3..end]});
            return end;
        }
    }
    if (eq(u8, lang, "vi") and c == '.' and previous >= '0' and previous <= '9' and s.len >= 4 and std.mem.indexOfNone(u8, s[1..4], "0123456789") == null and (s.len == 4 or !std.ascii.isDigit(s[4]))) return 1;
    if (eq(u8, lang, "ko") and c >= '0' and c <= '9' and (starts(u8, s[1..], "명") or starts(u8, s[1..], "개"))) {
        try out.print(a, "{c} ", .{@as(u8, @intCast(c))});
        return 1;
    }
    return null;
}
fn index(t: Text, list: []const Text) ?usize {
    for (list, 0..) |name, n| if (name.len != 0 and eq(u8, name, t)) return n;
    return null;
}
pub fn localNumber(lang: Text, t: Text) ?usize {
    if (eq(u8, lang, "es")) {
        if (index(t, &.{ "veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve" })) |n| return n + 20;
        if (one(t, &.{ "veintiuna", "veintiún" })) return 21;
        if (index(t, &.{ "", "cien", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos" })) |n| return n * 100;
    }
    if (eq(u8, lang, "de") or eq(u8, lang, "nl")) {
        const de = eq(u8, lang, "de");
        const tails: []const Text = if (de) &.{ "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig" } else &.{ "twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig", "negentig" };
        for (tails, 2..) |suffix, n| if (std.mem.endsWith(u8, t, suffix)) {
            const start = t[0 .. t.len - suffix.len];
            if (start.len == 0) return n * 10;
            const heads: []const Text = if (de) &.{ "", "einund", "zweiund", "dreiund", "vierund", "fünfund", "sechsund", "siebenund", "achtund", "neunund" } else &.{ "", "eenen", "tweeën", "drieën", "vieren", "vijfen", "zesen", "zevenen", "achten", "negenen" };
            return n * 10 + (index(start, heads) orelse return null);
        };
    }
    if (eq(u8, lang, "it")) for ([_]Text{ "venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta" }, 2..) |v, i| {
        const stem = v[0 .. v.len - 1];
        if (!starts(u8, t, stem)) continue;
        const rest = t[stem.len..];
        if (eq(u8, rest, "uno")) return i * 10 + 1;
        if (eq(u8, rest, "otto")) return i * 10 + 8;
        if (!starts(u8, t, v)) continue;
        if (t.len == v.len) return i * 10;
        if (index(t[v.len..], &.{ "", "", "due", "tré", "quattro", "cinque", "sei", "sette", "", "nove" })) |n| return i * 10 + n;
    };
    if (eq(u8, lang, "pt") and eq(u8, t, "cem")) return 100;
    if (eq(u8, lang, "ko")) return index(t, &.{ "", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉", "열" });
    if (eq(u8, lang, "pl")) return index(t, &.{ "zero", "jeden", "dwa", "trzy", "cztery", "pięć", "sześć", "siedem", "osiem", "dziewięć", "dziesięć" });
    if (eq(u8, lang, "bn")) if (index(t, &.{ "", "", "বিশ", "ত্রিশ", "চল্লিশ", "পঞ্চাশ", "ষাট", "সত্তর", "আশি", "নব্বই" })) |n| return n * 10;
    if (eq(u8, lang, "th")) if (std.mem.indexOf(u8, t, "สิบ")) |i| {
        const t1 = if (i == 0) 1 else index(t[0..i], &.{ "", "", "ยี่", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า" }) orelse return null;
        const rest = t[i + "สิบ".len ..];
        return t1 * 10 + if (rest.len == 0) @as(usize, 0) else index(rest, &.{ "", "เอ็ด", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า" }) orelse return null;
    };
    return null;
}
