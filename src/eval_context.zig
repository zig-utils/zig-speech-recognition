// Context-sensitive lexical forms that must be resolved before case folding.
const std = @import("std");
const Strings = []const u8;
const forms = @import("eval_forms.zig");
const Pair = [2]Strings;
const List = std.ArrayList(u8);

fn prefix(s: Strings, k: Strings) bool {
    return std.mem.startsWith(u8, s, k) and (s.len == k.len or !std.ascii.isAlphanumeric(s[k.len]));
}
fn appendCp(a: std.mem.Allocator, out: *List, cp: u21) !void {
    var buf: [4]u8 = undefined;
    const n = try std.unicode.utf8Encode(cp, &buf);
    try out.appendSlice(a, buf[0..n]);
}
const data_units = [_]Pair{
    .{ "GB", "gigabytes" },             .{ "Gb", "gigabits" },               .{ "MB", "megabytes" },             .{ "Mb", "megabits" },               .{ "KB", "kilobytes" }, .{ "kb", "kilobits" },
    .{ "Mbps", "megabits per second" }, .{ "MBps", "megabytes per second" }, .{ "Gbps", "gigabits per second" }, .{ "GBps", "gigabytes per second" },
};
const extra = [_]Pair{
    .{ "R&D", "research and development" },
    .{ "’n’", "and" },
    .{ "'n'", "and" },
    .{ "e.g.", "for example" },
    .{ "No.", "number" },
};
const han = [_]u21{ '零', '一', '二', '三', '四', '五', '六', '七', '八', '九' };
fn zhDigit(c: u21) ?u8 {
    if (c == '〇') return '0';
    for (han, 0..) |h, i| if (h == c) return '0' + @as(u8, @intCast(i));
    return null;
}
// Only fold unambiguous variants. A locale can supply additional mappings.
const variants = [_]Pair{ .{ "兩", "两" }, .{ "個", "个" }, .{ "漢", "汉" }, .{ "語", "语" }, .{ "書", "书" }, .{ "電", "电" }, .{ "車", "车" }, .{ "門", "门" }, .{ "國", "国" }, .{ "東", "东" }, .{ "學", "学" }, .{ "時", "时" }, .{ "話", "话" } };
fn korean(it: *std.unicode.Utf8Iterator, c: u21) ?u21 {
    const initial = std.mem.indexOfScalar(u21, &[_]u21{ 'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ' }, c) orelse return null;
    var t = it.*;
    const vowel = t.nextCodepoint() orelse return null;
    if (vowel < 'ㅏ' or vowel > 'ㅣ') return null;
    it.* = t;
    var last: usize = 0;
    if (t.nextCodepoint()) |k| {
        const end = t;
        const next = t.nextCodepoint() orelse 0;
        if (next < 'ㅏ' or next > 'ㅣ') if (std.mem.indexOfScalar(u21, &[_]u21{ 0, 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ' }, k)) |idx| {
            last = idx;
            it.* = end;
            var peek = t;
            const following = peek.nextCodepoint() orelse 0;
            if (following < 'ㅏ' or following > 'ㅣ') {
                const clusters = [_][3]u21{ .{ 'ㄱ', 'ㅅ', 3 }, .{ 'ㄴ', 'ㅈ', 5 }, .{ 'ㄴ', 'ㅎ', 6 }, .{ 'ㄹ', 'ㄱ', 9 }, .{ 'ㄹ', 'ㅁ', 10 }, .{ 'ㄹ', 'ㅂ', 11 }, .{ 'ㄹ', 'ㅅ', 12 }, .{ 'ㄹ', 'ㅌ', 13 }, .{ 'ㄹ', 'ㅍ', 14 }, .{ 'ㄹ', 'ㅎ', 15 }, .{ 'ㅂ', 'ㅅ', 18 } };
                for (clusters) |cluster| if (k == cluster[0] and next == cluster[1]) {
                    last = cluster[2];
                    it.* = t;
                    break;
                };
            }
        };
    }
    return @intCast(0xac00 + (initial * 21 + vowel - 'ㅏ') * 28 + last);
}
pub fn expand(a: std.mem.Allocator, text: Strings, lang: Strings, opts: anytype) ![]u8 {
    const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
    var it = view.iterator();
    var out: List = .empty;
    errdefer out.deinit(a);
    const en = std.mem.eql(u8, lang, "en");
    var previous: u21 = 0;
    loop: while (it.i < text.len) {
        const begin = it.i;
        const c = it.nextCodepoint().?;
        defer previous = c;
        const s = text[begin..];
        const boundary = begin == 0 or !std.ascii.isAlphanumeric(text[begin - 1]);
        if (opts.join_initials and c == '․') {
            try out.append(a, '.');
            continue;
        }
        if (!opts.contextual) {
            try out.appendSlice(a, text[begin..it.i]);
            continue;
        }
        if (try forms.locale(a, &out, s, lang, c, previous)) |len| {
            it.i = begin + len;
            continue;
        }
        if (en) if (try forms.english(a, &out, text, begin, c, &data_units)) |len| {
            it.i = begin + len;
            continue;
        };
        if (c >= 0x1d400 and c <= 0x1d6a3) {
            const idx = (c - 0x1d400) % 52;
            try out.append(a, @intCast(if (idx < 26) 'A' + idx else 'a' + idx - 26));
            continue;
        }
        if (c >= 0x2160 and c <= 0x217f) {
            const roman = [_]Strings{ "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "L", "C", "D", "M" };
            try out.appendSlice(a, roman[c % 16]);
            continue;
        }
        if (c >= 0x2460 and c <= 0x2473) {
            try out.print(a, "{d}", .{c - 0x2460 + 1});
            continue;
        }
        if (c >= 0x24b6 and c <= 0x24e9) {
            try out.append(a, @intCast('a' + (c - 0x24b6) % 26));
            continue;
        }
        if (c >= 0x2150 and c <= 0x215a) {
            const fractions = [_]Strings{ "1/7", "1/9", "1/10", "1/3", "2/3", "1/5", "2/5", "3/5", "4/5", "1/6", "5/6" };
            try out.print(a, " {s} ", .{fractions[c - 0x2150]});
            continue;
        }
        if (c == '⁄' and previous >= '0' and previous <= '9' and it.i < text.len and std.ascii.isDigit(text[it.i])) {
            try out.append(a, '/');
            continue;
        }
        if (c >= '0' and c <= '9') for ([_]Strings{ "️⃣", "⃣" }) |key| {
            if (std.mem.startsWith(u8, text[it.i..], key)) {
                try out.append(a, @intCast(c));
                it.i += key.len;
                continue :loop;
            }
        };
        if (en) {
            if (boundary) for (extra) |p| {
                if (prefix(s, p[0]) and (!std.mem.eql(u8, p[0], "No.") or (s.len > 4 and std.ascii.isDigit(s[4])))) {
                    try out.appendSlice(a, p[1]);
                    it.i = begin + p[0].len;
                    continue :loop;
                }
            };
            if (c == '′' or c == '″') {
                try out.appendSlice(a, if (c == '′') " feet " else " inches ");
                continue;
            }
            if (c == '×' and previous >= '0' and previous <= '9' and std.mem.startsWith(u8, text[it.i..], " faster")) {
                try out.appendSlice(a, " times as fast");
                it.i += 7;
                continue;
            }
            if (prefix(s, "twice as fast") and boundary) {
                try out.appendSlice(a, "2 times as fast");
                it.i = begin + 13;
                continue;
            }
            if (c == '¥' or c == '₹') {
                try out.appendSlice(a, if (c == '¥') " jpy " else " inr ");
                continue;
            }
            if (c == '/' and (prefix(s, "/hr") or prefix(s, "/hour"))) {
                try out.appendSlice(a, " per hour ");
                it.i = begin + if (prefix(s, "/hr")) @as(usize, 3) else 5;
                continue;
            }
            if (prefix(s, "kg/m²")) {
                try out.appendSlice(a, " kilograms per square meter ");
                it.i = begin + "kg/m²".len;
                continue;
            }
            if ((boundary or (previous >= '0' and previous <= '9')) and std.ascii.isAlphabetic(text[begin])) {
                const left = std.mem.trimEnd(u8, text[0..begin], " ");
                if (left.len > 0 and std.ascii.isDigit(left[left.len - 1])) for (data_units) |u| if (prefix(s, u[0])) {
                    try out.print(a, " {s} ", .{u[1]});
                    it.i = begin + u[0].len;
                    continue :loop;
                };
            }
        }
        if (std.mem.eql(u8, lang, "th") and c == 'ำ') {
            try out.appendSlice(a, "ํา");
            continue;
        }
        if (std.mem.eql(u8, lang, "fr") and (c == 'œ' or c == 'Œ')) {
            try out.appendSlice(a, "oe");
            continue;
        }
        if (std.mem.eql(u8, lang, "fa") and c == 0x200c and opts.fold_joiners) continue;
        if (opts.ignore_vocalization and ((std.mem.eql(u8, lang, "ar") and ((c >= 0x64b and c <= 0x652) or c == 0x670)) or (std.mem.eql(u8, lang, "he") and ((c >= 0x5b0 and c <= 0x5bd) or c == 0x5c1 or c == 0x5c2 or c == 0x5c7)))) continue;
        if (std.mem.eql(u8, lang, "ja") and c == '々' and previous >= 0x4e00 and previous <= 0x9fff) {
            try appendCp(a, &out, previous);
            continue;
        }
        if (std.mem.eql(u8, lang, "ko")) if (korean(&it, c)) |syllable| {
            try appendCp(a, &out, syllable);
            continue;
        };
        if (std.mem.eql(u8, lang, "zh")) {
            if (opts.fold_han) for (variants) |v| if (std.mem.startsWith(u8, s, v[0])) {
                try out.appendSlice(a, v[1]);
                continue :loop;
            };
            if (zhDigit(c)) |digit| {
                var peek = it;
                if (zhDigit(previous) != null or zhDigit(peek.nextCodepoint() orelse 0) != null) {
                    try out.append(a, digit);
                    continue;
                }
            }
        }
        try out.appendSlice(a, text[begin..it.i]);
    }
    return out.toOwnedSlice(a);
}

fn smallFrench(t: Strings) ?usize {
    for ([_]Strings{ "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize" }, 0..) |w, i| if (std.mem.eql(u8, t, w)) return i;
    for ([_]Strings{ "vingt", "trente", "quarante", "cinquante", "soixante" }, 2..) |w, i| if (std.mem.eql(u8, t, w)) return i * 10;
    return std.fmt.parseInt(u32, t, 10) catch null;
}
pub fn localized(a: std.mem.Allocator, lang: Strings, tokens: []const Strings) ![]u8 {
    var out: List = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < tokens.len) : (i += 1) {
        const t = tokens[i];
        if (i > 0) try out.append(a, ' ');
        const lexicon: []const Strings = if (std.mem.eql(u8, lang, "de"))
            &.{ "null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn", "zwanzig" }
        else if (std.mem.eql(u8, lang, "es"))
            &.{ "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte", "veintiuno" }
        else
            &.{};
        const fr = std.mem.eql(u8, lang, "fr");
        if (fr and (std.mem.eql(u8, t, "première") or std.mem.eql(u8, t, "premiere"))) {
            try out.appendSlice(a, "1re");
            continue;
        }
        if (fr and i + 1 < tokens.len and std.mem.eql(u8, t, "quatre") and (std.mem.eql(u8, tokens[i + 1], "vingt") or std.mem.eql(u8, tokens[i + 1], "vingts"))) {
            var value: usize = 80;
            i += 1;
            if (i + 1 < tokens.len) if (smallFrench(tokens[i + 1])) |v| {
                if (v < 17) {
                    i += 1;
                    value += v;
                    if (v == 10 and i + 1 < tokens.len) if (smallFrench(tokens[i + 1])) |u| {
                        if (u > 6 and u < 10) {
                            i += 1;
                            value += u;
                        }
                    };
                }
            };
            try out.print(a, "{d}", .{value});
            continue;
        }
        if (std.mem.eql(u8, lang, "sw") and i + 2 < tokens.len and std.mem.eql(u8, tokens[i + 1], "na")) {
            const tens = [_]Strings{ "kumi", "ishirini", "thelathini", "arobaini", "hamsini", "sitini", "sabini", "themanini", "tisini" };
            const ones = [_]Strings{ "moja", "mbili", "tatu", "nne", "tano", "sita", "saba", "nane", "tisa" };
            var value: usize = 0;
            for (tens, 1..) |w, n| if (std.mem.eql(u8, t, w)) {
                for (ones, 1..) |u, m| if (std.mem.eql(u8, tokens[i + 2], u)) {
                    value = n * 10 + m;
                    break;
                };
            };
            if (value != 0) {
                try out.print(a, "{d}", .{value});
                i += 2;
                continue;
            }
        }
        if (forms.localNumber(lang, t)) |n| {
            if (std.mem.eql(u8, lang, "es") and n >= 100 and i + 1 < tokens.len) {
                var tail: usize = forms.localNumber(lang, tokens[i + 1]) orelse 0;
                for (lexicon, 0..) |w, v| if (std.mem.eql(u8, tokens[i + 1], w)) {
                    tail = v;
                    break;
                };
                if (tail > 0 and tail < 100) {
                    i += 1;
                    try out.print(a, "{d}", .{n + tail});
                    continue;
                }
            }
            try out.print(a, "{d}", .{n});
            continue;
        }
        if ((fr or std.mem.eql(u8, lang, "de")) and i + 2 < tokens.len and std.mem.eql(u8, tokens[i + 1], if (fr) "virgule" else "komma")) {
            const major = if (fr) smallFrench(t) else (for (lexicon, 0..) |w, v| {
                if (std.mem.eql(u8, t, w)) break @as(?usize, v);
            } else null);
            if (major) |v| {
                var j = i + 2;
                while (j < tokens.len) : (j += 1) {
                    const n = if (fr) smallFrench(tokens[j]) else (for (lexicon, 0..) |w, k| {
                        if (std.mem.eql(u8, tokens[j], w)) break @as(?usize, k);
                    } else null);
                    if (n == null or n.? > 9) break;
                    if (j == i + 2) try out.print(a, "{d}.", .{v});
                    try out.print(a, "{d}", .{n.?});
                }
                if (j > i + 2) {
                    i = j - 1;
                    continue;
                }
            }
        }
        const number = for (lexicon, 0..) |word, n| {
            if (std.mem.eql(u8, t, word)) break @as(?usize, n);
        } else null;
        if (number) |value| {
            try out.print(a, "{d}", .{value});
            continue;
        }
        if (std.mem.eql(u8, lang, "fr") and i + 1 < tokens.len) {
            const unit = tokens[i + 1];
            if (std.mem.eql(u8, unit, "€")) {
                if (std.mem.indexOfScalar(u8, t, '.')) |p| {
                    const frac = t[p + 1 ..];
                    if (frac.len > 0 and frac.len <= 2) {
                        try out.print(a, "{s} euro {d} centimes", .{ t[0..p], (smallFrench(frac) orelse 0) * @as(usize, if (frac.len == 1) 10 else 1) });
                        i += 1;
                        continue;
                    }
                }
            }
            if (std.mem.eql(u8, unit, "euro") or std.mem.eql(u8, unit, "euros")) {
                if (smallFrench(t)) |major| {
                    var j = i + 2;
                    if (j < tokens.len and std.mem.eql(u8, tokens[j], "et")) j += 1;
                    if (j < tokens.len) if (smallFrench(tokens[j])) |first| {
                        j += 1;
                        var minor = first;
                        if (first >= 20 and first % 10 == 0 and j < tokens.len) if (smallFrench(tokens[j])) |last| {
                            if (last < 10) {
                                minor += last;
                                j += 1;
                            }
                        };
                        if (minor < 100 and j < tokens.len and (std.mem.eql(u8, tokens[j], "centimes") or std.mem.eql(u8, tokens[j], "centime"))) {
                            try out.print(a, "{d} euro {d} centimes", .{ major, minor });
                            i = j;
                            continue;
                        }
                    };
                }
            }
        }
        try out.appendSlice(a, t);
    }
    return out.toOwnedSlice(a);
}
