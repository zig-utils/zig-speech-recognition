//! OpenAI Whisper-compatible English/Multilingual Text Normalizer + Exact Levenshtein
//! WER (Word Error Rate), CER (Character Error Rate), and S/I/D error breakdown!
const std = @import("std");
const unicode = @import("unicode.zig");
const philippine = @import("eval_philippine.zig");

pub const EvalScore = struct {
    wer: f64,
    cer: f64,
    substitutions: usize,
    insertions: usize,
    deletions: usize,
    ref_words: usize,
    ref_chars: usize,
    char_edits: usize = 0,
    exact_match: bool,
    primary_zero_edits: bool,
};

/// Whisper-style text normalization: lowercase, strip diacritics & punctuation, remove English
/// hesitation fillers (`uh`, `um`, `hmm`), expand common English contractions (`don't` -> `do not`),
/// normalize UK/US spelling pairs, compose multi-word English numbers (`twenty five` -> `25`,
/// `two hundred and thirty four` -> `234`, `twenty first` -> `21st`), and collapse whitespace
/// for standardized Open ASR Leaderboard WER comparisons.
pub fn normalizeWhisperText(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    return normalizeWithOptions(allocator, raw, .{});
}

pub const Profile = @import("eval_profiles.zig").Profile;
pub const Options = struct {
    profile: Profile = .standard,
    language: ?[]const u8 = null,
    join_initials: bool = false,
    ignore_sound_tags: bool = false,
    sound_tags: []const []const u8 = &.{ "music", "applause", "laughter", "silence", "noise", "background noise", "music playing", "cough", "coughing", "sigh", "breathing", "music fades", "music ends", "music starts" },
    contextual: bool = false,
    ignore_vocalization: bool = true,
    fold_joiners: bool = true,
    fold_han: bool = true,
    /// Optional locale-specific lexical substitution. Returned slices must outlive evaluation.
    locale_token: ?*const fn ([]const u8, []const u8) ?[]const u8 = null,
    count_cer_spaces: ?bool = null,
    accents: enum { auto, preserve, strip } = .auto,

    pub fn code(self: Options) ?[]const u8 {
        const requested = self.language orelse return null;
        if (std.ascii.eqlIgnoreCase(requested, "auto")) return null;
        if (philippine.variety(requested)) |lang| return @tagName(lang);
        return @import("model/tokenizer.zig").languageCode(requested) orelse "und";
    }
    pub fn primaryMetric(self: Options) []const u8 {
        const lang = self.code() orelse return "wer";
        for ([_][]const u8{ "zh", "ja", "yue", "th", "lo", "km", "my" }) |code_| if (std.mem.eql(u8, lang, code_)) return "cer";
        return "wer";
    }
    pub fn stripAccents(self: Options) bool {
        return switch (self.accents) {
            .strip => true,
            .preserve => false,
            .auto => if (self.code()) |lang| std.mem.eql(u8, lang, "en") or philippine.variety(self.language) != null else true,
        };
    }
};

// Unicode 17.0 decimal zeroes, generated from unicodedata.decimal(cp, None) == 0.
// Each decimal set is ten consecutive code points. Roman numerals and
// superscripts are numeric characters but are not decimal digits.
const decimal_zeroes = [_]u21{
    0x660,   0x6f0,   0x7c0,   0x966,   0x9e6,   0xa66,   0xae6,   0xb66,
    0xbe6,   0xc66,   0xce6,   0xd66,   0xde6,   0xe50,   0xed0,   0xf20,
    0x1040,  0x1090,  0x17e0,  0x1810,  0x1946,  0x19d0,  0x1a80,  0x1a90,
    0x1b50,  0x1bb0,  0x1c40,  0x1c50,  0xa620,  0xa8d0,  0xa900,  0xa9d0,
    0xa9f0,  0xaa50,  0xabf0,  0xff10,  0x104a0, 0x10d30, 0x10d40, 0x11066,
    0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650, 0x116c0,
    0x116d0, 0x116da, 0x11730, 0x118e0, 0x11950, 0x11bf0, 0x11c50, 0x11d50,
    0x11da0, 0x11de0, 0x11f50, 0x16130, 0x16a60, 0x16ac0, 0x16b50, 0x16d70,
    0x1ccf0, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0,
    0x1e4f0, 0x1e5f1, 0x1e950, 0x1fbf0,
};
pub fn decimalDigit(cp: u21) ?u8 {
    var lo: usize = 0;
    var hi: usize = decimal_zeroes.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const zero = decimal_zeroes[mid];
        if (cp < zero) hi = mid else if (cp >= zero + 10) lo = mid + 1 else return @intCast(cp - zero);
    }
    return null;
}

fn frenchGroups(bytes: []u8) void {
    // Only a complete group of three can follow a grouping space.
    var digits: usize = 0;
    for (bytes, 0..) |c, i| {
        if (std.ascii.isDigit(c)) {
            digits += 1;
            continue;
        }
        if (c == ' ' and digits > 0 and digits <= 3 and bytes.len - i >= 4 and
            std.ascii.isDigit(bytes[i + 1]) and std.ascii.isDigit(bytes[i + 2]) and std.ascii.isDigit(bytes[i + 3]) and
            (bytes.len == i + 4 or !std.ascii.isDigit(bytes[i + 4]))) bytes[i] = '.';
        digits = 0;
    }
}

fn foldInput(a: std.mem.Allocator, text: []const u8, lang: []const u8, strip: bool, opts: Options) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    const turkish = std.mem.eql(u8, lang, "tr") or std.mem.eql(u8, lang, "az");
    const french = std.mem.eql(u8, lang, "fr");
    const view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
    var it = view.iterator();
    while (it.nextCodepoint()) |scalar| {
        const cp = if (scalar >= 0xff01 and scalar <= 0xff5e) scalar - 0xfee0 else if (scalar == 0x66a) @as(u21, '%') else scalar;
        if (scalar == '≠' and std.mem.eql(u8, lang, "en")) {
            try out.appendSlice(a, " does not equal ");
            continue;
        }
        if (std.mem.eql(u8, lang, "ja") and scalar >= 0xff61 and scalar <= 0xff9f) {
            const kana = [_]u21{ '。', '「', '」', '、', '・', 'ヲ', 'ァ', 'ィ', 'ゥ', 'ェ', 'ォ', 'ャ', 'ュ', 'ョ', 'ッ', 'ー', 'ア', 'イ', 'ウ', 'エ', 'オ', 'カ', 'キ', 'ク', 'ケ', 'コ', 'サ', 'シ', 'ス', 'セ', 'ソ', 'タ', 'チ', 'ツ', 'テ', 'ト', 'ナ', 'ニ', 'ヌ', 'ネ', 'ノ', 'ハ', 'ヒ', 'フ', 'ヘ', 'ホ', 'マ', 'ミ', 'ム', 'メ', 'モ', 'ヤ', 'ユ', 'ヨ', 'ラ', 'リ', 'ル', 'レ', 'ロ', 'ワ', 'ン', '゙', '゚' };
            var buf: [4]u8 = undefined;
            const size = try std.unicode.utf8Encode(kana[scalar - 0xff61], &buf);
            try out.appendSlice(a, buf[0..size]);
            continue;
        }
        if (scalar == 0x200b and std.mem.eql(u8, lang, "th")) {
            if (opts.count_cer_spaces orelse false) try out.append(a, ' ');
            continue;
        }
        if (opts.contextual and (scalar == '½' or scalar == '¼' or scalar == '¾' or scalar == '⅓' or scalar == '⅔' or scalar == '⅛' or scalar == '⅜' or scalar == '⅝' or scalar == '⅞')) {
            try out.appendSlice(a, switch (scalar) {
                '½' => " 1/2 ",
                '¼' => " 1/4 ",
                '¾' => " 3/4 ",
                '⅔' => " 2/3 ",
                '⅛' => " 1/8 ",
                '⅜' => " 3/8 ",
                '⅝' => " 5/8 ",
                '⅞' => " 7/8 ",
                else => " 1/3 ",
            });
            continue;
        }
        if (opts.ignore_sound_tags and (cp == '[' or cp == '(' or cp == '<')) {
            const close: []const u8 = switch (scalar) {
                '［' => "］",
                '（' => "）",
                '[' => "]",
                '<' => ">",
                else => ")",
            };
            const before = it.i;
            const rest = text[it.i..@min(text.len, it.i + 128)];
            if (std.mem.indexOf(u8, rest, close)) |end| {
                var tagbuf: [128]u8 = undefined;
                var w: usize = 0;
                var p: usize = 0;
                while (p < end) {
                    const len = try std.unicode.utf8ByteSequenceLength(rest[p]);
                    if (unicode.isWhitespace(try std.unicode.utf8Decode(rest[p..][0..len]))) {
                        tagbuf[w] = ' ';
                        w += 1;
                    } else {
                        @memcpy(tagbuf[w..][0..len], rest[p..][0..len]);
                        w += len;
                    }
                    p += len;
                }
                for (opts.sound_tags) |tag| {
                    var parts = std.mem.tokenizeAny(u8, std.mem.trimStart(u8, tagbuf[0..w], "/"), " \t\r\n");
                    var names = std.mem.tokenizeAny(u8, tag, " \t\r\n");
                    while (names.next()) |word| {
                        if (!std.ascii.eqlIgnoreCase(word, parts.next() orelse break)) break;
                    } else if (parts.next() == null) {
                        it.i += end + close.len;
                        try out.append(a, ' ');
                        break;
                    }
                }
                if (before != it.i) continue;
            }
        }
        if ((opts.join_initials or opts.contextual) and scalar < 128 and (it.i == 1 or !std.ascii.isAlphanumeric(text[it.i - 2]))) {
            const at = it.i - 1;
            for ([_][]const u8{ "a.m.", "p.m.", "e.g.", "i.e." }) |abbr| {
                if (std.ascii.startsWithIgnoreCase(text[at..], abbr) and (at + 4 == text.len or !std.ascii.isAlphanumeric(text[at + 4]))) {
                    try out.appendSlice(a, &.{ abbr[0], abbr[2] });
                    it.i = at + 4;
                    break;
                }
            }
            if (it.i == at + 4) continue;
        }
        if (opts.join_initials and scalar < 128 and std.ascii.isAlphabetic(@intCast(scalar)) and (it.i == 1 or !std.ascii.isAlphanumeric(text[it.i - 2]))) {
            var pos = it.i - 1;
            const base = out.items.len;
            while (pos < text.len and std.ascii.isAlphabetic(text[pos])) {
                if (pos + 1 < text.len and std.ascii.isAlphanumeric(text[pos + 1])) break;
                try out.append(a, text[pos]);
                pos += 1;
                if (pos == text.len or text[pos] != '.') break;
                pos += 1;
                if (pos + 2 < text.len and text[pos] == ' ' and std.ascii.isAlphabetic(text[pos + 1]) and text[pos + 2] == '.') pos += 1;
            }
            if (out.items.len >= base + 2 and out.items.len <= base + 12 and (pos == text.len or !std.ascii.isAlphabetic(text[pos]))) {
                it.i = pos;
                continue;
            }
            out.items.len = base;
        }
        if ((cp == 0x66b or cp == 0x66c) and out.items.len > 0 and std.ascii.isDigit(out.items[out.items.len - 1]) and it.i < text.len) {
            const length = try std.unicode.utf8ByteSequenceLength(text[it.i]);
            if (decimalDigit(try std.unicode.utf8Decode(text[it.i..][0..length])) != null) {
                try out.append(a, if (cp == 0x66b) '.' else ',');
                continue;
            }
        }
        if (turkish and (cp == 'I' or cp == 'İ')) {
            if (cp == 'I' and std.mem.startsWith(u8, text[it.i..], "\u{307}")) {
                it.i += 2;
                try out.append(a, 'i');
            } else try out.appendSlice(a, if (cp == 'I') "ı" else "i");
            continue;
        }
        if (french and (cp == 0x202f or cp == 0xa0)) {
            try out.append(a, ' ');
            continue;
        }
        if (cp < 128) {
            try out.append(a, @intCast(cp));
            continue;
        }
        if (decimalDigit(cp)) |digit| {
            try out.append(a, '0' + digit);
        } else {
            var buf: [4]u8 = undefined;
            const len = try std.unicode.utf8Encode(cp, &buf);
            try out.appendSlice(a, buf[0..len]);
        }
    }
    if (french) frenchGroups(out.items);
    return @import("casefold.zig").normalize(a, out.items, strip);
}

// Consume an entire literal. Invalid groupings retain their separators,
// so they cannot accidentally compare equal to a different valid number.
pub fn numberLiteral(a: std.mem.Allocator, out: *std.ArrayList(u8), raw: []const u8, comma: bool, indian: bool) !usize {
    const decimal: u8 = if (comma) ',' else '.';
    var i: usize = 0;
    var grouped = false;
    var interior: ?usize = null;
    var fraction = false;
    var valid = true;
    var digits: usize = 0;
    while (i < raw.len) : (i += 1) {
        const c = raw[i];
        if (std.ascii.isDigit(c)) {
            digits += 1;
            continue;
        }
        if ((c != ',' and c != '.') or i + 1 == raw.len or !std.ascii.isDigit(raw[i + 1])) break;
        if (fraction or (grouped and digits != 3 and !(indian and c == ',' and digits == 2))) valid = false;
        if (c == decimal) fraction = true else {
            if (digits > 3) valid = false;
            if (grouped) {
                if (interior) |n| if (n != digits) {
                    valid = false;
                };
                interior = digits;
            }
            grouped = true;
        }
        digits = 0;
    }
    if (grouped and !fraction and digits != 3) valid = false;
    const start = out.items.len;
    if (!valid) try out.appendSlice(a, raw[0..i]) else for (raw[0..i]) |c| {
        if (std.ascii.isDigit(c)) try out.append(a, c) else if (c == decimal) try out.append(a, '.');
    }
    if (valid and fraction) trimFraction(out, start);
    return i;
}
fn trimFraction(out: *std.ArrayList(u8), start: usize) void {
    if (std.mem.indexOfScalar(u8, out.items[start..], '.') == null) return;
    while (out.items.len > start and out.items[out.items.len - 1] == '0') out.items.len -= 1;
    if (out.items.len > start and out.items[out.items.len - 1] == '.') out.items.len -= 1;
}
const calendar = [_][]const u8{ "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december" };
pub fn normalizeWithOptions(allocator: std.mem.Allocator, input: []const u8, opts: Options) ![]u8 {
    const lang = opts.code() orelse "en";
    if (opts.profile != .standard) {
        const phrase = try @import("eval_profiles.zig").prepare(allocator, input, lang, opts.profile);
        if (opts.profile == .technical) return phrase;
        defer allocator.free(phrase);
        var policy = opts;
        policy.profile = .standard;
        policy.contextual = true;
        return normalizeWithOptions(allocator, phrase, policy);
    }
    const english = std.mem.eql(u8, lang, "en");
    const comma_decimal = for ([_][]const u8{ "de", "fr", "es", "pt", "it", "nl", "ru", "pl", "tr", "sv", "da", "no", "fi" }) |code_| {
        if (std.mem.eql(u8, lang, code_)) break true;
    } else false;
    const expanded = if (opts.contextual or opts.join_initials) try @import("eval_context.zig").expand(allocator, input, lang, opts) else null;
    defer if (expanded) |buf| allocator.free(buf);
    const raw = try foldInput(allocator, expanded orelse input, lang, opts.stripAccents(), opts);
    defer allocator.free(raw);
    if (philippine.variety(opts.language)) |variety| return philippine.normalize(allocator, raw, variety, opts);
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(allocator);

    var i: usize = 0;
    while (i < raw.len) {
        const boundary = i == 0 or std.mem.endsWith(u8, raw[0..i], "–") or std.mem.indexOfScalar(u8, " \t(+-", raw[i - 1]) != null;
        if (english and opts.contextual and boundary and std.ascii.isDigit(raw[i])) {
            var end = i;
            while (end < raw.len and std.ascii.isDigit(raw[end])) end += 1;
            if (end - i == 4 and i + 10 <= raw.len and raw[i + 4] == '-' and raw[i + 7] == '-' and (i + 10 == raw.len or !std.ascii.isDigit(raw[i + 10]))) {
                const m = std.fmt.parseInt(usize, raw[i + 5 .. i + 7], 10) catch 0;
                const d = std.fmt.parseInt(usize, raw[i + 8 .. i + 10], 10) catch 0;
                if (m >= 1 and m <= 12 and d > 0 and d <= 31) {
                    try clean.print(allocator, "{s} {d} {s} ", .{ calendar[m - 1], d, raw[i..end] });
                    i += 10;
                    continue;
                }
            }
            if (end < raw.len and (raw[end] == ':' or raw[end] == '/') and end + 1 < raw.len and std.ascii.isDigit(raw[end + 1])) {
                const sep = raw[end];
                var j = end + 1;
                while (j < raw.len and std.ascii.isDigit(raw[j])) j += 1;
                if (j + 1 < raw.len and raw[j] == sep and std.ascii.isDigit(raw[j + 1])) {
                    j += 1;
                    while (j < raw.len and std.ascii.isDigit(raw[j])) j += 1;
                }
                try clean.appendSlice(allocator, raw[i..j]);
                try clean.append(allocator, ' ');
                i = j;
                continue;
            }
        }
        if (raw[i] == (if (comma_decimal) @as(u8, ',') else '.') and i + 1 < raw.len and std.ascii.isDigit(raw[i + 1]) and (i == 0 or (!std.ascii.isAlphanumeric(raw[i - 1]) and raw[i - 1] != '.'))) {
            try clean.append(allocator, '0');
            i += try numberLiteral(allocator, &clean, raw[i..], comma_decimal, false);
            continue;
        }
        if (std.ascii.isDigit(raw[i])) {
            if (opts.contextual and english and boundary) if (try scientific(allocator, &clean, raw[i..])) |n| {
                i += n;
                continue;
            };
            i += try numberLiteral(allocator, &clean, raw[i..], comma_decimal, std.mem.eql(u8, lang, "hi") or std.ascii.eqlIgnoreCase(opts.language orelse "", "en-IN") or std.ascii.eqlIgnoreCase(opts.language orelse "", "en_IN"));
            if (english and opts.contextual) {
                for ([_][]const u8{ "k", "hz", "khz", "mhz", "ms", "fps", "db", "ml", "bp", "min", "h", "°", "km/h", "km", "mph", "kg", "ft", "m", "°c", "°f", "am", "pm", "lbs", "cm", "m/s" }) |unit| {
                    if (std.mem.startsWith(u8, raw[i..], unit) and (i + unit.len == raw.len or !std.ascii.isAlphabetic(raw[i + unit.len]))) {
                        try clean.append(allocator, ' ');
                        break;
                    }
                }
            }
            continue;
        }
        const len = std.unicode.utf8ByteSequenceLength(raw[i]) catch {
            i += 1;
            continue;
        };
        if (i + len > raw.len) break;
        const cp = std.unicode.utf8Decode(raw[i .. i + len]) catch {
            i += 1;
            continue;
        };
        i += len;

        if (english) {
            const prev = if (i > len) raw[i - len - 1] else @as(u8, ' ');
            const next = if (i < raw.len) raw[i] else @as(u8, ' ');
            const symbolic: ?[]const u8 = switch (cp) {
                '<' => " less than ",
                '>' => " greater than ",
                '=' => " equals ",
                '≠' => " does not equal ",
                '‰' => " per mille ",
                '^' => " to the power of ",
                '*' => if (std.ascii.isDigit(next) or std.ascii.isDigit(prev)) " star " else null,
                '#' => if (std.ascii.isDigit(prev)) " hash " else if (std.ascii.isDigit(next)) " number " else null,
                '№' => " number ",
                '-' => if (std.ascii.isAlphabetic(prev) and (i == len + 1 or !std.ascii.isAlphabetic(raw[i - len - 2])) and std.ascii.isWhitespace(next)) " minus " else null,
                '_' => if (std.ascii.isAlphanumeric(prev) and std.ascii.isAlphanumeric(next)) " underscore " else null,
                '/', '\\' => if (std.ascii.isAlphabetic(next) and !(opts.contextual and (std.mem.endsWith(u8, raw[0..i], "km/") or std.mem.endsWith(u8, raw[0..i], "m/")))) " slash " else if (prev == 'f' and std.ascii.isDigit(next)) " stop " else null,
                else => null,
            };
            if (symbolic) |v| {
                try clean.appendSlice(allocator, v);
                continue;
            }
        }
        if (english and opts.contextual) {
            if (cp == '/' and i >= 2 and raw[i - 2] == 'm' and i < raw.len and raw[i] == 's') {
                try clean.append(allocator, '/');
                continue;
            }
            if ((cp == '\'' or cp == '"') and i >= 2 and std.ascii.isDigit(raw[i - 2]) and (i == raw.len or raw[i] == ' ')) {
                if (cp == '\'' and std.mem.indexOfScalar(u8, raw[i..], '"') != null) {
                    try clean.appendSlice(allocator, " feet ");
                    continue;
                }
                if (cp == '"' and std.mem.indexOfScalar(u8, raw[0..i], '\'') != null) {
                    try clean.appendSlice(allocator, " inches ");
                    continue;
                }
            }
        }
        if (english and opts.contextual and cp == '/' and i >= 3 and std.mem.eql(u8, raw[i - 3 .. i], "km/") and i < raw.len and raw[i] == 'h') {
            try clean.append(allocator, '/');
            continue;
        }
        if (english and (cp == '-' or cp == '–' or cp == '−' or cp == '+')) {
            const right = std.mem.trimStart(u8, raw[i..], " \t");
            const left = std.mem.trimEnd(u8, raw[0 .. i - len], " \t");
            if (right.len != 0 and (std.ascii.isDigit(right[0]) or (right.len > 1 and right[0] == '.' and std.ascii.isDigit(right[1])))) {
                const binary = left.len != 0 and std.ascii.isDigit(left[left.len - 1]);
                if (opts.contextual and binary and (cp == '–' or (cp == '-' and i > len and raw[i - len - 1] != ' ' and raw[i] != ' '))) try clean.appendSlice(allocator, " to ") else try clean.appendSlice(allocator, if (cp == '+') " plus " else " minus ");
                continue;
            }
            if (cp == '+' and opts.contextual and i > len and std.ascii.isDigit(raw[i - len - 1])) {
                try clean.appendSlice(allocator, " plus ");
                continue;
            }
        }
        if (english and opts.contextual and cp == '#' and i >= 2 and std.ascii.isAlphabetic(raw[i - 2])) {
            try clean.append(allocator, '#');
            continue;
        }
        if (english and (cp == '&' or cp == '+')) {
            const left = std.mem.trimEnd(u8, raw[0 .. i - len], " \t");
            const right = std.mem.trimStart(u8, raw[i..], " \t");
            if (left.len > 0 and right.len > 0 and ((cp == '&' and std.ascii.isAlphabetic(left[left.len - 1]) and std.ascii.isAlphabetic(right[0])) or
                (cp == '+' and std.ascii.isDigit(left[left.len - 1]) and std.ascii.isDigit(right[0]))))
            {
                try clean.appendSlice(allocator, if (cp == '&') " and " else " plus ");
                continue;
            }
            if (cp == '+' and opts.contextual and i > 1 and (std.ascii.isAlphanumeric(raw[i - 2]) or raw[i - 2] == '+')) {
                try clean.append(allocator, '+');
                continue;
            }
        }
        const after_sign = if (cp == '-' or cp == 0x2212 or cp == '+') std.mem.trimStart(u8, raw[i..], " \t") else "";
        if (english and (cp == '-' or cp == 0x2212 or cp == '+') and (std.mem.startsWith(u8, after_sign, "$") or std.mem.startsWith(u8, after_sign, "£") or std.mem.startsWith(u8, after_sign, "€"))) {
            try clean.appendSlice(allocator, if (cp == '+') " plus " else " minus ");
            continue;
        }
        if (english and (cp == '$' or cp == '£' or cp == '€')) {
            var next = i;
            while (next < raw.len and raw[next] == ' ') next += 1;
            if (next < raw.len and (raw[next] == '-' or raw[next] == '+')) {
                try clean.appendSlice(allocator, if (raw[next] == '+') " plus " else " minus ");
                next += 1;
                while (next < raw.len and raw[next] == ' ') next += 1;
            }
            if (next < raw.len and std.ascii.isDigit(raw[next])) i = next;
        }
        if (english and cp == '¢' and i > len and std.ascii.isDigit(raw[i - len - 1])) {
            try clean.appendSlice(allocator, " cents ");
            continue;
        }
        // Keep apostrophe temporarily for contraction expansion
        if (cp == '\'' or cp == 0x2019) {
            try clean.append(allocator, '\'');
            continue;
        }
        // A signed or fractional literal must stay distinct from a sequence
        // of unsigned integers. Hyphens inside ordinary words remain separators.
        if (i < raw.len and std.ascii.isDigit(raw[i])) {
            const prev = if (i > len) raw[i - len - 1] else @as(u8, ' ');
            if (cp == '+' and std.ascii.isDigit(prev)) {
                try clean.appendSlice(allocator, if (english) " plus " else " + ");
                continue;
            }
            if ((cp == '-' or cp == '+' or cp == 0x2212) and !std.ascii.isAlphanumeric(prev)) {
                if (english) {
                    try clean.appendSlice(allocator, if (cp == '+') " plus " else " minus ");
                } else try clean.append(allocator, if (cp == 0x2212) '-' else @intCast(cp));
                continue;
            }
        }
        // Keep currency/percent symbols attached so Pass 1 normalizes `$25` <-> `twenty five dollars`, `50%` <-> `fifty percent`
        if (cp == '$' or cp == '%') {
            try clean.append(allocator, @intCast(cp));
            continue;
        }
        if (cp == 0x20AC) { // €
            try clean.appendSlice(allocator, "€");
            continue;
        }
        if (cp == 0x00A3) { // £
            try clean.appendSlice(allocator, "£");
            continue;
        }
        if (unicode.isPunctuation(cp) or unicode.isWhitespace(cp)) {
            try clean.append(allocator, ' ');
            continue;
        }
        try clean.appendSlice(allocator, raw[i - len .. i]);
    }

    // Pass 1: expand contractions / UK->US / fillers / currency & percent symbols into a flat token list
    var toks: std.ArrayList([]const u8) = .empty;
    defer toks.deinit(allocator);
    var it = std.mem.tokenizeScalar(u8, clean.items, ' ');
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, "'");
        if (tok.len == 0) continue;
        if (!english) {
            const mapped = if (opts.locale_token) |func| func(lang, tok) orelse tok else tok;
            try toks.append(allocator, mapped);
            continue;
        }
        if (isFiller(tok)) continue;
        if (opts.contextual and oneOf(tok, &.{"point"}) and toks.items.len > 0 and oneOf(toks.items[toks.items.len - 1], &.{ "negative", "minus", "plus", "positive" })) try toks.append(allocator, "0");
        if (std.mem.eql(u8, tok, "per") and std.mem.eql(u8, it.peek() orelse "", "cent")) {
            _ = it.next();
            try toks.append(allocator, "%");
            continue;
        }
        var codeUnit: ?[]const u8 = null;
        if (opts.contextual) {
            const nextWord = it.peek() orelse "";
            if (oneOf(tok, &.{ "rd", "mt", "vs", "prof", "dept" }) and (!oneOf(tok, &.{"mt"}) or nextWord.len > 0)) {
                try toks.append(allocator, switch (tok[0]) {
                    'r' => "road",
                    'm' => "mount",
                    'v' => "versus",
                    'p' => "professor",
                    else => "department",
                });
                continue;
            }
            if (oneOf(tok, &.{ "apt", "jr" })) {
                try toks.append(allocator, if (tok[0] == 'a') "apartment" else "junior");
                continue;
            }
            if (oneOf(tok, &.{ "i'd", "we'd", "they'd", "he'd", "she'd", "you'd", "she's", "he's" }) and nextWord.len != 0) {
                const participle = (tok[tok.len - 1] == 'd' and oneOf(nextWord, &.{"better"})) or oneOf(nextWord, &.{ "gone", "been", "seen", "done", "eaten", "taken", "left", "written", "had", "said" }) or std.mem.endsWith(u8, nextWord, "ed");
                if (participle or (tok[tok.len - 1] == 'd' and oneOf(nextWord, &.{ "go", "like", "prefer", "want", "rather", "have", "say", "do", "love" }))) {
                    try toks.appendSlice(allocator, &.{ tok[0 .. tok.len - 2], if (!participle) "would" else if (tok[tok.len - 1] == 's') "has" else "had" });
                    continue;
                }
            }
            if (oneOf(tok, &.{ "cad", "aud" }) and nextWord.len > 0 and std.ascii.isDigit(nextWord[0])) {
                try toks.appendSlice(allocator, &.{ it.next().?, if (tok[0] == 'c') "canadian" else "australian", "dollars" });
                continue;
            }
            if (std.mem.eql(u8, tok, "st")) {
                try toks.append(allocator, if (it.peek() != null and (toks.items.len == 0 or oneOf(toks.items[toks.items.len - 1], &.{ "in", "near", "at", "to", "from" }))) "saint" else "street");
                continue;
            }
            if (std.mem.eql(u8, tok, "dr") and it.peek() == null and toks.items.len > 0) {
                try toks.append(allocator, "drive");
                continue;
            }
            if (oneOf(tok, &.{ "usd", "jpy", "inr", "gbp", "eur" })) {
                const major: []const u8 = switch (tok[0]) {
                    'u' => "dollars",
                    'j' => "yen",
                    'i' => "rupees",
                    'g' => "pounds",
                    else => "euros",
                };
                if (it.peek() != null and std.ascii.isDigit(it.peek().?[0])) {
                    codeUnit = major;
                }
                if (codeUnit == null and toks.items.len != 0 and std.ascii.isDigit(toks.items[toks.items.len - 1][0])) {
                    try toks.append(allocator, major);
                    continue;
                }
            }
        }
        if (opts.contextual and it.peek() != null and std.ascii.isAlphabetic(it.peek().?[0])) {
            if (std.mem.eql(u8, tok, "dr") and !oneOf(it.peek().?, &.{ "near", "at", "on", "in", "by", "and", "is", "from" }) and (toks.items.len == 0 or !std.ascii.isDigit(toks.items[toks.items.len - 1][0]))) {
                try toks.append(allocator, "doctor");
                continue;
            }
            if (std.mem.eql(u8, tok, "mr")) {
                try toks.append(allocator, "mister");
                continue;
            }
        }
        if (std.mem.eql(u8, tok, "penny") and toks.items.len > 0 and std.mem.eql(u8, toks.items[toks.items.len - 1], "a")) {
            toks.items[toks.items.len - 1] = "one";
            try toks.append(allocator, "pence");
            continue;
        }
        if (toks.items.len != 0) {
            const prev = toks.items[toks.items.len - 1];
            if (std.ascii.isDigit(prev[0]) or lookupNumberWord(prev) != null) {
                if (std.mem.eql(u8, tok, "penny") or std.mem.eql(u8, tok, "cent")) {
                    try toks.append(allocator, if (tok[0] == 'p') "pence" else "cents");
                    continue;
                }
                if (std.mem.eql(u8, tok, "dollar")) {
                    try toks.append(allocator, "dollars");
                    continue;
                }
                if (std.mem.eql(u8, tok, "euro")) {
                    try toks.append(allocator, "euros");
                    continue;
                }
                if (std.mem.eql(u8, tok, "pound")) {
                    try toks.append(allocator, "pounds");
                    continue;
                }
            }
        }
        const suffix = std.ascii.isDigit(tok[0]) and std.mem.indexOfScalar(u8, tok, '.') != null and oneOf(it.peek() orelse "", &.{ "dollar", "dollars", "pound", "pounds", "euro", "euros" });
        const unit: ?[]const u8 = if (codeUnit != null) codeUnit else if (suffix) switch (it.next().?[0]) {
            'p' => "pounds",
            'd' => "dollars",
            else => "euros",
        } else if (tok[0] == '$') "dollars" else if (std.mem.startsWith(u8, tok, "€")) "euros" else if (std.mem.startsWith(u8, tok, "£")) "pounds" else null;
        if (unit) |major| {
            var amount = if (codeUnit != null) it.next().? else if (suffix) tok else tok[try std.unicode.utf8ByteSequenceLength(tok[0])..];
            while (amount.len > 1 and amount[0] == '0' and std.ascii.isDigit(amount[1])) amount = amount[1..];
            if (amount.len != 0 and std.ascii.isDigit(amount[0])) {
                if (opts.contextual and oneOf(it.peek() orelse "", &.{ "m", "bn", "k" })) {
                    try toks.appendSlice(allocator, &.{ amount, switch (it.next().?[0]) {
                        'm' => "million",
                        'k' => "thousand",
                        else => "billion",
                    }, major });
                    continue;
                }
                if (it.peek()) |next| {
                    if (lookupNumberWord(next)) |nw| if (nw.kind == .scale) {
                        try toks.appendSlice(allocator, &.{ amount, it.next().?, major });
                        continue;
                    };
                }
                if (std.mem.indexOfScalar(u8, amount, '.')) |dot| {
                    const fraction = amount[dot + 1 ..];
                    if (fraction.len >= 1 and fraction.len <= 2 and std.mem.indexOfNone(u8, fraction, "0123456789") == null) {
                        const cents = if (fraction.len == 1) ([_][]const u8{ "00", "10", "20", "30", "40", "50", "60", "70", "80", "90" })[fraction[0] - '0'] else fraction;
                        const minor = std.mem.trimStart(u8, cents, "0");
                        if (minor.len == 0 or std.mem.trimStart(u8, amount[0..dot], "0").len != 0) try toks.appendSlice(allocator, &.{ amount[0..dot], major });
                        if (minor.len > 0) try toks.appendSlice(allocator, &.{ minor, if (major[0] == 'p') "pence" else "cents" });
                        continue;
                    }
                }
                try toks.append(allocator, amount);
                try toks.append(allocator, major);
                continue;
            }
        }
        if (tok.len > 1 and tok[tok.len - 1] == '%' and std.ascii.isDigit(tok[0])) {
            try toks.append(allocator, tok[0 .. tok.len - 1]);
            try toks.append(allocator, "%");
            continue;
        }
        const mapped = mapContractionOrSpelling(tok);
        var sub_it = std.mem.tokenizeScalar(u8, mapped, ' ');
        while (sub_it.next()) |st| try toks.append(allocator, st);
    }

    if (!english) {
        if (opts.contextual) return @import("eval_context.zig").localized(allocator, lang, toks.items);
        return std.mem.join(allocator, " ", toks.items);
    }
    return composeTokens(allocator, toks.items, opts.contextual);
}

/// Join normalized tokens, composing English number words, signs and decimals.
pub fn composeTokens(allocator: std.mem.Allocator, toks: []const []const u8, contextual: bool) ![]u8 {
    // Pass 2: compose multi-word English numbers & ordinals (`twenty five` -> `25`,
    // `two hundred and thirty four` -> `234`, `three thousand five hundred` -> `3500`, `twenty first` -> `21st`)
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var first = true;
    var ti: usize = 0;
    while (ti < toks.len) {
        const tok = toks[ti];
        if (ti > 0 and ti + 2 < toks.len and std.mem.eql(u8, tok, "and")) {
            const prev = toks[ti - 1];
            const value = parseNumberSpan(toks, ti + 1);
            const unit_index = if (value) |amount| amount.next_idx else ti + 2;
            const unit = if (unit_index < toks.len and (value != null or std.ascii.isDigit(toks[ti + 1][0]))) toks[unit_index] else "";
            if (((std.mem.eql(u8, prev, "dollars") or std.mem.eql(u8, prev, "euros")) and std.mem.eql(u8, unit, "cents")) or
                (std.mem.eql(u8, prev, "pounds") and std.mem.eql(u8, unit, "pence")))
            {
                ti = if (oneOf(toks[ti + 1], &.{ "zero", "0" }) and unit_index == ti + 2) unit_index + 1 else ti + 1;
                continue;
            }
        }
        const rest = toks[ti..];
        if (rest.len >= 5 and oneOf(tok, &.{ "zero", "0" }) and std.mem.eql(u8, rest[2], "and")) {
            const minor = parseNumberSpan(rest, 3);
            const j = if (minor) |m| m.next_idx else 4;
            if (j < rest.len and !oneOf(rest[3], &.{ "zero", "0" }) and (minor != null or std.ascii.isDigit(rest[3][0])) and
                ((oneOf(rest[1], &.{ "dollars", "euros" }) and std.mem.eql(u8, rest[j], "cents")) or (std.mem.eql(u8, rest[1], "pounds") and std.mem.eql(u8, rest[j], "pence"))))
            {
                ti += 3;
                continue;
            }
        }
        if (!first) try out.append(allocator, ' ');
        first = false;
        if (contextual) {
            if (operand(toks, ti)) |num| if (num.next_idx < toks.len and oneOf(toks[num.next_idx], &.{ "lakh", "lakhs", "crore", "crores" })) {
                const scale: u64 = if (toks[num.next_idx][0] == 'l') 100000 else 10000000;
                if (num.value <= std.math.maxInt(u64) / scale) {
                    try out.print(allocator, "{d}", .{num.value * scale});
                    ti = num.next_idx + 1;
                    continue;
                }
            };
            if (try contextualForm(allocator, &out, toks, ti)) |advance| {
                ti += advance;
                continue;
            }
        }
        const sign: ?u8 = if (std.mem.eql(u8, tok, "minus") or std.mem.eql(u8, tok, "negative")) '-' else if (std.mem.eql(u8, tok, "plus") or std.mem.eql(u8, tok, "positive")) '+' else null;
        const start = ti + @as(usize, @intFromBool(sign != null));
        const span = if (start < toks.len) parseNumberSpan(toks, start) else null;
        const literal = start < toks.len and std.ascii.isDigit(toks[start][0]);
        if (span == null and !literal) {
            try out.appendSlice(allocator, tok);
            ti += 1;
            continue;
        }
        if (sign) |c| try out.append(allocator, c);
        const number_start = out.items.len;
        if (span) |num| {
            var buf: [32]u8 = undefined;
            const digits = try std.fmt.bufPrint(&buf, "{d}", .{num.value});
            try out.appendSlice(allocator, digits);
            ti = num.next_idx;
            if (num.ordinal) {
                try out.appendSlice(allocator, ordinalSuffix(num.value));
                continue;
            }
        } else {
            try out.appendSlice(allocator, toks[start]);
            ti = start + 1;
        }
        // Keep each spoken decimal digit, including leading zeroes.
        if (ti + 1 < toks.len and std.mem.eql(u8, toks[ti], "point")) {
            var end = ti + 1;
            if (contextual) if (parseNumberSpan(toks, end)) |group| {
                if (!group.ordinal and group.value >= 10 and group.value <= 99) {
                    try out.print(allocator, ".{d}", .{group.value});
                    end = group.next_idx;
                }
            };
            while (end < toks.len) : (end += 1) {
                const digit = toks[end];
                const value: u8 = if (digit.len == 1 and std.ascii.isDigit(digit[0])) digit[0] else if (std.mem.eql(u8, digit, "oh")) '0' else blk: {
                    const nw = lookupNumberWord(digit) orelse break;
                    if (nw.kind != .unit) break;
                    break :blk @as(u8, @intCast(nw.val)) + '0';
                };
                if (end == ti + 1) try out.append(allocator, '.');
                try out.append(allocator, value);
            }
            if (end > ti + 1) {
                ti = end;
                trimFraction(&out, number_start);
                if (ti < toks.len) {
                    const pair = [_][]const u8{ out.items[number_start..], toks[ti] };
                    if (parseNumberSpan(&pair, 0)) |scaled| {
                        out.items.len = number_start;
                        try out.print(allocator, "{d}", .{scaled.value});
                        ti += 1;
                    }
                }
            }
        }
    }
    return out.toOwnedSlice(allocator);
}

fn oneOf(tok: []const u8, choices: []const []const u8) bool {
    for (choices) |word| if (std.mem.eql(u8, tok, word)) return true;
    return false;
}
const Fraction = struct { suffix: []const u8, n: usize };
fn fractionOf(tokens: []const []const u8) ?Fraction {
    if (tokens.len == 0) return null;
    const t = tokens[0];
    if (tokens.len >= 2 and oneOf(t, &.{ "one", "a" })) {
        for ([_][]const u8{ "fifth", "sixth", "seventh", "ninth", "tenth" }, [_][]const u8{ "1/5", "1/6", "1/7", "1/9", "1/10" }) |ordinal, value| if (std.mem.eql(u8, tokens[1], ordinal) and (tokens.len == 2 or !oneOf(tokens[2], &.{ "place", "round", "position" }))) return .{ .suffix = value, .n = 2 };
    }
    if (oneOf(t, &.{ "1/8", "3/8", "5/8", "7/8" })) return .{ .suffix = t, .n = 1 };
    if (tokens.len > 1 and oneOf(tokens[1], &.{ "eighth", "eighths" })) {
        for ([_][]const u8{ "one", "three", "five", "seven" }, [_][]const u8{ "1/8", "3/8", "5/8", "7/8" }) |word, value| if (std.mem.eql(u8, t, word)) return .{ .suffix = value, .n = 2 };
    }
    if (oneOf(t, &.{ "1/3", "2/3" })) return .{ .suffix = t, .n = 1 };
    if (oneOf(t, &.{ "1/2", "half" })) return .{ .suffix = ".5", .n = 1 };
    if (oneOf(t, &.{ "1/4", "quarter" })) return .{ .suffix = ".25", .n = 1 };
    if (oneOf(t, &.{"3/4"})) return .{ .suffix = ".75", .n = 1 };
    if (tokens.len < 2 or (tokens.len > 2 and oneOf(tokens[2], &.{ "place", "places", "position", "prize", "round" }))) return null;
    if (oneOf(t, &.{ "one", "a" })) {
        if (oneOf(tokens[1], &.{ "half", "quarter", "fourth", "third" })) return .{ .suffix = switch (tokens[1][0]) {
            'h' => ".5",
            't' => "1/3",
            else => ".25",
        }, .n = 2 };
    }
    if (oneOf(t, &.{"three"}) and oneOf(tokens[1], &.{ "quarters", "fourths" })) return .{ .suffix = ".75", .n = 2 };
    if (oneOf(t, &.{"two"}) and oneOf(tokens[1], &.{"thirds"})) return .{ .suffix = "2/3", .n = 2 };
    return null;
}
fn clockValue(a: std.mem.Allocator, out: *std.ArrayList(u8), hour: u64, minute: u64) !void {
    try out.print(a, "{d}:{d:0>2}", .{ hour, minute });
}
fn clockHour(h: u64, meridiem: []const u8) u64 {
    if (h == 0 or h > 12) return h;
    if (std.mem.eql(u8, meridiem, "pm")) return h % 12 + 12;
    if (std.mem.eql(u8, meridiem, "am")) return h % 12;
    return h;
}
fn operand(words: []const []const u8, i: usize) ?NumberSpan {
    if (i >= words.len) return null;
    return parseNumberSpan(words, i) orelse .{ .value = std.fmt.parseInt(u64, words[i], 10) catch return null, .ordinal = false, .next_idx = i + 1 };
}
fn contextualForm(a: std.mem.Allocator, out: *std.ArrayList(u8), words: []const []const u8, i: usize) !?usize {
    const rest = words[i..];
    if (rest.len >= 3 and oneOf(rest[1], &.{"hundred"}) and oneOf(rest[2], &.{"hours"})) {
        const h = std.fmt.parseInt(u8, rest[0], 10) catch 255;
        if (h <= 23) {
            try clockValue(a, out, h, 0);
            return 3;
        }
    }
    const prev = if (i == 0) "" else words[i - 1];
    const following = if (rest.len > 1) rest[1] else "";
    if (oneOf(rest[0], &.{"sq"}) and oneOf(following, &.{ "ft", "m" })) {
        try out.appendSlice(a, if (following[0] == 'f') "square feet" else "square meters");
        return 2;
    }
    if (oneOf(rest[0], &.{ "a", "one" }) and oneOf(following, &.{"dozen"})) {
        try out.appendSlice(a, "12");
        return 2;
    }
    if (rest.len > 1 and oneOf(rest[0], &.{"the"})) if (parseNumberSpan(rest, 1)) |d| {
        if (d.ordinal and d.value <= 31 and d.value > 0 and rest.len > d.next_idx + 1 and oneOf(rest[d.next_idx], &.{"of"}) and oneOf(rest[d.next_idx + 1], &calendar)) {
            try out.print(a, "{s} {d}", .{ rest[d.next_idx + 1], d.value });
            const j = d.next_idx + 2;
            if (j + 1 < rest.len and oneOf(rest[j], &.{ "nineteen", "twenty" })) if (parseNumberSpan(rest, j + 1)) |tail| {
                if (!tail.ordinal and tail.value >= 10 and tail.value <= 99) {
                    try out.print(a, " {d}", .{(smallNumber(rest[j]) orelse unreachable) * 100 + tail.value});
                    return tail.next_idx;
                }
            };
            return j;
        }
    };
    if (rest.len >= 3 and oneOf(rest[0], &.{ "quarter", "half" }) and oneOf(following, &.{"past"}) and oneOf(rest[2], &.{ "midnight", "noon" })) {
        try clockValue(a, out, if (rest[2][0] == 'm') 0 else 12, if (rest[0][0] == 'q') 15 else 30);
        return 3;
    }
    if (rest.len >= 2 and oneOf(following, &.{ "am", "pm" }) and (rest[0].len == 3 or rest[0].len == 4)) {
        const t = std.fmt.parseInt(u16, rest[0], 10) catch 0;
        if (t >= 100 and t / 100 <= 12 and t % 100 < 60) {
            try clockValue(a, out, clockHour(t / 100, following), t % 100);
            return 2;
        }
    }
    if (oneOf(rest[0], &.{"24:00"})) {
        try clockValue(a, out, 0, 0);
        return 1;
    }
    if (rest.len >= 6 and oneOf(following, &.{ "oh", "zero" }) and oneOf(rest[3], &.{"and"}) and oneOf(rest[5], &.{ "seconds", "second" })) {
        const h = smallNumber(rest[0]) orelse 99;
        const m = smallNumber(rest[2]) orelse 99;
        const sec = smallNumber(rest[4]) orelse 99;
        if (h < 24 and m < 10 and sec < 60) {
            try out.print(a, "{d}:{d:0>2}:{d:0>2}", .{ h, m, sec });
            return 6;
        }
    }
    if (rest.len >= 3 and rest[2].len == 4 and std.ascii.isDigit(rest[0][0])) {
        const d = std.fmt.parseInt(u8, rest[0], 10) catch 0;
        if (d > 0 and d <= 31 and std.fmt.parseInt(u16, rest[2], 10) catch 0 > 0) for (calendar) |m| {
            if (std.mem.eql(u8, m, following) or std.mem.eql(u8, m[0..3], following)) {
                try out.print(a, "{s} {d} {s}", .{ m, d, rest[2] });
                return 3;
            }
        };
    }
    if (oneOf(rest[0], &calendar) and rest.len >= 3) if (parseNumberSpan(rest, 1)) |d| {
        if (d.ordinal and d.value > 0 and d.value <= 31) {
            try out.print(a, "{s} {d}", .{ rest[0], d.value });
            const k = d.next_idx;
            if (k + 1 < rest.len and oneOf(rest[k], &.{ "nineteen", "twenty" })) if (parseNumberSpan(rest, k + 1)) |yr| {
                if (yr.value < 100 and !yr.ordinal) {
                    try out.print(a, " {d}", .{(smallNumber(rest[k]) orelse unreachable) * 100 + yr.value});
                    return yr.next_idx;
                }
            };
            return k;
        }
    };
    if (oneOf(prev, &.{ "henry", "elizabeth", "louis", "george", "richard", "charles", "philip", "pope", "edward", "william" })) {
        for ([_][]const u8{ "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx" }, 1..) |roman, n| if (std.mem.eql(u8, rest[0], roman)) {
            try out.print(a, "the {d}{s}", .{ n, ordinalSuffix(n) });
            return 1;
        };
    }
    if (oneOf(rest[0], &.{"x"}) and prev.len != 0 and std.ascii.isDigit(prev[0]) and following.len != 0 and std.ascii.isDigit(following[0])) {
        try out.appendSlice(a, "by");
        return 1;
    }
    if (std.mem.eql(u8, prev, "per") and std.mem.eql(u8, rest[0], "second")) {
        try out.appendSlice(a, "second");
        return 1;
    }
    if (std.mem.indexOfScalar(u8, rest[0], ':')) |colon| {
        if (oneOf(following, &.{"ratio"}) or oneOf(prev, &.{ "ratio", "odds" })) {
            const l = std.fmt.parseInt(u32, rest[0][0..colon], 10) catch return null;
            const r = std.fmt.parseInt(u32, rest[0][colon + 1 ..], 10) catch return null;
            try out.print(a, "{d} to {d}", .{ l, r });
            return 1;
        }
        if (rest[0].len == colon + 3 and colon <= 2) {
            const h = std.fmt.parseInt(u8, rest[0][0..colon], 10) catch return null;
            const min = std.fmt.parseInt(u8, rest[0][colon + 1 ..], 10) catch return null;
            if (h <= 23 and min < 60) {
                const marked = oneOf(following, &.{ "am", "pm" }) and h >= 1 and h <= 12;
                try clockValue(a, out, clockHour(h, following), min);
                return if (marked) 2 else 1;
            }
        }
    }
    if (oneOf(prev, &.{ "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december" })) {
        const day = std.mem.trimEnd(u8, rest[0], "stndrh");
        const span = if (day.len != rest[0].len and day.len > 0 and std.ascii.isDigit(day[0])) NumberSpan{ .value = std.fmt.parseInt(u64, day, 10) catch return null, .next_idx = 1, .ordinal = false } else operand(rest, 0);
        if (span) |s| if (s.value > 0 and s.value <= 31) {
            try out.print(a, "{d}", .{s.value});
            return s.next_idx;
        };
    }
    if (oneOf(prev, &.{ "the", "in" })) for ([_][]const u8{ "twenties", "thirties", "forties", "fifties", "sixties", "seventies", "eighties", "nineties" }, 2..) |d, k| if (std.mem.eql(u8, rest[0], d)) {
        try out.print(a, "{d}s", .{k * 10});
        return 1;
    };
    if (i > 0 and oneOf(prev, &.{ "dollars", "pounds", "euros" }) and oneOf(rest[0], &.{"oh"}) and rest.len > 1) {
        if (operand(rest, 1)) |minor| if (minor.value < 10 and !minor.ordinal) {
            try out.print(a, "{d} {s}", .{ minor.value, if (prev[0] == 'p') "pence" else "cents" });
            return minor.next_idx;
        };
    }
    if (i > 0 and out.items.len >= 2) {
        const prior = out.items[0 .. out.items.len - 1];
        const amount = prior[if (std.mem.lastIndexOfScalar(u8, prior, ' ')) |p| p + 1 else 0..];
        if (amount.len > 0 and std.ascii.isDigit(amount[amount.len - 1]) and std.mem.indexOfNone(u8, amount, "+-.0123456789") == null) {
            if (oneOf(rest[0], &.{"°"}) and oneOf(following, &.{ "c", "f" })) {
                try out.appendSlice(a, if (following[0] == 'c') "degrees celsius" else "degrees fahrenheit");
                return 2;
            }
            if (oneOf(rest[0], &.{ "miles", "mile" }) and rest.len >= 3 and oneOf(following, &.{ "an", "per" }) and oneOf(rest[2], &.{"hour"})) {
                try out.appendSlice(a, "miles per hour");
                return 3;
            }
            const units = [_][2][]const u8{ .{ "hz", "hertz" }, .{ "khz", "kilohertz" }, .{ "mhz", "megahertz" }, .{ "ms", "milliseconds" }, .{ "fps", "frames per second" }, .{ "db", "decibels" }, .{ "ml", "milliliters" }, .{ "bp", "basis points" }, .{ "°", "degrees" }, .{ "h", "hours" }, .{ "min", "minutes" }, .{ "foot", "feet" }, .{ "kilogram", "kilograms" }, .{ "meter", "meters" }, .{ "metre", "meters" }, .{ "degree", "degrees" }, .{ "lbs", "pounds" }, .{ "lb", "pounds" }, .{ "cm", "centimeters" }, .{ "m²", "square meters" }, .{ "m³", "cubic meters" }, .{ "m/s", "meters per second" }, .{ "ft", "feet" }, .{ "kg", "kilograms" }, .{ "m", "meters" }, .{ "mph", "miles per hour" }, .{ "km/h", "kilometers per hour" }, .{ "°c", "degrees celsius" }, .{ "°f", "degrees fahrenheit" } };
            for (units) |unit| if (std.mem.eql(u8, rest[0], unit[0])) {
                try out.appendSlice(a, unit[1]);
                return 1;
            };
            for ([_][]const u8{ "km", "kilometer", "kilometers", "kilometre", "kilometres" }) |unit| if (std.mem.eql(u8, rest[0], unit)) {
                try out.appendSlice(a, "kilometers");
                return 1;
            };
        }
    }
    const neg = oneOf(rest[0], &.{ "minus", "negative" });
    const first: usize = @intFromBool(neg);
    if (first >= rest.len) return null;
    if (oneOf(rest[0], &.{ "noon", "midday", "midnight" })) {
        try clockValue(a, out, if (oneOf(rest[0], &.{"midnight"})) 0 else 12, 0);
        return 1;
    }
    const cue = if (i > 1 and oneOf(prev, &.{"is"})) words[i - 2] else prev;
    const identifier = oneOf(cue, &.{ "room", "code", "zip", "pin", "flight", "phone" });
    if (identifier or (i == 0 and (oneOf(rest[0], &.{ "double", "triple" }) or (rest.len == 3 and oneOf(rest[0], &.{ "nine", "one" }) and oneOf(rest[1], &.{"one"}) and oneOf(rest[2], &.{ "one", "two" }))))) {
        var digits: [20]u8 = undefined;
        var n: usize = 0;
        var j: usize = 0;
        while (j < rest.len) {
            const repeat: usize = if (oneOf(rest[j], &.{"double"})) 2 else if (oneOf(rest[j], &.{"triple"})) 3 else 1;
            const idx = j + @as(usize, @intFromBool(repeat > 1));
            if (idx == rest.len) break;
            const word = rest[idx];
            const num: u64 = if (word.len == 1 and std.ascii.isDigit(word[0])) word[0] - '0' else if (oneOf(word, &.{"oh"})) 0 else blk: {
                const x = lookupNumberWord(word) orelse break;
                if (x.kind != .unit) break;
                break :blk x.val;
            };
            if (n + repeat > digits.len) return null;
            @memset(digits[n .. n + repeat], '0' + @as(u8, @intCast(num)));
            n += repeat;
            j = idx + 1;
        }
        if (n >= 2 and (!oneOf(cue, &.{"phone"}) or (n >= 7 and n <= 15)) and (!oneOf(cue, &.{"zip"}) or n == 5 or n == 9) and (!oneOf(cue, &.{"pin"}) or (n >= 4 and n <= 8))) {
            try out.appendSlice(a, digits[0..n]);
            return j;
        }
    }
    const x = parseNumberSpan(rest, first);
    const whole: ?u64 = if (x) |v| if (v.ordinal) null else v.value else std.fmt.parseInt(u64, rest[first], 10) catch null;
    const j = if (x) |v| v.next_idx else first + 1;
    if (j + 1 < rest.len and whole != null and whole.? < 24 and oneOf(rest[j], &.{"hundred"}) and oneOf(rest[j + 1], &.{"hours"})) {
        try clockValue(a, out, whole.?, 0);
        return j + 2;
    }
    if (j + 1 < rest.len and whole != null and whole.? < 60 and oneOf(rest[j], &.{"past"}) and oneOf(rest[j + 1], &.{ "midnight", "noon" })) {
        try clockValue(a, out, if (rest[j + 1][0] == 'm') 0 else 12, whole.?);
        return j + 2;
    }
    const fraction = fractionOf(rest[first..]);
    const edge = if (fraction) |f| first + f.n else j;
    if (!oneOf(prev, &.{ "ratio", "odds" }) and !neg and edge + 1 < rest.len and (oneOf(rest[edge], &.{"past"}) or (fraction != null and oneOf(fraction.?.suffix, &.{".25"}) and oneOf(rest[edge], &.{"of"})) or (!std.ascii.isDigit(rest[0][0]) and oneOf(rest[edge], &.{"to"})))) {
        const minutes = if (fraction) |f| if (oneOf(f.suffix, &.{".25"})) @as(u64, 15) else if (oneOf(f.suffix, &.{".5"})) @as(u64, 30) else 0 else whole orelse 0;
        if (operand(rest, edge + 1)) |hr| if ((hr.next_idx == rest.len or oneOf(rest[hr.next_idx], &.{ "am", "pm", "today", "tomorrow", "yesterday", "tonight" })) and minutes > 0 and minutes < 60 and (oneOf(rest[edge], &.{"past"}) or minutes % 5 == 0) and hr.value > 0 and hr.value <= 12 and !hr.ordinal) {
            const back = rest[edge][0] != 'p';
            try clockValue(a, out, if (back) (hr.value + 10) % 12 + 1 else hr.value, if (back) 60 - minutes else minutes);
            return hr.next_idx;
        };
    }
    if (fraction) |f| {
        if (neg) try out.append(a, '-');
        if (f.suffix[0] == '.') try out.append(a, '0');
        try out.appendSlice(a, f.suffix);
        if (edge + 2 < rest.len and oneOf(rest[edge], &.{"of"}) and oneOf(rest[edge + 1], &.{ "a", "one" }) and oneOf(rest[edge + 2], &.{"%"})) return edge + 2;
        if (edge + 1 < rest.len and oneOf(rest[edge], &.{"a"}) and oneOf(rest[edge + 1], &.{"%"})) return edge + 1;
        return edge;
    }
    if (whole) |v| if (j < rest.len) {
        const and_word = oneOf(rest[j], &.{"and"});
        if (and_word or std.mem.indexOfScalar(u8, rest[j], '/') != null) {
            if (fractionOf(rest[j + @as(usize, @intFromBool(and_word)) ..])) |f| {
                try out.print(a, "{s}{d}{s}{s}", .{ if (neg) "-" else "", v, if (f.suffix[0] == '.') "" else " ", f.suffix });
                return j + @as(usize, @intFromBool(and_word)) + f.n;
            }
        }
        if (!neg and !identifier and v <= 23) {
            if (v >= 1 and v <= 12 and oneOf(rest[j], &.{ "am", "pm", "o'clock" })) {
                try clockValue(a, out, clockHour(v, rest[j]), 0);
                return j + 1;
            }
            if (j + 1 < rest.len and oneOf(rest[j], &.{"oh"})) {
                if (lookupNumberWord(rest[j + 1])) |d| if (d.kind == .unit and v <= 12 and !(i > 0 and oneOf(words[i - 1], &.{ "in", "year" }))) {
                    const meridian = if (j + 2 < rest.len) rest[j + 2] else "";
                    try clockValue(a, out, clockHour(v, meridian), d.val);
                    return j + 2 + @as(usize, @intFromBool(oneOf(meridian, &.{ "am", "pm" })));
                };
            }
            if (v >= 1 and v <= 12) if (parseNumberSpan(rest, j)) |m| if (m.value < 60 and !m.ordinal and m.next_idx < rest.len and oneOf(rest[m.next_idx], &.{ "am", "pm" })) {
                try clockValue(a, out, clockHour(v, rest[m.next_idx]), m.value);
                return m.next_idx + 1;
            };
        }
        if (!neg and v < 24 and (oneOf(prev, &.{ "at", "by", "until" }) or (rest.len > j + 1 and oneOf(rest[j + 1], &.{"and"})))) {
            if (operand(rest, j)) |m| if (m.value < 60 and !m.ordinal) {
                const k = m.next_idx;
                if (k + 2 < rest.len and oneOf(rest[k], &.{"and"}) and oneOf(rest[k + 2], &.{ "second", "seconds" })) {
                    if (operand(rest, k + 1)) |sec| if (sec.value < 60) {
                        try out.print(a, "{d:0>2}:{d:0>2}:{d:0>2}", .{ v, m.value, sec.value });
                        return k + 3;
                    };
                }
                if (oneOf(prev, &.{ "at", "by", "until" })) {
                    try clockValue(a, out, v, m.value);
                    return k;
                }
            };
        }
        if (v >= 10 and v <= 20 and oneOf(rest[j], &.{"hundreds"})) {
            try out.print(a, "{d}00s", .{v});
            return j + 1;
        }
        if (v == 2 and oneOf(rest[j], &.{"thousands"})) {
            try out.appendSlice(a, "2000s");
            return j + 1;
        }
        if (v >= 10 and v <= 20) for ([_][]const u8{ "twenties", "thirties", "forties", "fifties", "sixties", "seventies", "eighties", "nineties" }, 2..) |decade, d| {
            if (std.mem.eql(u8, rest[j], decade)) {
                try out.print(a, "{d}s", .{v * 100 + d * 10});
                return j + 1;
            }
        };
    };
    if (i > 0 and oneOf(words[i - 1], &.{ "dollars", "pounds", "euros" }) and whole != null and whole.? >= 1 and whole.? <= 99 and (j == rest.len or oneOf(rest[j], &.{ "each", "per" }))) {
        try out.print(a, "{d} {s}", .{ whole.?, if (words[i - 1][0] == 'p') "pence" else "cents" });
        return j;
    }
    const number = parseNumberSpan(rest, 0) orelse return null;
    if (number.ordinal) return null;
    const k = number.next_idx;
    if (rest.len >= k + 3 and std.mem.eql(u8, rest[k], "and") and std.mem.eql(u8, rest[k + 1], "a") and std.mem.eql(u8, rest[k + 2], "half")) {
        try out.print(a, "{d}.5", .{number.value});
        return k + 3;
    }
    if (k < rest.len and (number.value == 19 or number.value == 20 or (number.value >= 10 and number.value <= 18 and i > 0 and oneOf(words[i - 1], &.{ "in", "year" })))) {
        if (k + 1 < rest.len and std.mem.eql(u8, rest[k], "oh")) {
            if (lookupNumberWord(rest[k + 1])) |digit| if (digit.val < 10 and digit.kind == .unit) {
                try out.print(a, "{d}", .{number.value * 100 + digit.val});
                return k + 2;
            };
        }
        if (parseNumberSpan(rest, k)) |year| if (year.value >= 10 and year.value < 100 and !year.ordinal) {
            try out.print(a, "{d}", .{number.value * 100 + year.value});
            return year.next_idx;
        };
    }
    return null;
}

pub fn isFiller(tok: []const u8) bool {
    const fillers = [_][]const u8{ "uh", "um", "uhh", "umm", "hmm", "mmm", "er", "erm" };
    for (fillers) |f| if (std.mem.eql(u8, tok, f)) return true;
    return false;
}

/// Single spoken integer shared with the bounded date grammar.
pub fn smallNumber(text: []const u8) ?usize {
    if (text.len == 0 or text.len > 16) return null;
    var buf: [16]u8 = undefined;
    const n = lookupNumberWord(std.ascii.lowerString(&buf, text)) orelse return null;
    return if (n.val <= 99) @intCast(n.val) else null;
}
pub fn ordinalSuffix(n: u64) []const u8 {
    const mod100 = n % 100;
    if (mod100 >= 11 and mod100 <= 13) return "th";
    return switch (n % 10) {
        1 => "st",
        2 => "nd",
        3 => "rd",
        else => "th",
    };
}

pub const NumWordKind = enum { unit, teen, ten, hundred, scale, ordinal };
pub const NumWord = struct { val: u64, kind: NumWordKind };

pub fn lookupNumberWord(tok: []const u8) ?NumWord {
    const words = [_]struct { k: []const u8, v: u64, kind: NumWordKind }{
        .{ .k = "zero", .v = 0, .kind = .unit },
        .{ .k = "one", .v = 1, .kind = .unit },
        .{ .k = "two", .v = 2, .kind = .unit },
        .{ .k = "three", .v = 3, .kind = .unit },
        .{ .k = "four", .v = 4, .kind = .unit },
        .{ .k = "five", .v = 5, .kind = .unit },
        .{ .k = "six", .v = 6, .kind = .unit },
        .{ .k = "seven", .v = 7, .kind = .unit },
        .{ .k = "eight", .v = 8, .kind = .unit },
        .{ .k = "nine", .v = 9, .kind = .unit },
        .{ .k = "ten", .v = 10, .kind = .teen },
        .{ .k = "eleven", .v = 11, .kind = .teen },
        .{ .k = "twelve", .v = 12, .kind = .teen },
        .{ .k = "thirteen", .v = 13, .kind = .teen },
        .{ .k = "fourteen", .v = 14, .kind = .teen },
        .{ .k = "fifteen", .v = 15, .kind = .teen },
        .{ .k = "sixteen", .v = 16, .kind = .teen },
        .{ .k = "seventeen", .v = 17, .kind = .teen },
        .{ .k = "eighteen", .v = 18, .kind = .teen },
        .{ .k = "nineteen", .v = 19, .kind = .teen },
        .{ .k = "twenty", .v = 20, .kind = .ten },
        .{ .k = "thirty", .v = 30, .kind = .ten },
        .{ .k = "forty", .v = 40, .kind = .ten },
        .{ .k = "fifty", .v = 50, .kind = .ten },
        .{ .k = "sixty", .v = 60, .kind = .ten },
        .{ .k = "seventy", .v = 70, .kind = .ten },
        .{ .k = "eighty", .v = 80, .kind = .ten },
        .{ .k = "ninety", .v = 90, .kind = .ten },
        .{ .k = "hundred", .v = 100, .kind = .hundred },
        .{ .k = "thousand", .v = 1_000, .kind = .scale },
        .{ .k = "trillion", .v = 1_000_000_000_000, .kind = .scale },
        .{ .k = "billion", .v = 1_000_000_000, .kind = .scale },
        .{ .k = "million", .v = 1_000_000, .kind = .scale },
        .{ .k = "first", .v = 1, .kind = .ordinal },
        .{ .k = "second", .v = 2, .kind = .ordinal },
        .{ .k = "third", .v = 3, .kind = .ordinal },
        .{ .k = "fourth", .v = 4, .kind = .ordinal },
        .{ .k = "fifth", .v = 5, .kind = .ordinal },
        .{ .k = "sixth", .v = 6, .kind = .ordinal },
        .{ .k = "seventh", .v = 7, .kind = .ordinal },
        .{ .k = "eighth", .v = 8, .kind = .ordinal },
        .{ .k = "ninth", .v = 9, .kind = .ordinal },
        .{ .k = "tenth", .v = 10, .kind = .ordinal },
        .{ .k = "eleventh", .v = 11, .kind = .ordinal },
        .{ .k = "twelfth", .v = 12, .kind = .ordinal },
        .{ .k = "thirteenth", .v = 13, .kind = .ordinal },
        .{ .k = "fourteenth", .v = 14, .kind = .ordinal },
        .{ .k = "fifteenth", .v = 15, .kind = .ordinal },
        .{ .k = "sixteenth", .v = 16, .kind = .ordinal },
        .{ .k = "seventeenth", .v = 17, .kind = .ordinal },
        .{ .k = "eighteenth", .v = 18, .kind = .ordinal },
        .{ .k = "nineteenth", .v = 19, .kind = .ordinal },
        .{ .k = "twentieth", .v = 20, .kind = .ordinal },
        .{ .k = "thirtieth", .v = 30, .kind = .ordinal },
        .{ .k = "fortieth", .v = 40, .kind = .ordinal },
        .{ .k = "fiftieth", .v = 50, .kind = .ordinal },
        .{ .k = "sixtieth", .v = 60, .kind = .ordinal },
        .{ .k = "seventieth", .v = 70, .kind = .ordinal },
        .{ .k = "eightieth", .v = 80, .kind = .ordinal },
        .{ .k = "ninetieth", .v = 90, .kind = .ordinal },
        .{ .k = "millionth", .v = 1_000_000, .kind = .ordinal },
        .{ .k = "hundredth", .v = 100, .kind = .ordinal },
        .{ .k = "thousandth", .v = 1_000, .kind = .ordinal },
    };
    for (words) |w| {
        if (std.mem.eql(u8, tok, w.k)) return .{ .val = w.v, .kind = w.kind };
    }
    return null;
}

const NumberSpan = struct { value: u64, ordinal: bool, next_idx: usize };

fn parseNumberSpan(toks: []const []const u8, start: usize) ?NumberSpan {
    if (start >= toks.len) return null;
    var idx = start;
    // Allow leading "a hundred" / "a thousand" / "a million"
    if (std.mem.eql(u8, toks[idx], "a") and idx + 1 < toks.len) {
        if (lookupNumberWord(toks[idx + 1])) |nw| {
            if (nw.kind == .hundred or nw.kind == .scale or (nw.kind == .ordinal and nw.val >= 100)) {
                idx += 1;
            }
        }
        if (idx == start) return null;
    }
    if (std.ascii.isDigit(toks[idx][0]) and idx + 1 < toks.len) {
        const scale = lookupNumberWord(toks[idx + 1]) orelse return null;
        if (scale.kind != .scale and scale.kind != .hundred) return null;
        if (std.mem.indexOfScalar(u8, toks[idx], '.')) |dot| {
            const fraction = toks[idx][dot + 1 ..];
            if (fraction.len == 0 or fraction.len > 18) return null;
            const divisor = std.math.powi(u64, 10, fraction.len) catch return null;
            const frac = std.fmt.parseInt(u64, fraction, 10) catch return null;
            const units = @as(u128, frac) * scale.val;
            if (units % divisor != 0) return null;
            const whole = std.fmt.parseInt(u64, toks[idx][0..dot], 10) catch return null;
            return .{ .value = std.math.cast(u64, @as(u128, whole) * scale.val + units / divisor) orelse return null, .ordinal = false, .next_idx = idx + 2 };
        }
        const number = std.fmt.parseInt(u64, toks[idx], 10) catch return null;
        return .{ .value = std.math.mul(u64, number, scale.val) catch return null, .ordinal = false, .next_idx = idx + 2 };
    }
    const first_nw = lookupNumberWord(toks[idx]) orelse return null;
    if (first_nw.kind == .ordinal) {
        return .{ .value = first_nw.val, .ordinal = true, .next_idx = idx + 1 };
    }

    var total: u64 = 0;
    var current: u64 = 0;
    var is_ordinal = false;
    var last_kind: ?NumWordKind = null;

    while (idx < toks.len) {
        // Optional "and" only after hundred/scale when followed by another number word
        if (std.mem.eql(u8, toks[idx], "and")) {
            if ((last_kind == .hundred or last_kind == .scale) and idx + 1 < toks.len and lookupNumberWord(toks[idx + 1]) != null) {
                idx += 1;
                continue;
            }
            break;
        }
        const nw = lookupNumberWord(toks[idx]) orelse break;
        switch (nw.kind) {
            .unit => {
                // Don't merge two standalone units ("one two" stays "1 2"), only after ten/hundred/scale or at start
                if (last_kind == .unit or last_kind == .teen) break;
                current += nw.val;
                last_kind = .unit;
                idx += 1;
            },
            .teen => {
                if (last_kind == .unit or last_kind == .teen or last_kind == .ten) break;
                current += nw.val;
                last_kind = .teen;
                idx += 1;
            },
            .ten => {
                if (last_kind == .unit or last_kind == .teen or last_kind == .ten) break;
                current += nw.val;
                last_kind = .ten;
                idx += 1;
            },
            .hundred => {
                if (last_kind == .hundred) break;
                current = std.math.mul(u64, if (last_kind == null or last_kind == .scale) 1 else current, 100) catch return null;
                last_kind = .hundred;
                idx += 1;
            },
            .scale => {
                total = std.math.add(u64, total, std.math.mul(u64, if (last_kind == null or last_kind == .scale) 1 else current, nw.val) catch return null) catch return null;
                current = 0;
                last_kind = .scale;
                idx += 1;
            },
            .ordinal => {
                if (nw.val >= 100 and current > 0 and current < nw.val) {
                    current = std.math.mul(u64, current, nw.val) catch return null;
                    is_ordinal = true;
                    idx += 1;
                } else if (last_kind == .ten and nw.val >= 1 and nw.val <= 9) {
                    current += nw.val;
                    is_ordinal = true;
                    idx += 1;
                } else if ((last_kind == .hundred or last_kind == .scale) and nw.val < 100) {
                    current += nw.val;
                    is_ordinal = true;
                    idx += 1;
                }
                break;
            },
        }
    }
    return .{ .value = std.math.add(u64, total, current) catch return null, .ordinal = is_ordinal, .next_idx = idx };
}

pub fn mapContractionOrSpelling(tok: []const u8) []const u8 {
    const table = [_]struct { k: []const u8, v: []const u8 }{
        .{ .k = "mustn't", .v = "must not" }, .{ .k = "needn't", .v = "need not" }, .{ .k = "mightn't", .v = "might not" },        .{ .k = "what're", .v = "what are" },           .{ .k = "where're", .v = "where are" },         .{ .k = "who're", .v = "who are" },               .{ .k = "y'all'd", .v = "you all would" }, .{ .k = "y'all'd've", .v = "you all would have" }, .{ .k = "can't've", .v = "cannot have" }, .{ .k = "i'd've", .v = "i would have" }, .{ .k = "you'd've", .v = "you would have" }, .{ .k = "he'd've", .v = "he would have" }, .{ .k = "she'd've", .v = "she would have" }, .{ .k = "we'd've", .v = "we would have" }, .{ .k = "they'd've", .v = "they would have" }, .{ .k = "y'all", .v = "you all" },  .{ .k = "d'you", .v = "do you" },
        .{ .k = "he'll", .v = "he will" },    .{ .k = "she'll", .v = "she will" },  .{ .k = "it'll", .v = "it will" },             .{ .k = "wouldn't've", .v = "would not have" }, .{ .k = "couldn't've", .v = "could not have" }, .{ .k = "shouldn't've", .v = "should not have" }, .{ .k = "could've", .v = "could have" },   .{ .k = "should've", .v = "should have" },         .{ .k = "would've", .v = "would have" },  .{ .k = "might've", .v = "might have" }, .{ .k = "must've", .v = "must have" },       .{ .k = "organise", .v = "organize" },     .{ .k = "theatre", .v = "theater" },         .{ .k = "grey", .v = "gray" },             .{ .k = "won't", .v = "will not" },            .{ .k = "can't", .v = "cannot" },   .{ .k = "don't", .v = "do not" },
        .{ .k = "doesn't", .v = "does not" }, .{ .k = "didn't", .v = "did not" },   .{ .k = "isn't", .v = "is not" },              .{ .k = "aren't", .v = "are not" },             .{ .k = "wasn't", .v = "was not" },             .{ .k = "weren't", .v = "were not" },             .{ .k = "haven't", .v = "have not" },      .{ .k = "hasn't", .v = "has not" },                .{ .k = "hadn't", .v = "had not" },       .{ .k = "wouldn't", .v = "would not" },  .{ .k = "couldn't", .v = "could not" },      .{ .k = "shouldn't", .v = "should not" },  .{ .k = "it's", .v = "it is" },              .{ .k = "that's", .v = "that is" },        .{ .k = "there's", .v = "there is" },          .{ .k = "i'm", .v = "i am" },       .{ .k = "you're", .v = "you are" },
        .{ .k = "we're", .v = "we are" },     .{ .k = "they're", .v = "they are" }, .{ .k = "he's", .v = "he is" },                .{ .k = "she's", .v = "she is" },               .{ .k = "who's", .v = "who is" },               .{ .k = "what's", .v = "what is" },               .{ .k = "let's", .v = "let us" },          .{ .k = "i've", .v = "i have" },                   .{ .k = "you've", .v = "you have" },      .{ .k = "we've", .v = "we have" },       .{ .k = "they've", .v = "they have" },       .{ .k = "i'll", .v = "i will" },           .{ .k = "you'll", .v = "you will" },         .{ .k = "we'll", .v = "we will" },         .{ .k = "they'll", .v = "they will" },         .{ .k = "gonna", .v = "going to" }, .{ .k = "wanna", .v = "want to" },
        .{ .k = "gotta", .v = "got to" },     .{ .k = "okay", .v = "ok" },          .{ .k = "alright", .v = "all right" },         .{ .k = "percent", .v = "%" },                  .{ .k = "cent", .v = "cents" },                 .{ .k = "favourite", .v = "favorite" },           .{ .k = "favourites", .v = "favorites" },  .{ .k = "colouring", .v = "coloring" },            .{ .k = "coloured", .v = "colored" },     .{ .k = "colour", .v = "color" },        .{ .k = "colours", .v = "colors" },          .{ .k = "favour", .v = "favor" },          .{ .k = "favours", .v = "favors" },          .{ .k = "honour", .v = "honor" },          .{ .k = "honours", .v = "honors" },            .{ .k = "centre", .v = "center" },  .{ .k = "centres", .v = "centers" },
        .{ .k = "metre", .v = "meter" },      .{ .k = "metres", .v = "meters" },    .{ .k = "organisation", .v = "organization" }, .{ .k = "realise", .v = "realize" },            .{ .k = "analyse", .v = "analyze" },            .{ .k = "defence", .v = "defense" },              .{ .k = "programme", .v = "program" },     .{ .k = "travelling", .v = "traveling" },
    };
    for (table) |e| {
        if (std.mem.eql(u8, tok, e.k)) return e.v;
    }
    return tok;
}

const EditCounts = struct { dist: usize, sub: usize, ins: usize, del: usize };

fn levenshteinSlice(comptime T: type, allocator: std.mem.Allocator, ref: []const T, hyp: []const T, comptime eqlFn: fn (T, T) bool) !EditCounts {
    const zero = EditCounts{ .dist = 0, .sub = 0, .ins = 0, .del = 0 };
    if (ref.len == hyp.len) {
        for (ref, hyp) |x, y| {
            if (!eqlFn(x, y)) break;
        } else return zero;
    }
    // Traverse the shorter dimension in memory. Retain the original
    // diagonal, deletion, insertion tie order even when transposed.
    const swap = hyp.len > ref.len;
    const rows = if (swap) hyp else ref;
    const cols = if (swap) ref else hyp;
    if (T == u21) {
        const costs = try allocator.alloc(usize, cols.len + 1);
        defer allocator.free(costs);
        for (costs, 0..) |*v, j| v.* = j;
        for (rows, 1..) |x, i| {
            var diagonal = costs[0];
            costs[0] = i;
            for (cols, 1..) |y, j| {
                const prev = costs[j];
                costs[j] = @min(diagonal + @as(usize, @intFromBool(x != y)), 1 + @min(prev, costs[j - 1]));
                diagonal = prev;
            }
        }
        var result = zero;
        result.dist = costs[cols.len];
        return result;
    }
    const dp = try allocator.alloc(EditCounts, cols.len + 1);
    defer allocator.free(dp);
    for (dp, 0..) |*e, j| e.* = .{ .dist = j, .sub = 0, .ins = if (swap) 0 else j, .del = if (swap) j else 0 };
    for (rows, 1..) |x, i| {
        var diag = dp[0];
        dp[0] = .{ .dist = i, .sub = 0, .ins = if (swap) i else 0, .del = if (swap) 0 else i };
        for (cols, 1..) |y, j| {
            var best = diag;
            diag = dp[j];
            if (!eqlFn(x, y)) {
                best.dist += 1;
                best.sub += 1;
            }
            const del = if (swap) dp[j - 1] else diag;
            const ins = if (swap) diag else dp[j - 1];
            if (del.dist + 1 < best.dist) {
                best = del;
                best.dist += 1;
                best.del += 1;
            }
            if (ins.dist + 1 < best.dist) {
                best = ins;
                best.dist += 1;
                best.ins += 1;
            }
            dp[j] = best;
        }
    }
    return dp[cols.len];
}

fn strEql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn u21Eql(a: u21, b: u21) bool {
    return a == b;
}

/// Evaluate exact normalized WER and CER between reference and hypothesis strings.
pub fn evaluate(allocator: std.mem.Allocator, reference: []const u8, hypothesis: []const u8) !EvalScore {
    return evaluateWithOptions(allocator, reference, hypothesis, .{});
}

pub fn evaluateWithOptions(allocator: std.mem.Allocator, reference: []const u8, hypothesis: []const u8, opts: Options) !EvalScore {
    const norm_ref = try normalizeWithOptions(allocator, reference, opts);
    defer allocator.free(norm_ref);
    const norm_hyp = try normalizeWithOptions(allocator, hypothesis, opts);
    defer allocator.free(norm_hyp);

    var ref_words: std.ArrayList([]const u8) = .empty;
    defer ref_words.deinit(allocator);
    var hyp_words: std.ArrayList([]const u8) = .empty;
    defer hyp_words.deinit(allocator);

    var rit = std.mem.tokenizeScalar(u8, norm_ref, ' ');
    while (rit.next()) |w| try ref_words.append(allocator, w);
    var hit = std.mem.tokenizeScalar(u8, norm_hyp, ' ');
    while (hit.next()) |w| try hyp_words.append(allocator, w);

    const w_edits = try levenshteinSlice([]const u8, allocator, ref_words.items, hyp_words.items, strEql);

    var ref_cps: std.ArrayList(u21) = .empty;
    defer ref_cps.deinit(allocator);
    var hyp_cps: std.ArrayList(u21) = .empty;
    defer hyp_cps.deinit(allocator);
    const spaces = opts.count_cer_spaces orelse !std.mem.eql(u8, opts.primaryMetric(), "cer");
    var rv = (std.unicode.Utf8View.init(norm_ref) catch std.unicode.Utf8View.initUnchecked("")).iterator();
    while (rv.nextCodepoint()) |cp| if (spaces or cp != ' ') try ref_cps.append(allocator, cp);
    var hv = (std.unicode.Utf8View.init(norm_hyp) catch std.unicode.Utf8View.initUnchecked("")).iterator();
    while (hv.nextCodepoint()) |cp| if (spaces or cp != ' ') try hyp_cps.append(allocator, cp);

    const c_edits = try levenshteinSlice(u21, allocator, ref_cps.items, hyp_cps.items, u21Eql);

    const wer: f64 = if (ref_words.items.len > 0)
        @as(f64, @floatFromInt(w_edits.dist)) / @as(f64, @floatFromInt(ref_words.items.len))
    else if (hyp_words.items.len > 0) 1.0 else 0.0;

    const cer: f64 = if (ref_cps.items.len > 0)
        @as(f64, @floatFromInt(c_edits.dist)) / @as(f64, @floatFromInt(ref_cps.items.len))
    else if (hyp_cps.items.len > 0) 1.0 else 0.0;

    return .{
        .wer = wer,
        .cer = cer,
        .substitutions = w_edits.sub,
        .insertions = w_edits.ins,
        .deletions = w_edits.del,
        .ref_words = ref_words.items.len,
        .ref_chars = ref_cps.items.len,
        .char_edits = c_edits.dist,
        .primary_zero_edits = if (std.mem.eql(u8, opts.primaryMetric(), "cer")) c_edits.dist == 0 else w_edits.dist == 0,
        .exact_match = std.mem.eql(u8, norm_ref, norm_hyp),
    };
}

test "Whisper normalizer and exact WER/CER evaluator" {
    const a = std.testing.allocator;
    const s1 = try evaluate(a, "Don't stop! There's three colours.", "Do not stop there is 3 colors");
    try std.testing.expect(s1.exact_match);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), s1.wer, 1e-9);

    const s_comp = try evaluate(a, "Uh twenty five colour gonna cost two hundred and thirty four on the twenty first", "25 color going to cost 234 on the 21st");
    try std.testing.expect(s_comp.exact_match);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), s_comp.wer, 1e-9);

    const s_thou = try evaluate(a, "three thousand five hundred", "3,500");
    try std.testing.expect(s_thou.exact_match);

    const s_curr = try evaluate(a, "$25 is 50% off a hundred euros", "twenty five dollars is fifty percent off 100 euros");
    try std.testing.expect(s_curr.exact_match);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), s_curr.wer, 1e-9);

    const s2 = try evaluate(a, "the quick brown fox", "the fast brown fox");
    try std.testing.expectEqual(@as(usize, 1), s2.substitutions);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), s2.wer, 1e-9);
}

test "numeric distinctions and bounded-memory edit accounting" {
    const a = std.testing.allocator;
    try std.testing.expect(!(try evaluate(a, "-10", "10")).exact_match);
    try std.testing.expect(!(try evaluate(a, "3.14", "3 14")).exact_match);
    try std.testing.expect((try evaluate(a, "a hundred and five", "105")).exact_match);
    const extra = try evaluate(a, "cat dog", "lion cat dog tiger");
    try std.testing.expectEqual(2, extra.insertions);
    try std.testing.expectEqual(0, extra.deletions);
    const long = try a.alloc(u21, 30000);
    defer a.free(long);
    @memset(long, 'a');
    var tiny: [32]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&tiny);
    try std.testing.expectEqual(0, (try levenshteinSlice(u21, fixed.allocator(), long, long, u21Eql)).dist);
    try std.testing.expectEqual(29999, (try levenshteinSlice(u21, fixed.allocator(), long, &.{'a'}, u21Eql)).dist);
}

test "caseless evaluation preserves Vietnamese contrast and canonical equivalence" {
    const a = std.testing.allocator;
    try std.testing.expect((try evaluate(a, "ΚΟΣΜΟΣ", "κόσμος")).exact_match);
    try std.testing.expect((try evaluate(a, "Straße", "STRASSE")).exact_match);
    const vi = Options{ .language = "vi" };
    try std.testing.expect(!(try evaluateWithOptions(a, "má", "ma", vi)).exact_match);
    try std.testing.expect((try evaluateWithOptions(a, "VIỆT", "Vie\u{302}\u{323}t", vi)).exact_match);
    try std.testing.expect((try evaluateWithOptions(a, "café", "cafe\u{301}", vi)).exact_match);
    try std.testing.expect((try evaluateWithOptions(a, "각", "각", vi)).exact_match);
}

test "spoken signs and decimal digits match signed numeric literals" {
    const a = std.testing.allocator;
    try std.testing.expect((try evaluate(a, "negative ten", "-10")).exact_match);
    try std.testing.expect((try evaluate(a, "plus three point one four", "+3.14")).exact_match);
    try std.testing.expect((try evaluate(a, "minus twelve point oh five", "-12.05")).exact_match);
    try std.testing.expect(!(try evaluate(a, "negative ten", "10")).exact_match);
    try std.testing.expect((try evaluate(a, "a thousand and five", "1005")).exact_match);
}

test "scoring preserves locale-specific words, numbers and accents" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "um", "colour", "one", "1,5", "1,2,3" }, [_][]const u8{ "", "color", "1", "15", "123" }, [_][]const u8{ "pt", "de", "fr", "de", "en" }) |ref, hyp, l| try std.testing.expect(!(try evaluateWithOptions(a, ref, hyp, .{ .language = l })).exact_match);
    for ([_][]const u8{ "$1", "€1", "£1", "café", "1.500,5", "1,500.5" }, [_][]const u8{ "one dollar", "one euro", "one pound", "cafe", "1500,5", "1500.5" }, [_][]const u8{ "en", "english", "en", "auto", "de", "en" }) |ref, hyp, l| try std.testing.expect((try evaluateWithOptions(a, ref, hyp, .{ .language = l })).exact_match);
}

test "regional metrics, Unicode numbers and literal integrity" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "en-US", "pt-BR", "tr", "tr", "fr", "ar", "hi", "en", "en", "en", "en", "en" }, [_][]const u8{ "one", "1,5", "I", "İ", "1 500,25", "١٢٣", "१२", "１", "1 billion", "$1.00", "$1.50", "2+2" }, [_][]const u8{ "1", "1.5", "ı", "i", "1500,25", "123", "12", "1", "1000000000", "one dollar", "one dollar fifty cents", "two plus two" }) |code, x, y| {
        try std.testing.expect((try evaluateWithOptions(a, x, y, .{ .language = code })).exact_match);
    }
    const zh = Options{ .language = "zh-Hans" };
    try std.testing.expectEqualStrings("cer", zh.primaryMetric());
    try std.testing.expectEqual(0, (try evaluateWithOptions(a, "北京 北京", "北京北京", zh)).char_edits);
    for ([_][]const u8{ "1.25,000", "1.2.3", "2+2" }, [_][]const u8{ "1.25000", "1 2.3", "2 2" }) |x, y| try std.testing.expect(!(try evaluate(a, x, y)).exact_match);
}

test "French grouping respects digit boundaries and Unicode decimal sets" {
    const a = std.testing.allocator;
    const fr = Options{ .language = "fr" };
    try std.testing.expect((try evaluateWithOptions(a, "1 500 000,25", "1500000,25", fr)).exact_match);
    try std.testing.expect(!(try evaluateWithOptions(a, "1 50", "150", fr)).exact_match);
    try std.testing.expect(!(try evaluateWithOptions(a, "1 et 500", "1500", fr)).exact_match);
    try std.testing.expect((try evaluate(a, "𝟙𝟚", "12")).exact_match);
    try std.testing.expect(!(try evaluate(a, "００１", "1")).exact_match);
    try std.testing.expect(decimalDigit('Ⅷ') == null);
}

test "unit-preserving amounts, script variants and reference policies" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "$0.50", "50¢", "£0.01", "$1.5", "$1.05", "$5 million", "1.2 million", "2.5 billion", "R&D", "١٢٣٫٤٥", "ＡＢＣ" }, [_][]const u8{ "fifty cents", "fifty cents", "one penny", "one dollar and fifty cents", "one dollar and five cents", "five million dollars", "1200000", "2500000000", "R and D", "123.45", "abc" }) |x, y| try std.testing.expect((try evaluate(a, x, y)).exact_match);
    try std.testing.expect((try evaluateWithOptions(a, "[music] U.S.A.", "usa", .{ .join_initials = true, .ignore_sound_tags = true })).exact_match);
    try std.testing.expect((try evaluateWithOptions(a, "你好", "你 好", .{ .language = "zh_Hant_TW" })).primary_zero_edits);
}

test "contextual scoring keeps dates, names, signs and programming terms distinct" {
    const a = std.testing.allocator;
    const opts = Options{ .contextual = true };
    for ([_][]const u8{ "3/4", "1/2", "one and a half", "Mr. Jones", "Dr. Smith", "5 km", "twenty twenty four", "room one oh one", "-1.2 million", "-$3", "one trillion", "zero point five million" }, [_][]const u8{ "three quarters", "one half", "1.5", "Mister Jones", "doctor smith", "five kilometres", "2024", "room 101", "-1200000", "minus three dollars", "1000000000000", "500000" }) |x, y| {
        if (!(try evaluateWithOptions(a, x, y, opts)).exact_match) {
            std.debug.print("scoring mismatch {s} vs {s}\n", .{ x, y });
            return error.TestUnexpectedResult;
        }
    }
    for ([_][]const u8{ "3/4/2024", "C++", "12 Dr West", "KM Smith", "-$3", "one two three" }, [_][]const u8{ "three quarters 2024", "C", "12 doctor west", "kilometers smith", "$3", "123" }) |x, y| try std.testing.expect(!(try evaluateWithOptions(a, x, y, opts)).exact_match);
    try std.testing.expect(parseNumberSpan(&.{ "18446745", "trillion" }, 0) == null);
}

test "contextual quantities and utterances retain meaning" {
    const a = std.testing.allocator;
    const policy = Options{ .contextual = true, .ignore_sound_tags = true, .join_initials = true, .language = "en" };
    const pairs = [_][2][]const u8{
        .{ "- $3", "minus three dollars" },             .{ "$ - 3", "minus three dollars" },                   .{ "zero thousand", "0" },
        .{ "1.01 dollars", "one dollar and one cent" }, .{ "zero dollars and twenty five cents", "$0.25" },    .{ "one dollar and zero cents", "$1" },
        .{ "5%", "five per cent" },                     .{ "2.5km", "two point five kilometres" },             .{ "room one two three four", "room 1234" },
        .{ "in twenty oh five", "in 2005" },            .{ "2024 was great", "twenty twenty four was great" }, .{ "3/4.", "three quarters" },
        .{ "minus one and a half", "-1.5" },            .{ "one hundred and first", "101st" },                 .{ "a hundredth", "100th" },
        .{ "12:30 pm", "12:30 p.m." },                  .{ "wouldn't've", "would not have" },                  .{ "he'll", "he will" },
        .{ "[background   noise]", "" },
    };
    for (pairs) |pair| try std.testing.expect((try evaluateWithOptions(a, pair[0], pair[1], policy)).primary_zero_edits);
    const distinct = [_][2][]const u8{
        .{ "- $3", "$3" },                                 .{ "zero thousand", "1000" }, .{ "A1 km", "A1 kilometers" }, .{ "a quarter past three", "0.25 past three" },
        .{ "Park Dr near here", "Park doctor near here" }, .{ "3+", "3" },               .{ "C#", "C" },
    };
    for (distinct) |pair| try std.testing.expect(!(try evaluateWithOptions(a, pair[0], pair[1], policy)).primary_zero_edits);
}

test "numeric contexts preserve magnitudes and separate observations" {
    const a = std.testing.allocator;
    const policy = Options{ .contextual = true, .language = "en", .ignore_sound_tags = true, .join_initials = true };
    for ([_][2][]const u8{
        .{ "-.5", "minus a half" },                .{ "$.50", "fifty cents" },                 .{ "- $3", "minus three dollars" },
        .{ "3–5", "three to five" },
        .{ "10-12", "10 to 12" },                  .{ "2 3/4", "two and three quarters" },
        .{ "3½", "three and a half" },
        .{ "1/3", "one third" },                   .{ "$1.50", "one dollar fifty" },           .{ "USD 5", "five dollars" },
        .{ "code five double six", "code 566" },   .{ "code one zero oh three", "code 1003" }, .{ "05:05", "five oh five" },
        .{ "11:50", "ten to twelve" },             .{ "in 1805", "in eighteen oh five" },      .{ "1990s", "nineteen nineties" },
        .{ "5 km/h", "five kilometers per hour" }, .{ "3m/s", "three meters per second" },
        .{ "-5 °F", "minus five degrees Fahrenheit" },
        .{ "[background noise] stop", "stop" },
    }) |p| try std.testing.expect((try evaluateWithOptions(a, p[0], p[1], policy)).primary_zero_edits);
    for ([_][2][]const u8{
        .{ ".05", "5" },                       .{ ".5%", "5 percent" },                    .{ "2 0.5", "2.5" },       .{ "- 5%", "5%" },
        .{ "code 007", "code 7" },             .{ "code first second third", "code 123" }, .{ "one third", "1 3rd" }, .{ "10-12", "11:50" },
        .{ "3-5", "3 5" },                     .{ "3 - 5", "3 5" },                        .{ "3-5", "3 - 5" },       .{ "12:30", "12 30" },
        .{ "$1.002", "one dollar two cents" },
    }) |p| try std.testing.expect(!(try evaluateWithOptions(a, p[0], p[1], policy)).primary_zero_edits);
    for ([_][3][]const u8{ .{ "hi", "१,२३,४५६", "123456" }, .{ "ja", "ｶﾀｶﾅ", "カタカナ" }, .{ "th", "กา​แฟ", "กาแฟ" } }) |p|
        try std.testing.expect((try evaluateWithOptions(a, p[1], p[2], .{ .language = p[0], .contextual = true })).primary_zero_edits);
}

// Shift the decimal separator directly so the result has no binary rounding error.
fn scientific(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !?usize {
    var digits: [64]u8 = undefined;
    var n: usize = 0;
    var dot: ?usize = null;
    var i: usize = 0;
    while (i < s.len and n < digits.len) : (i += 1) {
        if (s[i] == '.' and dot == null) {
            dot = n;
            continue;
        }
        if (!std.ascii.isDigit(s[i])) break;
        digits[n] = s[i];
        n += 1;
    }
    if (i >= s.len or s[i] != 'e' or n == 0) return null;
    const start = i + 1;
    i = start;
    if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
    while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
    if (i < s.len and std.ascii.isAlphabetic(s[i])) return null;
    const exponent = std.fmt.parseInt(i16, s[start..i], 10) catch return null;
    if (exponent < -64 or exponent > 64) return null;
    const offset = @as(i16, @intCast(dot orelse n)) + exponent;
    const base = out.items.len;
    if (offset <= 0) {
        try out.appendSlice(a, "0.");
        try out.appendNTimes(a, '0', @intCast(-offset));
        try out.appendSlice(a, digits[0..n]);
    } else {
        const split: usize = @intCast(offset);
        try out.appendSlice(a, digits[0..@min(n, split)]);
        if (split > n) try out.appendNTimes(a, '0', split - n);
        if (split < n) {
            try out.append(a, '.');
            try out.appendSlice(a, digits[split..n]);
        }
    }
    trimFraction(out, base);
    return i;
}

test "optional locale token mapping and contextual number words" {
    const Custom = struct {
        fn map(lang: []const u8, tok: []const u8) ?[]const u8 {
            if (std.mem.eql(u8, lang, "de") and std.mem.eql(u8, tok, "zwo")) return "zwei";
            return null;
        }
    };
    const a = std.testing.allocator;
    const custom = try evaluateWithOptions(a, "zwo", "2", .{ .language = "de", .contextual = true, .locale_token = Custom.map });
    try std.testing.expect(custom.primary_zero_edits);
    const literal = try evaluateWithOptions(a, "zwei", "2", .{ .language = "de" });
    try std.testing.expect(!literal.primary_zero_edits);
    const es = try evaluateWithOptions(a, "veintiuno", "21", .{ .language = "es", .contextual = true });
    try std.testing.expect(es.primary_zero_edits);
}

test "profile choices preserve symbols and separate dates, scales and languages" {
    const a = std.testing.allocator;
    for ([_][2][]const u8{ .{ "a != b", "a = b" }, .{ "2 kΩ", "2 Ω" }, .{ "file.tar", "file tar" }, .{ "A", "a" } }) |p| {
        try std.testing.expect(!(try evaluateWithOptions(a, p[0], p[1], .{ .language = "en", .profile = .technical })).primary_zero_edits);
    }
    for ([_][3][]const u8{
        .{ "en", "3/4/2025", "March fourth twenty twenty five" },
        .{ "en", "1 Gbps", "one gigabit per second" },
        .{ "es", "treinta y dos", "32" },
        .{ "bn", "পঁচিশ", "25" },
    }) |p| try std.testing.expect((try evaluateWithOptions(a, p[1], p[2], .{ .language = p[0], .profile = .spoken, .contextual = true, .join_initials = true })).primary_zero_edits);
    try std.testing.expect(!(try evaluateWithOptions(a, "3/4/2025", "March fourth twenty twenty five", .{ .language = "en", .profile = .spoken_dmy, .contextual = true })).primary_zero_edits);
    try std.testing.expect(!(try evaluateWithOptions(a, "1 Gbps", "one megabit per second", .{ .language = "en", .profile = .spoken, .contextual = true })).primary_zero_edits);
}
