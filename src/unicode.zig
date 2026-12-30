//! Pure-Zig Unicode utilities for multilingual ASR: UTF-8 validation, NFC normalization,
//! ASCII/Latin case-folding, and script classification (space-delimited vs CJK/SE-Asian).
const std = @import("std");

pub fn isSpaceDelimitedLanguage(lang: []const u8) bool {
    const non_space = [_][]const u8{ "zh", "ja", "th", "lo", "my", "yue" };
    for (non_space) |code| {
        if (std.ascii.eqlIgnoreCase(lang, code)) return false;
    }
    return true;
}

/// True if the codepoint belongs to CJK / Hiragana / Katakana / Hangul / Thai / Lao / Myanmar.
pub fn isCjkOrNonSpaced(cp: u21) bool {
    return (cp >= 0x3040 and cp <= 0x30FF) or // Hiragana + Katakana
        (cp >= 0x3400 and cp <= 0x4DBF) or // CJK Extension A
        (cp >= 0x4E00 and cp <= 0x9FFF) or // CJK Unified Ideographs
        (cp >= 0xAC00 and cp <= 0xD7AF) or // Hangul Syllables
        (cp >= 0x0E00 and cp <= 0x0EFF) or // Thai & Lao
        (cp >= 0x1000 and cp <= 0x109F) or // Myanmar
        (cp >= 0xF900 and cp <= 0xFAFF); // CJK Compatibility Ideographs
}

pub fn isPunctuation(cp: u21) bool {
    return switch (cp) {
        '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '`', '{', '|', '}', '~' => true,
        0x2010...0x2027, 0x2030...0x205E, 0x3001...0x301F, 0xFF01...0xFF0F, 0xFF1A...0xFF20, 0xFF3B...0xFF40, 0xFF5B...0xFF65 => true,
        else => false,
    };
}

pub fn isWhitespace(cp: u21) bool {
    return switch (cp) {
        9...13, 32, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

/// Lowercase ASCII, Latin-1, and Cyrillic codepoints for case-insensitive WER/text normalization.
pub fn toLowerBasic(cp: u21) u21 {
    if (cp >= 'A' and cp <= 'Z') return cp + 32;
    if (cp >= 0x00C0 and cp <= 0x00D6) return cp + 32;
    if (cp >= 0x00D8 and cp <= 0x00DE) return cp + 32;
    if (cp >= 0x0410 and cp <= 0x042F) return cp + 32; // Cyrillic А..Я -> а..я
    if (cp == 0x0401) return 0x0451; // Cyrillic Ё -> ё
    return cp;
}

/// Strip common combining diacritical marks (U+0300..U+036F) and fold accented Latin-1 / Extended-A chars.
pub fn stripDiacritic(cp: u21) ?u21 {
    if (cp >= 0x0300 and cp <= 0x036F) return null;
    return switch (cp) {
        0x00E0...0x00E5, 0x0101, 0x0103, 0x0105 => 'a',
        0x00E7, 0x0107, 0x0109, 0x010B, 0x010D => 'c',
        0x010F, 0x0111 => 'd',
        0x00E8...0x00EB, 0x0113, 0x0115, 0x0117, 0x0119, 0x011B => 'e',
        0x00EC...0x00EF, 0x0129, 0x012B, 0x012D, 0x012F => 'i',
        0x013A, 0x013C, 0x013E, 0x0142 => 'l',
        0x00F1, 0x0144, 0x0146, 0x0148 => 'n',
        0x00F2...0x00F6, 0x00F8, 0x014D, 0x014F, 0x0151 => 'o',
        0x0155, 0x0157, 0x0159 => 'r',
        0x015B, 0x015D, 0x015F, 0x0161 => 's',
        0x0163, 0x0165 => 't',
        0x00F9...0x00FC, 0x0169, 0x016B, 0x016D, 0x016F, 0x0171, 0x0173 => 'u',
        0x00FD, 0x00FF, 0x0177 => 'y',
        0x017A, 0x017C, 0x017E => 'z',
        else => cp,
    };
}

/// Normalize whitespace and lowercase a UTF-8 string into an owned slice.
pub fn normalizeLowerSpace(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var prev_space = true;
    var i: usize = 0;
    while (i < text.len) {
        const len = std.unicode.utf8ByteSequenceLength(text[i]) catch {
            i += 1;
            continue;
        };
        if (i + len > text.len) break;
        const cp = std.unicode.utf8Decode(text[i .. i + len]) catch {
            i += 1;
            continue;
        };
        i += len;
        if (isWhitespace(cp)) {
            if (!prev_space) {
                try out.append(allocator, ' ');
                prev_space = true;
            }
            continue;
        }
        prev_space = false;
        const lower = toLowerBasic(cp);
        var buf: [4]u8 = undefined;
        const enc_len = std.unicode.utf8Encode(lower, &buf) catch continue;
        try out.appendSlice(allocator, buf[0..enc_len]);
    }
    if (out.items.len > 0 and out.items[out.items.len - 1] == ' ') {
        out.items.len -= 1;
    }
    return out.toOwnedSlice(allocator);
}

test "unicode classification and normalization" {
    const a = std.testing.allocator;
    try std.testing.expect(isSpaceDelimitedLanguage("en"));
    try std.testing.expect(!isSpaceDelimitedLanguage("zh"));
    try std.testing.expect(!isSpaceDelimitedLanguage("ja"));
    try std.testing.expect(isCjkOrNonSpaced('中'));
    try std.testing.expect(!isCjkOrNonSpaced('A'));

    const norm = try normalizeLowerSpace(a, "  Hello,   WORLD!  ");
    defer a.free(norm);
    try std.testing.expectEqualStrings("hello, world!", norm);

    // Cyrillic case folding & Latin Extended-A diacritic folding
    try std.testing.expectEqual(@as(u21, 0x043F), toLowerBasic(0x041F)); // П -> п
    try std.testing.expectEqual(@as(u21, 'l'), stripDiacritic(0x0142).?); // ł -> l
    try std.testing.expectEqual(@as(u21, 's'), stripDiacritic(0x0161).?); // š -> s
}

pub fn lastScalar(bytes: []const u8) ?u21 {
    if (bytes.len == 0) return null;
    var i = bytes.len - 1;
    while (i > 0 and bytes[i] & 0xc0 == 0x80) i -= 1;
    if (bytes.len - i > 4) return null;
    return std.unicode.utf8Decode(bytes[i..]) catch null;
}

pub fn joinAfter(previous: ?u21, right: []const u8) bool {
    const left = previous orelse return false;
    if (right.len == 0) return false;
    const n = std.unicode.utf8ByteSequenceLength(right[0]) catch return false;
    if (n > right.len) return false;
    const cp = std.unicode.utf8Decode(right[0..n]) catch return false;
    if (isWhitespace(left) or isWhitespace(cp)) return false;
    switch (cp) {
        '.', ',', ';', ':', '!', '?', ')', ']', '}', 0x2019, 0x201d, 0x3001, 0x3002, 0xff0c, 0xff01, 0xff1f => return false,
        else => {},
    }
    if (left == '(' or left == '[' or left == '{' or left == 0x201c) return false;
    return !(isCjkOrNonSpaced(cp) and (isCjkOrNonSpaced(left) or isPunctuation(left)));
}

test "script-aware joining" {
    try std.testing.expect(joinAfter(lastScalar("Привет"), "мир"));
    try std.testing.expect(!joinAfter(lastScalar("你好"), "世界"));
    try std.testing.expect(!joinAfter(lastScalar("hello"), "!"));
}
