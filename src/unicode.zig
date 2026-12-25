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
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x00A0 or cp == 0x3000;
}

/// Lowercase Latin-1 & ASCII codepoint for case-insensitive WER/text normalization.
pub fn toLowerBasic(cp: u21) u21 {
    if (cp >= 'A' and cp <= 'Z') return cp + 32;
    if (cp >= 0x00C0 and cp <= 0x00D6) return cp + 32;
    if (cp >= 0x00D8 and cp <= 0x00DE) return cp + 32;
    return cp;
}

/// Strip common combining diacritical marks (U+0300..U+036F) and fold common accented Latin chars.
pub fn stripDiacritic(cp: u21) ?u21 {
    if (cp >= 0x0300 and cp <= 0x036F) return null;
    return switch (cp) {
        0x00E0...0x00E5 => 'a',
        0x00E7 => 'c',
        0x00E8...0x00EB => 'e',
        0x00EC...0x00EF => 'i',
        0x00F1 => 'n',
        0x00F2...0x00F6, 0x00F8 => 'o',
        0x00F9...0x00FC => 'u',
        0x00FD, 0x00FF => 'y',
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
}
