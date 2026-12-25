//! OpenAI Whisper-compatible English/Multilingual Text Normalizer + Exact Levenshtein
//! WER (Word Error Rate), CER (Character Error Rate), and S/I/D error breakdown!
const std = @import("std");
const unicode = @import("unicode.zig");

pub const EvalScore = struct {
    wer: f64,
    cer: f64,
    substitutions: usize,
    insertions: usize,
    deletions: usize,
    ref_words: usize,
    ref_chars: usize,
    exact_match: bool,
};

/// Whisper-style text normalization: lowercase, strip diacritics & punctuation, expand common
/// English contractions (`don't` -> `do not`, `it's` -> `it is`), normalize basic number words,
/// and collapse whitespace for standardized Open ASR Leaderboard WER comparisons.
pub fn normalizeWhisperText(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(allocator);

    var i: usize = 0;
    while (i < raw.len) {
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

        // Keep apostrophe temporarily for contraction expansion
        if (cp == '\'' or cp == 0x2019) {
            try clean.append(allocator, '\'');
            continue;
        }
        if (unicode.isPunctuation(cp) or unicode.isWhitespace(cp)) {
            try clean.append(allocator, ' ');
            continue;
        }
        const lower = unicode.toLowerBasic(cp);
        const stripped = unicode.stripDiacritic(lower) orelse continue;
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(stripped, &buf) catch continue;
        try clean.appendSlice(allocator, buf[0..n]);
    }

    // Token-level contraction & number-word normalization
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var it = std.mem.tokenizeScalar(u8, clean.items, ' ');
    var first = true;
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, "'");
        if (tok.len == 0) continue;
        const mapped = mapContractionOrNumber(tok);
        if (!first) try out.append(allocator, ' ');
        first = false;
        try out.appendSlice(allocator, mapped);
    }
    return out.toOwnedSlice(allocator);
}

fn mapContractionOrNumber(tok: []const u8) []const u8 {
    const table = [_]struct { k: []const u8, v: []const u8 }{
        .{ .k = "won't", .v = "will not" },
        .{ .k = "can't", .v = "cannot" },
        .{ .k = "don't", .v = "do not" },
        .{ .k = "doesn't", .v = "does not" },
        .{ .k = "didn't", .v = "did not" },
        .{ .k = "isn't", .v = "is not" },
        .{ .k = "aren't", .v = "are not" },
        .{ .k = "wasn't", .v = "was not" },
        .{ .k = "weren't", .v = "were not" },
        .{ .k = "haven't", .v = "have not" },
        .{ .k = "hasn't", .v = "has not" },
        .{ .k = "hadn't", .v = "had not" },
        .{ .k = "wouldn't", .v = "would not" },
        .{ .k = "couldn't", .v = "could not" },
        .{ .k = "shouldn't", .v = "should not" },
        .{ .k = "it's", .v = "it is" },
        .{ .k = "that's", .v = "that is" },
        .{ .k = "there's", .v = "there is" },
        .{ .k = "i'm", .v = "i am" },
        .{ .k = "you're", .v = "you are" },
        .{ .k = "we're", .v = "we are" },
        .{ .k = "they're", .v = "they are" },
        .{ .k = "he's", .v = "he is" },
        .{ .k = "she's", .v = "she is" },
        .{ .k = "who's", .v = "who is" },
        .{ .k = "what's", .v = "what is" },
        .{ .k = "let's", .v = "let us" },
        .{ .k = "i've", .v = "i have" },
        .{ .k = "you've", .v = "you have" },
        .{ .k = "we've", .v = "we have" },
        .{ .k = "they've", .v = "they have" },
        .{ .k = "i'll", .v = "i will" },
        .{ .k = "you'll", .v = "you will" },
        .{ .k = "we'll", .v = "we will" },
        .{ .k = "they'll", .v = "they will" },
        .{ .k = "gonna", .v = "going to" },
        .{ .k = "wanna", .v = "want to" },
        .{ .k = "gotta", .v = "got to" },
        .{ .k = "okay", .v = "ok" },
        .{ .k = "alright", .v = "all right" },
        .{ .k = "colour", .v = "color" },
        .{ .k = "colours", .v = "colors" },
        .{ .k = "favour", .v = "favor" },
        .{ .k = "favours", .v = "favors" },
        .{ .k = "honour", .v = "honor" },
        .{ .k = "honours", .v = "honors" },
        .{ .k = "centre", .v = "center" },
        .{ .k = "centres", .v = "centers" },
        .{ .k = "metre", .v = "meter" },
        .{ .k = "metres", .v = "meters" },
        .{ .k = "organisation", .v = "organization" },
        .{ .k = "realise", .v = "realize" },
        .{ .k = "analyse", .v = "analyze" },
        .{ .k = "defence", .v = "defense" },
        .{ .k = "programme", .v = "program" },
        .{ .k = "travelling", .v = "traveling" },
        .{ .k = "zero", .v = "0" },
        .{ .k = "one", .v = "1" },
        .{ .k = "two", .v = "2" },
        .{ .k = "three", .v = "3" },
        .{ .k = "four", .v = "4" },
        .{ .k = "five", .v = "5" },
        .{ .k = "six", .v = "6" },
        .{ .k = "seven", .v = "7" },
        .{ .k = "eight", .v = "8" },
        .{ .k = "nine", .v = "9" },
        .{ .k = "ten", .v = "10" },
        .{ .k = "eleven", .v = "11" },
        .{ .k = "twelve", .v = "12" },
        .{ .k = "thirteen", .v = "13" },
        .{ .k = "fourteen", .v = "14" },
        .{ .k = "fifteen", .v = "15" },
        .{ .k = "sixteen", .v = "16" },
        .{ .k = "seventeen", .v = "17" },
        .{ .k = "eighteen", .v = "18" },
        .{ .k = "nineteen", .v = "19" },
        .{ .k = "twenty", .v = "20" },
        .{ .k = "thirty", .v = "30" },
        .{ .k = "forty", .v = "40" },
        .{ .k = "fifty", .v = "50" },
        .{ .k = "sixty", .v = "60" },
        .{ .k = "seventy", .v = "70" },
        .{ .k = "eighty", .v = "80" },
        .{ .k = "ninety", .v = "90" },
        .{ .k = "hundred", .v = "100" },
        .{ .k = "thousand", .v = "1000" },
    };
    for (table) |e| {
        if (std.mem.eql(u8, tok, e.k)) return e.v;
    }
    return tok;
}

const EditCounts = struct { dist: usize, sub: usize, ins: usize, del: usize };

fn levenshteinSlice(comptime T: type, allocator: std.mem.Allocator, ref: []const T, hyp: []const T, comptime eqlFn: fn (T, T) bool) !EditCounts {
    const m = ref.len;
    const n = hyp.len;
    const cols = n + 1;
    const dp = try allocator.alloc(usize, (m + 1) * cols);
    defer allocator.free(dp);

    for (0..m + 1) |i| dp[i * cols] = i;
    for (0..n + 1) |j| dp[j] = j;

    for (1..m + 1) |i| {
        for (1..n + 1) |j| {
            const cost: usize = if (eqlFn(ref[i - 1], hyp[j - 1])) 0 else 1;
            const d_del = dp[(i - 1) * cols + j] + 1;
            const d_ins = dp[i * cols + (j - 1)] + 1;
            const d_sub = dp[(i - 1) * cols + (j - 1)] + cost;
            dp[i * cols + j] = @min(d_sub, @min(d_del, d_ins));
        }
    }

    // Backtrack S/I/D
    var i = m;
    var j = n;
    var sub: usize = 0;
    var ins: usize = 0;
    var del: usize = 0;
    while (i > 0 or j > 0) {
        if (i > 0 and j > 0) {
            const cost: usize = if (eqlFn(ref[i - 1], hyp[j - 1])) 0 else 1;
            if (dp[i * cols + j] == dp[(i - 1) * cols + (j - 1)] + cost) {
                if (cost == 1) sub += 1;
                i -= 1;
                j -= 1;
                continue;
            }
        }
        if (i > 0 and dp[i * cols + j] == dp[(i - 1) * cols + j] + 1) {
            del += 1;
            i -= 1;
        } else {
            ins += 1;
            j -= 1;
        }
    }
    return .{ .dist = dp[m * cols + n], .sub = sub, .ins = ins, .del = del };
}

fn strEql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn u21Eql(a: u21, b: u21) bool {
    return a == b;
}

/// Evaluate exact normalized WER and CER between reference and hypothesis strings.
pub fn evaluate(allocator: std.mem.Allocator, reference: []const u8, hypothesis: []const u8) !EvalScore {
    const norm_ref = try normalizeWhisperText(allocator, reference);
    defer allocator.free(norm_ref);
    const norm_hyp = try normalizeWhisperText(allocator, hypothesis);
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
    var rv = (std.unicode.Utf8View.init(norm_ref) catch std.unicode.Utf8View.initUnchecked("")).iterator();
    while (rv.nextCodepoint()) |cp| try ref_cps.append(allocator, cp);
    var hv = (std.unicode.Utf8View.init(norm_hyp) catch std.unicode.Utf8View.initUnchecked("")).iterator();
    while (hv.nextCodepoint()) |cp| try hyp_cps.append(allocator, cp);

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
        .exact_match = std.mem.eql(u8, norm_ref, norm_hyp),
    };
}

test "Whisper normalizer and exact WER/CER evaluator" {
    const a = std.testing.allocator;
    const s1 = try evaluate(a, "Don't stop! There's three colours.", "Do not stop there is 3 colors");
    try std.testing.expect(s1.exact_match);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), s1.wer, 1e-9);

    const s2 = try evaluate(a, "the quick brown fox", "the fast brown fox");
    try std.testing.expectEqual(@as(usize, 1), s2.substitutions);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), s2.wer, 1e-9);
}
