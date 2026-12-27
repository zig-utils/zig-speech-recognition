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
    char_edits: usize = 0,
    exact_match: bool,
};

/// Whisper-style text normalization: lowercase, strip diacritics & punctuation, remove English
/// hesitation fillers (`uh`, `um`, `hmm`), expand common English contractions (`don't` -> `do not`),
/// normalize UK/US spelling pairs, compose multi-word English numbers (`twenty five` -> `25`,
/// `two hundred and thirty four` -> `234`, `twenty first` -> `21st`), and collapse whitespace
/// for standardized Open ASR Leaderboard WER comparisons.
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
        // Strip thousands separator commas directly between ASCII digits (`2,500` -> `2500`)
        if (cp == ',' and clean.items.len > 0 and std.ascii.isDigit(clean.items[clean.items.len - 1]) and i < raw.len and std.ascii.isDigit(raw[i])) {
            continue;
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
        const lower = unicode.toLowerBasic(cp);
        const stripped = unicode.stripDiacritic(lower) orelse continue;
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(stripped, &buf) catch continue;
        try clean.appendSlice(allocator, buf[0..n]);
    }

    // Pass 1: expand contractions / UK->US / fillers / currency & percent symbols into a flat token list
    var toks: std.ArrayList([]const u8) = .empty;
    defer toks.deinit(allocator);
    var it = std.mem.tokenizeScalar(u8, clean.items, ' ');
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, "'");
        if (tok.len == 0 or isFiller(tok)) continue;
        if (tok.len > 1 and tok[0] == '$' and std.ascii.isDigit(tok[1])) {
            try toks.append(allocator, tok[1..]);
            try toks.append(allocator, "dollars");
            continue;
        }
        if (tok.len > 3 and std.mem.startsWith(u8, tok, "€") and std.ascii.isDigit(tok[3])) {
            try toks.append(allocator, tok[3..]);
            try toks.append(allocator, "euros");
            continue;
        }
        if (tok.len > 2 and std.mem.startsWith(u8, tok, "£") and std.ascii.isDigit(tok[2])) {
            try toks.append(allocator, tok[2..]);
            try toks.append(allocator, "pounds");
            continue;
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

    // Pass 2: compose multi-word English numbers & ordinals (`twenty five` -> `25`,
    // `two hundred and thirty four` -> `234`, `three thousand five hundred` -> `3500`, `twenty first` -> `21st`)
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var first = true;
    var ti: usize = 0;
    while (ti < toks.items.len) {
        if (parseNumberSpan(toks.items, ti)) |span| {
            if (!first) try out.append(allocator, ' ');
            first = false;
            var nbuf: [32]u8 = undefined;
            const nstr = if (span.ordinal)
                std.fmt.bufPrint(&nbuf, "{d}{s}", .{ span.value, ordinalSuffix(span.value) }) catch "0"
            else
                std.fmt.bufPrint(&nbuf, "{d}", .{span.value}) catch "0";
            try out.appendSlice(allocator, nstr);
            ti = span.next_idx;
            continue;
        }
        if (!first) try out.append(allocator, ' ');
        first = false;
        try out.appendSlice(allocator, toks.items[ti]);
        ti += 1;
    }
    return out.toOwnedSlice(allocator);
}

fn isFiller(tok: []const u8) bool {
    const fillers = [_][]const u8{ "uh", "um", "uhh", "umm", "hmm", "mmm", "er", "erm" };
    for (fillers) |f| if (std.mem.eql(u8, tok, f)) return true;
    return false;
}

fn ordinalSuffix(n: u64) []const u8 {
    const mod100 = n % 100;
    if (mod100 >= 11 and mod100 <= 13) return "th";
    return switch (n % 10) {
        1 => "st",
        2 => "nd",
        3 => "rd",
        else => "th",
    };
}

const NumWordKind = enum { unit, teen, ten, hundred, scale, ordinal };
const NumWord = struct { val: u64, kind: NumWordKind };

fn lookupNumberWord(tok: []const u8) ?NumWord {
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
    var idx = start;
    // Allow leading "a hundred" / "a thousand" / "a million"
    if (std.mem.eql(u8, toks[idx], "a") and idx + 1 < toks.len) {
        if (lookupNumberWord(toks[idx + 1])) |nw| {
            if (nw.kind == .hundred or nw.kind == .scale) {
                return .{ .value = nw.val, .ordinal = false, .next_idx = idx + 2 };
            }
        }
        return null;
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
                current = (if (current == 0) 1 else current) * 100;
                last_kind = .hundred;
                idx += 1;
            },
            .scale => {
                total += (if (current == 0) 1 else current) * nw.val;
                current = 0;
                last_kind = .scale;
                idx += 1;
            },
            .ordinal => {
                if (last_kind == .ten and nw.val >= 1 and nw.val <= 9) {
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
    return .{ .value = total + current, .ordinal = is_ordinal, .next_idx = idx };
}

fn mapContractionOrSpelling(tok: []const u8) []const u8 {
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
        .{ .k = "percent", .v = "%" },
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
        .char_edits = c_edits.dist,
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
