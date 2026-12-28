//! OpenAI Whisper-compatible English/Multilingual Text Normalizer + Exact Levenshtein
//! WER (Word Error Rate), CER (Character Error Rate), and S/I/D error breakdown!
const std = @import("std");
const unicode = @import("unicode.zig");
const tok_mod = @import("model/tokenizer.zig");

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
    return normalizeWithOptions(allocator, raw, .{});
}

pub const Options = struct {
    language: ?[]const u8 = null,
    accents: enum { auto, preserve, strip } = .auto,

    pub fn stripAccents(self: Options) bool {
        return switch (self.accents) {
            .strip => true,
            .preserve => false,
            .auto => if (self.language) |lang| english(lang) or philippine(lang) != null else true,
        };
    }
};

fn english(spec: []const u8) bool {
    const r = tok_mod.resolveLanguage(spec) orelse return false;
    return std.mem.eql(u8, r.code, "en");
}

/// Filipino, Tagalog and Cebuano share one normalizer with per-language words.
/// A candidate list such as `tl,en` scores with the first Philippine language.
pub const Philippine = enum { tl, ceb };

pub fn philippine(language: ?[]const u8) ?Philippine {
    var parts = std.mem.splitScalar(u8, language orelse return null, ',');
    while (parts.next()) |part| {
        const r = tok_mod.resolveLanguage(part) orelse continue;
        if (std.mem.eql(u8, r.tag, "ceb")) return .ceb;
        if (std.mem.eql(u8, r.tag, "tl")) return .tl;
    }
    return null;
}

const Scope = enum { both, tl, ceb };
fn inScope(scope: Scope, lang: Philippine) bool {
    return scope == .both or (scope == .tl and lang == .tl) or (scope == .ceb and lang == .ceb);
}

/// Elided and contracted spellings expand to their full forms, like English
/// `don't` -> `do not`. Bare spellings that ASR emits without the apostrophe
/// map to the same form. English words (`to`, `no`) only match with the mark.
fn philippineWord(tok: []const u8, lang: Philippine) ?[]const u8 {
    const table = [_]struct { k: []const u8, v: []const u8, s: Scope = .both }{
        .{ .k = "'yung", .v = "iyong" },          .{ .k = "yung", .v = "iyong" },
        .{ .k = "'yun", .v = "iyon" },            .{ .k = "yun", .v = "iyon" },
        .{ .k = "'yon", .v = "iyon" },            .{ .k = "yon", .v = "iyon" },
        .{ .k = "'yan", .v = "iyan" },            .{ .k = "yan", .v = "iyan" },
        .{ .k = "'to", .v = "ito" },              .{ .k = "'no", .v = "ano" },
        .{ .k = "'di", .v = "hindi", .s = .tl },  .{ .k = "di", .v = "hindi", .s = .tl },
        .{ .k = "di'", .v = "hindi", .s = .tl },  .{ .k = "'di", .v = "dili", .s = .ceb },
        .{ .k = "di", .v = "dili", .s = .ceb },   .{ .k = "di'", .v = "dili", .s = .ceb },
        .{ .k = "'pag", .v = "kapag" },           .{ .k = "pag", .v = "kapag" },
        .{ .k = "'wag", .v = "huwag" },           .{ .k = "wag", .v = "huwag" },
        .{ .k = "'kaw", .v = "ikaw" },            .{ .k = "kaw", .v = "ikaw" },
        .{ .k = "sa'n", .v = "saan" },            .{ .k = "san", .v = "saan" },
        .{ .k = "nasa'n", .v = "nasaan" },        .{ .k = "nasan", .v = "nasaan" },
        .{ .k = "n'yo", .v = "ninyo" },           .{ .k = "nyo", .v = "ninyo" },
        .{ .k = "niyo", .v = "ninyo" },           .{ .k = "n'ya", .v = "niya" },
        .{ .k = "nya", .v = "niya" },             .{ .k = "s'ya", .v = "siya" },
        .{ .k = "sya", .v = "siya" },             .{ .k = "ba't", .v = "bakit" },
        .{ .k = "bat", .v = "bakit" },            .{ .k = "pa'no", .v = "paano" },
        .{ .k = "pano", .v = "paano" },           .{ .k = "ga'no", .v = "gaano" },
        .{ .k = "gano", .v = "gaano" },           .{ .k = "kel'n", .v = "kailan" },
        .{ .k = "kelan", .v = "kailan" },         .{ .k = "wa'y", .v = "walay" },
        .{ .k = "way", .v = "walay", .s = .ceb }, .{ .k = "jud", .v = "gyud", .s = .ceb },
        .{ .k = "kamusta", .v = "kumusta" },      .{ .k = "okey", .v = "ok" },
        .{ .k = "piso", .v = "pesos" },           .{ .k = "peso", .v = "pesos" },
    };
    for (table) |e| {
        if (inScope(e.s, lang) and std.mem.eql(u8, tok, e.k)) return e.v;
    }
    return null;
}

/// Tagalog, Cebuano and Spanish-loan number words, expressed as the English
/// words the shared composer already turns into digits. `daan` means `old`
/// in Cebuano and `tulo` means `drip` in Tagalog, so each stays in its scope.
fn philippineNumber(tok: []const u8, lang: Philippine) ?[]const u8 {
    const table = [_]struct { k: []const u8, v: []const u8, s: Scope = .both }{
        .{ .k = "isa", .v = "one" },                     .{ .k = "dalawa", .v = "two" },
        .{ .k = "tatlo", .v = "three" },                 .{ .k = "apat", .v = "four" },
        .{ .k = "lima", .v = "five" },                   .{ .k = "anim", .v = "six" },
        .{ .k = "pito", .v = "seven" },                  .{ .k = "walo", .v = "eight" },
        .{ .k = "siyam", .v = "nine" },                  .{ .k = "sampu", .v = "ten" },
        .{ .k = "sampo", .v = "ten" },                   .{ .k = "labingisa", .v = "eleven" },
        .{ .k = "labindalawa", .v = "twelve" },          .{ .k = "labintatlo", .v = "thirteen" },
        .{ .k = "labingapat", .v = "fourteen" },         .{ .k = "labinlima", .v = "fifteen" },
        .{ .k = "labinganim", .v = "sixteen" },          .{ .k = "labimpito", .v = "seventeen" },
        .{ .k = "labingwalo", .v = "eighteen" },         .{ .k = "labinsiyam", .v = "nineteen" },
        .{ .k = "dalawampu", .v = "twenty" },            .{ .k = "tatlumpu", .v = "thirty" },
        .{ .k = "apatnapu", .v = "forty" },              .{ .k = "limampu", .v = "fifty" },
        .{ .k = "animnapu", .v = "sixty" },              .{ .k = "pitumpu", .v = "seventy" },
        .{ .k = "walumpu", .v = "eighty" },              .{ .k = "siyamnapu", .v = "ninety" },
        .{ .k = "daan", .v = "hundred", .s = .tl },      .{ .k = "raan", .v = "hundred", .s = .tl },
        .{ .k = "sandaan", .v = "one hundred" },         .{ .k = "isandaan", .v = "one hundred" },
        .{ .k = "dalawandaan", .v = "two hundred" },     .{ .k = "tatlondaan", .v = "three hundred" },
        .{ .k = "apatnaraan", .v = "four hundred" },     .{ .k = "limandaan", .v = "five hundred" },
        .{ .k = "animnaraan", .v = "six hundred" },      .{ .k = "pitondaan", .v = "seven hundred" },
        .{ .k = "walondaan", .v = "eight hundred" },     .{ .k = "siyamnaraan", .v = "nine hundred" },
        .{ .k = "libo", .v = "thousand" },               .{ .k = "sanlibo", .v = "one thousand" },
        .{ .k = "isanlibo", .v = "one thousand" },       .{ .k = "milyon", .v = "million" },
        // Cebuano
        .{ .k = "usa", .v = "one", .s = .ceb },          .{ .k = "duha", .v = "two", .s = .ceb },
        .{ .k = "tulo", .v = "three", .s = .ceb },       .{ .k = "upat", .v = "four", .s = .ceb },
        .{ .k = "unom", .v = "six", .s = .ceb },         .{ .k = "napulo", .v = "ten", .s = .ceb },
        .{ .k = "napulog", .v = "ten", .s = .ceb },      .{ .k = "kawhaan", .v = "twenty", .s = .ceb },
        .{ .k = "katloan", .v = "thirty", .s = .ceb },   .{ .k = "kapatan", .v = "forty", .s = .ceb },
        .{ .k = "kaliman", .v = "fifty", .s = .ceb },    .{ .k = "kanuman", .v = "sixty", .s = .ceb },
        .{ .k = "kapitoan", .v = "seventy", .s = .ceb }, .{ .k = "kawaloan", .v = "eighty", .s = .ceb },
        .{ .k = "kasiyaman", .v = "ninety", .s = .ceb }, .{ .k = "gatos", .v = "hundred", .s = .ceb },
        // Spanish loans for money, time and age
        .{ .k = "uno", .v = "one" },                     .{ .k = "dos", .v = "two" },
        .{ .k = "tres", .v = "three" },                  .{ .k = "kwatro", .v = "four" },
        .{ .k = "kuwatro", .v = "four" },                .{ .k = "singko", .v = "five" },
        .{ .k = "sinko", .v = "five" },                  .{ .k = "sais", .v = "six" },
        .{ .k = "siyete", .v = "seven" },                .{ .k = "syete", .v = "seven" },
        .{ .k = "otso", .v = "eight" },                  .{ .k = "nuwebe", .v = "nine" },
        .{ .k = "diyes", .v = "ten" },                   .{ .k = "dyes", .v = "ten" },
        .{ .k = "onse", .v = "eleven" },                 .{ .k = "dose", .v = "twelve" },
        .{ .k = "trese", .v = "thirteen" },              .{ .k = "katorse", .v = "fourteen" },
        .{ .k = "kinse", .v = "fifteen" },               .{ .k = "beinte", .v = "twenty" },
        .{ .k = "bente", .v = "twenty" },                .{ .k = "trenta", .v = "thirty" },
        .{ .k = "kwarenta", .v = "forty" },              .{ .k = "singkwenta", .v = "fifty" },
        .{ .k = "sisenta", .v = "sixty" },               .{ .k = "setenta", .v = "seventy" },
        .{ .k = "otsenta", .v = "eighty" },              .{ .k = "nobenta", .v = "ninety" },
        .{ .k = "mil", .v = "thousand" },
    };
    for (table) |e| {
        if (inScope(e.s, lang) and std.mem.eql(u8, tok, e.k)) return e.v;
    }
    // The linker is `-ng` after a vowel (isang, limang) and `-g` after `n` (daang).
    if (tok.len > 3 and std.mem.endsWith(u8, tok, "ng")) {
        const stems = [_][]const u8{ tok[0 .. tok.len - 2], tok[0 .. tok.len - 1] };
        for (stems) |stem| for (table) |e| {
            if (inScope(e.s, lang) and std.mem.eql(u8, stem, e.k) and (stem.len == tok.len - 2) != std.mem.endsWith(u8, stem, "n")) return e.v;
        };
    }
    return null;
}

fn isLinker(tok: []const u8) bool {
    for ([_][]const u8{ "at", "ug", "na", "ka", "y" }) |l| if (std.mem.eql(u8, tok, l)) return true;
    return false;
}

fn cardinal(tok: []const u8) bool {
    for (tok) |c| if (!std.ascii.isDigit(c) and c != '.') return false;
    return std.ascii.isDigit(tok[0]);
}

fn numeric(tok: []const u8, lang: Philippine) bool {
    if (cardinal(tok) or philippineNumber(tok, lang) != null) return true;
    const nw = lookupNumberWord(tok) orelse return false;
    return nw.kind != .ordinal;
}

/// `ika-5`, `ikalima`, `ikalawa`, `pangalawa` and `una` score like `5th`, `fifth`.
fn philippineOrdinal(a: std.mem.Allocator, tok: []const u8, lang: Philippine) !?[]const u8 {
    const value: u64 = blk: {
        if (std.mem.eql(u8, tok, "una")) break :blk 1;
        if (std.mem.eql(u8, tok, "pangalawa")) break :blk 2;
        if (std.mem.eql(u8, tok, "pangatlo")) break :blk 3;
        if (tok.len <= 3 or !std.mem.startsWith(u8, tok, "ika")) return null;
        const rest = tok[3..];
        if (std.mem.eql(u8, rest, "lawa")) break :blk 2;
        if (std.mem.eql(u8, rest, "tlo")) break :blk 3;
        if (std.fmt.parseInt(u64, rest, 10)) |n| break :blk n else |_| {}
        const word = philippineNumber(rest, lang) orelse return null;
        const nw = lookupNumberWord(word) orelse return null;
        if (nw.kind != .unit and nw.kind != .teen and nw.kind != .ten) return null;
        break :blk nw.val;
    };
    return try std.fmt.allocPrint(a, "{d}{s}", .{ value, ordinalSuffix(value) });
}

/// Pass 1 for Filipino and Cebuano: expand contractions and linkers, remove
/// elision marks, map number words, and join full reduplications.
fn philippineTokens(a: std.mem.Allocator, words: []const []const u8, lang: Philippine, out: *std.ArrayList([]const u8)) !void {
    var expanded: std.ArrayList([]const u8) = .empty;
    for (words) |raw| {
        if (philippineWord(raw, lang)) |w| {
            try appendWords(a, &expanded, w);
            continue;
        }
        const tok = std.mem.trim(u8, raw, "'");
        if (tok.len == 0 or isFiller(tok)) continue;
        if (philippineWord(tok, lang) orelse mapEnglishContraction(tok)) |w| {
            try appendWords(a, &expanded, w);
            continue;
        }
        // `'t` and `'y` contract `at` and `ay` in Tagalog: bata't matanda, ako'y.
        if (tok.len > 2 and tok[tok.len - 2] == '\'' and !std.mem.endsWith(u8, tok, "n't") and (tok[tok.len - 1] == 't' or (tok[tok.len - 1] == 'y' and lang == .tl))) {
            try expanded.append(a, try withoutApostrophes(a, tok[0 .. tok.len - 2]));
            try expanded.append(a, if (tok[tok.len - 1] == 't') "at" else "ay");
            continue;
        }
        const bare = try withoutApostrophes(a, tok);
        try expanded.append(a, philippineWord(bare, lang) orelse bare);
    }

    var last_number = false;
    var last_ten = false;
    var i: usize = 0;
    while (i < expanded.items.len) : (i += 1) {
        var tok = expanded.items[i];
        const next: ?[]const u8 = if (i + 1 < expanded.items.len) expanded.items[i + 1] else null;
        // Full reduplication is one word: araw araw = araw-araw.
        if (next != null and std.mem.eql(u8, tok, next.?) and !std.ascii.isDigit(tok[0])) {
            tok = try std.mem.concat(a, u8, &.{ tok, tok });
            i += 1;
        }
        const next_word: ?[]const u8 = if (i + 1 < expanded.items.len) expanded.items[i + 1] else null;
        if (last_number and isLinker(tok) and next_word != null and numeric(next_word.?, lang)) continue;
        if (try philippineOrdinal(a, tok, lang)) |ord| {
            try out.append(a, ord);
            last_number = false;
            last_ten = false;
            continue;
        }
        const teen_prefix = (std.mem.eql(u8, tok, "labing") or std.mem.eql(u8, tok, "labin") or std.mem.eql(u8, tok, "labim")) and
            next_word != null and (if (philippineNumber(next_word.?, lang)) |w| (lookupNumberWord(w) orelse NumWord{ .val = 0, .kind = .scale }).kind == .unit else false);
        if (if (teen_prefix) @as(?[]const u8, "ten") else philippineNumber(tok, lang)) |word| {
            const nw = lookupNumberWord(word);
            if (last_ten and nw != null and nw.?.kind == .unit and nw.?.val > 0) {
                const teens = [_][]const u8{ "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen" };
                out.items[out.items.len - 1] = teens[nw.?.val - 1];
                last_ten = false;
            } else {
                try appendWords(a, out, word);
                last_ten = std.mem.eql(u8, word, "ten");
            }
            last_number = true;
            continue;
        }
        try out.append(a, tok);
        last_number = numeric(tok, lang);
        last_ten = false;
    }
}

fn appendWords(a: std.mem.Allocator, list: *std.ArrayList([]const u8), words: []const u8) !void {
    var it = std.mem.tokenizeScalar(u8, words, ' ');
    while (it.next()) |w| try list.append(a, w);
}

fn withoutApostrophes(a: std.mem.Allocator, tok: []const u8) ![]const u8 {
    if (std.mem.indexOfScalar(u8, tok, '\'') == null) return tok;
    const buf = try a.alloc(u8, tok.len);
    var n: usize = 0;
    for (tok) |c| if (c != '\'') {
        buf[n] = c;
        n += 1;
    };
    return buf[0..n];
}

fn mapEnglishContraction(tok: []const u8) ?[]const u8 {
    const mapped = mapContractionOrSpelling(tok);
    return if (mapped.ptr == tok.ptr) null else mapped;
}

pub fn normalizeWithOptions(allocator: std.mem.Allocator, input: []const u8, opts: Options) ![]u8 {
    const raw = try @import("casefold.zig").normalize(allocator, input, opts.stripAccents());
    defer allocator.free(raw);
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(allocator);
    const ph = philippine(opts.language);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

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
        // A signed or fractional literal must stay distinct from a sequence
        // of unsigned integers. Hyphens inside ordinary words remain separators.
        if (i < raw.len and std.ascii.isDigit(raw[i])) {
            const prev = if (i > len) raw[i - len - 1] else @as(u8, ' ');
            if ((cp == '.' and std.ascii.isDigit(prev)) or
                ((cp == '-' or cp == '+' or cp == 0x2212) and !std.ascii.isAlphanumeric(prev)))
            {
                try clean.append(allocator, if (cp == 0x2212) '-' else @intCast(cp));
                continue;
            }
        }
        // Filipino affixes and reduplications join: mag-aral, araw-araw, ika-5.
        if (ph != null and (cp == '-' or cp == 0x2010 or cp == 0x2011) and clean.items.len > 0 and i < raw.len) {
            const before = clean.items[clean.items.len - 1];
            if ((std.ascii.isAlphabetic(before) or before >= 0x80) and (std.ascii.isAlphanumeric(raw[i]) or raw[i] >= 0x80)) continue;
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
        if (cp == 0x20B1) { // Philippine peso sign
            try clean.appendSlice(allocator, "₱");
            continue;
        }
        if (unicode.isPunctuation(cp) or unicode.isWhitespace(cp)) {
            try clean.append(allocator, ' ');
            continue;
        }
        try clean.appendSlice(allocator, raw[i - len .. i]);
    }

    // Pass 1: expand contractions / UK->US / fillers / currency & percent symbols into a flat token list
    // Pass 1 tokens live in the arena with any strings they create.
    var toks: std.ArrayList([]const u8) = .empty;
    var it = std.mem.tokenizeScalar(u8, clean.items, ' ');
    var pending: std.ArrayList([]const u8) = .empty;
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, "'");
        if (tok.len == 0 or isFiller(tok)) continue;
        if (ph != null and !(tok[0] == '$' or tok[tok.len - 1] == '%' or std.mem.startsWith(u8, tok, "€") or std.mem.startsWith(u8, tok, "£") or std.mem.startsWith(u8, tok, "₱"))) {
            try pending.append(arena, raw_tok);
            continue;
        }
        if (pending.items.len != 0) {
            try philippineTokens(arena, pending.items, ph.?, &toks);
            pending.clearRetainingCapacity();
        }
        if (tok.len > 3 and std.mem.startsWith(u8, tok, "₱") and std.ascii.isDigit(tok[3])) {
            try toks.append(arena, tok[3..]);
            try toks.append(arena, "pesos");
            continue;
        }
        if (tok.len > 1 and tok[0] == '$' and std.ascii.isDigit(tok[1])) {
            try toks.append(arena, tok[1..]);
            try toks.append(arena, "dollars");
            continue;
        }
        if (tok.len > 3 and std.mem.startsWith(u8, tok, "€") and std.ascii.isDigit(tok[3])) {
            try toks.append(arena, tok[3..]);
            try toks.append(arena, "euros");
            continue;
        }
        if (tok.len > 2 and std.mem.startsWith(u8, tok, "£") and std.ascii.isDigit(tok[2])) {
            try toks.append(arena, tok[2..]);
            try toks.append(arena, "pounds");
            continue;
        }
        if (tok.len > 1 and tok[tok.len - 1] == '%' and std.ascii.isDigit(tok[0])) {
            try toks.append(arena, tok[0 .. tok.len - 1]);
            try toks.append(arena, "%");
            continue;
        }
        const mapped = mapContractionOrSpelling(tok);
        var sub_it = std.mem.tokenizeScalar(u8, mapped, ' ');
        while (sub_it.next()) |st| try toks.append(arena, st);
    }
    if (pending.items.len != 0) try philippineTokens(arena, pending.items, ph.?, &toks);

    // Pass 2: compose multi-word English numbers & ordinals (`twenty five` -> `25`,
    // `two hundred and thirty four` -> `234`, `three thousand five hundred` -> `3500`, `twenty first` -> `21st`)
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var first = true;
    var ti: usize = 0;
    while (ti < toks.items.len) {
        if (!first) try out.append(allocator, ' ');
        first = false;
        const tok = toks.items[ti];
        const sign: ?u8 = if (std.mem.eql(u8, tok, "minus") or std.mem.eql(u8, tok, "negative")) '-' else if (std.mem.eql(u8, tok, "plus") or std.mem.eql(u8, tok, "positive")) '+' else null;
        const start = ti + @as(usize, @intFromBool(sign != null));
        const span = if (start < toks.items.len) parseNumberSpan(toks.items, start) else null;
        const literal = start < toks.items.len and std.ascii.isDigit(toks.items[start][0]);
        if (span == null and !literal) {
            try out.appendSlice(allocator, tok);
            ti += 1;
            continue;
        }
        if (sign) |c| try out.append(allocator, c);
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
            try out.appendSlice(allocator, toks.items[start]);
            ti = start + 1;
        }
        // Keep each spoken decimal digit, including leading zeroes.
        if (ti + 1 < toks.items.len and std.mem.eql(u8, toks.items[ti], "point")) {
            var end = ti + 1;
            while (end < toks.items.len) : (end += 1) {
                const digit = toks.items[end];
                const value: u8 = if (digit.len == 1 and std.ascii.isDigit(digit[0])) digit[0] else if (std.mem.eql(u8, digit, "oh")) '0' else blk: {
                    const nw = lookupNumberWord(digit) orelse break;
                    if (nw.kind != .unit) break;
                    break :blk @as(u8, @intCast(nw.val)) + '0';
                };
                if (end == ti + 1) try out.append(allocator, '.');
                try out.append(allocator, value);
            }
            if (end > ti + 1) ti = end;
        }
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
                idx += 1;
            }
        }
        if (idx == start) return null;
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

fn expectNormalized(lang: []const u8, input: []const u8, expected: []const u8) !void {
    const a = std.testing.allocator;
    const got = try normalizeWithOptions(a, input, .{ .language = lang });
    defer a.free(got);
    try std.testing.expectEqualStrings(expected, got);
}

fn expectSame(lang: []const u8, ref: []const u8, hyp: []const u8) !void {
    const s = try evaluateWithOptions(std.testing.allocator, ref, hyp, .{ .language = lang });
    if (!s.exact_match) {
        const a = std.testing.allocator;
        const nr = try normalizeWithOptions(a, ref, .{ .language = lang });
        defer a.free(nr);
        const nh = try normalizeWithOptions(a, hyp, .{ .language = lang });
        defer a.free(nh);
        std.debug.print("[{s}] ref='{s}' hyp='{s}'\n", .{ lang, nr, nh });
        return error.TestExpectedEqual;
    }
    try std.testing.expectEqual(@as(f64, 0), s.wer);
    try std.testing.expectEqual(@as(f64, 0), s.cer);
}

test "Filipino and Cebuano language tags select the Philippine normalizer" {
    for ([_][]const u8{ "tl", "fil", "fil-PH", "tagalog", "filipino", "taglish", "tl,en" }) |l| try std.testing.expectEqual(Philippine.tl, philippine(l).?);
    for ([_][]const u8{ "ceb", "cebuano", "bisaya", "ceb-PH", "bislish", "en,ceb" }) |l| try std.testing.expectEqual(Philippine.ceb, philippine(l).?);
    for ([_][]const u8{ "en", "en-PH", "ms", "id", "es", "xx" }) |l| try std.testing.expect(philippine(l) == null);
    try std.testing.expect(philippine(null) == null);
    try std.testing.expect((Options{ .language = "fil-PH" }).stripAccents());
    try std.testing.expect((Options{ .language = "ceb" }).stripAccents());
    try std.testing.expect((Options{ .language = "en-PH" }).stripAccents());
    try std.testing.expect(!(Options{ .language = "vi" }).stripAccents());
}

test "Tagalog and Cebuano contractions and elisions expand to full forms" {
    try expectNormalized("tl", "Sa'n mo nakita 'yung libro? 'Di ko alam, ba't ka nagtanong?", "saan mo nakita iyong libro hindi ko alam bakit ka nagtanong");
    try expectSame("tl", "Sa'n mo nakita 'yung libro? 'Di ko alam, ba't ka nagtanong?", "saan mo nakita yung libro di ko alam bakit ka nagtanong");
    try expectSame("tl", "'Pag gutom kayo, sabihin n'yo.", "kapag gutom kayo sabihin niyo");
    try expectSame("tl", "'Wag kang mag-alala, 'kaw ang bahala.", "huwag kang magalala ikaw ang bahala");
    try expectSame("tl", "Ako'y Pilipino, bata't matanda.", "ako ay pilipino bata at matanda");
    try expectSame("tl", "Pa'no 'yan? Nasa'n s'ya?", "paano iyan nasaan siya");
    try expectNormalized("ceb", "Wa'y problema, di' ko mokaon.", "walay problema dili ko mokaon");
    try expectSame("ceb", "Wa'y problema, di' ko mokaon jud.", "walay problema dili ko mokaon gyud");
    // English contractions inside Taglish still expand the English way.
    try expectSame("tl", "I'll send it, it's okay na.", "i will send it it is ok na");
    // Bare English `to` and `no` never become Tagalog `ito` or `ano`.
    try expectNormalized("tl", "Go to the mall, no?", "go to the mall no");
    try expectNormalized("tl", "Kain 'to, 'no?", "kain ito ano");
}

test "Filipino hyphenated affixes and reduplications score as one word" {
    try expectNormalized("tl", "Mag-aral tayo araw-araw, nag-usap sila isa-isa para sa pag-ibig.", "magaral tayo arawaraw nagusap sila isaisa para sa pagibig");
    try expectSame("tl", "Mag-aral tayo araw-araw, nag-usap sila isa-isa.", "magaral tayo araw araw nagusap sila isa isa");
    try expectSame("ceb", "Nag-istorya mi adlaw-adlaw.", "nagistorya mi adlaw adlaw");
    const s = try evaluateWithOptions(std.testing.allocator, "Mag-aral tayo araw-araw", "mag aral tayo araw araw", .{ .language = "tl" });
    try std.testing.expectEqual(@as(usize, 3), s.ref_words);
    try std.testing.expectEqual(@as(usize, 1), s.substitutions);
    try std.testing.expectEqual(@as(usize, 1), s.insertions);
    // English mode keeps the previous separator behavior.
    try expectNormalized("en", "well-known", "well known");
}

test "Filipino diacritics and enye fold, unless accents are preserved" {
    try expectSame("tl", "Sa Parañaque si Santo Niño, bakâ pô.", "sa paranaque si santo nino baka po");
    try expectSame("ceb", "Taga-Cebú ko, salamat kaayo.", "tagacebu ko salamat kaayo");
    const kept = try evaluateWithOptions(std.testing.allocator, "Parañaque", "Paranaque", .{ .language = "tl", .accents = .preserve });
    try std.testing.expect(!kept.exact_match);
}

test "Tagalog, Cebuano and Spanish-loan number words match digits and English" {
    try expectNormalized("tl", "dalawampu't isang piso", "21 pesos");
    try expectSame("tl", "dalawampu't isang piso", "21 pesos");
    try expectSame("tl", "dalawampu at isa", "twenty one");
    try expectSame("tl", "apat na raan at lima", "405");
    try expectSame("tl", "isang libo't dalawang daan", "1,200");
    try expectSame("tl", "labing-isa", "11");
    try expectSame("tl", "labing isa", "eleven");
    try expectSame("tl", "labinlima", "15");
    try expectSame("tl", "sampu", "10");
    try expectSame("tl", "limandaan", "five hundred");
    try expectSame("tl", "isang daang piso", "100 pesos");
    try expectSame("tl", "ika-5 na araw", "fifth na araw");
    try expectSame("tl", "ikalima na araw", "5th na araw");
    try expectSame("tl", "ikalawa at pangatlo", "2nd at 3rd");
    try expectSame("tl", "alas singko", "alas 5");
    try expectSame("tl", "bente singko pesos", "₱25");
    try expectSame("tl", "₱1,500", "isang libo at limandaang piso");
    try expectSame("ceb", "napulog usa", "11");
    try expectSame("ceb", "napulo ug usa", "eleven");
    try expectSame("ceb", "kawhaan ug lima", "25");
    try expectSame("ceb", "usa ka gatos", "100");
    try expectSame("ceb", "duha ka libo", "2000");
    try expectSame("ceb", "upat ka bata", "4 ka bata");
    try expectSame("ceb", "kap-atan", "40");
    // `daan` means old in Cebuano and `tulo` means drip in Tagalog.
    try expectNormalized("ceb", "daan nga balay", "daan nga balay");
    try expectNormalized("tl", "tulo ang gripo", "tulo ang gripo");
    // A number before a noun keeps its linker.
    try expectNormalized("tl", "apat na bata", "4 na bata");
}

test "WER, CER and S/I/D breakdowns on Tagalog, Cebuano, PH English and Taglish" {
    const a = std.testing.allocator;
    const tl = try evaluateWithOptions(a, "Pupunta ako sa palengke bukas ng umaga.", "pupunta ko sa bukas ng umaga po", .{ .language = "tl" });
    try std.testing.expectEqual(@as(usize, 7), tl.ref_words);
    try std.testing.expectEqual(@as(usize, 1), tl.substitutions);
    try std.testing.expectEqual(@as(usize, 1), tl.insertions);
    try std.testing.expectEqual(@as(usize, 1), tl.deletions);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0 / 7.0), tl.wer, 1e-12);
    try std.testing.expectEqual(@as(usize, 38), tl.ref_chars);
    try std.testing.expectEqual(@as(usize, 13), tl.char_edits);
    try std.testing.expectApproxEqAbs(@as(f64, 13.0 / 38.0), tl.cer, 1e-12);

    const ceb = try evaluateWithOptions(a, "Moadto ko sa merkado ugma sa buntag.", "moadto ako sa merkado ugma buntag", .{ .language = "ceb" });
    try std.testing.expectEqual(@as(usize, 1), ceb.substitutions);
    try std.testing.expectEqual(@as(usize, 0), ceb.insertions);
    try std.testing.expectEqual(@as(usize, 1), ceb.deletions);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 7.0), ceb.wer, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 / 35.0), ceb.cer, 1e-12);

    const en = try evaluateWithOptions(a, "Can you open the aircon? It's so hot.", "can you open the air con it is so hot", .{ .language = "en-PH" });
    try std.testing.expectEqual(@as(usize, 9), en.ref_words);
    try std.testing.expectEqual(@as(usize, 1), en.substitutions);
    try std.testing.expectEqual(@as(usize, 1), en.insertions);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 9.0), en.wer, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 36.0), en.cer, 1e-12);
    try std.testing.expect((try evaluateWithOptions(a, "I'll fall in line at the mall later, okay?", "i will fall in line at the mall later ok", .{ .language = "en-PH" })).exact_match);

    const taglish = try evaluateWithOptions(a, "Na-late ako kasi traffic sa EDSA kanina.", "nalate ako kasi trapik sa edsa kanina", .{ .language = "tl,en" });
    try std.testing.expectEqual(@as(usize, 7), taglish.ref_words);
    try std.testing.expectEqual(@as(usize, 1), taglish.substitutions);
    try std.testing.expectEqual(@as(usize, 0), taglish.insertions + taglish.deletions);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 7.0), taglish.wer, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0 / 38.0), taglish.cer, 1e-12);
    try std.testing.expect((try evaluateWithOptions(a, "Nag-meeting kami kanina, then I'll send the report bukas ng alas tres.", "nagmeeting kami kanina then i will send the report bukas ng alas 3", .{ .language = "taglish" })).exact_match);
    try std.testing.expect((try evaluateWithOptions(a, "Nagkita mi ganina, unya I'll call you ugma sa alas singko.", "nagkita mi ganina unya i will call you ugma sa alas 5", .{ .language = "bislish" })).exact_match);
}
