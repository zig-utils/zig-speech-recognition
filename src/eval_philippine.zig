//! Filipino, Tagalog and Cebuano normalization for WER and CER, including the
//! English loans of Taglish and Bislish.
const std = @import("std");
const eval = @import("eval.zig");
const tok_mod = @import("model/tokenizer.zig");
const unicode = @import("unicode.zig");

/// Filipino, Tagalog and Cebuano share one normalizer with per-language words.
/// A candidate list such as `tl,en` scores with the first Philippine language.
pub const Variety = enum { tl, ceb };

pub fn variety(language: ?[]const u8) ?Variety {
    var parts = std.mem.splitScalar(u8, language orelse return null, ',');
    while (parts.next()) |part| {
        const r = tok_mod.resolveLanguage(part) orelse continue;
        if (std.mem.eql(u8, r.tag, "ceb")) return .ceb;
        if (std.mem.eql(u8, r.tag, "tl")) return .tl;
    }
    return null;
}

const Scope = enum { both, tl, ceb };
fn inScope(scope: Scope, lang: Variety) bool {
    return scope == .both or (scope == .tl and lang == .tl) or (scope == .ceb and lang == .ceb);
}

/// Elided and contracted spellings expand to their full forms, like English
/// `don't` -> `do not`. Bare spellings that ASR emits without the apostrophe
/// map to the same form. English words (`to`, `no`) only match with the mark.
fn philippineWord(tok: []const u8, lang: Variety) ?[]const u8 {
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
fn philippineNumber(tok: []const u8, lang: Variety) ?[]const u8 {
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

fn numeric(tok: []const u8, lang: Variety) bool {
    if (cardinal(tok) or philippineNumber(tok, lang) != null) return true;
    const nw = eval.lookupNumberWord(tok) orelse return false;
    return nw.kind != .ordinal;
}

/// `ika-5`, `ikalima`, `ikalawa`, `pangalawa` and `una` score like `5th`, `fifth`.
fn philippineOrdinal(a: std.mem.Allocator, tok: []const u8, lang: Variety) !?[]const u8 {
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
        const nw = eval.lookupNumberWord(word) orelse return null;
        if (nw.kind != .unit and nw.kind != .teen and nw.kind != .ten) return null;
        break :blk nw.val;
    };
    return try std.fmt.allocPrint(a, "{d}{s}", .{ value, eval.ordinalSuffix(value) });
}

/// Pass 1 for Filipino and Cebuano: expand contractions and linkers, remove
/// elision marks, map number words, and join full reduplications.
fn philippineTokens(a: std.mem.Allocator, words: []const []const u8, lang: Variety, out: *std.ArrayList([]const u8)) !void {
    var expanded: std.ArrayList([]const u8) = .empty;
    for (words) |raw| {
        if (philippineWord(raw, lang)) |w| {
            try appendWords(a, &expanded, w);
            continue;
        }
        const tok = std.mem.trim(u8, raw, "'");
        if (tok.len == 0 or eval.isFiller(tok)) continue;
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
            next_word != null and (if (philippineNumber(next_word.?, lang)) |w| (eval.lookupNumberWord(w) orelse eval.NumWord{ .val = 0, .kind = .scale }).kind == .unit else false);
        if (if (teen_prefix) @as(?[]const u8, "ten") else philippineNumber(tok, lang)) |word| {
            const nw = eval.lookupNumberWord(word);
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
    const mapped = eval.mapContractionOrSpelling(tok);
    return if (mapped.ptr == tok.ptr) null else mapped;
}

/// Normalize case-folded Philippine text. Digits, English loans and currency
/// follow the English rules, so Taglish and Bislish score like their parts.
pub fn normalize(allocator: std.mem.Allocator, raw: []const u8, lang: Variety, opts: eval.Options) ![]u8 {
    // Tokens borrow `clean` and any strings that expansion creates.
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var clean: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < raw.len) {
        if (std.ascii.isDigit(raw[i])) {
            i += try eval.numberLiteral(arena, &clean, raw[i..], false, false);
            continue;
        }
        const len = std.unicode.utf8ByteSequenceLength(raw[i]) catch return error.InvalidUtf8;
        const prev = if (i > 0) raw[i - 1] else @as(u8, ' ');
        const cp = std.unicode.utf8Decode(raw[i..][0..len]) catch return error.InvalidUtf8;
        i += len;
        const next = if (i < raw.len) raw[i] else @as(u8, ' ');
        // Keep apostrophes until contractions are expanded.
        if (cp == '\'' or cp == 0x2019) {
            try clean.append(arena, '\'');
        } else if (std.ascii.isDigit(next) and !std.ascii.isAlphanumeric(prev) and (cp == '-' or cp == '+' or cp == 0x2212)) {
            // A signed literal stays distinct from an unsigned one.
            try clean.append(arena, if (cp == '+') '+' else '-');
        } else if ((cp == '-' or cp == 0x2010 or cp == 0x2011) and (std.ascii.isAlphabetic(prev) or prev >= 0x80) and (std.ascii.isAlphanumeric(next) or next >= 0x80)) {
            // Affixes and reduplications join: mag-aral, araw-araw, ika-5.
        } else if (cp == '$' or cp == '%' or cp == '€' or cp == '£' or cp == '₱' or !(unicode.isPunctuation(cp) or unicode.isWhitespace(cp))) {
            try clean.appendSlice(arena, raw[i - len .. i]);
        } else try clean.append(arena, ' ');
    }

    var toks: std.ArrayList([]const u8) = .empty;
    var pending: std.ArrayList([]const u8) = .empty;
    var it = std.mem.tokenizeScalar(u8, clean.items, ' ');
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, "'");
        if (tok.len == 0 or eval.isFiller(tok)) continue;
        const amount = currency(tok) orelse {
            const mapped = if (opts.locale_token) |func| func(@tagName(lang), raw_tok) else null;
            try pending.append(arena, mapped orelse raw_tok);
            continue;
        };
        try philippineTokens(arena, pending.items, lang, &toks);
        pending.clearRetainingCapacity();
        try toks.appendSlice(arena, &amount);
    }
    try philippineTokens(arena, pending.items, lang, &toks);
    return eval.composeTokens(allocator, toks.items, false);
}

/// `₱25`, `$25` and `50%` read as an amount followed by its unit.
fn currency(tok: []const u8) ?[2][]const u8 {
    const symbols = [_][2][]const u8{ .{ "₱", "pesos" }, .{ "$", "dollars" }, .{ "€", "euros" }, .{ "£", "pounds" } };
    for (symbols) |s| {
        if (tok.len > s[0].len and std.mem.startsWith(u8, tok, s[0]) and std.ascii.isDigit(tok[s[0].len])) return .{ tok[s[0].len..], s[1] };
    }
    if (tok.len > 1 and tok[tok.len - 1] == '%' and std.ascii.isDigit(tok[0])) return .{ tok[0 .. tok.len - 1], "%" };
    return null;
}

fn expectNormalized(lang: []const u8, input: []const u8, expected: []const u8) !void {
    const a = std.testing.allocator;
    const got = try eval.normalizeWithOptions(a, input, .{ .language = lang });
    defer a.free(got);
    try std.testing.expectEqualStrings(expected, got);
}

fn expectSame(lang: []const u8, ref: []const u8, hyp: []const u8) !void {
    const s = try eval.evaluateWithOptions(std.testing.allocator, ref, hyp, .{ .language = lang });
    if (!s.exact_match) {
        const a = std.testing.allocator;
        const nr = try eval.normalizeWithOptions(a, ref, .{ .language = lang });
        defer a.free(nr);
        const nh = try eval.normalizeWithOptions(a, hyp, .{ .language = lang });
        defer a.free(nh);
        std.debug.print("[{s}] ref='{s}' hyp='{s}'\n", .{ lang, nr, nh });
        return error.TestExpectedEqual;
    }
    try std.testing.expectEqual(@as(f64, 0), s.wer);
    try std.testing.expectEqual(@as(f64, 0), s.cer);
}

test "Filipino and Cebuano language tags select the Philippine normalizer" {
    for ([_][]const u8{ "tl", "fil", "fil-PH", "tagalog", "filipino", "taglish", "tl,en" }) |l| try std.testing.expectEqual(Variety.tl, variety(l).?);
    for ([_][]const u8{ "ceb", "cebuano", "bisaya", "ceb-PH", "bislish", "en,ceb" }) |l| try std.testing.expectEqual(Variety.ceb, variety(l).?);
    for ([_][]const u8{ "en", "en-PH", "ms", "id", "es", "xx" }) |l| try std.testing.expect(variety(l) == null);
    try std.testing.expect(variety(null) == null);
    try std.testing.expect((eval.Options{ .language = "fil-PH" }).stripAccents());
    try std.testing.expect((eval.Options{ .language = "ceb" }).stripAccents());
    try std.testing.expect((eval.Options{ .language = "en-PH" }).stripAccents());
    try std.testing.expect(!(eval.Options{ .language = "vi" }).stripAccents());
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
    const s = try eval.evaluateWithOptions(std.testing.allocator, "Mag-aral tayo araw-araw", "mag aral tayo araw araw", .{ .language = "tl" });
    try std.testing.expectEqual(@as(usize, 3), s.ref_words);
    try std.testing.expectEqual(@as(usize, 1), s.substitutions);
    try std.testing.expectEqual(@as(usize, 1), s.insertions);
    // English mode keeps the previous separator behavior.
    try expectNormalized("en", "well-known", "well known");
}

test "Filipino diacritics and enye fold, unless accents are preserved" {
    try expectSame("tl", "Sa Parañaque si Santo Niño, bakâ pô.", "sa paranaque si santo nino baka po");
    try expectSame("ceb", "Taga-Cebú ko, salamat kaayo.", "tagacebu ko salamat kaayo");
    const kept = try eval.evaluateWithOptions(std.testing.allocator, "Parañaque", "Paranaque", .{ .language = "tl", .accents = .preserve });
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
    const tl = try eval.evaluateWithOptions(a, "Pupunta ako sa palengke bukas ng umaga.", "pupunta ko sa bukas ng umaga po", .{ .language = "tl" });
    try std.testing.expectEqual(@as(usize, 7), tl.ref_words);
    try std.testing.expectEqual(@as(usize, 1), tl.substitutions);
    try std.testing.expectEqual(@as(usize, 1), tl.insertions);
    try std.testing.expectEqual(@as(usize, 1), tl.deletions);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0 / 7.0), tl.wer, 1e-12);
    try std.testing.expectEqual(@as(usize, 38), tl.ref_chars);
    try std.testing.expectEqual(@as(usize, 13), tl.char_edits);
    try std.testing.expectApproxEqAbs(@as(f64, 13.0 / 38.0), tl.cer, 1e-12);

    const ceb = try eval.evaluateWithOptions(a, "Moadto ko sa merkado ugma sa buntag.", "moadto ako sa merkado ugma buntag", .{ .language = "ceb" });
    try std.testing.expectEqual(@as(usize, 1), ceb.substitutions);
    try std.testing.expectEqual(@as(usize, 0), ceb.insertions);
    try std.testing.expectEqual(@as(usize, 1), ceb.deletions);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 7.0), ceb.wer, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 / 35.0), ceb.cer, 1e-12);

    const en = try eval.evaluateWithOptions(a, "Can you open the aircon? It's so hot.", "can you open the air con it is so hot", .{ .language = "en-PH" });
    try std.testing.expectEqual(@as(usize, 9), en.ref_words);
    try std.testing.expectEqual(@as(usize, 1), en.substitutions);
    try std.testing.expectEqual(@as(usize, 1), en.insertions);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 9.0), en.wer, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 36.0), en.cer, 1e-12);
    try std.testing.expect((try eval.evaluateWithOptions(a, "I'll fall in line at the mall later, okay?", "i will fall in line at the mall later ok", .{ .language = "en-PH" })).exact_match);

    const taglish = try eval.evaluateWithOptions(a, "Na-late ako kasi traffic sa EDSA kanina.", "nalate ako kasi trapik sa edsa kanina", .{ .language = "tl,en" });
    try std.testing.expectEqual(@as(usize, 7), taglish.ref_words);
    try std.testing.expectEqual(@as(usize, 1), taglish.substitutions);
    try std.testing.expectEqual(@as(usize, 0), taglish.insertions + taglish.deletions);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 7.0), taglish.wer, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0 / 38.0), taglish.cer, 1e-12);
    try std.testing.expect((try eval.evaluateWithOptions(a, "Nag-meeting kami kanina, then I'll send the report bukas ng alas tres.", "nagmeeting kami kanina then i will send the report bukas ng alas 3", .{ .language = "taglish" })).exact_match);
    try std.testing.expect((try eval.evaluateWithOptions(a, "Nagkita mi ganina, unya I'll call you ugma sa alas singko.", "nagkita mi ganina unya i will call you ugma sa alas 5", .{ .language = "bislish" })).exact_match);
}
