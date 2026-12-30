//! Full Whisper GPT-2 Byte-Level BPE tokenizer (50,257 English-only `.en`, 51,865 multilingual
//! v1/v2 with 99 languages, 51,866 multilingual v3/v3-turbo with 100 languages including Cantonese
//! `yue`), special token arithmetic, exact OpenAI `non_speech_tokens` suppression set, streaming
//! UTF-8-safe detokenizer, and BPE encoder for `--prompt` and `--hotword` biasing.
const std = @import("std");

pub const LanguageInfo = struct {
    code: []const u8,
    name: []const u8,
};

/// Official OpenAI Whisper 100-language table (v1/v2 use indices 0..99, v3/v3-turbo use 0..100).
pub const languages = [_]LanguageInfo{
    .{ .code = "en", .name = "english" },
    .{ .code = "zh", .name = "chinese" },
    .{ .code = "de", .name = "german" },
    .{ .code = "es", .name = "spanish" },
    .{ .code = "ru", .name = "russian" },
    .{ .code = "ko", .name = "korean" },
    .{ .code = "fr", .name = "french" },
    .{ .code = "ja", .name = "japanese" },
    .{ .code = "pt", .name = "portuguese" },
    .{ .code = "tr", .name = "turkish" },
    .{ .code = "pl", .name = "polish" },
    .{ .code = "ca", .name = "catalan" },
    .{ .code = "nl", .name = "dutch" },
    .{ .code = "ar", .name = "arabic" },
    .{ .code = "sv", .name = "swedish" },
    .{ .code = "it", .name = "italian" },
    .{ .code = "id", .name = "indonesian" },
    .{ .code = "hi", .name = "hindi" },
    .{ .code = "fi", .name = "finnish" },
    .{ .code = "vi", .name = "vietnamese" },
    .{ .code = "he", .name = "hebrew" },
    .{ .code = "uk", .name = "ukrainian" },
    .{ .code = "el", .name = "greek" },
    .{ .code = "ms", .name = "malay" },
    .{ .code = "cs", .name = "czech" },
    .{ .code = "ro", .name = "romanian" },
    .{ .code = "da", .name = "danish" },
    .{ .code = "hu", .name = "hungarian" },
    .{ .code = "ta", .name = "tamil" },
    .{ .code = "no", .name = "norwegian" },
    .{ .code = "th", .name = "thai" },
    .{ .code = "ur", .name = "urdu" },
    .{ .code = "hr", .name = "croatian" },
    .{ .code = "bg", .name = "bulgarian" },
    .{ .code = "lt", .name = "lithuanian" },
    .{ .code = "la", .name = "latin" },
    .{ .code = "mi", .name = "maori" },
    .{ .code = "ml", .name = "malayalam" },
    .{ .code = "cy", .name = "welsh" },
    .{ .code = "sk", .name = "slovak" },
    .{ .code = "te", .name = "telugu" },
    .{ .code = "fa", .name = "persian" },
    .{ .code = "lv", .name = "latvian" },
    .{ .code = "bn", .name = "bengali" },
    .{ .code = "sr", .name = "serbian" },
    .{ .code = "az", .name = "azerbaijani" },
    .{ .code = "sl", .name = "slovenian" },
    .{ .code = "kn", .name = "kannada" },
    .{ .code = "et", .name = "estonian" },
    .{ .code = "mk", .name = "macedonian" },
    .{ .code = "br", .name = "breton" },
    .{ .code = "eu", .name = "basque" },
    .{ .code = "is", .name = "icelandic" },
    .{ .code = "hy", .name = "armenian" },
    .{ .code = "ne", .name = "nepali" },
    .{ .code = "mn", .name = "mongolian" },
    .{ .code = "bs", .name = "bosnian" },
    .{ .code = "kk", .name = "kazakh" },
    .{ .code = "sq", .name = "albanian" },
    .{ .code = "sw", .name = "swahili" },
    .{ .code = "gl", .name = "galician" },
    .{ .code = "mr", .name = "marathi" },
    .{ .code = "pa", .name = "punjabi" },
    .{ .code = "si", .name = "sinhala" },
    .{ .code = "km", .name = "khmer" },
    .{ .code = "sn", .name = "shona" },
    .{ .code = "yo", .name = "yoruba" },
    .{ .code = "so", .name = "somali" },
    .{ .code = "af", .name = "afrikaans" },
    .{ .code = "oc", .name = "occitan" },
    .{ .code = "ka", .name = "georgian" },
    .{ .code = "be", .name = "belarusian" },
    .{ .code = "tg", .name = "tajik" },
    .{ .code = "sd", .name = "sindhi" },
    .{ .code = "gu", .name = "gujarati" },
    .{ .code = "am", .name = "amharic" },
    .{ .code = "yi", .name = "yiddish" },
    .{ .code = "lo", .name = "lao" },
    .{ .code = "uz", .name = "uzbek" },
    .{ .code = "fo", .name = "faroese" },
    .{ .code = "ht", .name = "haitian creole" },
    .{ .code = "ps", .name = "pashto" },
    .{ .code = "tk", .name = "turkmen" },
    .{ .code = "nn", .name = "nynorsk" },
    .{ .code = "mt", .name = "maltese" },
    .{ .code = "sa", .name = "sanskrit" },
    .{ .code = "lb", .name = "luxembourgish" },
    .{ .code = "my", .name = "myanmar" },
    .{ .code = "bo", .name = "tibetan" },
    .{ .code = "tl", .name = "tagalog" },
    .{ .code = "mg", .name = "malagasy" },
    .{ .code = "as", .name = "assamese" },
    .{ .code = "tt", .name = "tatar" },
    .{ .code = "haw", .name = "hawaiian" },
    .{ .code = "ln", .name = "lingala" },
    .{ .code = "ha", .name = "hausa" },
    .{ .code = "ba", .name = "bashkir" },
    .{ .code = "jw", .name = "javanese" },
    .{ .code = "su", .name = "sundanese" },
    .{ .code = "yue", .name = "cantonese" },
};

/// How a requested language reaches the decoder. `code` selects the Whisper
/// language token. `tag` is the language reported in transcripts and differs
/// from `code` only for a proxied language. `steer` is a short orthography
/// prompt used when the caller gives no prompt and no history exists yet.
/// `name` is the canonical spelling: two hints with the same `name` decode
/// identically.
pub const ResolvedLanguage = struct {
    code: []const u8,
    tag: []const u8,
    name: []const u8,
    steer: ?[]const u8 = null,
};

/// Cebuano has no Whisper token. It is decoded with the Tagalog token, the
/// closest Central Philippine language in Whisper's training data, and a
/// Cebuano prompt keeps spelling and function words in Cebuano instead of
/// drifting toward Tagalog, Malay, Indonesian or Spanish.
pub const cebuano_steer = "Maayong buntag sa tanan. Unsa may atong hisgotan karon? Salamat kaayo.";
pub const taglish_steer = "Okay, so kailangan natin i-check 'yung schedule bago mag-meeting bukas.";
pub const bislish_steer = "Okay ra, pero kinahanglan nato i-check ang schedule before sa meeting ugma.";

const LanguageAlias = struct { names: []const []const u8, resolved: ResolvedLanguage };
const language_aliases = [_]LanguageAlias{
    .{ .names = &.{ "fil", "filipino", "pilipino", "tgl" }, .resolved = .{ .code = "tl", .tag = "tl", .name = "tl" } },
    .{ .names = &.{"taglish"}, .resolved = .{ .code = "tl", .tag = "tl", .name = "taglish", .steer = taglish_steer } },
    .{ .names = &.{ "ceb", "cebuano", "bisaya", "binisaya", "visayan", "sugbuanon" }, .resolved = .{ .code = "tl", .tag = "ceb", .name = "ceb", .steer = cebuano_steer } },
    .{ .names = &.{"bislish"}, .resolved = .{ .code = "tl", .tag = "ceb", .name = "bislish", .steer = bislish_steer } },
    .{ .names = &.{"eng"}, .resolved = .{ .code = "en", .tag = "en", .name = "en" } },
};

fn resolveExact(name: []const u8) ?ResolvedLanguage {
    for (language_aliases) |alias| for (alias.names) |n| {
        if (std.ascii.eqlIgnoreCase(n, name)) return alias.resolved;
    };
    for (languages) |lang| {
        if (std.ascii.eqlIgnoreCase(lang.code, name) or std.ascii.eqlIgnoreCase(lang.name, name)) return .{ .code = lang.code, .tag = lang.code, .name = lang.code };
    }
    return null;
}

/// Resolve a Whisper code, English language name, ISO 639-3 alias or BCP-47
/// tag (`fil-PH`, `en_PH`, `ceb-Latn-PH`). Well-formed script, region and
/// variant subtags are accepted and ignored. Returns null for unknown languages.
pub fn resolveLanguage(spec: []const u8) ?ResolvedLanguage {
    const name = std.mem.trim(u8, spec, " \t\r\n");
    if (resolveExact(name)) |r| return r;
    const cut = std.mem.indexOfAny(u8, name, "-_") orelse return null;
    if (std.mem.indexOfScalar(u8, name, if (name[cut] == '-') '_' else '-') != null) return null;
    // Qualifiers follow a two or three letter code, not a language name.
    return if (cut <= 3 and validSubtags(name[cut + 1 ..])) resolveExact(name[0..cut]) else null;
}

/// The Whisper language code that `spec` decodes with.
pub fn languageCode(spec: []const u8) ?[]const u8 {
    return (resolveLanguage(spec) orelse return null).code;
}

/// Whether every entry of a language or a candidate list such as `tl,en` is known.
pub fn knownLanguages(spec: []const u8) bool {
    var parts = std.mem.splitScalar(u8, spec, ',');
    while (parts.next()) |part| if (resolveLanguage(part) == null) return false;
    return true;
}

/// One optional script, then one optional region, then distinct variants.
fn validSubtags(tags: []const u8) bool {
    var parts = std.mem.splitAny(u8, tags, "-_");
    var script = false;
    var region = false;
    var variants: [16][]const u8 = undefined;
    var n: usize = 0;
    while (parts.next()) |sub| {
        if (sub.len < 2 or sub.len > 8) return false;
        var alpha = true;
        var numeric = true;
        for (sub) |c| {
            if (!std.ascii.isAlphanumeric(c)) return false;
            alpha = alpha and std.ascii.isAlphabetic(c);
            numeric = numeric and std.ascii.isDigit(c);
        }
        if (alpha and sub.len == 4 and !script and !region and n == 0) {
            script = true;
            continue;
        }
        if (!region and n == 0 and ((alpha and sub.len == 2) or (numeric and sub.len == 3))) {
            region = true;
            continue;
        }
        if (n == variants.len or sub.len < 4 or (sub.len == 4 and !std.ascii.isDigit(sub[0]))) return false;
        for (variants[0..n]) |known| if (std.ascii.eqlIgnoreCase(known, sub)) return false;
        variants[n] = sub;
        n += 1;
    }
    return true;
}

pub const SpecialTokens = struct {
    eot: u32,
    sot: u32,
    lang_start: u32,
    n_langs: u32,
    translate: u32,
    transcribe: u32,
    sot_lm: u32,
    sot_prev: u32,
    no_speech: u32,
    no_timestamps: u32,
    timestamp_begin: u32,
    is_multilingual: bool,

    pub fn fromVocabSize(n_vocab: u32) SpecialTokens {
        if (n_vocab >= 51_866) {
            // Multilingual v3 / large-v3-turbo (100 languages including yue)
            return .{
                .eot = 50_257,
                .sot = 50_258,
                .lang_start = 50_259,
                .n_langs = 100,
                .translate = 50_359,
                .transcribe = 50_360,
                .sot_lm = 50_361,
                .sot_prev = 50_362,
                .no_speech = 50_363,
                .no_timestamps = 50_364,
                .timestamp_begin = 50_365,
                .is_multilingual = true,
            };
        } else if (n_vocab >= 51_865) {
            // Multilingual v1 / v2 (99 languages)
            return .{
                .eot = 50_257,
                .sot = 50_258,
                .lang_start = 50_259,
                .n_langs = 99,
                .translate = 50_358,
                .transcribe = 50_359,
                .sot_lm = 50_360,
                .sot_prev = 50_361,
                .no_speech = 50_362,
                .no_timestamps = 50_363,
                .timestamp_begin = 50_364,
                .is_multilingual = true,
            };
        } else if (n_vocab >= 50_364) {
            // English-only (.en) — 51,864 tokens (retains the 99 unused language slots 50258..50356;
            // timestamp_begin = 50,363 so 50,363 + 1,501 = 51,864 exactly!).
            return .{
                .eot = 50_256,
                .sot = 50_257,
                .lang_start = 50_258,
                .n_langs = 0,
                .translate = 50_357,
                .transcribe = 50_358,
                .sot_lm = 50_359,
                .sot_prev = 50_360,
                .no_speech = 50_361,
                .no_timestamps = 50_362,
                .timestamp_begin = 50_363,
                .is_multilingual = false,
            };
        } else {
            // Compact/synthetic test vocabulary: place control & timestamp tokens within [0, n_vocab)
            const base = n_vocab -| 24;
            return .{
                .eot = base,
                .sot = @min(base + 1, n_vocab -| 1),
                .lang_start = @min(base + 1, n_vocab -| 1),
                .n_langs = 0,
                .translate = @min(base + 2, n_vocab -| 1),
                .transcribe = @min(base + 3, n_vocab -| 1),
                .sot_lm = @min(base + 4, n_vocab -| 1),
                .sot_prev = @min(base + 5, n_vocab -| 1),
                .no_speech = @min(base + 6, n_vocab -| 1),
                .no_timestamps = @min(base + 7, n_vocab -| 1),
                .timestamp_begin = @min(base + 8, n_vocab -| 1),
                .is_multilingual = false,
            };
        }
    }

    pub fn languageToken(self: SpecialTokens, code_or_name: []const u8) ?u32 {
        if (!self.is_multilingual) {
            return null;
        }
        const resolved = resolveLanguage(code_or_name) orelse return null;
        const limit = @min(@as(usize, self.n_langs), languages.len);
        for (languages[0..limit], 0..) |lang, idx| {
            if (std.mem.eql(u8, lang.code, resolved.code)) {
                return self.lang_start + @as(u32, @intCast(idx));
            }
        }
        return null;
    }

    pub fn languageCodeFromToken(self: SpecialTokens, tok: u32) ?[]const u8 {
        if (!self.is_multilingual or tok < self.lang_start) return null;
        const idx = tok - self.lang_start;
        if (idx >= self.n_langs or idx >= languages.len) return null;
        return languages[idx].code;
    }

    pub fn isTimestamp(self: SpecialTokens, tok: u32) bool {
        return tok >= self.timestamp_begin;
    }

    pub fn timestampMs(self: SpecialTokens, tok: u32) u32 {
        if (tok < self.timestamp_begin) return 0;
        return (tok - self.timestamp_begin) * 20;
    }
};

pub const Tokenizer = struct {
    /// Raw UTF-8 byte piece for each token id `0..tokens.len`.
    tokens: []const []const u8,
    /// Optional single contiguous backing slab owning all token byte slices (eliminates 51k mallocs!).
    token_slab: ?[]u8 = null,
    borrowed_tokens: bool = false,
    /// Reverse lookup map `piece -> token_id` for ranked byte-pair BPE encoding (`--prompt` / `--hotword`).
    piece_to_id: std.StringHashMap(u32),
    special: SpecialTokens,
    sentence_piece: bool = false,
    /// Precomputed OpenAI `non_speech_tokens` suppression list (token IDs).
    non_speech_tokens: []u32,
    space_token: u32 = 220,
    max_piece_len: usize = 0,

    pub fn initFromTokens(allocator: std.mem.Allocator, raw_tokens: [][]u8, n_vocab: u32) !Tokenizer {
        return initFromSlab(allocator, raw_tokens, null, n_vocab);
    }

    /// Initialize from a single contiguous `token_slab` backing all `raw_tokens` slices (1 malloc/free!).
    pub fn initFromSlab(allocator: std.mem.Allocator, raw_tokens: []const []const u8, token_slab: ?[]u8, n_vocab: u32) !Tokenizer {
        const special = SpecialTokens.fromVocabSize(n_vocab);
        var map = std.StringHashMap(u32).init(allocator);
        errdefer map.deinit();
        try map.ensureTotalCapacity(@intCast(raw_tokens.len));

        var max_len: usize = 0;
        var space_tok: u32 = 220;
        for (raw_tokens, 0..) |piece, i| {
            const id: u32 = @intCast(i);
            if (id < special.eot and piece.len > 0) {
                if (piece.len > max_len) max_len = piece.len;
                const gop = map.getOrPutAssumeCapacity(piece);
                if (!gop.found_existing) gop.value_ptr.* = id;
                if (piece.len == 1 and piece[0] == ' ') space_tok = id;
            }
        }

        const non_speech = try buildNonSpeechTokens(allocator, &map, raw_tokens, special);
        errdefer allocator.free(non_speech);

        return .{
            .tokens = raw_tokens,
            .token_slab = token_slab,
            .piece_to_id = map,
            .special = special,
            .non_speech_tokens = non_speech,
            .space_token = space_tok,
            .max_piece_len = max_len,
        };
    }

    /// Build a minimal synthetic tokenizer for unit tests.
    pub fn initSynthetic(allocator: std.mem.Allocator, vocab_size: u32) !Tokenizer {
        const toks = try allocator.alloc([]u8, vocab_size);
        var filled: usize = 0;
        errdefer {
            for (toks[0..filled]) |t| allocator.free(t);
            allocator.free(toks);
        }
        for (0..vocab_size) |i| {
            if (i < 128 and i >= 32) {
                const s = try allocator.alloc(u8, 1);
                s[0] = @intCast(i);
                toks[i] = s;
            } else {
                toks[i] = try std.fmt.allocPrint(allocator, "<t{d}>", .{i});
            }
            filled += 1;
        }
        return initFromTokens(allocator, toks, vocab_size);
    }

    pub fn deinit(self: *Tokenizer, allocator: std.mem.Allocator) void {
        if (self.token_slab) |slab| {
            allocator.free(slab);
        } else if (!self.borrowed_tokens) {
            for (self.tokens) |t| allocator.free(t);
        }
        allocator.free(self.tokens);
        self.piece_to_id.deinit();
        allocator.free(self.non_speech_tokens);
        self.* = undefined;
    }

    pub fn tokenBytes(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.tokens.len) return "";
        return self.tokens[id];
    }

    /// Moonshine uses SentencePiece text and byte fallback, with explicit
    /// control IDs. Padding and extra timestamp entries have no text.
    pub fn initSentencePiece(a: std.mem.Allocator, json: []const u8, size: usize, bos: u32, eos: u32) !Tokenizer {
        const doc = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer doc.deinit();
        if (doc.value != .object or bos >= size or eos >= size or bos == eos) return error.InvalidModel;
        const vocab = if (doc.value.object.get("model")) |m| blk: {
            if (m != .object) return error.InvalidModel;
            break :blk m.object.get("vocab") orelse return error.InvalidModel;
        } else doc.value;
        if (vocab != .object or vocab.object.count() > size or vocab.object.count() <= @max(bos, eos)) return error.InvalidModel;
        const pieces = try a.alloc([]u8, size);
        errdefer a.free(pieces);
        @memset(pieces, &.{});
        const seen = try a.alloc(bool, vocab.object.count());
        defer a.free(seen);
        @memset(seen, false);
        const slab = try a.alloc(u8, json.len);
        errdefer a.free(slab);
        var used: usize = 0;
        var it = vocab.object.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.* != .integer or entry.value_ptr.integer < 0 or entry.value_ptr.integer >= seen.len) return error.InvalidModel;
            const id: usize = @intCast(entry.value_ptr.integer);
            if (seen[id]) return error.InvalidModel;
            seen[id] = true;
            const key = entry.key_ptr.*;
            if (id == bos or id == eos or std.mem.eql(u8, key, "<unk>")) continue;
            const start = used;
            if (key.len == 6 and std.mem.startsWith(u8, key, "<0x") and key[5] == '>') {
                slab[used] = std.fmt.parseInt(u8, key[3..5], 16) catch return error.InvalidModel;
                used += 1;
            } else {
                var rest = key;
                while (rest.len > 0) {
                    const space = std.mem.startsWith(u8, rest, "▁");
                    slab[used] = if (space) ' ' else rest[0];
                    used += 1;
                    rest = rest[if (space) @as(usize, 3) else 1..];
                }
            }
            pieces[id] = slab[start..used];
        }
        const end: u32 = @intCast(size);
        return .{ .tokens = pieces, .token_slab = slab, .sentence_piece = true, .non_speech_tokens = &.{}, .piece_to_id = std.StringHashMap(u32).init(a), .special = .{ .sot = bos, .eot = eos, .lang_start = end, .n_langs = 0, .translate = end, .transcribe = end, .sot_lm = end, .sot_prev = end, .no_speech = end, .no_timestamps = end, .timestamp_begin = end, .is_multilingual = false } };
    }

    /// Decode a sequence of token IDs into a UTF-8 string, skipping special/timestamp tokens.
    pub fn decode(self: *const Tokenizer, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
        var total_bytes: usize = 0;
        for (ids) |id| {
            if ((self.sentence_piece or id < self.special.eot) and id < self.tokens.len) {
                total_bytes += self.tokens[id].len;
            }
        }
        const buf = try allocator.alloc(u8, total_bytes);
        var pos: usize = 0;
        for (ids) |id| {
            if ((self.sentence_piece or id < self.special.eot) and id < self.tokens.len) {
                const piece = self.tokens[id];
                @memcpy(buf[pos .. pos + piece.len], piece);
                pos += piece.len;
            }
        }
        const text = if (self.sentence_piece and buf.len != 0 and buf[0] == ' ') buf[1..] else buf;
        if (text.len == buf.len and std.unicode.utf8ValidateSlice(text)) return buf;
        defer allocator.free(buf);
        return validText(allocator, text);
    }

    const Class = enum { space, letter, number, symbol };
    fn classOf(cp: u21) Class {
        const unicode = @import("regex").unicode;
        if (unicode.isWhitespace(cp)) return .space;
        if (unicode.isLetter(cp)) return .letter;
        return switch (unicode.getGeneralCategory(cp)) {
            .Nd, .Nl, .No => .number,
            else => .symbol,
        };
    }

    // Whisper's contractions and optional leading ASCII space are separate
    // pre-tokenization rules. Adjacent BPE pairs cannot cross these boundaries.
    fn pieceLength(bytes: []const u8) usize {
        if (bytes[0] == '\'') {
            for ([_][]const u8{ "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" }) |suffix| {
                if (std.mem.startsWith(u8, bytes, suffix)) return suffix.len;
            }
        }
        var it = (std.unicode.Utf8View.initUnchecked(bytes)).iterator();
        const first = it.nextCodepoint().?;
        var kind = classOf(first);
        var end = it.i;
        var last = end;
        while (it.nextCodepoint()) |cp| {
            const next = classOf(cp);
            if (end == 1 and first == ' ' and next != .space) kind = next;
            if (next != kind) {
                if (kind == .space and last != end) return last;
                break;
            }
            last = end;
            end = it.i;
        }
        return end;
    }

    const Link = struct { prev: usize, next: usize };
    const Pair = struct {
        rank: u32,
        left: usize,
        right: usize,
        end: usize,
        fn order(_: void, a: Pair, b: Pair) std.math.Order {
            return if (a.rank == b.rank) std.math.order(a.left, b.left) else std.math.order(a.rank, b.rank);
        }
    };
    const Heap = std.PriorityQueue(Pair, void, Pair.order);
    fn enqueue(self: *const Tokenizer, a: std.mem.Allocator, heap: *Heap, links: []Link, part: []const u8, i: usize) !void {
        if (i >= part.len) return;
        const j = links[i].next;
        if (j >= part.len) return;
        const end = links[j].next;
        if (end - i > self.max_piece_len) return;
        const rank = self.piece_to_id.get(part[i..end]) orelse return;
        try heap.push(a, .{ .rank = rank, .left = i, .right = j, .end = end });
    }

    fn encodeLong(self: *const Tokenizer, a: std.mem.Allocator, part: []const u8, out: *std.ArrayList(u32)) !void {
        const links = try a.alloc(Link, part.len);
        defer a.free(links);
        var heap: Heap = .empty;
        defer heap.deinit(a);
        for (links, 0..) |*link, i| link.* = .{ .prev = if (i == 0) part.len else i - 1, .next = i + 1 };
        for (0..part.len - 1) |i| try self.enqueue(a, &heap, links, part, i);
        while (heap.pop()) |pair| {
            // An adjacent merge invalidates a queued pair. Endpoints only
            // move forward, so stale entries never need a heap search.
            const i = pair.left;
            const j = pair.right;
            if (links[i].next != j or links[j].next != pair.end) continue;
            links[i].next = pair.end;
            links[j].next = 0;
            if (pair.end < part.len) links[pair.end].prev = i;
            try self.enqueue(a, &heap, links, part, links[i].prev);
            try self.enqueue(a, &heap, links, part, i);
        }
        var i: usize = 0;
        while (i < part.len) : (i = links[i].next) try out.append(a, self.piece_to_id.get(part[i..links[i].next]) orelse return error.UnmappedByte);
    }

    /// Match the initial space token used by Whisper word-boundary BPE.
    pub fn encodeTrainingTarget(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8) ![]u32 {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0) return error.MissingTranscript;
        var view = try std.unicode.Utf8View.init(trimmed);
        var it = view.iterator();
        if (@import("../unicode.zig").isCjkOrNonSpaced(it.nextCodepoint().?)) return self.encode(a, trimmed);
        const padded = try std.mem.concat(a, u8, &.{ " ", trimmed });
        defer a.free(padded);
        return self.encode(a, padded);
    }

    pub fn encode(self: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        var bounds: std.ArrayList(usize) = .empty;
        defer bounds.deinit(allocator);
        var pos: usize = 0;
        while (pos < text.len) {
            const n = pieceLength(text[pos..]);
            const part = text[pos..][0..n];
            pos += n;
            if (self.piece_to_id.get(part)) |id| {
                try out.append(allocator, id);
                continue;
            }
            if (n > 64) {
                try self.encodeLong(allocator, part, &out);
                continue;
            }
            try bounds.resize(allocator, n + 1);
            for (bounds.items, 0..) |*b, i| b.* = i;
            while (bounds.items.len > 2) {
                var rank: u32 = std.math.maxInt(u32);
                var best: usize = 0;
                for (0..bounds.items.len - 2) |i| {
                    const pair = part[bounds.items[i]..bounds.items[i + 2]];
                    if (pair.len > self.max_piece_len) continue;
                    const id = self.piece_to_id.get(pair) orelse continue;
                    if (id < rank) {
                        rank = id;
                        best = i + 1;
                    }
                }
                if (best == 0) break;
                _ = bounds.orderedRemove(best);
            }
            for (0..bounds.items.len - 1) |i| {
                const token = part[bounds.items[i]..bounds.items[i + 1]];
                try out.append(allocator, self.piece_to_id.get(token) orelse return error.UnmappedByte);
            }
        }
        return out.toOwnedSlice(allocator);
    }
};

/// Construct OpenAI Whisper's exact `non_speech_tokens` suppression set (`suppress_tokens = [-1]`):
/// symbols, brackets, musical notes, dashes, quotes, etc. that produce hallucinated annotations.
fn buildNonSpeechTokens(
    allocator: std.mem.Allocator,
    map: *const std.StringHashMap(u32),
    tokens: []const []const u8,
    special: SpecialTokens,
) ![]u32 {
    const symbols = [_][]const u8{
        "\"", "#",  "(",   ")",   "*",  "+",   "/",  ":",  ";",  "<",
        "=",  ">",  "@",   "[",   "\\", "]",   "^",  "_",  "`",  "{",
        "|",  "}",  "~",
        "「",
        "」",
        "『",
        "』",
        "<<", ">>", "<<<", ">>>", "--", "---", "-(", "-[", "('", "(\"",
        "((", "))", "(((", ")))", "[[", "]]",  "{{", "}}",
        "♪♪",
        "♪♪♪",
        "♪",
        "♫",
        "♩",
        "♬",
        "♭",
        "♮",
        "♯",
    };

    var set = std.AutoHashMap(u32, void).init(allocator);
    defer set.deinit();

    // Always suppress control special tokens during text decoding (except EOT and timestamps)
    if (special.sot < tokens.len) try set.put(special.sot, {});
    if (special.translate < tokens.len) try set.put(special.translate, {});
    if (special.transcribe < tokens.len) try set.put(special.transcribe, {});
    if (special.sot_lm < tokens.len) try set.put(special.sot_lm, {});
    if (special.sot_prev < tokens.len) try set.put(special.sot_prev, {});
    if (special.no_speech < tokens.len) try set.put(special.no_speech, {});

    var pref_buf: [16]u8 = undefined;
    for (symbols) |sym| {
        if (map.get(sym)) |id| try set.put(id, {});
        if (sym.len + 1 <= pref_buf.len) {
            pref_buf[0] = ' ';
            @memcpy(pref_buf[1 .. 1 + sym.len], sym);
            if (map.get(pref_buf[0 .. 1 + sym.len])) |id| try set.put(id, {});
        }
    }

    for ([_][]const u8{ " -", " '" }) |piece| if (map.get(piece)) |id| try set.put(id, {});
    // A split musical symbol shares the U+26xx prefix. Suppress the
    // actual first BPE token for each spelling, including the space form.
    const temp = Tokenizer{ .tokens = tokens, .special = special, .piece_to_id = map.*, .non_speech_tokens = &.{}, .max_piece_len = 4 };
    for ([_][]const u8{ "♩", "♪", "♫", "♬", "♭", "♮", "♯" }) |sym| {
        pref_buf[0] = ' ';
        @memcpy(pref_buf[1..4], sym);
        for (0..2) |start| {
            const ids = temp.encode(allocator, pref_buf[start..4]) catch |err| switch (err) {
                error.UnmappedByte => continue,
                else => return err,
            };
            defer allocator.free(ids);
            if (ids.len != 0) try set.put(ids[0], {});
        }
    }

    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(allocator);
    var it = set.keyIterator();
    while (it.next()) |k| try list.append(allocator, k.*);
    std.mem.sort(u32, list.items, {}, std.sort.asc(u32));
    return list.toOwnedSlice(allocator);
}

/// Convert GPT-2 byte-level BPE unicode codepoint string (used in HuggingFace `vocab.json` /
/// `tokenizer.json`) into raw UTF-8 bytes.
pub fn decodeGpt2BpeToken(allocator: std.mem.Allocator, unicode_str: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var i: usize = 0;
    while (i < unicode_str.len) {
        const len = std.unicode.utf8ByteSequenceLength(unicode_str[i]) catch {
            try out.append(allocator, unicode_str[i]);
            i += 1;
            continue;
        };
        if (i + len > unicode_str.len) break;
        const cp = std.unicode.utf8Decode(unicode_str[i .. i + len]) catch {
            try out.append(allocator, unicode_str[i]);
            i += 1;
            continue;
        };
        i += len;
        if (gpt2UnicodeToByte(cp)) |b| {
            try out.append(allocator, b);
        } else {
            var tmp: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &tmp) catch continue;
            try out.appendSlice(allocator, tmp[0..n]);
        }
    }
    return out.toOwnedSlice(allocator);
}

fn gpt2UnicodeToByte(cp: u21) ?u8 {
    if ((cp >= 33 and cp <= 126) or (cp >= 161 and cp <= 172) or (cp >= 174 and cp <= 255)) {
        return @intCast(cp);
    }
    if (cp >= 256 and cp < 256 + 68) {
        // Inverse of GPT-2 bytes_to_unicode() order: 0..32 (33), 127..160 (34), 173 (1)
        const idx = cp - 256;
        if (idx <= 32) return @intCast(idx);
        if (idx <= 32 + 34) return @intCast(127 + (idx - 33));
        return 173;
    }
    return null;
}

test "SpecialTokens and GPT-2 BPE decoding" {
    const a = std.testing.allocator;
    const v3 = SpecialTokens.fromVocabSize(51_866);
    try std.testing.expectEqual(@as(u32, 50_258), v3.sot);
    try std.testing.expectEqual(@as(u32, 50_259), v3.languageToken("en").?);
    try std.testing.expectEqual(@as(u32, 50_358), v3.languageToken("yue").?);
    try std.testing.expectEqualStrings("de", v3.languageCodeFromToken(v3.languageToken("german").?).?);
    try std.testing.expectEqual(@as(u32, 1000), v3.timestampMs(v3.timestamp_begin + 50));

    // Ġ (U+0120 = 288 -> idx 32 -> space 0x20) + "hello"
    const decoded = try decodeGpt2BpeToken(a, "\xc4\xa0hello");
    defer a.free(decoded);
    try std.testing.expectEqualStrings(" hello", decoded);
}

test "ranked BPE respects byte ranks, contractions, accents and leading spaces" {
    const a = std.testing.allocator;
    const pieces = [_][]const u8{ "a", "b", "c", "bc", "ab", " ", " a", "'", "s", "'s", "a's", "\xc3", "\xa9", "é", "abc!" };
    const raw = try a.alloc([]u8, pieces.len);
    for (raw, pieces) |*dst, src| dst.* = try a.dupe(u8, src);
    var tok = try Tokenizer.initFromTokens(a, raw, 64);
    defer tok.deinit(a);
    const ids = try tok.encode(a, "abc a's é");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 3, 6, 9, 5, 13 }, ids);
    try std.testing.expectError(error.UnmappedByte, tok.encode(a, "z"));
}

pub fn validText(a: std.mem.Allocator, bytes: []const u8) ![]u8 {
    if (std.unicode.utf8ValidateSlice(bytes)) return a.dupe(u8, bytes);
    var result: std.ArrayList(u8) = .empty;
    errdefer result.deinit(a);
    var i: usize = 0;
    while (i < bytes.len) {
        const n = std.unicode.utf8ByteSequenceLength(bytes[i]) catch 1;
        if (i + n <= bytes.len and std.unicode.utf8ValidateSlice(bytes[i..][0..n])) {
            try result.appendSlice(a, bytes[i..][0..n]);
            i += n;
        } else {
            try result.appendSlice(a, "�");
            i += 1;
            while (i < bytes.len and bytes[i] & 0xc0 == 0x80) i += 1;
        }
    }
    return result.toOwnedSlice(a);
}

test "SentencePiece decodes high IDs, byte fallback and truncated scalars" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.initSentencePiece(a,
        \\{"model":{"vocab":{"<unk>":0,"<s>":1,"</s>":2,"<0xC3>":3,"<0xA9>":4,"▁caf":5}}}
    , 6, 1, 2);
    defer tok.deinit(a);
    const full = try tok.decode(a, &.{ 1, 5, 3, 4, 2 });
    defer a.free(full);
    try std.testing.expectEqualStrings("café", full);
    const cut = try tok.decode(a, &.{ 5, 3 });
    defer a.free(cut);
    try std.testing.expectEqualStrings("caf�", cut);
}

test "long BPE merges preserve rank and leftmost tie order" {
    const a = std.testing.allocator;
    const pieces = try a.alloc([]u8, 6);
    for (pieces, [_][]const u8{ "a", "aa", "aaaa", "'", " -", " '" }) |*p, word| p.* = try a.dupe(u8, word);
    var tok = try Tokenizer.initFromTokens(a, pieces, 64);
    defer tok.deinit(a);
    const bytes: [1027]u8 = @splat(97);
    const ids = try tok.encode(a, &bytes);
    defer a.free(ids);
    try std.testing.expectEqual(258, ids.len);
    for (ids[0..256]) |id| try std.testing.expectEqual(2, id);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, ids[256..]);
    try std.testing.expect(std.mem.indexOfScalar(u32, tok.non_speech_tokens, 3) == null);
    try std.testing.expect(std.mem.indexOfScalar(u32, tok.non_speech_tokens, 4) != null);
}

test "Philippine language aliases resolve to Whisper tokens and reported tags" {
    const v3 = SpecialTokens.fromVocabSize(51_866);
    const v2 = SpecialTokens.fromVocabSize(51_865);
    const tl = v3.languageToken("tl").?;
    for ([_][]const u8{ "tl", "TL", "tagalog", "Tagalog", "fil", "FIL", "filipino", "Filipino", "pilipino", "tgl", "tl-PH", "tl-ph", "tl_PH", "fil-PH", "fil-ph", "fil_PH", "fil-Latn-PH", "taglish", " fil " }) |name| {
        try std.testing.expectEqual(tl, v3.languageToken(name).?);
        try std.testing.expectEqual(v2.languageToken("tl").?, v2.languageToken(name).?);
        try std.testing.expectEqualStrings("tl", resolveLanguage(name).?.tag);
    }
    for ([_][]const u8{ "ceb", "CEB", "cebuano", "Cebuano", "bisaya", "Bisaya", "binisaya", "visayan", "sugbuanon", "ceb-PH", "ceb-ph", "ceb_PH", "bislish" }) |name| {
        const r = resolveLanguage(name).?;
        try std.testing.expectEqualStrings("tl", r.code);
        try std.testing.expectEqualStrings("ceb", r.tag);
        try std.testing.expect(r.steer != null);
        try std.testing.expectEqual(tl, v3.languageToken(name).?);
    }
    for ([_][]const u8{ "en", "english", "English", "eng", "en-PH", "en-ph", "en_PH", "en-US", "en-GB" }) |name| {
        try std.testing.expectEqual(v3.languageToken("en").?, v3.languageToken(name).?);
        try std.testing.expectEqualStrings("en", resolveLanguage(name).?.tag);
        try std.testing.expect(resolveLanguage(name).?.steer == null);
    }
    // Plain Tagalog and English never receive an injected prompt.
    try std.testing.expect(resolveLanguage("tl").?.steer == null);
    try std.testing.expect(resolveLanguage("fil-PH").?.steer == null);
    try std.testing.expectEqualStrings("ceb", resolveLanguage("bislish").?.tag);
    try std.testing.expect(std.mem.indexOf(u8, resolveLanguage("bislish").?.steer.?, "kinahanglan") != null);
    // Proxying never lands on the languages Philippine speech commonly drifts to.
    for ([_][]const u8{ "ceb", "fil", "taglish", "bislish" }) |name| {
        const tok = v3.languageToken(name).?;
        for ([_][]const u8{ "ms", "id", "es", "jw" }) |drift| try std.testing.expect(tok != v3.languageToken(drift).?);
    }
    for ([_][]const u8{ "", "-", "fil-", "-PH", "xx", "xx-PH", "fil-P!", "fil-PHILIPPINES", "tl,en", "cebu" }) |bad| {
        try std.testing.expect(v3.languageToken(bad) == null);
    }
    // English-only models have no language tokens at all.
    try std.testing.expect(SpecialTokens.fromVocabSize(51_864).languageToken("fil") == null);
    try std.testing.expectEqualStrings("tl", v3.languageCodeFromToken(v3.languageToken("ceb").?).?);
}

test "Philippine steering prompts encode with byte-level BPE" {
    const a = std.testing.allocator;
    // A byte-only vocabulary maps every UTF-8 byte, so every steer prompt encodes.
    const raw = try a.alloc([]u8, 256);
    for (raw, 0..) |*piece, i| piece.* = try a.dupe(u8, &.{@intCast(i)});
    var tok = try Tokenizer.initFromTokens(a, raw, 300);
    defer tok.deinit(a);
    for ([_][]const u8{ cebuano_steer, taglish_steer, bislish_steer }) |text| {
        try std.testing.expect(std.unicode.utf8ValidateSlice(text));
        try std.testing.expect(std.mem.indexOf(u8, text, "\u{2014}") == null);
        const ids = try tok.encode(a, text);
        defer a.free(ids);
        const back = try tok.decode(a, ids);
        defer a.free(back);
        try std.testing.expectEqualStrings(text, back);
    }
}

test "teacher forcing distinguishes space-prefixed words and unspaced scripts" {
    const a = std.testing.allocator;
    const pieces = [_][]const u8{ "a", " ", " a", "\xe4", "\xb8", "\xad", "\xe4\xb8", "中" };
    const raw = try a.alloc([]u8, pieces.len);
    for (raw, pieces) |*dst, src| dst.* = try a.dupe(u8, src);
    var tok = try Tokenizer.initFromTokens(a, raw, 64);
    defer tok.deinit(a);
    const en = try tok.encodeTrainingTarget(a, " a ");
    defer a.free(en);
    try std.testing.expectEqualSlices(u32, &.{2}, en);
    const zh = try tok.encodeTrainingTarget(a, "中");
    defer a.free(zh);
    try std.testing.expectEqualSlices(u32, &.{7}, zh);
}

test "language qualifiers use a single script, region and unique variants" {
    for ([_][]const u8{ "en-US", "en_001", "zh-Hant-TW", "de-CH-1901", "en-GB-oxendict" }) |tag| try std.testing.expect(languageCode(tag) != null);
    for ([_][]const u8{ "en-00", "en_US_US", "en-GB-US", "en-Latn_US", "en-GB-extra-extra", "en-UK-Latn" }) |tag| try std.testing.expect(languageCode(tag) == null);
}

test "canonical language names keep proxied and steered hints distinct" {
    for ([_][2][]const u8{ .{ "Tagalog", "fil-PH" }, .{ "bisaya", "ceb-PH" }, .{ "english", "en" }, .{ "pt", "Portuguese" } }) |pair|
        try std.testing.expectEqualStrings(resolveLanguage(pair[0]).?.name, resolveLanguage(pair[1]).?.name);
    const names = [_][]const u8{ "tl", "ceb", "taglish", "bislish", "en" };
    for (names, 0..) |l, i| for (names[i + 1 ..]) |r|
        try std.testing.expect(!std.mem.eql(u8, resolveLanguage(l).?.name, resolveLanguage(r).?.name));
    for ([_][]const u8{ "tl,en", "ceb", "fil-PH,en_PH" }) |spec| try std.testing.expect(knownLanguages(spec));
    for ([_][]const u8{ "", "tl,", "tl,xx", "auto" }) |spec| try std.testing.expect(!knownLanguages(spec));
}
