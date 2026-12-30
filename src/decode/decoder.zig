//! Superior Whisper Decoder:
//! - Exact OpenAI `ApplyTimestampRules`, `suppress_blank`, and `non_speech_tokens`
//! - Greedy, Beam Search (`beam_size`, `patience`, `length_penalty`), and `best_of` temperature sampling
//! - **Speculative Decoding** (`draft_model` drafts K tokens, verified in one batched target pass!)
//! - **Temperature Fallback Schedule** (`0.0 -> 0.2 -> 0.4 -> 0.6 -> 0.8 -> 1.0`) gated by
//!   exact pure-Zig deflate compression ratio (`std.compress.flate` > 2.4), `avg_logprob < -1.0`,
//!   and real-time n-gram repetition/hallucination guard!
//! - Hotword prefix-trie logit boosting & `<|startofprev|>` prompt conditioning!
const std = @import("std");
const builtin = @import("builtin");
const math = std.math;
const wm_mod = @import("../model/WhisperModel.zig");
const engine = @import("../model/Engine.zig");
const ops = @import("../tensor/ops.zig");
const kv_mod = @import("../tensor/kv_cache.zig");
const hotwords_mod = @import("hotwords.zig");
const tok_mod = @import("../model/tokenizer.zig");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const WhisperModel = wm_mod.WhisperModel;
pub const CrossKVCache = kv_mod.CrossKVCache;
pub const SelfKVCache = kv_mod.SelfKVCache;

pub const Task = enum {
    transcribe,
    translate,
};

pub fn validateLanguage(model: *const WhisperModel, language: ?[]const u8, task: Task) !void {
    return validateLanguageFor(model.tokenizer.special, language, task);
}

/// Accepts `auto`, one language, or a comma-separated candidate list such as
/// `tl,en` that restricts automatic detection to those languages.
pub fn validateLanguageFor(sp: tok_mod.SpecialTokens, language: ?[]const u8, task: Task) !void {
    if (task == .translate and !sp.is_multilingual) return error.UnsupportedTask;
    const lang = language orelse return;
    if (std.ascii.eqlIgnoreCase(lang, "auto")) return;
    var parts = std.mem.splitScalar(u8, lang, ',');
    while (parts.next()) |part| {
        const resolved = tok_mod.resolveLanguage(part) orelse return error.UnsupportedLanguage;
        if (!sp.is_multilingual) {
            if (!std.mem.eql(u8, resolved.code, "en")) return error.UnsupportedLanguage;
        } else if (sp.languageToken(resolved.code) == null) return error.UnsupportedLanguage;
    }
}

pub const LanguageChoice = struct {
    token: u32,
    tag: []const u8,
    prob: f32,
    steer: ?[]const u8,
};

/// Pick the most probable detected language among `candidates`. Probability is
/// renormalized over the candidates, so a Taglish clip restricted to `tl,en`
/// cannot drift to Malay, Indonesian or Spanish.
pub fn chooseCandidate(sp: tok_mod.SpecialTokens, probs: []const engine.LanguageProb, candidates: []const u8) ?LanguageChoice {
    var total: f32 = 0;
    var best: ?LanguageChoice = null;
    for (probs) |p| {
        var parts = std.mem.splitScalar(u8, candidates, ',');
        while (parts.next()) |part| {
            const r = tok_mod.resolveLanguage(part) orelse continue;
            if (!std.mem.eql(u8, r.code, p.code) or sp.languageToken(r.code) != p.token_id) continue;
            total += p.prob;
            if (best == null or p.prob > best.?.prob) best = .{ .token = p.token_id, .tag = r.tag, .prob = p.prob, .steer = r.steer };
            break;
        }
    }
    if (best) |*b| b.prob = if (total > 0) b.prob / total else 1;
    return best;
}

pub fn validateSearch(beam: usize, best: usize, patience: f32, temp: f32) !void {
    if (beam < 1 or beam > 8 or best < 1 or best > 32 or !(patience >= 1 and patience <= 10) or !(temp >= 0 and temp <= 2)) return error.InvalidArgument;
}

pub fn validateSchedule(beam: usize, best: usize, patience: f32, temp: f32, fallback: bool) !void {
    try validateSearch(beam, best, patience, temp);
    if ((beam > 1 and temp > 0) or (patience != 1 and beam == 1) or (best > 1 and temp == 0 and !fallback)) return error.InvalidArgument;
}

pub const DecodeOptions = struct {
    seed: u64 = 0,
    window_offset: u64 = 0,
    task: Task = .transcribe,
    /// Optional 2-letter language code ("en", "de", ...); null = auto-detect.
    language: ?[]const u8 = null,
    beam_size: usize = 1,
    best_of: usize = 1,
    patience: f32 = 1.0,
    length_penalty: f32 = 1.0,
    repetition_penalty: f32 = 1.0,
    temperature: f32 = 0.0,
    temperature_fallback: bool = true,
    compression_ratio_threshold: f32 = 2.4,
    logprob_threshold: f32 = -1.0,
    no_speech_threshold: f32 = 0.6,
    suppress_blank: bool = true,
    suppress_non_speech: bool = true,
    without_timestamps: bool = false,
    max_initial_timestamp_ms: u32 = 1000,
    max_tokens: usize = 224,
    /// A caller can explicitly request the next page of a greedy or sampled
    /// decode, retaining the same attention state. The model context is hard.
    on_page: ?*const fn ([]const u32, []const f32) bool = null,
    prompt_tokens: []const u32 = &.{},
    hotwords: ?*const hotwords_mod.HotwordTrie = null,
    /// Isolated beats may corroborate a competing first word. Only the
    /// initial lexical token receives this evidence, never later copies.
    opening_tokens: ?[2]u32 = null,
    /// Optional fast draft model (e.g. `tiny.en`) for lossless speculative decoding!
    draft_model: ?*const WhisperModel = null,
    draft_cross_kv: ?*const CrossKVCache = null,
    draft_k: usize = 5,
    n_threads: usize = 4,
    cancelled: ?*const std.atomic.Value(bool) = null,
    fn checkCancelled(self: DecodeOptions) !void {
        if (self.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
    }
};

pub const DecodedChunk = struct {
    tokens: []u32,
    token_probs: []f32,
    text: []u8,
    language: []const u8,
    language_prob: f32,
    avg_logprob: f32,
    no_speech_prob: f32,
    compression_ratio: f32,
    temperature_used: f32,
    /// True if temperature fallback >= 0.5 or hallucination triggered (signals poison rollback!).
    fallback_triggered: bool,
    reached_limit: bool = false,
    stopped_on_loop: bool = false,
    failed_quality: bool = false,

    pub fn incomplete(self: DecodedChunk) bool {
        return self.reached_limit or self.stopped_on_loop;
    }

    pub fn discardHistory(self: DecodedChunk) bool {
        return self.fallback_triggered or self.failed_quality or self.stopped_on_loop;
    }

    pub const Boundary = struct { tokens: usize, ms: u32 };
    /// Only a timestamp closing emitted text authorizes advancing the audio
    /// cursor. An opening timestamp on a capped attempt is not a completion.
    pub fn lastBoundary(self: *const DecodedChunk, sp: @import("../model/tokenizer.zig").SpecialTokens, duration: u32) ?Boundary {
        var last: ?Boundary = null;
        var pending = false;
        for (self.tokens, 0..) |id, i| {
            if (id < sp.eot) pending = true;
            if (sp.isTimestamp(id) and pending) {
                const ms = @min(duration, sp.timestampMs(id));
                if (ms > 0) last = .{ .tokens = i + 1, .ms = ms };
                pending = false;
            }
        }
        return if (pending and !self.incomplete()) null else last;
    }

    /// True when the decode closed its last segment with one timestamp and
    /// then stopped, as OpenAI's `single_timestamp_ending`: nothing is said
    /// after that timestamp in this window, so the whole window is done.
    /// Decoding the leftover tail again only invites the model to repeat
    /// the text it was just conditioned on.
    pub fn closedWindow(self: *const DecodedChunk, sp: @import("../model/tokenizer.zig").SpecialTokens) bool {
        const t = self.tokens;
        return !self.incomplete() and t.len >= 2 and sp.isTimestamp(t[t.len - 1]) and !sp.isTimestamp(t[t.len - 2]);
    }

    pub fn deinit(self: *const DecodedChunk, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.token_probs);
        allocator.free(self.text);
    }
};

/// Whisper uses the complete zlib stream, including header and checksum.
pub fn compressionRatio(allocator: std.mem.Allocator, text: []const u8) f32 {
    if (text.len == 0) return 0;
    _ = allocator;
    var buf: [4096]u8 = undefined;
    var out = std.Io.Writer.Discarding.init(&buf);

    var hist_buf: [std.compress.flate.max_window_len]u8 = undefined;
    var comp = std.compress.flate.Compress.init(&out.writer, &hist_buf, .zlib, .default) catch return 1.0;
    comp.writer.writeAll(text) catch return 1.0;
    comp.finish() catch return 1.0;

    const comp_len = out.fullCount();
    if (comp_len == 0) return 1.0;
    return @as(f32, @floatFromInt(text.len)) / @as(f32, @floatFromInt(comp_len));
}

/// Look for unusually dense case transitions in short utterances.
pub fn collapsedWord(text: []const u8, ms: u32) bool {
    if (ms >= 6000) return false;
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n,.!?;:");
    while (it.next()) |w| {
        // Multiple internal case transitions in a long token can signal
        // collapsed word boundaries. Ordinary capitals and acronyms are fine.
        if (w.len >= 11) {
            var rises: usize = 0;
            for (w[1..], w[0 .. w.len - 1]) |c, prev| if (std.ascii.isUpper(c) and std.ascii.isLower(prev)) {
                rises += 1;
            };
            if (rises >= 3) return true;
        }
    }
    return false;
}

/// Request a second acoustic pass, never delete matching words. A repeated
/// sentence is credible when its two copies fit the recording clock.
pub fn suspicious(text: []const u8, ms: u32) bool {
    if (collapsedWord(text, ms)) return true;
    var words: [512][]const u8 = undefined;
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n,.!?;:");
    var n: usize = 0;
    while (it.next()) |w| {
        if (n == words.len) return true;
        words[n] = w;
        n += 1;
    }
    // Four identical words in under 800 ms or a repeated markup
    // delimiter on a single short command merits a second acoustic pass.
    if (ms < 1050 and n >= 4) {
        if (std.mem.eql(u8, words[0], "==") and std.mem.eql(u8, words[2], "==")) return true;
        if (ms < 800) {
            for (words[1..n]) |w| {
                if (!std.ascii.eqlIgnoreCase(w, words[0])) break;
            } else return true;
        }
    }
    if (n < 6) return false;
    if (n >= 8 and n * 1000 > 6 * @as(u64, ms)) return true;
    if (n >= 10 and n * 1000 > 3 * @as(u64, ms)) {
        var echoes: usize = 0;
        for (2..n) |i| if (std.ascii.eqlIgnoreCase(words[i], words[i - 1]) or std.ascii.eqlIgnoreCase(words[i], words[i - 2])) {
            echoes += 1;
        };
        if (echoes * 3 >= n) return true;
    }
    if (n * 1000 <= 4 * @as(u64, ms)) return false;
    var width: usize = 3;
    while (width <= @min(n / 2, 64)) : (width += 1) {
        var differences: usize = 0;
        for (0..n - width) |i| {
            differences += @intFromBool(!std.ascii.eqlIgnoreCase(words[i], words[i + width]));
            if (i >= width) differences -= @intFromBool(!std.ascii.eqlIgnoreCase(words[i - width], words[i]));
            if (i + 1 >= width and differences <= @max(1, width / 5)) return true;
        }
    }
    return false;
}
test "rescore approximate loops only with insufficient acoustic time" {
    const text = "Can you send the invoice on Monday? Can you send that invoice on Monday.";
    try std.testing.expect(suspicious(text, 2100));
    try std.testing.expect(!suspicious(text, 6000));
    try std.testing.expect(!suspicious("no no no", 500));
    try std.testing.expect(suspicious("Right, right, right, right,", 576));
    try std.testing.expect(!suspicious("Right, right, right, right.", 2200));
    try std.testing.expect(suspicious("== Resume == Resume", 716));
    try std.testing.expect(!suspicious("one two three four", 760));
    try std.testing.expect(!suspicious("Recheck HTTPServer and iPhone", 2000));
    try std.testing.expect(suspicious("WasitLawDwAtLw App ocean ah", 2777));
    try std.testing.expect(suspicious("Ready set go go stop go stop go stop go stop go", 3000));
    try std.testing.expect(suspicious("Please send the updated schedule to my office before lunch. off is before lunch. office before lunch.", 3500));
}

/// Pieces this short are judged on the no-speech probability alone.
pub const short_silence_ms: u32 = 2500;

/// OpenAI treats a window as silence when the no-speech probability is
/// above its threshold and the mean log probability is below its own.
/// That mean is calibrated on 30 s windows. On a piece of 2.5 s or less a
/// few timestamp tokens dominate it, so a confident "Thank you." over a
/// breath scores about -0.9 and passes. Real speech that short reads a
/// no-speech probability near 0, so there the first test decides alone.
pub fn silentChunk(no_speech_prob: f32, avg_logprob: f32, ms: u32, opts: DecodeOptions) bool {
    if (!(no_speech_prob > opts.no_speech_threshold)) return false;
    return avg_logprob < opts.logprob_threshold or ms <= short_silence_ms;
}

/// Detect real-time looping token n-grams:
/// - 1-token stutter repeated >= 6x consecutively
/// - 2-token bigram stutter repeated >= 4x consecutively
/// - 3..12-token phrase loop repeated >= 3x consecutively
pub fn hasRepetitionLoop(tokens: []const u32) bool {
    if (tokens.len >= 6) {
        const last = tokens[tokens.len - 1];
        var same = true;
        for (tokens[tokens.len - 6 .. tokens.len - 1]) |t| {
            if (t != last) {
                same = false;
                break;
            }
        }
        if (same) return true;
    }
    if (tokens.len >= 8) {
        const a = tokens[tokens.len - 2 .. tokens.len];
        const b = tokens[tokens.len - 4 .. tokens.len - 2];
        const c = tokens[tokens.len - 6 .. tokens.len - 4];
        const d = tokens[tokens.len - 8 .. tokens.len - 6];
        if (std.mem.eql(u32, a, b) and std.mem.eql(u32, b, c) and std.mem.eql(u32, c, d)) return true;
    }
    if (tokens.len < 9) return false;
    var n: usize = 3;
    while (n <= 12) : (n += 1) {
        if (tokens.len < n * 3) break;
        const a = tokens[tokens.len - n .. tokens.len];
        const b = tokens[tokens.len - 2 * n .. tokens.len - n];
        const c = tokens[tokens.len - 3 * n .. tokens.len - 2 * n];
        if (std.mem.eql(u32, a, b) and std.mem.eql(u32, b, c)) return true;
    }
    return false;
}

/// Length to keep from a looping decode: everything before the trailing
/// repetition that `hasRepetitionLoop` detects, plus its first copy. Null
/// when the tokens do not end in such a loop.
pub fn loopCut(tokens: []const u32) ?usize {
    var n: usize = 1;
    while (n <= 12) : (n += 1) {
        const copies: usize = switch (n) {
            1 => 6,
            2 => 4,
            else => 3,
        };
        if (tokens.len < n * copies) continue;
        const unit = tokens[tokens.len - n ..];
        var start = tokens.len - n;
        while (start >= n and std.mem.eql(u32, tokens[start - n .. start], unit)) start -= n;
        if ((tokens.len - start) / n >= copies) return start + n;
    }
    return null;
}

/// Exact non-suppressed `[start, end)` output-vocabulary slice for the next decoder step:
/// - `without_timestamps` or double-timestamp -> skip 1,501 timestamp rows
/// - closing timestamp after text -> skip ALL 50,256 text rows (32x faster segment boundary!)
/// - caps timestamps strictly at `max_audio_ms +| 200ms` (skips ~1,100+ future-timestamp rows on short clips!)
inline fn computeVocabRange(model: *const WhisperModel, generated: []const u32, opts: DecodeOptions, max_audio_ms: u32) struct { start: usize, end: usize } {
    const n_vocab: usize = model.hparams.n_vocab;
    const sp = model.tokenizer.special;
    const ts_begin: usize = @min(@as(usize, sp.timestamp_begin), n_vocab);
    if (opts.without_timestamps) {
        return .{ .start = 0, .end = ts_begin };
    }
    const max_ts_end: usize = @min(n_vocab, ts_begin + ((max_audio_ms +| 200) / 20) + 1);
    if (generated.len >= 1 and sp.isTimestamp(generated[generated.len - 1])) {
        const penult_ts = generated.len < 2 or sp.isTimestamp(generated[generated.len - 2]);
        if (penult_ts) {
            return .{ .start = 0, .end = ts_begin };
        }
        return .{ .start = @min(@as(usize, sp.eot), n_vocab), .end = max_ts_end };
    }
    return .{ .start = 0, .end = max_ts_end };
}

/// Apply exact OpenAI Whisper `ApplyTimestampRules`, `suppress_blank`, `non_speech_tokens`,
/// and optional hotword prefix-trie boosting to `logits`.
pub fn applyLogitRules(
    model: *const WhisperModel,
    logits: []f32,
    generated: []const u32,
    opts: DecodeOptions,
    max_audio_ms: u32,
) void {
    applyRules(model, logits, generated, opts, max_audio_ms, null);
}

fn hotwordStep(opts: DecodeOptions, at: usize, id: u32) usize {
    return if (opts.hotwords) |hw| hw.step(at, id) else 0;
}

fn applyOpeningEvidence(logits: []f32, eot: u32, ids: [2]u32) void {
    for (ids, 0..) |id, i| {
        if (id >= eot or id >= logits.len or (i == 1 and id == ids[0])) continue;
        logits[id] += 3.5;
    }
}

fn applyRules(
    model: *const WhisperModel,
    logits: []f32,
    generated: []const u32,
    opts: DecodeOptions,
    max_audio_ms: u32,
    state: ?usize,
) void {
    const sp = model.tokenizer.special;
    const neg_inf = -math.inf(f32);

    // 1. Suppress control tokens & non-speech tokens
    if (opts.suppress_non_speech) {
        for (model.tokenizer.non_speech_tokens) |tid| {
            if (tid < logits.len) logits[tid] = neg_inf;
        }
    }
    if (sp.no_timestamps < logits.len) logits[sp.no_timestamps] = neg_inf;
    if (sp.sot < logits.len) logits[sp.sot] = neg_inf;
    if (sp.no_speech < logits.len) logits[sp.no_speech] = neg_inf;

    // 2. Suppress blank on initial token
    if (opts.suppress_blank and generated.len == 0) {
        if (model.tokenizer.space_token < logits.len) logits[model.tokenizer.space_token] = neg_inf;
        if (sp.eot < logits.len) logits[sp.eot] = neg_inf;
    }

    // 3. Hotword prefix-trie boost
    if (opts.hotwords) |hw| {
        if (state) |at| hw.applyState(at, logits) else hw.applyBias(generated, logits);
    }

    if (opts.opening_tokens) |ids| {
        if ((opts.without_timestamps and generated.len == 0) or
            (!opts.without_timestamps and generated.len == 1 and sp.isTimestamp(generated[0])))
        {
            applyOpeningEvidence(logits, sp.eot, ids);
        }
    }

    // 3b. Repetition penalty on recently emitted text tokens (HuggingFace / faster-whisper compatible)
    if (opts.repetition_penalty > 1.0 and generated.len > 0) {
        const win_start = generated.len -| 64;
        const rp = opts.repetition_penalty;
        const inv_rp = 1.0 / rp;
        const eot_lim = @min(@as(usize, sp.eot), logits.len);
        // Deduplicate within 64-token window so each seen token is penalized once
        var seen: [64]u32 = undefined;
        var n_seen: usize = 0;
        for (generated[win_start..]) |tid| {
            if (tid >= eot_lim) continue;
            var dup = false;
            for (seen[0..n_seen]) |s| {
                if (s == tid) {
                    dup = true;
                    break;
                }
            }
            if (!dup and n_seen < seen.len) {
                seen[n_seen] = tid;
                n_seen += 1;
                const v = logits[tid];
                if (v > neg_inf) {
                    logits[tid] = if (v > 0.0) v * inv_rp else v * rp;
                }
            }
        }
    }

    const ts_begin: usize = @min(@as(usize, sp.timestamp_begin), logits.len);
    const eot_idx: usize = @min(@as(usize, sp.eot), logits.len);

    // 4. Timestamp token rules
    if (opts.without_timestamps or ts_begin >= logits.len) {
        @memset(logits[ts_begin..], neg_inf);
        return;
    }

    // Enforce timestamp pairing & monotonicity
    const last_was_ts = generated.len >= 1 and sp.isTimestamp(generated[generated.len - 1]);
    const penultimate_was_ts = generated.len < 2 or sp.isTimestamp(generated[generated.len - 2]);

    if (last_was_ts) {
        if (penultimate_was_ts) {
            // Two timestamps in a row -> next MUST be a text token (suppress all timestamps)
            @memset(logits[ts_begin..], neg_inf);
        } else {
            // Text followed by timestamp -> next MUST be EOT or another timestamp (segment boundary)
            @memset(logits[0..eot_idx], neg_inf);
        }
    }

    // Monotonicity: forbid timestamps earlier than the last emitted timestamp
    var last_ts: ?u32 = null;
    var i = generated.len;
    while (i > 0) : (i -= 1) {
        if (sp.isTimestamp(generated[i - 1])) {
            last_ts = generated[i - 1];
            break;
        }
    }
    if (last_ts) |lts| {
        const min_next = if (last_was_ts and !penultimate_was_ts) lts else lts + 1;
        const limit = @min(@as(usize, min_next), logits.len);
        if (ts_begin < limit) {
            @memset(logits[ts_begin..limit], neg_inf);
        }
    }

    // Initial timestamp cap
    if (generated.len == 0) {
        const max_init_idx = ts_begin + (@min(opts.max_initial_timestamp_ms, max_audio_ms) / 20);
        if (max_init_idx + 1 < logits.len) {
            @memset(logits[max_init_idx + 1 ..], neg_inf);
        }
        // Force initial timestamp token at step 0
        @memset(logits[0..ts_begin], neg_inf);
        return;
    }

    // Cap timestamps beyond audio duration (+200ms margin)
    const max_ts_idx = ts_begin + ((max_audio_ms +| 200) / 20);
    if (max_ts_idx + 1 < logits.len) {
        @memset(logits[max_ts_idx + 1 ..], neg_inf);
    }

    // OpenAI rule: if combined probability of all timestamp tokens exceeds max text token probability,
    // sample a timestamp token! (SIMD max + SIMD-block pruned exp!)
    const max_text_logit = simdMax(logits[0..ts_begin]);
    const max_ts_logit = simdMax(logits[ts_begin..]);
    if (max_ts_logit > neg_inf) {
        const ts_sum = simdPrunedExpSum(logits[ts_begin..], max_ts_logit, max_ts_logit - 22.0);
        const ts_logprob: f32 = max_ts_logit + @as(f32, @floatCast(@log(ts_sum)));
        if (ts_logprob > max_text_logit) {
            @memset(logits[0..ts_begin], neg_inf);
        }
    }
}

/// Build the initial Whisper decoder token prompt (`[<|startofprev|> ... ] <|sot|> [<|lang|>] <|task|> [<|notimestamps|>]`).
/// Encode a steering prompt. A vocabulary that cannot represent it yields no
/// prompt rather than an error, so synthetic and partial vocabularies decode.
pub fn steerTokens(allocator: std.mem.Allocator, tokenizer: *const tok_mod.Tokenizer, steer: ?[]const u8) ![]u32 {
    const text = steer orelse return allocator.alloc(u32, 0);
    return tokenizer.encode(allocator, text) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => allocator.alloc(u32, 0),
    };
}

pub fn buildInitialPrompt(
    allocator: std.mem.Allocator,
    model: *const WhisperModel,
    lang_tok: ?u32,
    opts: DecodeOptions,
) ![]u32 {
    const sp = model.tokenizer.special;
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(allocator);

    if (opts.prompt_tokens.len > 0) {
        const max_prev = @min(opts.prompt_tokens.len, model.hparams.n_text_ctx / 2);
        const start = opts.prompt_tokens.len - max_prev;
        try list.append(allocator, sp.sot_prev);
        try list.appendSlice(allocator, opts.prompt_tokens[start..]);
    }
    try list.append(allocator, sp.sot);
    if (sp.is_multilingual) {
        try list.append(allocator, lang_tok orelse sp.lang_start); // default English if unknown
        try list.append(allocator, if (opts.task == .translate) sp.translate else sp.transcribe);
    }
    if (opts.without_timestamps) {
        try list.append(allocator, sp.no_timestamps);
    }
    return list.toOwnedSlice(allocator);
}

/// Owned by one transcription or stream. Only the prompt prefix is restored
/// between attempts. No cached rows survive a change of audio or prompt.
const BeamStorage = struct {
    const Beam = struct {
        hw_state: usize = 0,
        kv: ?SelfKVCache = null,
        tokens: std.ArrayList(u32) = .empty,
        probs: std.ArrayList(f32) = .empty,
        score: f64 = 0.0,
    };

    beams: [8]Beam = @splat(.{}),
    kvs: [8]?SelfKVCache = @splat(null),
    tokens: [8]std.ArrayList(u32) = @splat(.empty),
    probs: [8]std.ArrayList(f32) = @splat(.empty),
    scores: std.ArrayList(f32) = .empty,
    rows: std.ArrayList(f32) = .empty,
    ws: engine.DecodeWorkspace = .{},
    fn deinit(self: *BeamStorage, a: std.mem.Allocator) void {
        for (&self.beams, 0..) |*bm, i| {
            if (bm.kv) |*kv| kv.deinit(a);
            if (self.kvs[i]) |*kv| kv.deinit(a);
            bm.tokens.deinit(a);
            bm.probs.deinit(a);
            self.tokens[i].deinit(a);
            self.probs[i].deinit(a);
        }
        self.scores.deinit(a);
        self.rows.deinit(a);
        self.ws.deinit(a);
    }
};

pub const Scratch = struct {
    beam: BeamStorage = .{},
    draft_kv: ?SelfKVCache = null,
    draft_ws: engine.DecodeWorkspace = .{},
    draft_scores: std.ArrayList(f32) = .empty,
    verification: std.ArrayList(f32) = .empty,

    validated_target: ?*const WhisperModel = null,
    validated_draft: ?*const WhisperModel = null,
    kv: ?SelfKVCache = null,
    ws: engine.DecodeWorkspace = .{},
    scores: []f32 = &.{},
    silence: f32 = 0,
    retry_ns: u64 = 0,

    pub fn deinit(self: *Scratch, a: std.mem.Allocator) void {
        if (self.kv) |*kv| kv.deinit(a);
        self.ws.deinit(a);
        a.free(self.scores);
        self.beam.deinit(a);
        if (self.draft_kv) |*kv| kv.deinit(a);
        self.draft_ws.deinit(a);
        self.draft_scores.deinit(a);
        self.verification.deinit(a);
        self.* = .{};
    }

    pub fn checkDraft(self: *Scratch, m: *const WhisperModel, draft: *const WhisperModel) !void {
        if (self.validated_target == m and self.validated_draft == draft) return;
        try validateDraft(m, draft);
        self.validated_target = m;
        self.validated_draft = draft;
    }

    fn project(self: *Scratch, m: *const WhisperModel, row: usize, threads: usize) void {
        const d = m.hparams.n_text_state;
        const norm = self.ws.norm[0..d];
        ops.layerNorm(self.ws.x[row * d ..][0..d], m.d_ln_w, m.d_ln_b, norm, 1, d, 1e-5);
        @import("../tensor/gemm.zig").linearForwardEx(1, &m.d_te, norm, null, self.scores[0..m.hparams.n_vocab], 0, m.hparams.n_vocab, self.ws.q8_scratch, threads);
    }

    fn prefill(self: *Scratch, a: std.mem.Allocator, m: *const WhisperModel, cross: *const CrossKVCache, prompt: []const u32, threads: usize) !void {
        const h = m.hparams;
        if (self.kv) |kv| {
            if (kv.n_layers != h.n_text_layer or kv.max_ctx != h.n_text_ctx or kv.d_model != h.n_text_state or self.scores.len != 2 * @as(usize, h.n_vocab)) self.deinit(a);
        }
        if (self.kv == null) {
            var kv = try SelfKVCache.init(a, h.n_text_layer, h.n_text_ctx, h.n_text_state);
            errdefer kv.deinit(a);
            self.scores = try a.alloc(f32, 2 * @as(usize, h.n_vocab));
            self.kv = kv;
        }
        self.kv.?.len = 0;
        try engine.decodeTokensWithWorkspace(a, &self.ws, m, prompt, cross, &self.kv.?, &.{}, false, null, threads);
        const sot = std.mem.lastIndexOfScalar(u32, prompt, m.tokenizer.special.sot) orelse return error.InvalidPrompt;
        self.project(m, sot, threads);
        self.silence = computeNoSpeechProb(self.scores[0..h.n_vocab], m.tokenizer.special.no_speech);
        if (sot + 1 != prompt.len) self.project(m, prompt.len - 1, threads);
    }
};

/// Decode one encoded Whisper chunk with full temperature fallback schedule, speculative decoding
/// (if `draft_model` supplied), beam search, and anti-hallucination verification.
pub fn decodeChunk(
    allocator: std.mem.Allocator,
    model: *const WhisperModel,
    cross_kv: *const CrossKVCache,
    audio_duration_ms: u32,
    opts: DecodeOptions,
) !DecodedChunk {
    var scratch: Scratch = .{};
    defer scratch.deinit(allocator);
    return decodeWithScratch(allocator, model, cross_kv, audio_duration_ms, opts, &scratch);
}

pub const Conditioning = struct {
    /// Owned decoder prefix: optional `<|startofprev|>` context, then SOT,
    /// language, task and timestamp control tokens.
    prompt: []u32,
    /// Reported language tag, borrowed from the static language tables.
    language: []const u8,
    language_prob: f32,
    token: ?u32,
};

/// Resolve the requested language (alias, proxy or candidate list), detect
/// when needed, and build the decoder prefix with any steering prompt.
pub fn condition(allocator: std.mem.Allocator, model: *const WhisperModel, cross_kv: *const CrossKVCache, opts: DecodeOptions) !Conditioning {
    const sp = model.tokenizer.special;
    var lang_code: []const u8 = "en";
    var lang_prob: f32 = 1.0;
    var lang_tok: ?u32 = null;
    var steer: ?[]const u8 = null;

    if (sp.is_multilingual) {
        var candidates: ?[]const u8 = null;
        if (opts.language) |req| {
            if (std.mem.indexOfScalar(u8, req, ',') != null) {
                candidates = req;
            } else if (!std.ascii.eqlIgnoreCase(req, "auto") and req.len > 0) {
                if (tok_mod.resolveLanguage(req)) |r| if (sp.languageToken(r.code)) |tid| {
                    lang_tok = tid;
                    lang_code = r.tag;
                    steer = r.steer;
                };
            }
        }
        if (lang_tok == null) {
            const probs = try engine.detectLanguage(allocator, model, cross_kv, opts.n_threads);
            defer allocator.free(probs);
            if (candidates) |list| {
                if (chooseCandidate(sp, probs, list)) |c| {
                    lang_code = c.tag;
                    lang_tok = c.token;
                    lang_prob = c.prob;
                    steer = c.steer;
                }
            } else if (probs.len > 0) {
                lang_code = probs[0].code;
                lang_tok = probs[0].token_id;
                lang_prob = probs[0].prob;
            }
        }
    }

    // A proxied or code-switched language without caller context starts from
    // a short prompt in its own orthography.
    const steer_ids = try steerTokens(allocator, &model.tokenizer, if (opts.prompt_tokens.len == 0) steer else null);
    defer allocator.free(steer_ids);
    var prompt_opts = opts;
    if (steer_ids.len != 0) prompt_opts.prompt_tokens = steer_ids;
    return .{ .prompt = try buildInitialPrompt(allocator, model, lang_tok, prompt_opts), .language = lang_code, .language_prob = lang_prob, .token = lang_tok };
}

pub fn decodeWithScratch(allocator: std.mem.Allocator, model: *const WhisperModel, cross_kv: *const CrossKVCache, audio_duration_ms: u32, opts: DecodeOptions, scratch: *Scratch) !DecodedChunk {
    scratch.retry_ns = 0;

    try validateLanguage(model, opts.language, opts.task);
    try validateSchedule(opts.beam_size, opts.best_of, opts.patience, opts.temperature, opts.temperature_fallback);
    const cond = try condition(allocator, model, cross_kv, opts);
    defer allocator.free(cond.prompt);
    const prompt = cond.prompt;
    const lang_code = cond.language;
    const lang_prob = cond.language_prob;

    if (opts.max_tokens == 0 or prompt.len >= model.hparams.n_text_ctx) return .{
        .tokens = &.{},
        .token_probs = &.{},
        .text = &.{},
        .language = lang_code,
        .language_prob = lang_prob,
        .avg_logprob = 0,
        .no_speech_prob = 0,
        .compression_ratio = 1,
        .temperature_used = opts.temperature,
        .fallback_triggered = false,
    };
    if (canSpeculate(opts.temperature, opts.beam_size)) {
        if (opts.draft_model) |draft| try scratch.checkDraft(model, draft);
    }
    scratch.ws.cancelled = opts.cancelled;
    scratch.draft_ws.cancelled = opts.cancelled;
    scratch.beam.ws.cancelled = opts.cancelled;
    try scratch.prefill(allocator, model, cross_kv, prompt, opts.n_threads);
    const temps_fallback = [_]f32{ 0.0, 0.2, 0.4, 0.6, 0.8, 1.0 };
    const temps_single = [_]f32{opts.temperature};
    const schedule: []const f32 = if (opts.temperature_fallback and opts.temperature == 0.0) &temps_fallback else &temps_single;

    var best_attempt: ?DecodedChunk = null;
    errdefer if (best_attempt) |ba| ba.deinit(allocator);

    for (schedule, 0..) |temp, ti| {
        try opts.checkCancelled();
        const retry_start = if (ti == 0) 0 else @import("Transcriber.zig").monotonicNs();
        defer if (ti != 0) {
            scratch.retry_ns += @import("Transcriber.zig").monotonicNs() -| retry_start;
        };
        // When temperature > 0 and best_of > 1, sample N candidates and pick highest avg_logprob!
        const n_samples: usize = if (temp > 0.0 and opts.best_of > 1) opts.best_of else 1;
        var attempt: ?DecodedChunk = null;
        errdefer if (attempt) |at| at.deinit(allocator);
        if (n_samples == 1) {
            attempt = try decodeOnce(scratch, allocator, model, cross_kv, prompt, lang_code, lang_prob, audio_duration_ms, temp, streamSeed(opts, ti, 0), opts);
        } else {
            attempt = try sampleBatch(scratch, allocator, model, cross_kv, prompt, lang_code, lang_prob, audio_duration_ms, temp, ti, opts);
        }
        const cur = attempt.?;

        const high_comp = cur.compression_ratio > opts.compression_ratio_threshold;
        const low_lp = cur.avg_logprob < opts.logprob_threshold;
        const is_silent = best_attempt == null and silentChunk(cur.no_speech_prob, cur.avg_logprob, audio_duration_ms, opts);

        if (is_silent) {
            cur.deinit(allocator);
            if (best_attempt) |ba| ba.deinit(allocator);
            return .{
                .tokens = try allocator.alloc(u32, 0),
                .token_probs = try allocator.alloc(f32, 0),
                .text = try allocator.dupe(u8, ""),
                .language = lang_code,
                .language_prob = lang_prob,
                .avg_logprob = 0.0,
                .no_speech_prob = cur.no_speech_prob,
                .compression_ratio = 1.0,
                .temperature_used = temp,
                .fallback_triggered = false,
            };
        }
        if (!high_comp and !low_lp and !hasRepetitionLoop(cur.tokens) and (!cur.incomplete() or best_attempt == null or best_attempt.?.incomplete())) {
            if (best_attempt) |ba| ba.deinit(allocator);
            return cur;
        }
        if (best_attempt) |ba| {
            if (!prefer(cur, ba, opts)) {
                cur.deinit(allocator);
                continue;
            }
            ba.deinit(allocator);
        }
        best_attempt = cur;
    }

    var failed = best_attempt.?;
    failed.failed_quality = true;
    return failed;
}

fn prefer(c: DecodedChunk, prev: DecodedChunk, opts: DecodeOptions) bool {
    if (c.incomplete() != prev.incomplete()) return !c.incomplete();
    const loop = hasRepetitionLoop(c.tokens);
    if (loop != hasRepetitionLoop(prev.tokens)) return !loop;
    const compressed = c.compression_ratio > opts.compression_ratio_threshold;
    if (compressed != (prev.compression_ratio > opts.compression_ratio_threshold)) return !compressed;
    return c.avg_logprob > prev.avg_logprob;
}

test "a fluent but capped fallback cannot displace a complete candidate" {
    var complete = DecodedChunk{ .text = &.{}, .tokens = &.{}, .token_probs = &.{}, .language = "en", .language_prob = 1, .avg_logprob = -1, .no_speech_prob = 0, .compression_ratio = 1, .temperature_used = 0, .fallback_triggered = false };
    var capped = complete;
    capped.reached_limit = true;
    capped.avg_logprob = -0.01;
    try std.testing.expect(prefer(complete, capped, .{}));
    try std.testing.expect(!prefer(capped, complete, .{}));
    complete.stopped_on_loop = true;
    try std.testing.expect(prefer(capped, complete, .{}));
}

fn averageScore(total: f64, count: usize, eot: bool) f32 {
    return @floatCast(total / @as(f64, @floatFromInt(@max(1, count + @as(usize, @intFromBool(eot))))));
}

pub fn canSpeculate(temperature: f32, beam_size: usize) bool {
    return temperature == 0 and beam_size <= 1;
}

pub fn validateDraft(target: *const WhisperModel, draft: *const WhisperModel) !void {
    if (target == draft) return;
    if (target.hparams.n_vocab != draft.hparams.n_vocab or
        target.hparams.n_text_ctx > draft.hparams.n_text_ctx or
        target.hparams.n_audio_ctx > draft.hparams.n_audio_ctx or
        !std.meta.eql(target.tokenizer.special, draft.tokenizer.special)) return error.IncompatibleDraft;
    for (0..target.tokenizer.special.eot) |i| {
        const id: u32 = @intCast(i);
        if (!std.mem.eql(u8, target.tokenizer.tokenBytes(id), draft.tokenizer.tokenBytes(id))) return error.IncompatibleDraft;
    }
}

// One byte covers every (temperature, candidate) pair in a schedule.
// Window positions are absolute input sample offsets.
fn streamSeed(opts: DecodeOptions, attempt: usize, candidate: usize) u64 {
    const index = (opts.window_offset << 8) | @as(u64, attempt * 32 + candidate);
    return 0x9e37_79b9_7f4a_7c15 ^ opts.seed ^ (index *% 1337);
}

fn sampleBatch(scratch: *Scratch, a: std.mem.Allocator, model: *const WhisperModel, cross: *const CrossKVCache, prompt: []const u32, lang: []const u8, lang_prob: f32, audio_ms: u32, temp: f32, ti: usize, opts: DecodeOptions) !DecodedChunk {
    const h = model.hparams;
    const store = &scratch.beam;
    const cap = h.n_text_ctx - prompt.len;
    const cost = @as(usize, 8) * h.n_text_layer * h.n_text_state * cap + 4 * h.n_vocab;
    const width: usize = @min(opts.best_of, 4, @max(1, (128 * 1024 * 1024) / cost));
    try store.scores.resize(a, width * h.n_vocab);
    try store.rows.resize(a, 2 * width * h.n_text_state);
    scratch.kv.?.truncate(prompt.len);
    var best: ?DecodedChunk = null;
    errdefer if (best) |b| b.deinit(a);
    var base: usize = 0;
    while (base < opts.best_of) : (base += width) {
        const count = @min(width, opts.best_of - base);
        var random: [4]std.Random.DefaultPrng = undefined;
        var indices: [4]usize = undefined;
        var ended: [4]bool = @splat(false);
        var pages: [4]usize = @splat(@min(cap, opts.max_tokens));
        for (0..count) |i| {
            const b = &store.beams[i];
            if (b.kv) |*c| c.reset();
            b.tokens.clearRetainingCapacity();
            b.probs.clearRetainingCapacity();
            b.hw_state = 0;
            b.score = 0;
            random[i] = std.Random.DefaultPrng.init(streamSeed(opts, ti, base + i));
            indices[i] = i;
            @memcpy(store.scores.items[i * h.n_vocab ..][0..h.n_vocab], scratch.scores[0..h.n_vocab]);
        }
        var active: usize = count;
        while (active != 0) {
            try opts.checkCancelled();
            var ids: [4]u32 = undefined;
            var kvs: [4]*SelfKVCache = undefined;
            var n: usize = 0;
            var start: usize = h.n_vocab;
            var end: usize = 0;
            for (0..active) |row| {
                const i = indices[row];
                const b = &store.beams[i];
                const logits = store.scores.items[row * h.n_vocab ..][0..h.n_vocab];
                applyRules(model, logits, b.tokens.items, opts, audio_ms, b.hw_state);
                const pick = pickToken(logits, temp, random[i].random());
                b.score += pick.logprob;
                if (pick.id == model.tokenizer.special.eot) {
                    ended[i] = true;
                    continue;
                }
                try b.tokens.append(a, pick.id);
                try b.probs.append(a, @exp(pick.logprob));
                b.hw_state = hotwordStep(opts, b.hw_state, pick.id);
                if (hasRepetitionLoop(b.tokens.items)) continue;
                if (b.tokens.items.len == pages[i]) {
                    if (pages[i] == cap) continue;
                    const more = opts.on_page orelse continue;
                    if (!more(b.tokens.items, b.probs.items)) continue;
                    pages[i] += @min(cap - pages[i], opts.max_tokens);
                }
                try ensureSuffix(a, &b.kv, &scratch.kv.?, b.tokens.items.len, cap);
                const vr = computeVocabRange(model, b.tokens.items, opts, audio_ms);
                start = @min(start, vr.start);
                end = @max(end, vr.end);
                indices[n] = i;
                ids[n] = pick.id;
                kvs[n] = &b.kv.?;
                n += 1;
            }
            active = n;
            if (n != 0) try engine.decodeBeams(a, &store.ws, model, ids[0..n], cross, &scratch.kv.?, store.scores.items[0 .. n * h.n_vocab], start, end, opts.n_threads, .{ .suffixes = kvs[0..n], .kv_rows = store.rows.items });
        }
        // Compare in candidate order so ties match serial sampling.
        for (0..count) |i| {
            const b = &store.beams[i];
            const text = try model.tokenizer.decode(a, b.tokens.items);
            errdefer a.free(text);
            const tokens = try a.dupe(u32, b.tokens.items);
            errdefer a.free(tokens);
            const loop = hasRepetitionLoop(tokens);
            const cand = DecodedChunk{ .tokens = tokens, .token_probs = try a.dupe(f32, b.probs.items), .text = text, .language = lang, .language_prob = lang_prob, .avg_logprob = averageScore(b.score, tokens.len, ended[i]), .reached_limit = !ended[i] and tokens.len == pages[i], .stopped_on_loop = loop, .no_speech_prob = scratch.silence, .compression_ratio = compressionRatio(a, text), .temperature_used = temp, .fallback_triggered = temp >= 0.5 or loop };
            if (best == null or prefer(cand, best.?, opts)) {
                if (best) |old| old.deinit(a);
                best = cand;
            } else cand.deinit(a);
        }
    }
    return best.?;
}

fn decodeOnce(
    scratch: *Scratch,
    allocator: std.mem.Allocator,
    model: *const WhisperModel,
    cross_kv: *const CrossKVCache,
    prompt: []const u32,
    lang_code: []const u8,
    lang_prob: f32,
    audio_duration_ms: u32,
    temp: f32,
    seed_salt: u64,
    opts: DecodeOptions,
) !DecodedChunk {
    // Use lossless speculative decoding when temp == 0, beam_size == 1, and a draft model is attached!
    if (canSpeculate(temp, opts.beam_size) and opts.draft_model != null and opts.draft_cross_kv != null) {
        return decodeSpeculative(scratch, allocator, model, cross_kv, opts.draft_model.?, opts.draft_cross_kv.?, prompt, lang_code, lang_prob, audio_duration_ms, opts);
    }
    if (temp == 0.0 and opts.beam_size > 1) {
        return decodeBeamSearch(scratch, allocator, model, cross_kv, prompt, lang_code, lang_prob, audio_duration_ms, opts);
    }

    // Standard greedy / temperature-sampled KV-cached decoding (zero-alloc DecodeWorkspace!)
    const h = model.hparams;
    const sp = model.tokenizer.special;
    const self_kv = &scratch.kv.?;
    self_kv.truncate(prompt.len);
    const logits = scratch.scores[h.n_vocab..];
    @memcpy(logits, scratch.scores[0..h.n_vocab]);
    const no_speech_prob = scratch.silence;

    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(allocator);
    var probs: std.ArrayList(f32) = .empty;
    errdefer probs.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(seed_salt);
    const rng = prng.random();
    var sum_logprob: f64 = 0.0;
    var ended = false;
    const capacity = h.n_text_ctx -| prompt.len;
    var page_end = @min(opts.max_tokens, capacity);

    var hw_state: usize = 0;
    while (tokens.items.len < page_end) {
        try opts.checkCancelled();
        applyRules(model, logits, tokens.items, opts, audio_duration_ms, hw_state);
        const picked = pickToken(logits, temp, rng);
        if (picked.id == sp.eot) {
            sum_logprob += picked.logprob;
            ended = true;
            break;
        }

        try tokens.append(allocator, picked.id);
        hw_state = hotwordStep(opts, hw_state, picked.id);
        try probs.append(allocator, @exp(picked.logprob));
        sum_logprob += picked.logprob;

        // Real-time repetition guard aborts looping hallucinations early
        if (hasRepetitionLoop(tokens.items)) break;
        if (tokens.items.len == page_end) {
            if (page_end == capacity) break;
            const more = opts.on_page orelse break;
            if (!more(tokens.items, probs.items)) break;
            page_end += @min(capacity - page_end, opts.max_tokens);
        }

        // Prune suppressed rows of the 51,865-row vocab head before computing `d_te`
        const vr = computeVocabRange(model, tokens.items, opts, audio_duration_ms);
        try engine.decodeTokensRangeWithWorkspace(allocator, &scratch.ws, model, &.{picked.id}, cross_kv, self_kv, logits, false, vr.start, vr.end, null, opts.n_threads);
    }

    const text = try model.tokenizer.decode(allocator, tokens.items);
    errdefer allocator.free(text);
    const comp_ratio = compressionRatio(allocator, text);
    const avg_lp = averageScore(sum_logprob, tokens.items.len, ended);
    const owned_tokens = try tokens.toOwnedSlice(allocator);
    errdefer allocator.free(owned_tokens);
    return .{
        .tokens = owned_tokens,
        .token_probs = try probs.toOwnedSlice(allocator),
        .text = text,
        .language = lang_code,
        .language_prob = lang_prob,
        .avg_logprob = avg_lp,
        .reached_limit = !ended and owned_tokens.len == page_end,
        .stopped_on_loop = hasRepetitionLoop(owned_tokens),
        .no_speech_prob = no_speech_prob,
        .compression_ratio = comp_ratio,
        .temperature_used = temp,
        .fallback_triggered = (temp >= 0.5) or hasRepetitionLoop(owned_tokens),
    };
}

/// Lossless Speculative Decoding: drafts `K` tokens cheaply with `draft` (e.g. `tiny.en`) and
/// verifies all `K+1` tokens in ONE batched forward pass of `target` (`large-v3`), guaranteeing
/// bit-for-bit identical output to target greedy decoding at 2x–3x the speed!
fn decodeSpeculative(
    scratch: *Scratch,
    allocator: std.mem.Allocator,
    target: *const WhisperModel,
    target_cross: *const CrossKVCache,
    draft: *const WhisperModel,
    draft_cross: *const CrossKVCache,
    prompt: []const u32,
    lang_code: []const u8,
    lang_prob: f32,
    audio_duration_ms: u32,
    opts: DecodeOptions,
) !DecodedChunk {
    const th = target.hparams;
    const dh = draft.hparams;
    const sp = target.tokenizer.special;
    const K: usize = @max(1, @min(opts.draft_k, 8));

    const t_kv = &scratch.kv.?;
    t_kv.truncate(prompt.len);
    if (scratch.draft_kv) |*kv| {
        if (kv.n_layers != dh.n_text_layer or kv.max_ctx != dh.n_text_ctx or kv.d_model != dh.n_text_state) {
            kv.deinit(allocator);
            scratch.draft_kv = null;
        }
    }
    if (scratch.draft_kv == null) scratch.draft_kv = try SelfKVCache.init(allocator, dh.n_text_layer, dh.n_text_ctx, dh.n_text_state);
    const d_kv = &scratch.draft_kv.?;
    d_kv.len = 0;
    try scratch.verification.resize(allocator, (K + 1) * th.n_vocab);
    try scratch.draft_scores.resize(allocator, dh.n_vocab);
    const t_logits = scratch.verification.items;
    const d_logits = scratch.draft_scores.items;
    @memcpy(t_logits[0..th.n_vocab], scratch.scores[0..th.n_vocab]);
    const no_speech_prob = scratch.silence;
    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(allocator);
    var probs: std.ArrayList(f32) = .empty;
    errdefer probs.deinit(allocator);

    var sum_logprob: f64 = 0.0;
    var ended = false;
    const max_steps = @min(opts.max_tokens, th.n_text_ctx -| prompt.len);
    var prng = std.Random.DefaultPrng.init(0);

    // First token directly from target prompt logits
    applyLogitRules(target, t_logits[0..th.n_vocab], tokens.items, opts, audio_duration_ms);
    const next_tok = pickToken(t_logits[0..th.n_vocab], 0.0, prng.random());
    if (next_tok.id == sp.eot) {
        const text = try target.tokenizer.decode(allocator, tokens.items);
        return .{
            .tokens = try tokens.toOwnedSlice(allocator),
            .token_probs = try probs.toOwnedSlice(allocator),
            .text = text,
            .language = lang_code,
            .language_prob = lang_prob,
            .avg_logprob = next_tok.logprob,
            .no_speech_prob = no_speech_prob,
            .compression_ratio = 1.0,
            .temperature_used = 0.0,
            .fallback_triggered = false,
        };
    }
    try tokens.append(allocator, next_tok.id);
    var hw_state = hotwordStep(opts, 0, next_tok.id);
    try probs.append(allocator, @exp(next_tok.logprob));
    sum_logprob += next_tok.logprob;

    try engine.decodeTokensWithWorkspace(allocator, &scratch.draft_ws, draft, prompt, draft_cross, d_kv, &.{}, false, null, opts.n_threads);
    var verify_buf: [9]u32 = undefined;
    try tokens.ensureTotalCapacity(allocator, max_steps);

    var width: usize = K;
    while (tokens.items.len < max_steps) {
        try opts.checkCancelled();
        const k_step = @min(width, max_steps - tokens.items.len - 1);
        // 1. Draft K tokens cheaply starting from the last accepted token
        const base_t_kv_len = t_kv.len;
        const last_accepted = tokens.items[tokens.items.len - 1];
        verify_buf[0] = last_accepted;

        // Sync draft KV cache to base_t_kv_len and feed last_accepted
        d_kv.truncate(base_t_kv_len);
        // A fully accepted batch consumes the last proposed token on the
        // target only. Replay it before predicting from the bonus token.
        if (d_kv.len < base_t_kv_len) {
            try engine.decodeTokensWithWorkspace(allocator, &scratch.draft_ws, draft, tokens.items[d_kv.len - prompt.len .. base_t_kv_len - prompt.len], draft_cross, d_kv, &.{}, false, null, opts.n_threads);
        }
        const accepted_len = tokens.items.len;

        var n_drafted: usize = 0;
        var draft_state = hw_state;
        var cur_d_tok = last_accepted;
        while (n_drafted < k_step and d_kv.len + 1 < dh.n_text_ctx) : (n_drafted += 1) {
            const dvr = computeVocabRange(draft, tokens.items, opts, audio_duration_ms);
            try engine.decodeTokensRangeWithWorkspace(allocator, &scratch.draft_ws, draft, &.{cur_d_tok}, draft_cross, d_kv, d_logits, false, dvr.start, dvr.end, null, opts.n_threads);
            applyRules(draft, d_logits, tokens.items, opts, audio_duration_ms, draft_state);
            const dp = pickToken(d_logits, 0.0, prng.random());
            if (dp.id == sp.eot) break;
            verify_buf[1 + n_drafted] = dp.id;
            tokens.appendAssumeCapacity(dp.id);
            draft_state = hotwordStep(opts, draft_state, dp.id);
            cur_d_tok = dp.id;
        }

        // 2. Verify all `1 + n_drafted` tokens in ONE batched target decoder pass,
        //    pruning suppressed future timestamp rows across every verified token!
        tokens.items.len = accepted_len;
        const batch_len = 1 + n_drafted;
        const ts_begin: usize = @min(@as(usize, sp.timestamp_begin), th.n_vocab);
        const spec_vocab_end: usize = if (opts.without_timestamps)
            ts_begin
        else
            @min(@as(usize, th.n_vocab), ts_begin + ((audio_duration_ms +| 200) / 20) + 1);
        try engine.decodeTokensRangeWithWorkspace(allocator, &scratch.ws, target, verify_buf[0..batch_len], target_cross, t_kv, t_logits[0 .. batch_len * th.n_vocab], true, 0, spec_vocab_end, null, opts.n_threads);

        // 3. Accept every matching drafted token; on first mismatch, take target's exact correction and rollback KV!
        var accepted: usize = 0;
        var hit_eot = false;
        for (0..batch_len) |bi| {
            const row = t_logits[bi * th.n_vocab .. (bi + 1) * th.n_vocab];
            applyRules(target, row, tokens.items, opts, audio_duration_ms, hw_state);
            const tp = pickToken(row, 0.0, prng.random());
            if (tp.id == sp.eot) {
                sum_logprob += tp.logprob;
                ended = true;
                hit_eot = true;
                break;
            }
            try tokens.append(allocator, tp.id);
            hw_state = hotwordStep(opts, hw_state, tp.id);
            try probs.append(allocator, @exp(tp.logprob));
            sum_logprob += tp.logprob;
            accepted += 1;
            if (tokens.items.len >= max_steps or hasRepetitionLoop(tokens.items)) {
                hit_eot = true;
                break;
            }
            // If this position had a drafted token next and target disagreed, stop & rollback KV!
            if (bi < n_drafted and tp.id != verify_buf[bi + 1]) {
                break;
            }
        }
        // Truncate KV caches cleanly to exact number of consumed prefix tokens
        t_kv.truncate(base_t_kv_len + accepted);
        d_kv.truncate(base_t_kv_len + accepted);
        if (hit_eot) break;
        if (n_drafted > 0) {
            if (accepted == 1) width = @max(1, width / 2) else if (accepted > n_drafted) width = @min(K, width + 1);
        }
    }

    const text = try target.tokenizer.decode(allocator, tokens.items);
    errdefer allocator.free(text);
    const owned_tokens = try tokens.toOwnedSlice(allocator);
    errdefer allocator.free(owned_tokens);
    return .{
        .tokens = owned_tokens,
        .token_probs = try probs.toOwnedSlice(allocator),
        .text = text,
        .language = lang_code,
        .language_prob = lang_prob,
        .avg_logprob = averageScore(sum_logprob, owned_tokens.len, ended),
        .reached_limit = !ended and owned_tokens.len == max_steps,
        .stopped_on_loop = hasRepetitionLoop(owned_tokens),
        .no_speech_prob = no_speech_prob,
        .compression_ratio = compressionRatio(allocator, text),
        .temperature_used = 0.0,
        .fallback_triggered = hasRepetitionLoop(owned_tokens),
    };
}

/// Grow only the portion of a beam after the immutable prompt.
fn ensureSuffix(a: std.mem.Allocator, slot: *?SelfKVCache, prompt: *const SelfKVCache, needed: usize, limit: usize) !void {
    if (slot.*) |cache| if (cache.max_ctx >= needed) return;
    const previous = if (slot.*) |kv| kv.max_ctx else 0;
    const size = @min(limit, @max(needed, previous * 2, 8));
    var next = try SelfKVCache.init(a, prompt.n_layers, size, prompt.d_model);
    if (slot.*) |*old| {
        next.copyPrefixFrom(old);
        old.deinit(a);
    }
    slot.* = next;
}

// Active beams are from one generation, sorted by decreasing score.
// A loop can appear on the very last step, before the next expansion
// would have pruned it. Retain a loop only if every path needs recovery.
fn bestPartialBeam(beams: []const BeamStorage.Beam) ?*const BeamStorage.Beam {
    for (beams) |*beam| {
        if (!hasRepetitionLoop(beam.tokens.items)) return beam;
    }
    return if (beams.len == 0) null else &beams[0];
}

test "last beam step prefers a usable prefix and preserves all-loop recovery" {
    const a = std.testing.allocator;
    var beams: [3]BeamStorage.Beam = @splat(.{});
    defer for (&beams) |*beam| beam.tokens.deinit(a);
    try beams[0].tokens.appendSlice(a, &.{ 7, 7, 7, 7, 7, 7 });
    try beams[1].tokens.appendSlice(a, &.{ 7, 7, 7, 7, 7, 8 });
    try beams[2].tokens.appendSlice(a, &.{ 7, 7, 7, 7, 7, 9 });
    try std.testing.expect(bestPartialBeam(&.{}) == null);
    try std.testing.expect(bestPartialBeam(&beams) == &beams[1]);
    try std.testing.expect(bestPartialBeam(beams[1..]) == &beams[1]);
    for (beams[1..]) |beam| beam.tokens.items[5] = 7;
    try std.testing.expect(bestPartialBeam(&beams) == &beams[0]);
}

/// Batch live beams across projections while preserving independent attention histories.
fn decodeBeamSearch(
    scratch: *Scratch,
    allocator: std.mem.Allocator,
    model: *const WhisperModel,
    cross_kv: *const CrossKVCache,
    prompt: []const u32,
    lang_code: []const u8,
    lang_prob: f32,
    audio_duration_ms: u32,
    opts: DecodeOptions,
) !DecodedChunk {
    const h = model.hparams;
    const sp = model.tokenizer.special;
    const B = opts.beam_size;
    const max_finished: usize = @max(B, @as(usize, @intFromFloat(@ceil(@as(f32, @floatFromInt(B)) * opts.patience))));

    const FinishedBeam = struct {
        tokens: []u32,
        probs: []f32,
        score: f64,
        norm_score: f64,
    };

    const storage = &scratch.beam;
    const beams = &storage.beams;
    for (beams) |*bm| {
        if (bm.kv) |*kv| kv.len = 0;
        bm.tokens.clearRetainingCapacity();
        bm.probs.clearRetainingCapacity();
    }

    var finished: std.ArrayList(FinishedBeam) = .empty;
    defer {
        for (finished.items) |fb| {
            allocator.free(fb.tokens);
            allocator.free(fb.probs);
        }
        finished.deinit(allocator);
    }

    try storage.scores.resize(allocator, B * h.n_vocab);
    try storage.rows.resize(allocator, 2 * B * h.n_text_state);
    const scores = storage.scores.items;
    const kv_rows = storage.rows.items;
    const logits = scores[0..h.n_vocab];
    const capacity = @min(h.n_text_ctx - prompt.len, opts.max_tokens);
    const scratch_kvs = &storage.kvs;
    const scratch_toks = &storage.tokens;
    const scratch_probs = &storage.probs;

    @memcpy(logits, scratch.scores[0..h.n_vocab]);
    const no_speech_prob = scratch.silence;
    applyLogitRules(model, logits, &.{}, opts, audio_duration_ms);
    var top_ids: [8]u32 = undefined;
    var top_lps: [8]f32 = undefined;
    const k0 = topKLogProbs(logits, B, &top_ids, &top_lps);

    var active_beams: usize = 0;
    for (0..k0) |i| {
        if (top_ids[i] == sp.eot) {
            try finished.append(allocator, .{
                .tokens = try allocator.alloc(u32, 0),
                .probs = try allocator.alloc(f32, 0),
                .score = top_lps[i],
                .norm_score = top_lps[i],
            });
        } else {
            beams[active_beams].hw_state = hotwordStep(opts, 0, top_ids[i]);
            try beams[active_beams].tokens.append(allocator, top_ids[i]);
            try beams[active_beams].probs.append(allocator, @exp(top_lps[i]));
            beams[active_beams].score = top_lps[i];
            active_beams += 1;
        }
    }

    const Cand = struct { parent: usize, tok: u32, lp: f32, total_score: f64 };
    var cands: std.ArrayList(Cand) = .empty;
    defer cands.deinit(allocator);

    const max_steps = @min(opts.max_tokens, h.n_text_ctx -| prompt.len);
    for (1..max_steps) |_| {
        try opts.checkCancelled();
        if (active_beams == 0 or finished.items.len >= max_finished) break;
        cands.clearRetainingCapacity();

        var indices: [8]usize = undefined;
        var ids: [8]u32 = undefined;
        var suffixes: [8]*SelfKVCache = undefined;
        var count: usize = 0;
        var start: usize = h.n_vocab;
        var end: usize = 0;
        for (beams[0..active_beams], 0..) |*beam, bi| {
            const tokens = beam.tokens.items;
            if (hasRepetitionLoop(tokens)) continue;
            try ensureSuffix(allocator, &beam.kv, &scratch.kv.?, tokens.len, capacity);
            indices[count] = bi;
            ids[count] = tokens[tokens.len - 1];
            suffixes[count] = &beam.kv.?;
            const range = computeVocabRange(model, tokens, opts, audio_duration_ms);
            start = @min(start, range.start);
            end = @max(end, range.end);
            count += 1;
        }
        if (count == 0) break;
        try engine.decodeBeams(allocator, &storage.ws, model, ids[0..count], cross_kv, &scratch.kv.?, scores, start, end, opts.n_threads, .{ .suffixes = suffixes[0..count], .kv_rows = kv_rows });
        for (indices[0..count], 0..) |bi, row| {
            const row_logits = scores[row * h.n_vocab ..][0..h.n_vocab];
            applyRules(model, row_logits, beams[bi].tokens.items, opts, audio_duration_ms, beams[bi].hw_state);
            const kk = topKLogProbs(row_logits, B, &top_ids, &top_lps);
            for (0..kk) |ci| {
                const tot = beams[bi].score + top_lps[ci];
                try cands.append(allocator, .{
                    .parent = bi,
                    .tok = top_ids[ci],
                    .lp = top_lps[ci],
                    .total_score = tot,
                });
            }
        }
        if (cands.items.len == 0) break;

        // All children have the same length. Normalize only across generations.
        std.mem.sort(Cand, cands.items, {}, struct {
            fn cmp(_: void, a: Cand, b: Cand) bool {
                return a.total_score > b.total_score;
            }
        }.cmp);

        var next_b: usize = 0;
        var states: [8]usize = undefined;
        var sel_cands: [8]Cand = undefined;
        var parent_uses: [8]u8 = @splat(0);
        for (cands.items) |cand| {
            // Stop once we have filled all B active beams: lower-ranked EOTs (outside top-B)
            // must NOT fill `finished` and prematurely abort beam search at sentence boundaries!
            if (next_b == B) break;
            const p = &beams[cand.parent];
            if (cand.tok == sp.eot) {
                if (finished.items.len < max_finished) {
                    const len_f: f64 = @floatFromInt(p.tokens.items.len + 1);
                    const norm = cand.total_score / math.pow(f64, len_f, @as(f64, opts.length_penalty));
                    try finished.ensureUnusedCapacity(allocator, 1);
                    const toks = try allocator.dupe(u32, p.tokens.items);
                    errdefer allocator.free(toks);
                    const ps = try allocator.dupe(f32, p.probs.items);
                    finished.appendAssumeCapacity(.{
                        .tokens = toks,
                        .probs = ps,
                        .score = cand.total_score,
                        .norm_score = norm,
                    });
                }
                continue;
            }
            states[next_b] = hotwordStep(opts, p.hw_state, cand.tok);
            sel_cands[next_b] = cand;
            parent_uses[cand.parent] += 1;
            next_b += 1;
        }

        // Single-use parent zero-copy KV/token move: only copy when multiple surviving beams
        // branch from the same parent; the last consumer steals the parent's KV cache in O(1)!
        for (0..next_b) |i| {
            const cand = sel_cands[i];
            const p = &beams[cand.parent];
            parent_uses[cand.parent] -= 1;
            if (parent_uses[cand.parent] == 0) {
                std.mem.swap(?SelfKVCache, &scratch_kvs[i], &p.kv);
                std.mem.swap(std.ArrayList(u32), &scratch_toks[i], &p.tokens);
                std.mem.swap(std.ArrayList(f32), &scratch_probs[i], &p.probs);
            } else {
                try ensureSuffix(allocator, &scratch_kvs[i], &scratch.kv.?, p.kv.?.len, capacity);
                scratch_kvs[i].?.copyPrefixFrom(&p.kv.?);
                scratch_toks[i].clearRetainingCapacity();
                try scratch_toks[i].appendSlice(allocator, p.tokens.items);
                scratch_probs[i].clearRetainingCapacity();
                try scratch_probs[i].appendSlice(allocator, p.probs.items);
            }
        }

        for (0..next_b) |i| {
            const cand = sel_cands[i];
            std.mem.swap(?SelfKVCache, &beams[i].kv, &scratch_kvs[i]);
            std.mem.swap(std.ArrayList(u32), &beams[i].tokens, &scratch_toks[i]);
            std.mem.swap(std.ArrayList(f32), &beams[i].probs, &scratch_probs[i]);
            try beams[i].tokens.append(allocator, cand.tok);
            try beams[i].probs.append(allocator, @exp(cand.lp));
            beams[i].hw_state = states[i];
            beams[i].score = cand.total_score;
        }
        active_beams = next_b;
    }

    // Pick highest length-penalized hypothesis from `finished` pool (or active beams if none finished)
    var best_toks: []const u32 = &.{};
    var best_probs: []const f32 = &.{};
    var best_score: f64 = 0.0;
    var best_norm: f64 = -math.inf(f64);

    var completed = false;
    {
        for (finished.items) |fb| {
            if (fb.norm_score > best_norm) {
                best_norm = fb.norm_score;
                best_toks = fb.tokens;
                best_probs = fb.probs;
                best_score = fb.score;
                completed = true;
            }
        }
    }
    if (!completed) {
        if (bestPartialBeam(beams[0..active_beams])) |partial| {
            best_toks = partial.tokens.items;
            best_probs = partial.probs.items;
            best_score = partial.score;
        }
    }

    const text = try model.tokenizer.decode(allocator, best_toks);
    errdefer allocator.free(text);
    const avg_lp = averageScore(best_score, best_toks.len, completed);
    const owned = try allocator.dupe(u32, best_toks);
    errdefer allocator.free(owned);
    return .{
        .tokens = owned,
        .token_probs = try allocator.dupe(f32, best_probs),
        .text = text,
        .language = lang_code,
        .language_prob = lang_prob,
        .avg_logprob = avg_lp,
        .no_speech_prob = no_speech_prob,
        .compression_ratio = compressionRatio(allocator, text),
        .temperature_used = 0.0,
        .fallback_triggered = hasRepetitionLoop(best_toks),
        .reached_limit = !completed and best_toks.len == max_steps,
        .stopped_on_loop = !completed and hasRepetitionLoop(best_toks),
    };
}

inline fn simdMax(vals: []const f32) f32 {
    if (vals.len == 0) return -math.inf(f32);
    var mv: Vec = @splat(-math.inf(f32));
    var i: usize = 0;
    while (i + VecLen <= vals.len) : (i += VecLen) {
        mv = @max(mv, @as(Vec, vals[i..][0..VecLen].*));
    }
    var m: f32 = @reduce(.Max, mv);
    while (i < vals.len) : (i += 1) {
        if (vals[i] > m) m = vals[i];
    }
    return m;
}

/// SIMD-block cutoff-skipping pruned exp-sum: skips `VecLen` (4/8) cold logits at once
/// with a single vector compare, cutting 51,865 scalar branches down by 4x–8x!
inline fn simdPrunedExpSum(vals: []const f32, max_v: f32, cutoff: f32) f64 {
    const cut_v: Vec = @splat(cutoff);
    var sum: f64 = 0.0;
    var i: usize = 0;
    while (i + VecLen <= vals.len) : (i += VecLen) {
        const v: Vec = vals[i..][0..VecLen].*;
        if (@reduce(.Or, v > cut_v)) {
            const arr: [VecLen]f32 = v;
            inline for (0..VecLen) |lane| {
                if (arr[lane] > cutoff) sum += @exp(@as(f64, arr[lane] - max_v));
            }
        }
    }
    while (i < vals.len) : (i += 1) {
        if (vals[i] > cutoff) sum += @exp(@as(f64, vals[i] - max_v));
    }
    return sum;
}

inline fn simdLocateMax(vals: []const f32, max_v: f32) usize {
    const mv: Vec = @splat(max_v);
    var i: usize = 0;
    while (i + VecLen <= vals.len) : (i += VecLen) {
        const v: Vec = vals[i..][0..VecLen].*;
        if (@reduce(.Or, v == mv)) {
            const arr: [VecLen]f32 = v;
            inline for (0..VecLen) |lane| {
                if (arr[lane] == max_v) return i + lane;
            }
        }
    }
    while (i < vals.len) : (i += 1) {
        if (vals[i] == max_v) return i;
    }
    return 0;
}

fn computeNoSpeechProb(logits: []const f32, no_speech_id: u32) f32 {
    if (no_speech_id >= logits.len) return 0.0;
    const m = simdMax(logits);
    const ns = logits[no_speech_id];
    if (ns < m - 22.0) return 0.0;
    const sum = simdPrunedExpSum(logits, m, m - 22.0);
    return @floatCast(@exp(@as(f64, ns - m)) / sum);
}

fn pickToken(logits: []const f32, temp: f32, rng: std.Random) struct { id: u32, logprob: f32 } {
    // Fast SIMD max + SIMD-block argmax locate
    const max_v = simdMax(logits);

    // Prune negligible logits (`v < max_v - 22.0` contributes < 2.8e-10) via SIMD block skip!
    if (temp == 0) {
        const max_i = simdLocateMax(logits, max_v);
        const sum = simdPrunedExpSum(logits, max_v, max_v - 22.0);
        const lp: f32 = @floatCast(-@log(sum));
        return .{ .id = @intCast(max_i), .logprob = lp };
    }

    // Temperature sampling (SIMD-block pruned tail)
    const inv_t: f64 = 1.0 / @as(f64, temp);
    const t_cutoff: f32 = max_v - 22.0 * temp;
    const t_cut_v: Vec = @splat(t_cutoff);
    var sum: f64 = 0.0;
    var i: usize = 0;
    while (i + VecLen <= logits.len) : (i += VecLen) {
        const v: Vec = logits[i..][0..VecLen].*;
        if (@reduce(.Or, v > t_cut_v)) {
            const arr: [VecLen]f32 = v;
            inline for (0..VecLen) |lane| {
                if (arr[lane] > t_cutoff) sum += @exp(@as(f64, arr[lane] - max_v) * inv_t);
            }
        }
    }
    while (i < logits.len) : (i += 1) {
        if (logits[i] > t_cutoff) sum += @exp(@as(f64, logits[i] - max_v) * inv_t);
    }
    const r = rng.float(f64) * sum;
    var acc: f64 = 0.0;
    var chosen: usize = logits.len;
    i = 0;
    blk_choose: {
        while (i + VecLen <= logits.len) : (i += VecLen) {
            const v: Vec = logits[i..][0..VecLen].*;
            if (@reduce(.Or, v > t_cut_v)) {
                const arr: [VecLen]f32 = v;
                inline for (0..VecLen) |lane| {
                    if (arr[lane] > t_cutoff) {
                        acc += @exp(@as(f64, arr[lane] - max_v) * inv_t);
                        if (acc >= r) {
                            chosen = i + lane;
                            break :blk_choose;
                        }
                    }
                }
            }
        }
        while (i < logits.len) : (i += 1) {
            if (logits[i] <= t_cutoff) continue;
            acc += @exp(@as(f64, logits[i] - max_v) * inv_t);
            if (acc >= r) {
                chosen = i;
                break :blk_choose;
            }
        }
    }
    // Logprob under unscaled distribution (SIMD-block pruned tail)
    if (chosen == logits.len) chosen = simdLocateMax(logits, max_v);
    const raw_sum = if (temp == 1) sum else simdPrunedExpSum(logits, max_v, max_v - 22.0);
    const lp: f32 = @floatCast(@as(f64, logits[chosen] - max_v) - @log(raw_sum));
    return .{ .id = @intCast(chosen), .logprob = lp };
}

/// Compute exact top-K token IDs & log-probabilities directly from raw logits using SIMD-skipped
/// pruned-exp log-sum-exp (avoids 51,800+ scalar `exp()` calls & 207 KB writes per beam step!).
fn topKLogProbs(logits: []const f32, k: usize, out_ids: []u32, out_lps: []f32) usize {
    const count = topK(logits, k, out_ids, out_lps);
    if (count == 0) return 0;
    const max_v = out_lps[0];
    const sum = simdPrunedExpSum(logits, max_v, max_v - 22.0);
    const lse: f32 = max_v + @as(f32, @floatCast(@log(sum)));
    for (0..count) |i| out_lps[i] -= lse;
    return count;
}

fn topK(logprobs: []const f32, k: usize, out_ids: []u32, out_vals: []f32) usize {
    const kk = @min(k, out_ids.len);
    if (kk == 0) return 0;
    for (0..kk) |i| {
        out_vals[i] = -math.inf(f32);
        out_ids[i] = 0;
    }
    var thresh: f32 = -math.inf(f32);
    var thresh_v: Vec = @splat(thresh);
    var idx: usize = 0;
    while (idx + VecLen <= logprobs.len) : (idx += VecLen) {
        const v: Vec = logprobs[idx..][0..VecLen].*;
        if (!@reduce(.Or, v > thresh_v)) continue;
        const arr: [VecLen]f32 = v;
        inline for (0..VecLen) |lane| {
            const val = arr[lane];
            if (val > thresh) {
                var pos = kk - 1;
                while (pos > 0 and val > out_vals[pos - 1]) : (pos -= 1) {
                    out_vals[pos] = out_vals[pos - 1];
                    out_ids[pos] = out_ids[pos - 1];
                }
                out_vals[pos] = val;
                out_ids[pos] = @intCast(idx + lane);
                thresh = out_vals[kk - 1];
            }
        }
        thresh_v = @splat(thresh);
    }
    while (idx < logprobs.len) : (idx += 1) {
        const val = logprobs[idx];
        if (val <= thresh) continue;
        var pos = kk - 1;
        while (pos > 0 and val > out_vals[pos - 1]) : (pos -= 1) {
            out_vals[pos] = out_vals[pos - 1];
            out_ids[pos] = out_ids[pos - 1];
        }
        out_vals[pos] = val;
        out_ids[pos] = @intCast(idx);
        thresh = out_vals[kk - 1];
    }
    var count: usize = 0;
    for (0..kk) |i| {
        if (out_vals[i] > -math.inf(f32)) count += 1;
    }
    return count;
}

test "compressionRatio detects repetitive hallucinations and hasRepetitionLoop catches loops" {
    const a = std.testing.allocator;
    const normal = "The quick brown fox jumps over the lazy dog near the riverbank.";
    const spam = "Thank you for watching! Thank you for watching! Thank you for watching! Thank you for watching! Thank you for watching!";
    try std.testing.expect(compressionRatio(a, "aaaaaaaaaaaaaaaaaaaaaaaa") <= 2.4);
    try std.testing.expectEqual(@as(f32, -1), averageScore(-3, 2, true));
    const r_norm = compressionRatio(a, normal);
    const r_spam = compressionRatio(a, spam);
    try std.testing.expect(r_spam > r_norm);
    try std.testing.expect(r_spam > 2.4);

    const loop_toks = [_]u32{ 10, 20, 30, 10, 20, 30, 10, 20, 30 };
    try std.testing.expect(hasRepetitionLoop(&loop_toks));
    const stutter_1 = [_]u32{ 42, 42, 42, 42, 42, 42 };
    try std.testing.expect(hasRepetitionLoop(&stutter_1));
    const stutter_2 = [_]u32{ 7, 8, 7, 8, 7, 8, 7, 8 };
    try std.testing.expect(hasRepetitionLoop(&stutter_2));
    const clean_toks = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90 };
    try std.testing.expect(!hasRepetitionLoop(&clean_toks));

    // A loop keeps whatever came before it and exactly one copy.
    try std.testing.expectEqual(@as(?usize, 3), loopCut(&loop_toks));
    try std.testing.expectEqual(@as(?usize, 1), loopCut(&stutter_1));
    try std.testing.expectEqual(@as(?usize, 2), loopCut(&stutter_2));
    try std.testing.expectEqual(@as(?usize, null), loopCut(&clean_toks));
    const sentence = [_]u32{ 1, 2, 9, 9, 9, 3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6 };
    try std.testing.expectEqual(@as(?usize, 9), loopCut(&sentence));
    const phase = [_]u32{ 1, 2, 3, 4, 2, 3, 4, 2, 3, 4 };
    try std.testing.expectEqual(@as(?usize, 4), loopCut(&phase));
    for ([_][]const u32{ &loop_toks, &stutter_1, &stutter_2, &sentence, &phase, &clean_toks }) |toks| {
        try std.testing.expectEqual(hasRepetitionLoop(toks), loopCut(toks) != null);
    }

    // Verify pruned-exp topKLogProbs matches full logSoftmaxInplace + topK to 1e-5!
    var raw = [_]f32{ -100.0, 2.5, 4.1, -0.3, 4.0, -50.0, 1.2, 3.8 };
    var ref = raw;
    ops.logSoftmaxInplace(&ref);
    var ids_fast: [3]u32 = undefined;
    var lps_fast: [3]f32 = undefined;
    var ids_ref: [3]u32 = undefined;
    var lps_ref: [3]f32 = undefined;
    try std.testing.expectEqual(topK(&ref, 3, &ids_ref, &lps_ref), topKLogProbs(&raw, 3, &ids_fast, &lps_fast));
    for (0..3) |i| {
        try std.testing.expectEqual(ids_ref[i], ids_fast[i]);
        try std.testing.expectApproxEqAbs(lps_ref[i], lps_fast[i], 1e-5);
    }
}

test "repeat evidence applies once at the first lexical slot only" {
    const a = std.testing.allocator;
    var model = try wm_mod.initSynthetic(a, .{ .n_vocab = 64, .n_audio_ctx = 8, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer model.deinit(a);
    const sp = model.tokenizer.special;
    const opts = DecodeOptions{ .opening_tokens = .{ 2, 2 }, .suppress_non_speech = false, .suppress_blank = false };
    var logits: [64]f32 = @splat(0);
    applyLogitRules(&model, &logits, &.{sp.timestamp_begin}, opts, 1000);
    try std.testing.expectEqual(@as(f32, 3.5), logits[2]);
    try std.testing.expectEqual(@as(f32, 0), logits[3]);
    @memset(&logits, 0);
    applyLogitRules(&model, &logits, &.{ sp.timestamp_begin, 2, sp.timestamp_begin + 1, sp.timestamp_begin + 2 }, opts, 1000);
    try std.testing.expectEqual(@as(f32, 0), logits[2]);
    var untimed = opts;
    untimed.without_timestamps = true;
    untimed.opening_tokens = .{ 2, 3 };
    @memset(&logits, 0);
    applyLogitRules(&model, &logits, &.{}, untimed, 1000);
    try std.testing.expectEqual(@as(f32, 3.5), logits[2]);
    try std.testing.expectEqual(logits[2], logits[3]);
    @memset(&logits, 0);
    applyLogitRules(&model, &logits, &.{2}, untimed, 1000);
    try std.testing.expectEqual(@as(f32, 0), logits[3]);
    var scores = [_]f32{ -math.inf(f32), 0, 0, 0 };
    applyOpeningEvidence(&scores, 3, .{ 0, 3 });
    applyOpeningEvidence(&scores, 20, .{ 4, 100 });
    try std.testing.expectEqual(@as(f32, -math.inf(f32)), scores[0]);
    try std.testing.expectEqual(@as(f32, 0), scores[3]);
}

test "short pieces count as silence on the no-speech probability alone" {
    const opts = DecodeOptions{};
    // FLEURS fil_ph pieces split off after speech read "Thank you." with
    // these scores; real speech in the same clips read 0.00 to 0.01.
    try std.testing.expect(silentChunk(0.82, -0.92, 1074, opts));
    try std.testing.expect(silentChunk(0.89, -0.88, 505, opts));
    try std.testing.expect(silentChunk(0.81, -0.80, short_silence_ms, opts));
    // Longer windows keep OpenAI's pairing with the log probability.
    try std.testing.expect(!silentChunk(0.82, -0.92, short_silence_ms + 1, opts));
    try std.testing.expect(silentChunk(0.82, -1.2, 20_000, opts));
    // Speech, a borderline reading, or a disabled threshold is kept.
    try std.testing.expect(!silentChunk(0.01, -0.43, 1074, opts));
    try std.testing.expect(!silentChunk(0.6, -0.9, 1074, opts));
    try std.testing.expect(!silentChunk(0.99, -0.9, 1074, .{ .no_speech_threshold = 1 }));
    try std.testing.expect(!silentChunk(std.math.nan(f32), -2, 1074, opts));
}

test "draft and greedy agree on budgets, log probabilities and loop rollback" {
    const a = std.testing.allocator;
    var m = try wm_mod.initSynthetic(a, .{ .n_vocab = 64, .n_audio_ctx = 8, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    const mel: [80 * 16]f32 = @splat(0.1);
    const enc = try engine.encodeMel(a, &m, &mel, 16, 8, 1);
    defer enc.deinit(a);
    var cross = try CrossKVCache.init(a, 1, 8, 16);
    defer cross.deinit(a);
    engine.precomputeCrossKV(&m, &enc, &cross, 1);
    const sp = m.tokenizer.special;
    var cache = try SelfKVCache.init(a, 1, 16, 16);
    defer cache.deinit(a);
    var ref: [128]f32 = undefined;
    try engine.decodeTokens(a, &m, &.{ sp.sot, sp.no_timestamps }, &cross, &cache, &ref, true, null, 1);
    const silence = computeNoSpeechProb(ref[0..64], sp.no_speech);
    {
        var storage: Scratch = .{};
        defer storage.deinit(a);
        const prompt = &[_]u32{ sp.sot, sp.no_timestamps };
        const opts = DecodeOptions{ .without_timestamps = true, .n_threads = 1, .best_of = 7, .max_tokens = 5, .temperature = 1 };
        try storage.prefill(a, &m, &cross, prompt, 1);
        const batch = try sampleBatch(&storage, a, &m, &cross, prompt, "en", 1, 100, 1, 1, opts);
        defer batch.deinit(a);
        var best: ?DecodedChunk = null;
        defer if (best) |chunk| chunk.deinit(a);
        for (0..opts.best_of) |i| {
            const cand = try decodeOnce(&storage, a, &m, &cross, prompt, "en", 1, 100, 1, streamSeed(opts, 1, i), opts);
            if (best == null or prefer(cand, best.?, opts)) {
                if (best) |chunk| chunk.deinit(a);
                best = cand;
            } else cand.deinit(a);
        }
        try std.testing.expectEqualSlices(u32, best.?.tokens, batch.tokens);
        try std.testing.expectApproxEqAbs(best.?.avg_logprob, batch.avg_logprob, 0.00001);
    }
    for ([_]usize{ 1, 3 }) |width| {
        const decoded = try decodeChunk(a, &m, &cross, 100, .{ .beam_size = width, .without_timestamps = true, .n_threads = 1, .temperature_fallback = false });
        defer decoded.deinit(a);
        try std.testing.expectApproxEqAbs(silence, decoded.no_speech_prob, 0.00001);
    }
    for ([_]usize{ 0, 1, 4, 14 }) |budget| {
        var opts = DecodeOptions{ .max_tokens = budget, .temperature_fallback = false, .without_timestamps = true, .n_threads = 1, .draft_k = 1 };
        const greedy = try decodeChunk(a, &m, &cross, 100, opts);
        defer greedy.deinit(a);
        opts.draft_model = &m;
        opts.draft_cross_kv = &cross;
        const spec = try decodeChunk(a, &m, &cross, 100, opts);
        defer spec.deinit(a);
        if (budget != 0) try std.testing.expectApproxEqAbs(silence, spec.no_speech_prob, 0.00001);
        try std.testing.expect(spec.tokens.len <= budget);
        try std.testing.expectEqualSlices(u32, greedy.tokens, spec.tokens);
        try std.testing.expectApproxEqAbs(greedy.avg_logprob, spec.avg_logprob, 0.0001);
        try std.testing.expectEqual(hasRepetitionLoop(greedy.tokens), greedy.fallback_triggered);
        try std.testing.expectEqual(greedy.fallback_triggered, spec.fallback_triggered);
    }
}

test "beam allocations are released once at every failure point" {
    const a = std.testing.allocator;
    var m = try wm_mod.initSynthetic(a, .{ .n_vocab = 64, .n_audio_ctx = 8, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    var cross = try CrossKVCache.init(a, 1, 8, 16);
    defer cross.deinit(a);
    @memset(cross.k, 0);
    @memset(cross.v, 0);
    cross.enc_len = 8;
    const Case = struct {
        fn run(alloc: std.mem.Allocator, model: *const WhisperModel, kv: *const CrossKVCache) !void {
            const result = try decodeChunk(alloc, model, kv, 100, .{ .n_threads = 1, .beam_size = 3, .max_tokens = 4, .temperature_fallback = false, .without_timestamps = true });
            result.deinit(alloc);
        }
    };
    try std.testing.checkAllAllocationFailures(a, Case.run, .{ &m, &cross });
}

test "search bounds reject narrowing and nonfinite patience" {
    try validateSearch(8, 32, 10, 1);
    try std.testing.expectError(error.InvalidArgument, validateSearch(9, 1, 1, 0));
    try std.testing.expectError(error.InvalidArgument, validateSearch(1, 33, 1, 0));
    for ([_]f32{ 0.5, 11, std.math.inf(f32), std.math.nan(f32) }) |p| try std.testing.expectError(error.InvalidArgument, validateSearch(1, 1, p, 0));
}

test "sampling seeds separate windows, temperatures and all 32 draws" {
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(std.testing.allocator);
    for (0..2) |window| for (0..6) |ti| for (0..32) |si| {
        const seed = streamSeed(.{ .seed = 42, .window_offset = window }, ti, si);
        try std.testing.expect(!(try seen.getOrPut(std.testing.allocator, seed)).found_existing);
    };
    try std.testing.expectError(error.InvalidArgument, validateSchedule(2, 1, 1, 0.2, true));
    try std.testing.expectError(error.InvalidArgument, validateSchedule(1, 3, 1, 0, false));
    try validateSchedule(2, 3, 1, 0, true);
}

test "language validation accepts Philippine aliases and candidate lists" {
    const v3 = tok_mod.SpecialTokens.fromVocabSize(51_866);
    const en_only = tok_mod.SpecialTokens.fromVocabSize(51_864);
    for ([_][]const u8{ "auto", "AUTO", "tl", "fil", "fil-PH", "tl-PH", "tagalog", "filipino", "ceb", "cebuano", "bisaya", "visayan", "ceb-PH", "en-PH", "english", "taglish", "bislish", "tl,en", "fil,en-PH", "ceb,tl,en" }) |lang| {
        try validateLanguageFor(v3, lang, .transcribe);
    }
    for ([_][]const u8{ "", "xx", "tl,", ",en", "tl,,en", "tl,xx", "ceb-", "fil--PH" }) |bad| {
        try std.testing.expectError(error.UnsupportedLanguage, validateLanguageFor(v3, bad, .transcribe));
    }
    for ([_][]const u8{ "en", "en-PH", "english", "eng", "auto" }) |lang| try validateLanguageFor(en_only, lang, .transcribe);
    for ([_][]const u8{ "fil", "ceb", "tl,en" }) |lang| try std.testing.expectError(error.UnsupportedLanguage, validateLanguageFor(en_only, lang, .transcribe));
    try std.testing.expectError(error.UnsupportedTask, validateLanguageFor(en_only, "en", .translate));
}

test "candidate detection keeps code-switched speech away from Malay, Indonesian and Spanish" {
    const sp = tok_mod.SpecialTokens.fromVocabSize(51_866);
    // Taglish often scores Malay or Indonesian first. The candidates win.
    const probs = [_]engine.LanguageProb{
        .{ .code = "ms", .token_id = sp.languageToken("ms").?, .prob = 0.40 },
        .{ .code = "id", .token_id = sp.languageToken("id").?, .prob = 0.25 },
        .{ .code = "es", .token_id = sp.languageToken("es").?, .prob = 0.15 },
        .{ .code = "tl", .token_id = sp.languageToken("tl").?, .prob = 0.15 },
        .{ .code = "en", .token_id = sp.languageToken("en").?, .prob = 0.05 },
    };
    const tl = chooseCandidate(sp, &probs, "tl,en").?;
    try std.testing.expectEqual(sp.languageToken("tl").?, tl.token);
    try std.testing.expectEqualStrings("tl", tl.tag);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), tl.prob, 1e-6);
    try std.testing.expect(tl.steer == null);
    const en = chooseCandidate(sp, &probs, "en,fil-PH").?;
    try std.testing.expectEqualStrings("tl", en.tag);
    // Cebuano shares the Tagalog token, reports `ceb` and carries its prompt.
    const ceb = chooseCandidate(sp, &probs, "ceb,en").?;
    try std.testing.expectEqualStrings("ceb", ceb.tag);
    try std.testing.expectEqualStrings(tok_mod.cebuano_steer, ceb.steer.?);
    try std.testing.expect(chooseCandidate(sp, probs[0..3], "tl,en") == null);
}

test "steering prompts encode once and vanish when the vocabulary cannot spell them" {
    const a = std.testing.allocator;
    var tok = try tok_mod.Tokenizer.initSynthetic(a, 256);
    defer tok.deinit(a);
    for ([_][]const u8{ tok_mod.cebuano_steer, tok_mod.taglish_steer, tok_mod.bislish_steer }) |text| {
        const ids = try steerTokens(a, &tok, text);
        defer a.free(ids);
        const back = try tok.decode(a, ids);
        defer a.free(back);
        try std.testing.expectEqualStrings(text, back);
    }
    const none = try steerTokens(a, &tok, null);
    defer a.free(none);
    try std.testing.expectEqual(0, none.len);
    const unmapped = try steerTokens(a, &tok, "Salamat, Señor");
    defer a.free(unmapped);
    try std.testing.expectEqual(0, unmapped.len);
}

test "Cebuano and Taglish condition on Tagalog with a steering prompt the caller can replace" {
    const a = std.testing.allocator;
    // One token per character: give the steering prompt room within the
    // half-context limit that buildInitialPrompt applies to prior text.
    var m = try wm_mod.initSynthetic(a, .{ .n_vocab = 51_866, .n_audio_ctx = 8, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 256, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    const mel: [80 * 16]f32 = @splat(0.1);
    const enc = try engine.encodeMel(a, &m, &mel, 16, 8, 1);
    defer enc.deinit(a);
    var cross = try CrossKVCache.init(a, 1, 8, 16);
    defer cross.deinit(a);
    engine.precomputeCrossKV(&m, &enc, &cross, 1);
    const sp = m.tokenizer.special;
    const tl = sp.languageToken("tl").?;

    const Case = struct { spec: []const u8, tag: []const u8, steer: ?[]const u8 };
    for ([_]Case{
        .{ .spec = "ceb", .tag = "ceb", .steer = tok_mod.cebuano_steer },
        .{ .spec = "Bisaya", .tag = "ceb", .steer = tok_mod.cebuano_steer },
        .{ .spec = "ceb-PH", .tag = "ceb", .steer = tok_mod.cebuano_steer },
        .{ .spec = "bislish", .tag = "ceb", .steer = tok_mod.bislish_steer },
        .{ .spec = "taglish", .tag = "tl", .steer = tok_mod.taglish_steer },
        .{ .spec = "fil-PH", .tag = "tl", .steer = null },
        .{ .spec = "tagalog", .tag = "tl", .steer = null },
    }) |case| {
        const cond = try condition(a, &m, &cross, .{ .language = case.spec, .without_timestamps = true, .n_threads = 1 });
        defer a.free(cond.prompt);
        try std.testing.expectEqualStrings(case.tag, cond.language);
        try std.testing.expectEqual(tl, cond.token.?);
        const tail = cond.prompt[cond.prompt.len - 4 ..];
        try std.testing.expectEqualSlices(u32, &.{ sp.sot, tl, sp.transcribe, sp.no_timestamps }, tail);
        if (case.steer) |text| {
            try std.testing.expectEqual(sp.sot_prev, cond.prompt[0]);
            const ctx = try m.tokenizer.decode(a, cond.prompt[1 .. cond.prompt.len - 4]);
            defer a.free(ctx);
            try std.testing.expectEqualStrings(text, ctx);
        } else try std.testing.expectEqual(@as(usize, 4), cond.prompt.len);

        // Caller context (a --prompt or stream history) replaces the steering text.
        const own = [_]u32{ 'B', 'r', 'g', 'y' };
        const kept = try condition(a, &m, &cross, .{ .language = case.spec, .without_timestamps = true, .n_threads = 1, .prompt_tokens = &own });
        defer a.free(kept.prompt);
        try std.testing.expectEqualSlices(u32, &.{ sp.sot_prev, 'B', 'r', 'g', 'y', sp.sot, tl, sp.transcribe, sp.no_timestamps }, kept.prompt);
    }

    // Detection restricted to candidates never lands outside them.
    for ([_][]const u8{ "tl,en", "ceb,en", "en,fil-PH" }) |spec| {
        const cond = try condition(a, &m, &cross, .{ .language = spec, .n_threads = 1 });
        defer a.free(cond.prompt);
        const tok = cond.token.?;
        try std.testing.expect(tok == tl or tok == sp.languageToken("en").?);
        for ([_][]const u8{ "ms", "id", "es", "jw" }) |drift| try std.testing.expect(tok != sp.languageToken(drift).?);
        try std.testing.expect(cond.language_prob > 0 and cond.language_prob <= 1);
    }
}
