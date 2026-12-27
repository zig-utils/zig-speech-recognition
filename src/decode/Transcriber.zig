//! High-Level ASR Transcriber orchestrator:
//! Audio Ingest -> Dual VAD Pause-Aware Chunking -> Dynamic `audio_ctx` / Batched Multi-Segment
//! Whisper Encode & Decode (with Speculative Decoding, Hotwords, Context Poison Rollback) ->
//! Exact Cross-Attention DTW Word Timestamps -> Optional Acoustic Speaker Diarization ->
//! Optional `zig-regex` PII Redaction -> Structured `Transcript` with RTF telemetry!
const std = @import("std");
const unicode = @import("../unicode.zig");
const wm_mod = @import("../model/WhisperModel.zig");
const engine = @import("../model/Engine.zig");
const mel_mod = @import("../audio/mel.zig");
const vad_mod = @import("../audio/vad.zig");
const silero_mod = @import("../audio/silero_vad.zig");
const kv_mod = @import("../tensor/kv_cache.zig");
const decoder = @import("decoder.zig");
const align_mod = @import("align.zig");
const diarize_mod = @import("diarize.zig");
const redact_mod = @import("redact.zig");
const hotwords_mod = @import("hotwords.zig");

pub const Segment = struct {
    id: u32,
    start_ms: u32,
    end_ms: u32,
    text: []u8,
    speaker: ?u32 = null,
    avg_logprob: f32 = 0.0,
    no_speech_prob: f32 = 0.0,
    compression_ratio: f32 = 1.0,
    words: []align_mod.WordTiming = &.{},

    pub fn deinit(self: *const Segment, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        for (self.words) |w| w.deinit(allocator);
        if (self.words.len > 0) allocator.free(self.words);
    }
};

pub const StageTimings = struct {
    vad_ms: f32 = 0.0,
    mel_ms: f32 = 0.0,
    encode_ms: f32 = 0.0,
    cross_kv_ms: f32 = 0.0,
    decode_ms: f32 = 0.0,
    align_ms: f32 = 0.0,
    diarize_ms: f32 = 0.0,
    /// Disjoint stages. Draft preparation excludes target-model work.
    draft_ms: f32 = 0,
    retry_ms: f32 = 0,
    other_ms: f32 = 0,
};

pub const Transcript = struct {
    text: []u8,
    task: []const u8 = "transcribe",
    language: []u8,
    language_prob: f32,
    duration_ms: u32,
    processing_ms: u32,
    rtf: f32,
    timings: StageTimings = .{},
    segments: []Segment,

    pub fn deinit(self: *const Transcript, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.language);
        for (self.segments) |s| s.deinit(allocator);
        allocator.free(self.segments);
    }
};

pub const SegmentCallback = struct {
    ctx: *anyopaque,
    on_segment: *const fn (ctx: *anyopaque, seg: *const Segment) void,
};

pub const TranscribeOptions = struct {
    task: decoder.Task = .transcribe,
    language: ?[]const u8 = null,
    prompt: ?[]const u8 = null,
    hotwords: []const []const u8 = &.{},
    hotword_boost: f32 = 2.5,
    beam_size: usize = 1,
    best_of: usize = 1,
    max_tokens: usize = 224,
    patience: f32 = 1.0,
    repetition_penalty: f32 = 1.0,
    temperature: f32 = 0.0,
    temperature_fallback: bool = true,
    compression_ratio_threshold: f32 = 2.4,
    logprob_threshold: f32 = -1.0,
    no_speech_threshold: f32 = 0.6,
    without_timestamps: bool = false,
    use_vad: bool = true,
    vad: vad_mod.VadOptions = .{},
    silero_vad: ?*const silero_mod.SileroVad = null,
    /// Dynamic `audio_ctx`: encodes only active speech duration + margin (huge speedup on short clips!).
    dynamic_audio_ctx: bool = true,
    word_timestamps: bool = false,
    condition_on_previous_text: bool = true,
    diarize: bool = false,
    diarize_opts: diarize_mod.DiarizeOptions = .{},
    redact: []const redact_mod.RedactCategory = &.{},
    draft_model: ?*const wm_mod.WhisperModel = null,
    /// Optional real-time callback fired as each segment finishes decoding (powers live SSE!).
    segment_cb: ?SegmentCallback = null,
    cancelled: ?*const std.atomic.Value(bool) = null,
    n_threads: usize = 4,
};

pub fn transcribePcm16k(
    allocator: std.mem.Allocator,
    model: *const wm_mod.WhisperModel,
    pcm_16k: []const f32,
    opts: TranscribeOptions,
) !Transcript {
    try decoder.validateLanguage(model, opts.language, opts.task);
    try decoder.validateSearch(opts.beam_size, opts.best_of, opts.patience, opts.temperature);
    const t0_ns = monotonicNs();
    const duration_ms: u32 = @intCast((pcm_16k.len * 1000) / 16_000);

    // 1. Optional hotword prefix trie & precompiled PII redactor (compiled ONCE per recording!)
    var hw_trie: ?hotwords_mod.HotwordTrie = null;
    defer if (hw_trie) |*t| t.deinit(allocator);
    if (opts.hotwords.len > 0) {
        hw_trie = try hotwords_mod.HotwordTrie.init(allocator, &model.tokenizer, opts.hotwords, opts.hotword_boost);
    }
    var redactor: ?redact_mod.Redactor = null;
    defer if (redactor) |*r| r.deinit();
    if (opts.redact.len > 0) {
        redactor = try redact_mod.Redactor.init(allocator, opts.redact);
    }

    // 2. VAD pause-aware segmentation (or fixed 30s chunking if --no-vad)
    var t_vad_ns: u64 = 0;
    var t_mel_ns: u64 = 0;
    var t_enc_ns: u64 = 0;
    var t_ckv_ns: u64 = 0;
    var t_draft_ns: u64 = 0;
    var t_retry_ns: u64 = 0;
    var t_dec_ns: u64 = 0;
    var t_align_ns: u64 = 0;
    var t_diar_ns: u64 = 0;

    const tv0 = monotonicNs();
    var vad_opts = opts.vad;
    const context_ms = @min(@as(u32, 30000), @as(u32, model.hparams.n_audio_ctx) * 20);
    if (context_ms < 25) return error.InvalidModel;
    vad_opts.max_chunk_ms = @min(vad_opts.max_chunk_ms, context_ms);
    if (opts.diarize) {
        vad_opts.merge_gap_ms = @min(vad_opts.merge_gap_ms, 250);
        vad_opts.speech_pad_ms = @min(vad_opts.speech_pad_ms, 120);
    }
    var spans: []vad_mod.SpeechSpan = undefined;
    if (opts.use_vad) {
        if (opts.silero_vad) |sv| {
            spans = try sv.detectSpeechSpans(allocator, pcm_16k, 0.5, vad_opts);
        } else {
            spans = try vad_mod.detectSpeechSpans(allocator, pcm_16k, vad_opts);
        }
    } else {
        try @import("../audio/ingest.zig").validateSamples(pcm_16k);
        spans = try fixedWindowSpans(allocator, pcm_16k.len, @as(usize, context_ms) * 16);
    }
    t_vad_ns += monotonicNs() -| tv0;
    defer allocator.free(spans);

    // Initial user prompt tokens
    var prev_tokens: std.ArrayList(u32) = .empty;
    defer prev_tokens.deinit(allocator);
    if (opts.prompt) |p| {
        const enc_p = try model.tokenizer.encode(allocator, p);
        defer allocator.free(enc_p);
        try prev_tokens.appendSlice(allocator, enc_p);
    }

    var segments: std.ArrayList(Segment) = .empty;
    errdefer {
        for (segments.items) |s| s.deinit(allocator);
        segments.deinit(allocator);
    }

    var detected_lang: []const u8 = opts.language orelse "en";
    var detected_lang_prob: f32 = 1.0;
    const h = model.hparams;

    // Reusable CrossKVCache & EncodeWorkspace across all VAD chunks (eliminates per-chunk multi-MB alloc/free!)
    var shared_cross_kv: ?kv_mod.CrossKVCache = null;
    defer if (shared_cross_kv) |*ckv| ckv.deinit(allocator);
    var shared_enc_ws: engine.EncodeWorkspace = .{};
    defer shared_enc_ws.deinit(allocator);
    var shared_draft_cross_kv: ?kv_mod.CrossKVCache = null;
    defer if (shared_draft_cross_kv) |*dckv| dckv.deinit(allocator);
    var shared_draft_enc_ws: engine.EncodeWorkspace = .{};
    defer shared_draft_enc_ws.deinit(allocator);

    var dec_scratch: decoder.Scratch = .{};
    defer dec_scratch.deinit(allocator);
    const draft = if (decoder.canSpeculate(opts.temperature, opts.beam_size)) opts.draft_model else null;
    if (draft) |dm| try dec_scratch.checkDraft(model, dm);
    var first_decode = true;
    for (spans) |region| {
        var cursor = region.start_sample;
        var limit = region.end_sample;
        while (cursor < region.end_sample) {
            var span = vad_mod.SpeechSpan{ .start_sample = cursor, .end_sample = limit };
            cursor = limit;
            limit = region.end_sample;
            if (opts.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
            const chunk_pcm = pcm_16k[span.start_sample..span.end_sample];
            if (chunk_pcm.len < 400 or std.mem.allEqual(f32, chunk_pcm, 0)) continue;
            const chunk_dur_ms: u32 = @intCast((chunk_pcm.len * 1000) / 16_000);

            // Dynamic audio_ctx trims trailing silence padding cleanly (keeping >= 1500 when chunk >= 26s)
            const enc_ctx: usize = if (opts.dynamic_audio_ctx and chunk_dur_ms < 26_000)
                @min(@as(usize, h.n_audio_ctx), @max(@as(usize, 150), (chunk_pcm.len / 320) + 100))
            else
                h.n_audio_ctx;

            // Compute exact 400-pt Log-Mel spectrogram ONLY for needed `enc_ctx * 2` frames (skips wasted 30s FFTs!)
            const tm0 = monotonicNs();
            const mel = try model.logMel(allocator, chunk_pcm, enc_ctx * 2, opts.n_threads);
            t_mel_ns += monotonicNs() -| tm0;
            defer mel.deinit(allocator);

            const te0 = monotonicNs();
            const enc = try engine.encodeMelWithWorkspace(allocator, &shared_enc_ws, model, mel.data, mel.n_frames, enc_ctx, opts.n_threads);
            t_enc_ns += monotonicNs() -| te0;
            defer enc.deinit(allocator);

            const tc0 = monotonicNs();
            if (shared_cross_kv == null or shared_cross_kv.?.max_enc_len < enc.enc_len) {
                const replacement = try kv_mod.CrossKVCache.init(allocator, h.n_text_layer, @max(enc.enc_len, @min(@as(usize, h.n_audio_ctx), 512)), h.n_text_state);
                if (shared_cross_kv) |*old_ckv| old_ckv.deinit(allocator);
                shared_cross_kv = replacement;
            }
            const cross_kv = &shared_cross_kv.?;
            engine.precomputeCrossKVWithScratch(model, &enc, cross_kv, shared_enc_ws.q8_scratch, opts.n_threads);
            t_ckv_ns += monotonicNs() -| tc0;

            // Optional draft model cross-KV for speculative decoding (reused across all VAD chunks!)
            if (draft) |dm| {
                const dh = dm.hparams;
                const dm0 = monotonicNs();
                const d_mel = if (dh.n_mels == h.n_mels) mel else try dm.logMel(allocator, chunk_pcm, enc_ctx * 2, opts.n_threads);
                defer if (dh.n_mels != h.n_mels) d_mel.deinit(allocator);
                const d_enc = try engine.encodeMelWithWorkspace(allocator, &shared_draft_enc_ws, dm, d_mel.data, d_mel.n_frames, enc_ctx, opts.n_threads);
                defer d_enc.deinit(allocator);
                if (shared_draft_cross_kv == null or shared_draft_cross_kv.?.max_enc_len < d_enc.enc_len) {
                    const replacement = try kv_mod.CrossKVCache.init(allocator, dh.n_text_layer, @max(d_enc.enc_len, @min(@as(usize, dh.n_audio_ctx), 512)), dh.n_text_state);
                    if (shared_draft_cross_kv) |*old_dckv| old_dckv.deinit(allocator);
                    shared_draft_cross_kv = replacement;
                }
                engine.precomputeCrossKVWithScratch(dm, &d_enc, &shared_draft_cross_kv.?, shared_draft_enc_ws.q8_scratch, opts.n_threads);
                t_draft_ns += monotonicNs() -| dm0;
            }

            const dec_opts = decoder.DecodeOptions{
                .task = opts.task,
                .language = opts.language,
                .beam_size = opts.beam_size,
                .best_of = opts.best_of,
                .max_tokens = opts.max_tokens,
                .cancelled = opts.cancelled,
                .patience = opts.patience,
                .repetition_penalty = opts.repetition_penalty,
                .temperature = opts.temperature,
                .temperature_fallback = opts.temperature_fallback,
                .compression_ratio_threshold = opts.compression_ratio_threshold,
                .logprob_threshold = opts.logprob_threshold,
                .no_speech_threshold = opts.no_speech_threshold,
                .without_timestamps = opts.without_timestamps,
                .prompt_tokens = if (first_decode or opts.condition_on_previous_text) prev_tokens.items else &.{},
                .hotwords = if (hw_trie) |*t| t else null,
                .draft_model = draft,
                .draft_cross_kv = if (shared_draft_cross_kv) |*dckv| dckv else null,
                .n_threads = opts.n_threads,
            };

            const td0 = monotonicNs();
            const decoded = try decoder.decodeWithScratch(allocator, model, cross_kv, chunk_dur_ms, dec_opts, &dec_scratch);
            t_dec_ns += (monotonicNs() -| td0) -| dec_scratch.retry_ns;
            t_retry_ns += dec_scratch.retry_ns;
            defer decoded.deinit(allocator);
            var published = decoded.tokens.len;
            if (decoded.lastBoundary(model.tokenizer.special, chunk_dur_ms)) |boundary| {
                const consumed = @as(usize, boundary.ms) * 16;
                if (consumed >= 400 and consumed + 400 <= chunk_pcm.len) {
                    span.end_sample = span.start_sample + consumed;
                    cursor = span.end_sample;
                    published = boundary.tokens;
                }
            } else if (decoded.reached_limit) {
                // Retry a smaller window before publishing any unverified text.
                if (chunk_pcm.len < 800) return error.TokenBudgetExceeded;
                cursor = span.start_sample;
                limit = cursor + chunk_pcm.len / 2;
                continue;
            }
            const accepted = decoded.tokens[0..published];
            first_decode = false;

            if (segments.items.len == 0) {
                detected_lang = decoded.language;
                detected_lang_prob = decoded.language_prob;
            }

            // Context poison rollback: never propagate hallucinated / high-fallback tokens to next window!
            if (opts.condition_on_previous_text) {
                if (decoded.fallback_triggered) {
                    prev_tokens.clearRetainingCapacity();
                } else {
                    for (accepted) |tid| {
                        if (tid < model.tokenizer.special.eot) try prev_tokens.append(allocator, tid);
                    }
                    if (prev_tokens.items.len > 224) {
                        const drop = prev_tokens.items.len - 224;
                        std.mem.copyForwards(u32, prev_tokens.items[0..224], prev_tokens.items[drop..]);
                        prev_tokens.items.len = 224;
                    }
                }
            }

            const trimmed = std.mem.trim(u8, decoded.text, " \t\r\n");
            if (trimmed.len == 0) continue;

            // Split Whisper's emitted `<|ts_start|> ... <|ts_end|>` pairs into crisp sentence-level sub-segments!
            const sub_ranges = try splitTimestampSubSegments(allocator, model, accepted, span.startMs(), span.endMs());
            defer allocator.free(sub_ranges);

            if (opts.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
            // Optional exact Cross-Attention DTW word-level timestamps across the chunk!
            var chunk_words: []align_mod.WordTiming = &.{};
            if ((opts.word_timestamps or opts.diarize) and decoded.tokens.len > 0) {
                const ta0 = monotonicNs();
                chunk_words = try computeChunkWordTimings(
                    allocator,
                    model,
                    cross_kv,
                    accepted,
                    decoded.token_probs[0..published],
                    sub_ranges,
                    span.startMs(),
                    span.endMs(),
                    decoded.language,
                    opts.task,
                    opts.n_threads,
                );
                t_align_ns += monotonicNs() -| ta0;
            }
            defer {
                // Free only unmoved word strings (moved words have zero-length text slice)
                for (chunk_words) |w| {
                    if (w.text.len > 0) w.deinit(allocator);
                }
                if (chunk_words.len > 0) allocator.free(chunk_words);
            }

            // Partition DTW words monotonically across sub-segments (every word assigned exactly once!)
            var word_cursor: usize = 0;
            for (sub_ranges, 0..) |sr, sr_idx| {
                const sub_raw = try model.tokenizer.decode(allocator, decoded.tokens[sr.tok_start..sr.tok_end]);
                defer allocator.free(sub_raw);
                const sub_trim = std.mem.trim(u8, sub_raw, " \t\r\n");
                if (sub_trim.len == 0) continue;

                const seg_text = try allocator.dupe(u8, sub_trim);
                errdefer allocator.free(seg_text);

                // Partition aligned words strictly once into this sub-segment (zero duplicates, zero drops!)
                var seg_words: []align_mod.WordTiming = &.{};
                if (chunk_words.len > 0 and word_cursor < chunk_words.len) {
                    const w_start = word_cursor;
                    while (word_cursor < chunk_words.len and chunk_words[word_cursor].segment_index == sr_idx) word_cursor += 1;
                    const count = word_cursor - w_start;
                    if (count > 0) {
                        const wlist = try allocator.alloc(align_mod.WordTiming, count);
                        for (chunk_words[w_start..word_cursor], 0..) |*w, wi| {
                            // Zero-copy ownership move (no string dupe/free churn!)
                            wlist[wi] = w.*;
                            w.text = &.{};
                        }
                        seg_words = wlist;
                    }
                }

                errdefer {
                    for (seg_words) |w| w.deinit(allocator);
                    allocator.free(seg_words);
                }
                try segments.append(allocator, .{
                    .id = @intCast(segments.items.len),
                    .start_ms = sr.start_ms,
                    .end_ms = sr.end_ms,
                    .text = seg_text,
                    .avg_logprob = segmentScore(decoded.token_probs[sr.tok_start..sr.tok_end]),
                    .no_speech_prob = decoded.no_speech_prob,
                    .compression_ratio = decoder.compressionRatio(allocator, sub_trim),
                    .words = seg_words,
                });
                if (redactor == null and !opts.diarize) if (opts.segment_cb) |cb| {
                    cb.on_segment(cb.ctx, &segments.items[segments.items.len - 1]);
                };
            }
        }
    }
    if (opts.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
    if (opts.diarize and segments.items.len > 0) {
        const tdia0 = monotonicNs();
        var diarize_opts = opts.diarize_opts;
        diarize_opts.n_threads = opts.n_threads;
        try splitTurns(allocator, pcm_16k, &segments, diarize_opts, opts.word_timestamps);
        t_diar_ns += monotonicNs() -| tdia0;
    }
    // Redaction must see adjacent speaker turns before any callback.
    if (redactor) |*r| try r.redactSegments(allocator, segments.items);

    if (redactor != null or opts.diarize) if (opts.segment_cb) |cb| for (segments.items) |*seg| {
        if (opts.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
        cb.on_segment(cb.ctx, seg);
    };
    // 4. Join full transcript text with exact pre-sized capacity
    var total_text_len: usize = 0;
    for (segments.items, 0..) |s, i| {
        if (i > 0) total_text_len += 1;
        total_text_len += s.text.len;
    }
    var full_text: std.ArrayList(u8) = .empty;
    errdefer full_text.deinit(allocator);
    try full_text.ensureTotalCapacity(allocator, total_text_len);
    for (segments.items, 0..) |s, i| {
        if (i > 0 and unicode.joinAfter(unicode.lastScalar(full_text.items), s.text)) full_text.appendAssumeCapacity(' ');
        full_text.appendSliceAssumeCapacity(s.text);
    }

    const elapsed_ns = monotonicNs() -| t0_ns;
    const other = elapsed_ns -| (t_vad_ns + t_mel_ns + t_enc_ns + t_ckv_ns + t_draft_ns + t_dec_ns + t_retry_ns + t_align_ns + t_diar_ns);
    const elapsed_ms: u32 = @intCast(@max(1, elapsed_ns / std.time.ns_per_ms));
    const rtf: f32 = if (duration_ms > 0)
        @as(f32, @floatFromInt(elapsed_ms)) / @as(f32, @floatFromInt(duration_ms))
    else
        0.0;

    const text = try full_text.toOwnedSlice(allocator);
    errdefer allocator.free(text);
    const language = try allocator.dupe(u8, detected_lang);
    errdefer allocator.free(language);
    return .{
        .text = text,
        .task = if (opts.task == .translate) "translate" else "transcribe",
        .language = language,
        .language_prob = detected_lang_prob,
        .duration_ms = duration_ms,
        .processing_ms = elapsed_ms,
        .rtf = rtf,
        .timings = .{
            .vad_ms = @as(f32, @floatFromInt(t_vad_ns)) / 1_000_000.0,
            .mel_ms = @as(f32, @floatFromInt(t_mel_ns)) / 1_000_000.0,
            .encode_ms = @as(f32, @floatFromInt(t_enc_ns)) / 1_000_000.0,
            .cross_kv_ms = @as(f32, @floatFromInt(t_ckv_ns)) / 1_000_000.0,
            .decode_ms = @as(f32, @floatFromInt(t_dec_ns)) / 1_000_000.0,
            .align_ms = @as(f32, @floatFromInt(t_align_ns)) / 1_000_000.0,
            .draft_ms = @as(f32, @floatFromInt(t_draft_ns)) / 1_000_000.0,
            .retry_ms = @as(f32, @floatFromInt(t_retry_ns)) / 1_000_000.0,
            .other_ms = @as(f32, @floatFromInt(other)) / 1_000_000.0,
            .diarize_ms = @as(f32, @floatFromInt(t_diar_ns)) / 1_000_000.0,
        },
        .segments = try segments.toOwnedSlice(allocator),
    };
}

fn speakerAt(labels: []const u32, start: u32, end: u32) ?u32 {
    const mid = start + (end -| start) / 2;
    const id = labels[@min(mid / 500, labels.len - 1)];
    return if (id == diarize_mod.unknown_speaker) null else id;
}

// Use 750 ms of acoustic evidence every 500 ms. Preserve the exact
// original text between turns, including punctuation and BPE separators.
fn splitTurns(a: std.mem.Allocator, pcm: []const f32, segments: *std.ArrayList(Segment), opts: diarize_mod.DiarizeOptions, keep_words: bool) !void {
    const count = @max(1, (pcm.len + 7999) / 8000);
    const spans = try a.alloc(diarize_mod.SegmentSpan, count);
    defer a.free(spans);
    for (spans, 0..) |*span, i| {
        span.* = .{ .start_ms = @intCast(i * 500 -| 125), .end_ms = @intCast(@min(pcm.len / 16, i * 500 + 625)) };
    }
    const labels = try diarize_mod.diarizeSegments(a, pcm, spans, opts);
    defer a.free(labels);
    var output: std.ArrayList(Segment) = .empty;
    errdefer {
        for (output.items) |seg| seg.deinit(a);
        output.deinit(a);
    }
    for (segments.items) |seg| {
        const words = seg.words;
        const offsets = try a.alloc(usize, words.len + 1);
        defer a.free(offsets);
        var pos: usize = 0;
        for (words, 0..) |w, i| {
            while (pos < seg.text.len and std.ascii.isWhitespace(seg.text[pos])) pos += 1;
            offsets[i] = pos;
            if (!std.mem.startsWith(u8, seg.text[pos..], w.text)) return error.WordAlignmentMismatch;
            pos += w.text.len;
        }
        offsets[words.len] = seg.text.len;
        var first: usize = 0;
        var start = seg.start_ms;
        while (true) {
            var next = first;
            var speaker = speakerAt(labels, seg.start_ms, seg.end_ms);
            if (words.len != 0) {
                speaker = speakerAt(labels, words[first].start_ms, words[first].end_ms);
                next += 1;
                while (next < words.len and speakerAt(labels, words[next].start_ms, words[next].end_ms) == speaker) next += 1;
            }
            var part = seg;
            part.id = @intCast(output.items.len);
            part.speaker = speaker;
            part.start_ms = start;
            part.end_ms = if (next == words.len) seg.end_ms else std.math.clamp(words[next].start_ms, start, seg.end_ms);
            part.text = try a.dupe(u8, std.mem.trim(u8, seg.text[if (first == 0) 0 else offsets[first]..offsets[next]], " "));
            errdefer a.free(part.text);
            part.words = &.{};
            if (keep_words and words.len != 0) {
                part.words = try a.dupe(align_mod.WordTiming, words[first..next]);
                for (part.words, words[first..next]) |*w, *old| {
                    w.segment_index = part.id;
                    old.text = &.{};
                }
            }
            errdefer {
                for (part.words) |w| w.deinit(a);
                a.free(part.words);
            }
            try output.append(a, part);
            if (next == words.len) break;
            first = next;
            start = part.end_ms;
        }
    }
    for (segments.items) |seg| seg.deinit(a);
    segments.deinit(a);
    segments.* = output;
}

pub fn computeChunkWordTimings(
    allocator: std.mem.Allocator,
    model: *const wm_mod.WhisperModel,
    cross_kv: *const kv_mod.CrossKVCache,
    tokens: []const u32,
    token_probs: []const f32,
    ranges: []const SubSegmentRange,
    start_ms: u32,
    end_ms: u32,
    language: []const u8,
    task: decoder.Task,
    n_threads: usize,
) ![]align_mod.WordTiming {
    const sp = model.tokenizer.special;
    // Filter to non-special text tokens
    var text_toks: std.ArrayList(u32) = .empty;
    defer text_toks.deinit(allocator);
    var text_probs: std.ArrayList(f32) = .empty;
    defer text_probs.deinit(allocator);
    for (tokens, 0..) |tid, i| {
        if (tid < sp.eot) {
            try text_toks.append(allocator, tid);
            try text_probs.append(allocator, if (i < token_probs.len) token_probs[i] else 1.0);
        }
    }
    if (text_toks.items.len == 0) return allocator.alloc(align_mod.WordTiming, 0);

    // Run one batched alignment pass capturing cross-attention on alignment heads!
    const h = model.hparams;
    var n_align_heads: usize = 0;
    for (0..h.n_text_layer) |li| n_align_heads += @popCount(model.alignmentHeadMask(li));

    const n_toks = text_toks.items.len;
    const enc_frames = @min(cross_kv.enc_len, @max(1, ((end_ms -| start_ms) + 19) / 20));

    const tok_starts = try allocator.alloc(usize, n_toks + 1);
    defer allocator.free(tok_starts);
    const tok_ends = try allocator.alloc(usize, n_toks + 1);
    defer allocator.free(tok_ends);

    const prefix = try decoder.buildInitialPrompt(allocator, model, sp.languageToken(language), .{ .task = task, .without_timestamps = true });
    defer allocator.free(prefix);
    if (n_align_heads > 0 and n_toks + prefix.len + 1 <= h.n_text_ctx) {
        const seq = try allocator.alloc(u32, n_toks + prefix.len + 1);
        defer allocator.free(seq);
        @memcpy(seq[0..prefix.len], prefix);
        @memcpy(seq[prefix.len..][0..n_toks], text_toks.items);
        seq[seq.len - 1] = sp.eot;

        var align_kv = try kv_mod.SelfKVCache.init(allocator, h.n_text_layer, h.n_text_ctx, h.n_text_state);
        defer align_kv.deinit(allocator);
        const probs_buf = try allocator.alloc(f32, n_align_heads * seq.len * cross_kv.enc_len);
        defer allocator.free(probs_buf);

        var align_out = engine.MultiLayerAlignmentOut{
            .probs = probs_buf,
            .enc_len = cross_kv.enc_len,
            .n_tokens = seq.len,
        };
        // Pass empty logits slice to skip the wasted 51,865-row vocab projection during DTW alignment,
        // and run zero-copy strided DTW directly on `probs_buf` starting at the no-timestamp query.
        try engine.decodeTokens(allocator, model, seq, cross_kv, &align_kv, &.{}, false, &align_out, n_threads);
        try align_mod.dtwAlignStrided(allocator, probs_buf, n_align_heads, n_toks + 1, enc_frames, seq.len, prefix.len - 1, cross_kv.enc_len, tok_starts, tok_ends);
    } else {
        try align_mod.dtwAlign(allocator, &.{}, 0, n_toks, enc_frames, tok_starts, tok_ends);
    }

    var result: std.ArrayList(align_mod.WordTiming) = .empty;
    errdefer {
        for (result.items) |w| w.deinit(allocator);
        result.deinit(allocator);
    }
    var index: usize = 0;
    for (ranges, 0..) |sr, ri| {
        const start = index;
        for (tokens[sr.tok_start..sr.tok_end]) |tid| {
            if (tid < sp.eot) index += 1;
        }
        if (index == start) continue;
        const words = try align_mod.groupTokensIntoWords(allocator, &model.tokenizer, text_toks.items[start..index], text_probs.items[start..index], tok_starts[start..index], tok_ends[start..index], start_ms, end_ms, if (task == .translate) "en" else language);
        defer allocator.free(words);
        errdefer for (words) |w| w.deinit(allocator);
        for (words) |*w| {
            w.segment_index = ri;
            w.start_ms = std.math.clamp(w.start_ms, sr.start_ms, sr.end_ms);
            w.end_ms = std.math.clamp(w.end_ms, w.start_ms, sr.end_ms);
        }
        try result.appendSlice(allocator, words);
    }
    return result.toOwnedSlice(allocator);
}

const SubSegmentRange = struct {
    tok_start: usize,
    tok_end: usize,
    start_ms: u32,
    end_ms: u32,
};

/// Split Whisper's emitted `<|ts_start|> text... <|ts_end|>` pairs into individual timed segments.
/// Falls back to a single chunk-bounded segment when `without_timestamps` or no closing pairs exist.
fn splitTimestampSubSegments(
    allocator: std.mem.Allocator,
    model: *const wm_mod.WhisperModel,
    tokens: []const u32,
    span_start_ms: u32,
    span_end_ms: u32,
) ![]SubSegmentRange {
    const sp = model.tokenizer.special;
    var out: std.ArrayList(SubSegmentRange) = .empty;
    errdefer out.deinit(allocator);

    var seg_start_ms: u32 = span_start_ms;
    var tok_start: usize = 0;
    var has_text = false;

    for (tokens, 0..) |tid, i| {
        if (sp.isTimestamp(tid)) {
            const ts_ms = @min(span_end_ms, span_start_ms + sp.timestampMs(tid));
            if (!has_text) {
                seg_start_ms = ts_ms;
                tok_start = i + 1;
            } else {
                const end_ms = @max(seg_start_ms, ts_ms);
                try out.append(allocator, .{
                    .tok_start = tok_start,
                    .tok_end = i,
                    .start_ms = seg_start_ms,
                    .end_ms = end_ms,
                });
                seg_start_ms = end_ms;
                tok_start = i + 1;
                has_text = false;
            }
        } else if (tid < sp.eot) {
            has_text = true;
        }
    }

    if (has_text and tok_start < tokens.len) {
        try out.append(allocator, .{
            .tok_start = tok_start,
            .tok_end = tokens.len,
            .start_ms = seg_start_ms,
            .end_ms = @max(seg_start_ms, span_end_ms),
        });
    }

    if (out.items.len == 0 and tokens.len > 0) {
        try out.append(allocator, .{
            .tok_start = 0,
            .tok_end = tokens.len,
            .start_ms = span_start_ms,
            .end_ms = span_end_ms,
        });
    }
    return out.toOwnedSlice(allocator);
}

fn fixedWindowSpans(allocator: std.mem.Allocator, total_samples: usize, window_samples: usize) ![]vad_mod.SpeechSpan {
    if (total_samples == 0) return allocator.alloc(vad_mod.SpeechSpan, 0);
    const n = (total_samples + window_samples - 1) / window_samples;
    const out = try allocator.alloc(vad_mod.SpeechSpan, n);
    for (0..n) |i| {
        // Balance the last pair if a hard cut would strand a sub-frame tail.
        const tail = total_samples % window_samples;
        const shift = if (n > 1 and tail > 0 and tail < 400) (window_samples - tail) / 2 else 0;
        out[i] = .{
            .start_sample = i * window_samples - (if (i + 1 == n) shift else 0),
            .end_sample = @min(total_samples, (i + 1) * window_samples - (if (i + 2 == n) shift else 0)),
        };
    }
    return out;
}

pub fn monotonicNs() u64 {
    const instant = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
    return @intCast(@max(0, instant.nanoseconds));
}

test "redaction covers phone numbers crossing segment and timing boundaries" {
    const a = std.testing.allocator;
    var r = try redact_mod.Redactor.init(a, &.{.phone});
    defer r.deinit();
    var segments: [2]Segment = undefined;
    for ([_][]const u8{ "555 867", "5309" }, 0..) |text, i| {
        segments[i] = .{ .id = @intCast(i), .start_ms = 0, .end_ms = 200, .text = try a.dupe(u8, text), .words = try a.alloc(align_mod.WordTiming, 1) };
        segments[i].words[0] = .{ .text = try a.dupe(u8, text), .start_ms = 0, .end_ms = 200, .probability = 1 };
    }
    defer for (segments) |seg| seg.deinit(a);
    try r.redactSegments(a, &segments);
    for (segments) |seg| {
        try std.testing.expectEqualStrings("[REDACTED:PHONE]", seg.text);
        try std.testing.expectEqualStrings(seg.text, seg.words[0].text);
    }
}

fn segmentScore(probs: []const f32) f32 {
    var total: f64 = 0;
    for (probs) |v| total += @log(@max(v, std.math.floatMin(f32)));
    return @floatCast(total / @as(f64, @floatFromInt(@max(1, probs.len))));
}

test "token limits resume only at a closed text boundary" {
    const sp = @import("../model/tokenizer.zig").SpecialTokens.fromVocabSize(51864);
    var ids = [_]u32{ sp.timestamp_begin, 2, sp.timestamp_begin + 50, sp.timestamp_begin + 60, 3 };
    var chunk: decoder.DecodedChunk = undefined;
    chunk.tokens = &ids;
    chunk.reached_limit = true;
    const b = chunk.lastBoundary(sp, 30000).?;
    try std.testing.expectEqual(1000, b.ms);
    try std.testing.expectEqual(3, b.tokens);
    chunk.tokens = ids[0..2];
    try std.testing.expect(chunk.lastBoundary(sp, 30000) == null);
}

test "one untimestamped segment can contain three acoustic turns A B A" {
    const a = std.testing.allocator;
    const pcm = try a.alloc(f32, 48000);
    defer a.free(pcm);
    for (pcm, 0..) |*x, i| {
        const t = @as(f32, @floatFromInt(i)) / 16000;
        x.* = if (i / 16000 == 1) 0.4 * @sin(2 * std.math.pi * 650 * t) + 0.25 * @sin(2 * std.math.pi * 1950 * t) else 0.4 * @sin(2 * std.math.pi * 130 * t) + 0.2 * @sin(2 * std.math.pi * 260 * t);
    }
    var list: std.ArrayList(Segment) = .empty;
    defer {
        for (list.items) |seg| seg.deinit(a);
        list.deinit(a);
    }
    const words = try a.alloc(align_mod.WordTiming, 3);
    for (words, [_][]const u8{ "hi", "there", "again" }, 0..) |*w, text, i| w.* = .{ .text = try a.dupe(u8, text), .start_ms = @intCast(i * 1000 + 100), .end_ms = @intCast(i * 1000 + 500), .probability = 1 };
    try list.append(a, .{ .id = 0, .start_ms = 0, .end_ms = 3000, .text = try a.dupe(u8, "hi there again"), .words = words });
    try splitTurns(a, pcm, &list, .{ .num_speakers = 2 }, false);
    try std.testing.expectEqual(3, list.items.len);
    try std.testing.expectEqual(list.items[0].speaker, list.items[2].speaker);
    try std.testing.expect(list.items[0].speaker != list.items[1].speaker);
    try std.testing.expectEqualStrings("there", list.items[1].text);
    try std.testing.expectEqual(0, list.items[1].words.len);
}
