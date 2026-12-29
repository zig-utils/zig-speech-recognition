//! High-Level ASR Transcriber orchestrator:
//! Audio Ingest -> Dual VAD Pause-Aware Chunking -> Dynamic `audio_ctx` / Batched Multi-Segment
//! Whisper Encode & Decode (with Speculative Decoding, Hotwords, Context Poison Rollback) ->
//! Exact Cross-Attention DTW Word Timestamps -> Optional Acoustic Speaker Diarization ->
//! Optional `zig-regex` PII Redaction -> Structured `Transcript` with RTF telemetry!
const std = @import("std");
const ingest = @import("../audio/ingest.zig");
const Windows = @import("../audio/windows.zig").Windows;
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
    wall_ms: f64 = 0,
    input_ms: f64 = 0,
    publish_ms: f64 = 0,
    queue_ms: f64 = 0,
    inference_ms: f64 = 0,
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
    segment_count: usize = 0,

    pub fn deinit(self: *const Transcript, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        allocator.free(self.language);
        for (self.segments) |s| s.deinit(allocator);
        allocator.free(self.segments);
    }
};

pub const SegmentCallback = struct {
    ctx: *anyopaque,
    on_segment: ?*const fn (ctx: *anyopaque, seg: *const Segment) void = null,
    write: ?*const fn (ctx: *anyopaque, seg: *const Segment) anyerror!void = null,
};

pub const SegmentOutput = struct {
    redactor: ?*const redact_mod.Redactor = null,
    callback: ?SegmentCallback = null,
    callback_only: bool = false,
    cancelled: ?*const std.atomic.Value(bool) = null,
};

/// Publish only settled segments. Return the number of already delivered
/// segments still in the list, which is zero for a callback-only consumer.
pub fn publishSegments(a: std.mem.Allocator, list: *std.ArrayList(Segment), published: usize, final: bool, output: SegmentOutput) !usize {
    if (output.callback_only and output.callback == null) return error.InvalidArgument;
    const items = list.items;
    var end = items.len;
    if (output.redactor) |redactor| {
        end = published + try redactor.redactReady(a, items[published..], final);
    }
    if (output.callback) |cb| for (items[published..end]) |*seg| {
        if (output.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
        if (cb.write) |write| try write(cb.ctx, seg) else if (cb.on_segment) |emit| emit(cb.ctx, seg) else return error.InvalidArgument;
    };
    if (!output.callback_only) return end;
    for (items[0..end]) |seg| seg.deinit(a);
    std.mem.copyForwards(Segment, items[0 .. items.len - end], items[end..]);
    list.items.len -= end;
    return 0;
}

pub const TranscribeOptions = struct {
    task: decoder.Task = .transcribe,
    language: ?[]const u8 = null,
    prompt: ?[]const u8 = null,
    hotwords: []const []const u8 = &.{},
    hotword_boost: f32 = 2.5,
    beam_size: usize = 1,
    best_of: usize = 1,
    seed: u64 = 0,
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
    /// Deliver borrowed segments to segment_cb and retain only summary metadata.
    callback_only: bool = false,
    cancelled: ?*const std.atomic.Value(bool) = null,
    n_threads: usize = 4,
};

pub fn transcribePcm16k(
    allocator: std.mem.Allocator,
    model: *const wm_mod.WhisperModel,
    pcm_16k: []const f32,
    opts: TranscribeOptions,
) !Transcript {
    return transcribe(allocator, model, .{ .mono = pcm_16k }, .{ .remove_dc = false }, opts);
}

/// Decode and infer synchronously. Backpressure from inference or the segment
/// callback stops the producer before it can queue another block.
pub fn transcribe(a: std.mem.Allocator, model: *const wm_mod.WhisperModel, source: ingest.Source, pre: ingest.PreprocessOptions, opts: TranscribeOptions) !Transcript {
    var session = try Session.init(a, model, opts);
    defer session.deinit();
    try source.conditioned(a, pre, .{ .ctx = &session, .write = Session.receive, .cancelled = opts.cancelled });
    return session.finish();
}

pub const Session = struct {
    allocator: std.mem.Allocator,
    model: *const wm_mod.WhisperModel,
    opts: TranscribeOptions,
    windows: Windows,
    closed: bool = false,
    published: usize = 0,
    hw_trie: ?hotwords_mod.HotwordTrie = null,
    redactor: ?redact_mod.Redactor = null,
    prev_tokens: std.ArrayList(u32) = .empty,
    segments: std.ArrayList(Segment) = .empty,
    segment_count: usize = 0,
    detected_lang: []const u8,
    detected_lang_prob: f32 = 0,
    speakers: diarize_mod.Speakers = .{},
    shared_cross_kv: ?kv_mod.CrossKVCache = null,
    shared_enc_ws: engine.EncodeWorkspace = .{},
    shared_draft_cross_kv: ?kv_mod.CrossKVCache = null,
    shared_draft_enc_ws: engine.EncodeWorkspace = .{},
    dec_scratch: decoder.Scratch = .{},
    alignment: AlignmentScratch = .{},
    features: mel_mod.FrameCache = .{ .reuse_output = true },
    draft: ?*const wm_mod.WhisperModel = null,
    first_decode: bool = true,
    t0_ns: u64,
    t_active_ns: u64 = 0,
    t_region_ns: u64 = 0,
    t_publish_ns: u64 = 0,
    t_vad_ns: u64 = 0,
    t_mel_ns: u64 = 0,
    t_enc_ns: u64 = 0,
    t_ckv_ns: u64 = 0,
    t_draft_ns: u64 = 0,
    t_retry_ns: u64 = 0,
    t_dec_ns: u64 = 0,
    t_align_ns: u64 = 0,
    t_diar_ns: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, model: *const wm_mod.WhisperModel, opts: TranscribeOptions) !Session {
        if (opts.max_tokens == 0 or (opts.callback_only and opts.segment_cb == null)) return error.InvalidArgument;
        try decoder.validateLanguage(model, opts.language, opts.task);
        try decoder.validateSchedule(opts.beam_size, opts.best_of, opts.patience, opts.temperature, opts.temperature_fallback);
        var vad_opts = opts.vad;
        const context_ms = @min(@as(u32, 30000), @as(u32, model.hparams.n_audio_ctx) * 20);
        if (context_ms < 25) return error.InvalidModel;
        vad_opts.max_chunk_ms = @min(vad_opts.max_chunk_ms, context_ms);
        if (opts.diarize) {
            vad_opts.merge_gap_ms = @min(vad_opts.merge_gap_ms, 250);
            vad_opts.speech_pad_ms = @min(vad_opts.speech_pad_ms, 120);
        }

        if (opts.use_vad) {
            try vad_mod.validate(&.{}, vad_opts);
            if (@max(vad_opts.min_speech_ms, vad_opts.min_silence_ms, vad_opts.speech_pad_ms, vad_opts.merge_gap_ms) > context_ms) return error.InvalidVadOptions;
        }
        var self = Session{
            .allocator = allocator,
            .model = model,
            .opts = opts,
            .windows = .{ .a = allocator, .context = @as(usize, context_ms) * 16, .options = if (opts.use_vad) vad_opts else null, .neural = opts.silero_vad },
            .detected_lang = "und",
            .t0_ns = monotonicNs(),
            .draft = if (decoder.canSpeculate(opts.temperature, opts.beam_size)) opts.draft_model else null,
        };
        errdefer self.deinit();
        if (opts.hotwords.len > 0) self.hw_trie = try hotwords_mod.HotwordTrie.init(allocator, &model.tokenizer, opts.hotwords, opts.hotword_boost);
        if (opts.redact.len > 0) self.redactor = try redact_mod.Redactor.init(allocator, opts.redact);
        if (opts.prompt) |prompt| {
            const tokens = try model.tokenizer.encode(allocator, prompt);
            defer allocator.free(tokens);
            try self.prev_tokens.appendSlice(allocator, tokens);
        }
        if (self.draft) |dm| try self.dec_scratch.checkDraft(model, dm);
        return self;
    }

    pub fn deinit(self: *Session) void {
        const a = self.allocator;
        self.windows.deinit();
        self.speakers.deinit(a);
        if (self.hw_trie) |*trie| trie.deinit(a);
        if (self.redactor) |*redactor| redactor.deinit();
        self.prev_tokens.deinit(a);
        for (self.segments.items) |seg| seg.deinit(a);
        self.segments.deinit(a);
        if (self.shared_cross_kv) |*kv| kv.deinit(a);
        self.shared_enc_ws.deinit(a);
        if (self.shared_draft_cross_kv) |*kv| kv.deinit(a);
        self.shared_draft_enc_ws.deinit(a);
        self.dec_scratch.deinit(a);
        self.alignment.deinit(a);
        self.features.deinit(a);
    }

    fn receive(ctx: *anyopaque, block: []const f32) !void {
        const self: *Session = @ptrCast(@alignCast(ctx));
        try self.pushValidated(block);
    }

    fn check(self: *Session) !void {
        if (self.closed) return error.SessionClosed;
        if (self.opts.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
    }

    /// Push preconditioned mono PCM. No input memory is retained after return.
    pub fn push(self: *Session, block: []const f32) !void {
        try self.check();
        errdefer self.closed = true;
        try ingest.validateSamples(block);
        try self.pushValidated(block);
    }

    // Only the checked ingest pipeline calls this entry point.
    fn pushValidated(self: *Session, block: []const f32) !void {
        try self.check();
        errdefer self.closed = true;
        const start = monotonicNs();
        const before = self.t_region_ns;
        try self.windows.push(block, self);
        const active = monotonicNs() -| start;
        self.t_active_ns += active;
        self.t_vad_ns += active -| (self.t_region_ns -| before);
    }

    fn inferenceNs(self: *const Session) u64 {
        return self.t_mel_ns + self.t_enc_ns + self.t_ckv_ns + self.t_draft_ns + self.t_retry_ns + self.t_dec_ns + self.t_align_ns + self.t_diar_ns;
    }

    pub fn region(self: *Session, pcm_16k: []const f32, base: usize) !void {
        const entered = monotonicNs();
        defer self.t_region_ns += monotonicNs() -| entered;
        const allocator = self.allocator;
        const model = self.model;
        const opts = self.opts;
        const h = model.hparams;
        const bounds = vad_mod.SpeechSpan{ .start_sample = base, .end_sample = base + pcm_16k.len };
        var segments: std.ArrayList(Segment) = .empty;
        defer {
            for (segments.items) |seg| seg.deinit(allocator);
            segments.deinit(allocator);
        }
        self.features.rows.clearRetainingCapacity();
        var origin = base;
        self.shared_enc_ws.reuse_output = true;
        self.shared_draft_enc_ws.reuse_output = true;
        self.shared_enc_ws.cancelled = opts.cancelled;
        self.shared_draft_enc_ws.cancelled = opts.cancelled;
        self.alignment.ws.cancelled = opts.cancelled;
        var cursor = bounds.start_sample;
        var limit = bounds.end_sample;
        while (cursor < bounds.end_sample) {
            var span = vad_mod.SpeechSpan{ .start_sample = cursor, .end_sample = limit };
            cursor = limit;
            limit = bounds.end_sample;
            if (opts.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
            const raw = pcm_16k[span.start_sample - base .. span.end_sample - base];
            const chunk_pcm = raw[0..speechEnd(raw, span.start_sample > base and segments.items.len != 0)];
            span.end_sample = span.start_sample + chunk_pcm.len;
            if (chunk_pcm.len < 400) continue;
            const chunk_dur_ms: u32 = @intCast((chunk_pcm.len * 1000) / 16_000);

            const enc_ctx = encoderContext(h, chunk_pcm.len, opts.dynamic_audio_ctx);

            // Compute exact 400-pt Log-Mel spectrogram ONLY for needed `enc_ctx * 2` frames (skips wasted 30s FFTs!)
            const tm0 = monotonicNs();
            self.features.advance(span.start_sample - origin);
            origin = span.start_sample;
            const mel = if (model.mel_ranges.len == 0) try model.logMel(allocator, chunk_pcm, enc_ctx * 2, opts.n_threads) else try mel_mod.computeCached(allocator, chunk_pcm, model.mel_filters, model.mel_ranges, enc_ctx * 2, opts.n_threads, &self.features);
            self.t_mel_ns += monotonicNs() -| tm0;
            defer mel.deinit(allocator);

            const te0 = monotonicNs();
            const enc = try engine.encodeMelWithWorkspace(allocator, &self.shared_enc_ws, model, mel.data, mel.n_frames, enc_ctx, opts.n_threads);
            self.t_enc_ns += monotonicNs() -| te0;
            defer enc.deinit(allocator);

            const tc0 = monotonicNs();
            if (self.shared_cross_kv == null or self.shared_cross_kv.?.max_enc_len < enc.enc_len) {
                const replacement = try kv_mod.CrossKVCache.init(allocator, h.n_text_layer, @min(h.n_audio_ctx, std.mem.alignForward(usize, enc.enc_len, 256)), h.n_text_state);
                if (self.shared_cross_kv) |*old_ckv| old_ckv.deinit(allocator);
                self.shared_cross_kv = replacement;
            }
            const cross_kv = &self.shared_cross_kv.?;
            engine.precomputeCrossKVWithScratch(model, &enc, cross_kv, self.shared_enc_ws.q8_scratch, opts.n_threads);
            self.t_ckv_ns += monotonicNs() -| tc0;

            // Optional draft model cross-KV for speculative decoding (reused across all VAD chunks!)
            if (self.draft) |dm| {
                const dh = dm.hparams;
                const dm0 = monotonicNs();
                const d_mel = if (dh.n_mels == h.n_mels) mel else try dm.logMel(allocator, chunk_pcm, enc_ctx * 2, opts.n_threads);
                defer if (dh.n_mels != h.n_mels) d_mel.deinit(allocator);
                const d_enc = try engine.encodeMelWithWorkspace(allocator, &self.shared_draft_enc_ws, dm, d_mel.data, d_mel.n_frames, enc_ctx, opts.n_threads);
                defer d_enc.deinit(allocator);
                if (self.shared_draft_cross_kv == null or self.shared_draft_cross_kv.?.max_enc_len < d_enc.enc_len) {
                    const replacement = try kv_mod.CrossKVCache.init(allocator, dh.n_text_layer, @min(dh.n_audio_ctx, std.mem.alignForward(usize, d_enc.enc_len, 256)), dh.n_text_state);
                    if (self.shared_draft_cross_kv) |*old_dckv| old_dckv.deinit(allocator);
                    self.shared_draft_cross_kv = replacement;
                }
                engine.precomputeCrossKVWithScratch(dm, &d_enc, &self.shared_draft_cross_kv.?, self.shared_draft_enc_ws.q8_scratch, opts.n_threads);
                self.t_draft_ns += monotonicNs() -| dm0;
            }

            const dec_opts = decoder.DecodeOptions{
                .task = opts.task,
                // Auto detection belongs to the recording. Lock it only
                // after the first nonempty accepted result.
                .language = if (std.mem.eql(u8, self.detected_lang, "und")) opts.language else self.detected_lang,
                .beam_size = opts.beam_size,
                .best_of = opts.best_of,
                .seed = opts.seed,
                .window_offset = span.start_sample,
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
                .prompt_tokens = if (self.first_decode or opts.condition_on_previous_text) self.prev_tokens.items else &.{},
                .hotwords = if (self.hw_trie) |*t| t else null,
                .draft_model = self.draft,
                .draft_cross_kv = if (self.shared_draft_cross_kv) |*dckv| dckv else null,
                .n_threads = opts.n_threads,
            };

            const td0 = monotonicNs();
            const decoded = try decoder.decodeWithScratch(allocator, model, cross_kv, chunk_dur_ms, dec_opts, &self.dec_scratch);
            self.t_dec_ns += (monotonicNs() -| td0) -| self.dec_scratch.retry_ns;
            self.t_retry_ns += self.dec_scratch.retry_ns;
            defer decoded.deinit(allocator);
            var advanced = false;
            var published = decoded.tokens.len;
            if (decoded.closedWindow(model.tokenizer.special)) {
                // Nothing follows the last timestamp: consume the whole span.
            } else if (decoded.lastBoundary(model.tokenizer.special, chunk_dur_ms)) |boundary| {
                const consumed = @as(usize, boundary.ms) * 16;
                if (consumed >= 400 and consumed + 400 <= chunk_pcm.len) {
                    span.end_sample = span.start_sample + consumed;
                    cursor = span.end_sample;
                    advanced = true;
                    published = boundary.tokens;
                }
            }
            if (!advanced and decoded.incomplete()) {
                // Retry a smaller window before publishing any unverified text.
                if (decoded.stopped_on_loop) self.prev_tokens.clearRetainingCapacity();
                if (chunk_pcm.len < 800) return if (decoded.stopped_on_loop) error.RepetitionLoop else error.TokenBudgetExceeded;
                cursor = span.start_sample;
                limit = cursor + chunk_pcm.len / 2;
                continue;
            }
            const accepted = decoded.tokens[0..published];
            self.first_decode = false;

            if (self.segment_count == 0 and segments.items.len == 0 and std.mem.trim(u8, decoded.text, " \t\r\n").len != 0) {
                self.detected_lang = decoded.language;
                self.detected_lang_prob = decoded.language_prob;
            }

            // Context poison rollback: never propagate hallucinated / high-fallback tokens to next window!
            if (opts.condition_on_previous_text) {
                if (decoded.discardHistory()) {
                    self.prev_tokens.clearRetainingCapacity();
                } else {
                    for (accepted) |tid| {
                        if (tid < model.tokenizer.special.eot) try self.prev_tokens.append(allocator, tid);
                    }
                    if (self.prev_tokens.items.len > 224) {
                        const drop = self.prev_tokens.items.len - 224;
                        std.mem.copyForwards(u32, self.prev_tokens.items[0..224], self.prev_tokens.items[drop..]);
                        self.prev_tokens.items.len = 224;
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
                chunk_words = try self.alignment.compute(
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
                self.t_align_ns += monotonicNs() -| ta0;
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
            }
        }
        try self.check();
        if (opts.diarize and segments.items.len > 0) {
            const start = monotonicNs();
            var config = opts.diarize_opts;
            config.n_threads = opts.n_threads;
            try splitTurns(allocator, pcm_16k, &segments, config, opts.word_timestamps, &self.speakers, @intCast(base / 16));
            self.t_diar_ns += monotonicNs() -| start;
        }
        for (segments.items) |*seg| {
            seg.id = @intCast(self.segment_count);
            for (seg.words) |*word| word.segment_index = seg.id;
            self.segment_count += 1;
        }
        try self.segments.appendSlice(allocator, segments.items);
        segments.clearRetainingCapacity();
        try self.publish(false);
    }

    fn publish(self: *Session, final: bool) !void {
        const entered = monotonicNs();
        defer self.t_publish_ns += monotonicNs() -| entered;
        self.published = try publishSegments(self.allocator, &self.segments, self.published, final, .{
            .redactor = if (self.redactor) |*r| r else null,
            .callback = self.opts.segment_cb,
            .callback_only = self.opts.callback_only,
            .cancelled = self.opts.cancelled,
        });
    }

    pub fn finish(self: *Session) !Transcript {
        try self.check();
        defer self.closed = true;
        const start = monotonicNs();
        const before = self.t_region_ns;
        try self.windows.finish(self);
        self.t_vad_ns += (monotonicNs() -| start) -| (self.t_region_ns -| before);
        try self.publish(true);
        try self.check();
        const allocator = self.allocator;
        const opts = self.opts;
        const duration_ms: u32 = @intCast(self.windows.position() / 16);
        const segments = &self.segments;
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

        const now = monotonicNs();
        const elapsed_ns = now -| self.t0_ns;
        const active_ns = self.t_active_ns + (now -| start);
        const other = active_ns -| (self.inferenceNs() + self.t_vad_ns + self.t_publish_ns);
        const elapsed_ms: u32 = @intCast(std.math.clamp(elapsed_ns / std.time.ns_per_ms, 1, std.math.maxInt(u32)));
        const rtf: f32 = if (duration_ms > 0)
            @as(f32, @floatFromInt(elapsed_ms)) / @as(f32, @floatFromInt(duration_ms))
        else
            0.0;

        const text = try full_text.toOwnedSlice(allocator);
        errdefer allocator.free(text);
        const language = try allocator.dupe(u8, self.detected_lang);
        errdefer allocator.free(language);
        return .{
            .text = text,
            .task = if (opts.task == .translate) "translate" else "transcribe",
            .language = language,
            .language_prob = self.detected_lang_prob,
            .duration_ms = duration_ms,
            .processing_ms = elapsed_ms,
            .rtf = rtf,
            .timings = .{
                .input_ms = @as(f64, @floatFromInt(elapsed_ns -| active_ns)) / 1e6,
                .wall_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1e6,
                .publish_ms = @as(f64, @floatFromInt(self.t_publish_ns)) / 1e6,
                .inference_ms = @as(f64, @floatFromInt(self.inferenceNs())) / 1e6,
                .vad_ms = @as(f32, @floatFromInt(self.t_vad_ns)) / 1_000_000.0,
                .mel_ms = @as(f32, @floatFromInt(self.t_mel_ns)) / 1_000_000.0,
                .encode_ms = @as(f32, @floatFromInt(self.t_enc_ns)) / 1_000_000.0,
                .cross_kv_ms = @as(f32, @floatFromInt(self.t_ckv_ns)) / 1_000_000.0,
                .decode_ms = @as(f32, @floatFromInt(self.t_dec_ns)) / 1_000_000.0,
                .align_ms = @as(f32, @floatFromInt(self.t_align_ns)) / 1_000_000.0,
                .draft_ms = @as(f32, @floatFromInt(self.t_draft_ns)) / 1_000_000.0,
                .retry_ms = @as(f32, @floatFromInt(self.t_retry_ns)) / 1_000_000.0,
                .other_ms = @as(f32, @floatFromInt(other)) / 1_000_000.0,
                .diarize_ms = @as(f32, @floatFromInt(self.t_diar_ns)) / 1_000_000.0,
            },
            .segments = try segments.toOwnedSlice(allocator),
            .segment_count = self.segment_count,
        };
    }
};

fn speakerAt(labels: []const u32, offset: u32, start: u32, end: u32) ?u32 {
    // Weight evidence by intersection with the word. Ambiguous turns
    // (including ties) remain unknown.
    const lo = start -| offset;
    const hi = @max(lo +| 1, end -| offset);
    var best: u32 = diarize_mod.unknown_speaker;
    var weight: u32 = 0;
    const first = @min(lo / 250, labels.len);
    const last = @min((hi +| 249) / 250, labels.len);
    for (first..last) |i| {
        const id = labels[i];
        if (id == diarize_mod.unknown_speaker) continue;
        var support: u32 = 0;
        for (first..last) |j| if (labels[j] == id) {
            const cell: u32 = @intCast(j * 250);
            support += @min(hi, cell + 250) -| @max(lo, cell);
        };
        if (support > weight) {
            weight = support;
            best = id;
        }
    }
    return if (weight > (hi - lo) / 2) best else null;
}

// Use 375 ms of acoustic evidence every 250 ms.
fn splitTurns(a: std.mem.Allocator, pcm: []const f32, segments: *std.ArrayList(Segment), opts: diarize_mod.DiarizeOptions, keep_words: bool, speakers: ?*diarize_mod.Speakers, offset: u32) !void {
    const count = @max(1, (pcm.len + 3999) / 4000);
    const spans = try a.alloc(diarize_mod.SegmentSpan, count);
    defer a.free(spans);
    for (spans, 0..) |*span, i| {
        span.* = .{ .start_ms = @intCast(i * 250 -| 62), .end_ms = @intCast(@min(pcm.len / 16, i * 250 + 313)) };
    }
    const labels = try diarize_mod.diarizeWindow(a, pcm, spans, opts, speakers);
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
            var speaker = speakerAt(labels, offset, seg.start_ms, seg.end_ms);
            if (words.len != 0) {
                speaker = speakerAt(labels, offset, words[first].start_ms, words[first].end_ms);
                next += 1;
                while (next < words.len and speakerAt(labels, offset, words[next].start_ms, words[next].end_ms) == speaker) next += 1;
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
    var scratch = AlignmentScratch{};
    defer scratch.deinit(allocator);
    return scratch.compute(allocator, model, cross_kv, tokens, token_probs, ranges, start_ms, end_ms, language, task, n_threads);
}

pub const AlignmentScratch = struct {
    kv: ?kv_mod.SelfKVCache = null,
    ws: engine.DecodeWorkspace = .{},
    scores: std.ArrayList(f32) = .empty,
    pub fn deinit(self: *AlignmentScratch, a: std.mem.Allocator) void {
        if (self.kv) |*kv| kv.deinit(a);
        self.ws.deinit(a);
        self.scores.deinit(a);
        self.* = .{};
    }

    pub fn compute(
        self: *AlignmentScratch,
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
        const capacity = h.n_text_ctx -| (prefix.len + 1);
        const approximate = n_align_heads == 0 or capacity == 0 or enc_frames == 0;
        if (!approximate) {
            // Replay left context without duplicating its rows. Stitch the
            // head matrices before DTW so all windows share one audio clock.
            const rows = n_toks + 1;
            const stride = cross_kv.enc_len;
            const cells = n_align_heads * rows * stride;
            const page = @min(n_toks, capacity);
            const extra = if (n_toks > page) n_align_heads * (page + 1) * stride else 0;
            try self.scores.resize(allocator, cells + extra);
            const probs_buf = self.scores.items[0..cells];
            const storage = try allocator.alloc(u32, prefix.len + page + 1);
            defer allocator.free(storage);
            @memcpy(storage[0..prefix.len], prefix);
            var start: usize = 0;
            while (start < n_toks) {
                const overlap = @min(start, @min(32, page / 4));
                const base = start - overlap;
                const end = @min(n_toks, base + page);
                const seq = storage[0 .. prefix.len + end - base + 1];
                @memcpy(seq[prefix.len .. seq.len - 1], text_toks.items[base..end]);
                seq[seq.len - 1] = sp.eot;
                if (self.kv) |*kv| if (kv.max_ctx < seq.len or kv.n_layers != h.n_text_layer or kv.d_model != h.n_text_state) {
                    kv.deinit(allocator);
                    self.kv = null;
                };
                if (self.kv == null) self.kv = try kv_mod.SelfKVCache.init(allocator, h.n_text_layer, @min(h.n_text_ctx, try std.math.ceilPowerOfTwo(usize, seq.len)), h.n_text_state);
                self.kv.?.len = 0;
                const kept = end - start + @as(usize, @intFromBool(end == n_toks));
                const captured = if (extra == 0) probs_buf else self.scores.items[cells..][0 .. n_align_heads * kept * stride];
                var align_out = engine.MultiLayerAlignmentOut{ .probs = captured, .enc_len = stride, .n_tokens = kept, .first_row = prefix.len - 1 + overlap };
                try engine.decodeTokensWithWorkspace(allocator, &self.ws, model, seq, cross_kv, &self.kv.?, &.{}, false, &align_out, n_threads);
                if (extra != 0) for (0..n_align_heads) |head| {
                    @memcpy(probs_buf[(head * rows + start) * stride ..][0 .. kept * stride], captured[head * kept * stride ..][0 .. kept * stride]);
                };
                start = end;
            }
            try align_mod.dtwAlignStrided(allocator, probs_buf, n_align_heads, n_toks + 1, enc_frames, rows, 0, cross_kv.enc_len, tok_starts, tok_ends);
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
            for (words) |*w| w.segment_index = ri;
            align_mod.fitInterval(words, sr.start_ms, sr.end_ms, approximate);
            try result.appendSlice(allocator, words);
        }
        return result.toOwnedSlice(allocator);
    }
};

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
    chunk.reached_limit = false;
    chunk.stopped_on_loop = true;
    try std.testing.expectEqual(3, chunk.lastBoundary(sp, 30000).?.tokens);
    chunk.tokens = ids[0..2];
    try std.testing.expect(chunk.lastBoundary(sp, 30000) == null);
}

test "a window closed by one timestamp is consumed whole" {
    const sp = @import("../model/tokenizer.zig").SpecialTokens.fromVocabSize(51865);
    // The FLEURS fil_ph clip small decoded as text closed at 12.00 s of
    // 13.86 s. Re-decoding the last 1.86 s repeated the sentence.
    var closed = [_]u32{ sp.timestamp_begin, 18913, 12, 282, 13, sp.timestamp_begin + 600 };
    var chunk: decoder.DecodedChunk = undefined;
    chunk.tokens = &closed;
    chunk.reached_limit = false;
    chunk.stopped_on_loop = false;
    try std.testing.expect(chunk.closedWindow(sp));
    try std.testing.expectEqual(12000, chunk.lastBoundary(sp, 13860).?.ms);
    // Two timestamps at the end open a segment the decode never finished,
    // and a capped or looping decode proves nothing about the tail.
    var open = [_]u32{ sp.timestamp_begin, 18913, sp.timestamp_begin + 300, sp.timestamp_begin + 300 };
    chunk.tokens = &open;
    try std.testing.expect(!chunk.closedWindow(sp));
    chunk.tokens = &closed;
    chunk.reached_limit = true;
    try std.testing.expect(!chunk.closedWindow(sp));
    chunk.reached_limit = false;
    chunk.stopped_on_loop = true;
    try std.testing.expect(!chunk.closedWindow(sp));
    // Untimestamped text has no boundary to trust either way.
    chunk.stopped_on_loop = false;
    chunk.tokens = closed[1..5];
    try std.testing.expect(!chunk.closedWindow(sp));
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
    try splitTurns(a, pcm, &list, .{ .num_speakers = 2 }, false, null, 0);
    try std.testing.expectEqual(3, list.items.len);
    try std.testing.expectEqual(list.items[0].speaker, list.items[2].speaker);
    try std.testing.expect(list.items[0].speaker != list.items[1].speaker);
    try std.testing.expectEqualStrings("there", list.items[1].text);
    try std.testing.expectEqual(0, list.items[1].words.len);
}

test "inference advances before EOF and closes with absolute time and bounded PCM" {
    const a = std.testing.allocator;
    var m = try wm_mod.initSyntheticTerminating(a, .{ .n_vocab = 64, .n_audio_ctx = 128, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    var session = try Session.init(a, &m, .{ .use_vad = false, .n_threads = 1, .without_timestamps = true, .temperature_fallback = false });
    defer session.deinit();
    const window = 128 * 320;
    const samples = try a.alloc(f32, window + 400);
    defer a.free(samples);
    @memset(samples, 0);
    @memset(samples[0..16000], 0.2);
    try session.push(samples);
    try std.testing.expect(session.shared_cross_kv != null);
    @memset(samples, 0);
    for (0..200) |_| try session.push(samples[0..window]);
    try std.testing.expectEqual(400, session.windows.pcm.items.len);
    const result = try session.finish();
    defer result.deinit(a);
    try std.testing.expectEqual((201 * window + 400) / 16, result.duration_ms);
    try std.testing.expectError(error.SessionClosed, session.push(&.{}));
    try std.testing.expectError(error.SessionClosed, session.finish());
}

test "callback-only publication bounds sensitive text and masks both sides of the cut" {
    const a = std.testing.allocator;
    var m = try wm_mod.initSynthetic(a, .{ .n_vocab = 64, .n_audio_ctx = 128, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    const Probe = struct {
        seen: usize = 0,
        valid: bool = true,
        fn emit(ctx: *anyopaque, seg: *const Segment) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.valid = self.valid and seg.id == self.seen and std.mem.eql(u8, seg.text, if (seg.id == 15 or seg.id == 16) "[REDACTED:PHONE]" else "ok");
            self.seen += 1;
        }
    };
    var probe = Probe{};
    var session = try Session.init(a, &m, .{ .callback_only = true, .redact = &.{.phone}, .segment_cb = .{ .ctx = &probe, .on_segment = Probe.emit } });
    defer session.deinit();
    for (0..100) |i| {
        const text: []const u8 = if (i == 15) "555 867" else if (i == 16) "5309" else "ok";
        try session.segments.append(a, .{ .id = @intCast(i), .start_ms = 0, .end_ms = 100, .text = try a.dupe(u8, text) });
        session.segment_count += 1;
        try session.publish(false);
        try std.testing.expect(session.segments.items.len <= 2);
        if (i == 0) try std.testing.expectEqual(1, probe.seen);
    }
    try std.testing.expect(probe.seen > 0);
    const summary = try session.finish();
    defer summary.deinit(a);
    try std.testing.expectEqual(100, summary.segment_count);
    try std.testing.expectEqual(0, summary.segments.len);
    try std.testing.expectEqual(100, probe.seen);
    try std.testing.expect(probe.valid);
}

test "conditioned PCM inference fits below a single full-length 16 kHz buffer" {
    const a = std.testing.allocator;
    var m = try wm_mod.initSynthetic(a, .{ .n_vocab = 64, .n_audio_ctx = 128, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    // Borrow four minutes of s16le. The former canonical recording alone
    // needed 15,360,000 bytes, before preprocessing and inference scratch.
    const input = try a.alloc(u8, 240 * 16000 * 2);
    defer a.free(input);
    @memset(input, 0);
    const workspace = try a.alloc(u8, 6 * 1024 * 1024);
    defer a.free(workspace);
    var fixed = std.heap.FixedBufferAllocator.init(workspace);
    const result = try transcribe(fixed.allocator(), &m, .{ .s16le = .{ .bytes = input, .rate = 16000, .channels = 1 } }, .{}, .{ .use_vad = false });
    defer result.deinit(fixed.allocator());
    try std.testing.expectEqual(240000, result.duration_ms);
    try std.testing.expectEqual(0, result.segment_count);
}

test "redaction matches the exact transcript join before masking words" {
    const a = std.testing.allocator;
    var r = try redact_mod.Redactor.init(a, &.{ .email, .ip });
    defer r.deinit();
    for ([_][3][]const u8{ .{ "test@example", ".com", "[REDACTED:EMAIL]" }, .{ "192.168", ".0.1", "[REDACTED:IP]" } }) |parts| {
        var segments: [2]Segment = undefined;
        for (parts[0..2], 0..) |part, i| {
            segments[i] = .{ .id = @intCast(i), .text = try a.dupe(u8, part), .start_ms = 0, .end_ms = 1, .words = try a.alloc(align_mod.WordTiming, 1) };
            segments[i].words[0] = .{ .start_ms = 0, .end_ms = 1, .text = try a.dupe(u8, part), .probability = 1 };
        }
        defer for (segments) |seg| seg.deinit(a);
        try r.redactSegments(a, &segments);
        for (segments) |seg| {
            try std.testing.expectEqualStrings(parts[2], seg.text);
            try std.testing.expectEqualStrings(parts[2], seg.words[0].text);
        }
    }
}

test "a zero token budget fails before touching the model or input" {
    const m: wm_mod.WhisperModel = undefined;
    try std.testing.expectError(error.InvalidArgument, Session.init(std.testing.allocator, &m, .{ .max_tokens = 0 }));
}

/// Encoder frames (20 ms each) to run for a chunk. Dynamic context trims
/// the 30 s window to the speech plus 2 s of silence, and keeps the full
/// window from 26 s on. Whisper only stops after a short phrase when it
/// sees enough silence behind it: with 3 s of context, `small` read a
/// 0.9 s "They were sweet." three times and then fell back to invented
/// text, and 5 s still repeated a short phrase, so a chunk never gets less
/// than 8 s. Models with a shallow decoder (under 12 layers: tiny, base and
/// large-v3-turbo) still invent text after trimmed audio, even with 10 s:
/// tiny lost 3 points of FLEURS WER and turbo wrote Greek into a Cebuano
/// clip, so they always see the full window.
pub fn encoderContext(h: wm_mod.HParams, samples: usize, dynamic: bool) usize {
    if (!dynamic or h.n_text_layer < 12 or samples >= 26 * 16_000) return h.n_audio_ctx;
    return @min(h.n_audio_ctx, @max(@as(usize, 400), samples / 320 + 100));
}

test "short chunks keep at least eight seconds of encoder context" {
    var h: wm_mod.HParams = .{ .n_vocab = 51_865, .n_audio_ctx = 1500, .n_audio_state = 768, .n_audio_head = 12, .n_audio_layer = 12, .n_text_ctx = 448, .n_text_state = 768, .n_text_head = 12, .n_text_layer = 12, .n_mels = 80 };
    try std.testing.expectEqual(400, encoderContext(h, 14_848, true));
    try std.testing.expectEqual(400, encoderContext(h, 400, true));
    try std.testing.expectEqual(400, encoderContext(h, 6 * 16_000, true));
    try std.testing.expectEqual(600, encoderContext(h, 10 * 16_000, true));
    try std.testing.expectEqual(1399, encoderContext(h, 25 * 16_000 + 15_999, true));
    try std.testing.expectEqual(1500, encoderContext(h, 26 * 16_000, true));
    try std.testing.expectEqual(1500, encoderContext(h, 14_848, false));
    // tiny, base and large-v3-turbo (32 encoder but 4 decoder layers) keep
    // the full window; medium and large trim.
    h.n_text_layer = 4;
    try std.testing.expectEqual(1500, encoderContext(h, 14_848, true));
    h.n_text_layer = 6;
    try std.testing.expectEqual(1500, encoderContext(h, 10 * 16_000, true));
    h.n_audio_layer = 32;
    h.n_text_layer = 4;
    try std.testing.expectEqual(1500, encoderContext(h, 10 * 16_000, true));
    h.n_text_layer = 32;
    try std.testing.expectEqual(600, encoderContext(h, 10 * 16_000, true));
    h.n_audio_ctx = 128;
    try std.testing.expectEqual(128, encoderContext(h, 14_848, true));
}

// Look for AC energy to avoid conditioning the decoder on room tone,
// residual DC, or the decaying end of an already timestamped syllable.
pub fn speechEnd(pcm: []const f32, after_boundary: bool) usize {
    var end = pcm.len;
    var last: usize = 0;
    var previous: f32 = 0;
    var onset = false;
    var pos: usize = 0;
    while (pos < pcm.len) : (pos += 160) {
        const block = pcm[pos..@min(pos + 160, pcm.len)];
        var lo = block[0];
        var hi = lo;
        for (block[1..]) |v| {
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const swing = hi - lo;
        if (swing >= 0.0006) {
            last = pos + block.len;
            if (pos != 0 and swing > previous * 1.5) onset = true;
        }
        previous = swing;
    }
    // If the activity threshold was never crossed, preserve low-level
    // recordings in full. Only exact digital silence is unambiguous.
    if (last == 0 and std.mem.allEqual(f32, pcm, 0)) return 0;
    if (after_boundary and last <= 1600 and !onset) return 0;
    if (last != 0) end = @min(end, last + 3840);
    return end;
}

test "timestamp tail gate keeps renewed quiet speech and rejects decay" {
    var pcm: [16000]f32 = @splat(0);
    try std.testing.expectEqual(0, speechEnd(&pcm, false));
    pcm[10] = 0.00001;
    try std.testing.expectEqual(pcm.len, speechEnd(&pcm, false));
    pcm[10] = 0.08;
    pcm[200] = 0.03;
    try std.testing.expectEqual(0, speechEnd(&pcm, true));
    pcm[3000] = 0.001;
    try std.testing.expect(speechEnd(&pcm, true) > 3000);
}

test "output failure halts delivery at the failed segment" {
    const a = std.testing.allocator;
    const Writer = struct {
        fn write(ctx: *anyopaque, _: *const Segment) !void {
            const calls: *usize = @ptrCast(@alignCast(ctx));
            calls.* += 1;
            return error.BrokenPipe;
        }
    };
    var calls: usize = 0;
    var list: std.ArrayList(Segment) = .empty;
    defer list.deinit(a);
    try list.resize(a, 3);
    try std.testing.expectError(error.BrokenPipe, publishSegments(a, &list, 0, false, .{ .callback = .{ .ctx = &calls, .write = Writer.write } }));
    try std.testing.expectEqual(1, calls);
}

test "speaker assignment preserves an interjection and leaves exact ties unknown" {
    const labels = [_]u32{ 0, 1, 0 };
    try std.testing.expectEqual(@as(?u32, 1), speakerAt(&labels, 0, 270, 470));
    try std.testing.expect(speakerAt(&labels, 0, 150, 350) == null);
}
