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
    display_end_ms: ?u32 = null,
    redaction_continuation: bool = false,
    text: []u8,
    speaker: ?u32 = null,
    confidence_available: bool = true,
    warning_flags: u16 = 0,
    candidate_margin: ?f32 = null,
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

pub const Warning = struct {
    pub const acoustic: u16 = 1;
    pub const disagreement: u16 = 2;
    pub const rhythm: u16 = 4;
    pub const capped: u16 = 8;
    pub const quality: u16 = 16;
    pub const retry: u16 = 32;
    pub const context: u16 = 64;
    pub const lexical: u16 = 128;
};

pub const Discard = struct {
    pub const Reason = enum { silent, transient, stationary, short, empty };
    start_sample: u64,
    samples: u64,
    reason: Reason,
};

/// Bounded recording trace. Aggregate counters always cover the full file.
pub const Discards = struct {
    entries: [8]Discard = undefined,
    len: usize = 0,
    pub fn jsonStringify(self: *const Discards, jws: anytype) !void {
        try jws.write(self.entries[0..self.len]);
    }
};

pub const Candidate = struct {
    start_ms: u32,
    duration_ms: u32,
    words: usize,
    opening_words: usize,
    lexical_tokens: usize,
    beam: usize,
    score: ?f32,
};
const Candidates = struct {
    entries: [8]Candidate = undefined,
    len: usize = 0,
    pub fn jsonStringify(self: *const Candidates, jws: anytype) !void {
        try jws.write(self.entries[0..self.len]);
    }
};
pub const WindowStats = struct {
    peak_pcm_bytes: u64 = 0,
    quiet_regions: u64 = 0,
    faint_frames: u64 = 0,
    level_scratch_bytes: u64 = 0,
    relocated_pcm_bytes: u64 = 0,
    score_copy_bytes: u64 = 0,
    flag_copy_bytes: u64 = 0,
    omitted_discards: u64 = 0,
    warned_ms: u64 = 0,
    confirmed_openings: u64 = 0,
    disputed_openings: u64 = 0,
    connected_checks: u64 = 0,
    connected_repairs: u64 = 0,
    ending_checks: u64 = 0,
    confirmed_endings: u64 = 0,
    /// Additional searches at a cut through speech, and accepted adjustments.
    boundary_checks: u64 = 0,
    continued_endings: u64 = 0,
    resumed_phrases: u64 = 0,
    /// Additional searches using the existing encoder output after
    /// a quality failure or an empty prompted reading. These do not
    /// start expanded passes.
    quality_checks: u64 = 0,
    confirmed_recoveries: u64 = 0,
    /// Comparisons against a caller's list of name spellings.
    spelling_checks: u64 = 0,
    spelling_revisions: u64 = 0,
    /// Beam searches and accepted changes on uncertain greedy sentences.
    lexical_checks: u64 = 0,
    lexical_revisions: u64 = 0,
    /// Short sentences re-encoded at full context and confirmed changes.
    context_checks: u64 = 0,
    context_revisions: u64 = 0,
    omitted_candidates: u64 = 0,
    last_discard: ?Discard = null,
    candidates: Candidates = .{},
    opening_end_ms: ?u32 = null,
    opening_probability: ?f32 = null,

    discards: Discards = .{},
    discarded_windows: u64 = 0,
    active_frames: u64 = 0,
    activity_without_text: bool = false,
    recovered_short: bool = false,
    copied_bytes: u64 = 0,
    warning_events: u32 = 0,
    capped_searches: u32 = 0,
    decoded_samples: u64 = 0,
    retry_count: u32 = 0,
    recoveries: u32 = 0,
    short_samples: u64 = 0,
    stationary_samples: u64 = 0,
    silent_samples: u64 = 0,
    transient_samples: u64 = 0,
    empty_samples: u64 = 0,

    fn observe(self: *WindowStats, decoded: anytype, eot: anytype, beam: usize, start: u32, duration: u32) void {
        const trace = &self.candidates;
        if (trace.len == trace.entries.len) {
            self.omitted_candidates += 1;
            return;
        }
        const run = repeatEdges(decoded.text);
        var count: usize = 0;
        for (decoded.tokens) |id| {
            if (id < eot) count += 1;
        }
        trace.entries[trace.len] = .{ .start_ms = start, .duration_ms = duration, .words = run.n, .opening_words = run.first, .lexical_tokens = count, .beam = beam, .score = if (std.math.isFinite(decoded.avg_logprob)) decoded.avg_logprob else null };
        trace.len += 1;
    }

    pub fn discard(self: *WindowStats, reason: Discard.Reason, start: usize, size: usize) void {
        self.discarded_windows += 1;
        switch (reason) {
            inline else => |tag| @field(self, @tagName(tag) ++ "_samples") += size,
        }
        self.last_discard = .{ .reason = reason, .start_sample = start, .samples = size };
        if (self.discards.len < self.discards.entries.len) {
            self.discards.entries[self.discards.len] = .{ .reason = reason, .start_sample = start, .samples = size };
            self.discards.len += 1;
        } else self.omitted_discards += 1;
    }

    /// Chronological intervals share an event up to and including a 250ms gap.
    /// Count their union independently, without any intervening gap.
    pub fn warn(self: *WindowStats, last: *?u32, begin: u32, end: u32) void {
        self.warned_ms += end -| @max(begin, last.* orelse 0);
        if (last.* == null or begin > last.*.? +| 250) self.warning_events +|= 1;
        last.* = @max(last.* orelse 0, end);
    }
};

test "trace truncation and warning union remain independent of grouping" {
    var w: WindowStats = .{};
    try std.testing.expect(w.last_discard == null);
    for (0..8) |i| w.discard(.silent, i, 1);
    try std.testing.expectEqual(0, w.omitted_discards);
    w.discard(.empty, 8, 32);
    try std.testing.expectEqual(1, w.omitted_discards);
    try std.testing.expectEqual(8, w.last_discard.?.start_sample);
    var prev: ?u32 = null;
    w.warn(&prev, 0, 50);
    w.warn(&prev, 25, 100);
    w.warn(&prev, 350, 400);
    w.warn(&prev, 651, 652);
    try std.testing.expectEqual(2, w.warning_events);
    try std.testing.expectEqual(151, w.warned_ms);
}
pub const StageTimings = struct {
    windows: WindowStats = .{},
    wall_ms: f64 = 0,
    input_ms: f64 = 0,
    publish_ms: f64 = 0,
    queue_ms: f64 = 0,
    /// Subsets of queue_ms. Dispatch precedes the session and reacquisition follows a callback.
    dispatch_ms: f64 = 0,
    reacquire_ms: f64 = 0,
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
    /// Inclusive diagnostic, already represented in the disjoint stages.
    expanded_ms: f64 = 0,
    expanded_encode_ms: f64 = 0,
    expanded_decode_ms: f64 = 0,
    // Causes below are mutually exclusive, one per expanded pass.
    early_boundary_retries: u32 = 0,
    implausible_text_retries: u32 = 0,
    quality_retries: u32 = 0,
    loop_retries: u32 = 0,
    detached_tail_expansions: u32 = 0,
    expanded_sampling_schedules: u32 = 0,
    command_retries: u32 = 0,
    search_disagreements: u32 = 0,
    count_disagreements: u32 = 0,
    uncertain_commands: u32 = 0,
    joint_searches: u32 = 0,
    joint_beam_size: usize = 0,
    expanded_passes: u32 = 0,
    expanded_beam_size: usize = 1,
    low_confidence_windows: u32 = 0,
};

pub const SpeakerStats = struct {
    requested: usize,
    usable_windows: usize,
    ambiguous_windows: usize = 0,
    clusters: usize,
    assigned: usize,
    unlabeled_segment_ms: u64,
};

pub const Transcript = struct {
    speaker_stats: ?SpeakerStats = null,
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
    /// Cap for automatic retries, including joint utterances and lexical
    /// checks. Set to 1 for strict greedy decoding.
    recovery_beam: usize = 3,
    /// Permit a full-context retry after short-window quality failures.
    allow_expansion: bool = true,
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
    /// Preserve weak frames only with the default energy detector.
    preserve_faint: bool = true,
    vad: vad_mod.VadOptions = .{},
    silero_vad: ?*const silero_mod.SileroVad = null,
    /// Dynamic `audio_ctx`: encodes only active speech duration + margin (huge speedup on short clips!).
    dynamic_audio_ctx: bool = true,
    word_timestamps: bool = false,
    condition_on_previous_text: bool = true,
    diarize: bool = false,
    diarize_opts: diarize_mod.DiarizeOptions = .{},
    redact: []const redact_mod.RedactCategory = &.{},
    spoken_digits: bool = false,
    verification_codes: bool = false,
    partial_card: bool = false,
    partial_ssn: bool = false,
    birth_cues_only: bool = false,
    preserve_quantities: bool = false,
    internal_mailboxes: bool = false,
    group_redactions: bool = false,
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
    level: @import("../audio/level.zig").QuietSpeech = .{},
    stats: WindowStats = .{},
    last_warning: ?u32 = null,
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
    visible_speakers: std.ArrayList(bool) = .empty,
    unlabeled_segment_ms: u64 = 0,
    shared_cross_kv: ?kv_mod.CrossKVCache = null,
    piece_cross_kv: ?kv_mod.CrossKVCache = null,
    shared_enc_ws: engine.EncodeWorkspace = .{},
    shared_draft_cross_kv: ?kv_mod.CrossKVCache = null,
    shared_draft_enc_ws: engine.EncodeWorkspace = .{},
    dec_scratch: decoder.Scratch = .{},
    alignment: AlignmentScratch = .{},
    features: mel_mod.FrameCache = .{ .reuse_output = true },
    draft: ?*const wm_mod.WhisperModel = null,
    first_decode: bool = true,
    recovery: StageTimings = .{},
    expanded_ns: u64 = 0,
    expanded_passes: u32 = 0,
    low_confidence_windows: u32 = 0,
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
        if (!(opts.repetition_penalty >= 1 and opts.repetition_penalty <= 10) or !(opts.hotword_boost >= 0 and opts.hotword_boost <= 100) or !(opts.no_speech_threshold >= 0 and opts.no_speech_threshold <= 1) or !(opts.compression_ratio_threshold > 0) or !(opts.logprob_threshold <= 0)) return error.InvalidArgument;
        try decoder.validateLanguage(model, opts.language, opts.task);
        try decoder.validateSchedule(opts.beam_size, opts.best_of, opts.patience, opts.temperature, opts.temperature_fallback);
        var vad_opts = opts.vad;
        const context_ms = @min(@as(u32, 30000), @as(u32, model.hparams.n_audio_ctx) * 20);
        if (context_ms < 25) return error.InvalidModel;
        vad_opts.max_chunk_ms = @min(vad_opts.max_chunk_ms, context_ms);
        // The base scheduler uses the model context in both annotation modes.
        if (opts.use_vad) {
            try vad_mod.validate(&.{}, vad_opts);
            if (@max(vad_opts.min_speech_ms, vad_opts.min_silence_ms, vad_opts.speech_pad_ms, vad_opts.merge_gap_ms) > context_ms) return error.InvalidVadOptions;
        }
        var self = Session{
            .allocator = allocator,
            .model = model,
            .opts = opts,
            .windows = .{
                .a = allocator,
                .context = @as(usize, context_ms) * 16,
                .options = if (opts.use_vad) vad_opts else null,
                .neural = opts.silero_vad,
                .reply = if (opts.task == .transcribe and opts.temperature == 0 and opts.temperature_fallback and
                    opts.best_of == 1 and opts.beam_size == 1 and opts.recovery_beam >= 3 and
                    opts.allow_expansion and opts.dynamic_audio_ctx and !opts.without_timestamps and
                    opts.prompt == null and opts.hotwords.len == 0 and opts.draft_model == null) .listening else .disabled,
                .preserve_faint = opts.use_vad and opts.preserve_faint and !opts.diarize and opts.silero_vad == null and
                    model.hparams.n_audio_ctx >= 1000 and !model.tokenizer.special.is_multilingual and
                    std.meta.eql(opts.vad, vad_mod.VadOptions{}),
            },
            .detected_lang = "und",
            .t0_ns = monotonicNs(),
            .draft = if (decoder.canSpeculate(opts.temperature, opts.beam_size)) opts.draft_model else null,
        };
        errdefer self.deinit();
        if (opts.hotwords.len > 0) {
            // Validate the supplied strings even when the boost is disabled.
            // An inert trie must not turn off automatic recovery or warnings.
            var trie = try hotwords_mod.HotwordTrie.init(allocator, &model.tokenizer, opts.hotwords, opts.hotword_boost);
            if (trie.boost == 0 or trie.sequences.len == 0) trie.deinit(allocator) else self.hw_trie = trie;
        }
        if (opts.redact.len > 0) self.redactor = try redact_mod.Redactor.init(allocator, opts.redact);
        if (self.redactor) |*r| {
            r.spoken_digits = opts.spoken_digits;
            r.verification_codes = opts.verification_codes;
            r.partial_card = opts.partial_card;
            r.partial_ssn = opts.partial_ssn;
            r.birth_cues_only = opts.birth_cues_only;
            r.preserve_quantities = opts.preserve_quantities;
            r.internal_mailboxes = opts.internal_mailboxes;
            r.group_segments = opts.group_redactions;
        }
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
        self.level.deinit(a);
        self.speakers.deinit(a);
        if (self.hw_trie) |*trie| trie.deinit(a);
        if (self.redactor) |*redactor| redactor.deinit();
        self.prev_tokens.deinit(a);
        for (self.segments.items) |seg| seg.deinit(a);
        self.visible_speakers.deinit(a);
        self.segments.deinit(a);
        if (self.shared_cross_kv) |*kv| kv.deinit(a);
        if (self.piece_cross_kv) |*kv| kv.deinit(a);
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

    pub fn region(self: *Session, raw: []const f32, base: usize) !void {
        if (self.opts.use_vad and self.model.hparams.n_audio_ctx >= 1000 and vad_mod.digitalLoop(raw)) {
            self.stats.discard(.stationary, base, raw.len);
            return;
        }
        // Treat an isolated quiet answer like a turn inside a region.
        if (self.windows.reply == .decoding and !self.first_decode) self.prev_tokens.clearRetainingCapacity();
        // Measure the entire detected region before deciding where to split.
        // Diarization retains the original signal for speaker comparisons.
        const pcm_16k = if (self.opts.use_vad and !self.opts.diarize and
            self.model.hparams.n_audio_ctx >= 1000 and !self.model.tokenizer.special.is_multilingual)
            if (self.windows.preserve_faint)
                try self.level.prepareDetected(self.allocator, raw) orelse {
                    self.stats.discard(.silent, base, raw.len);
                    return;
                }
            else
                try self.level.prepare(self.allocator, raw)
        else
            raw;
        if (pcm_16k.ptr != raw.ptr) {
            self.stats.quiet_regions += 1;
            self.stats.level_scratch_bytes = self.level.scratch.capacity * @sizeOf(f32);
        }
        var pos: usize = 0;
        while (pos < pcm_16k.len) {
            const remaining = pcm_16k[pos..];
            if (self.model.hparams.n_audio_ctx >= 1000 and (rhythmicPhrase(remaining) or pairedEnding(remaining) or (!self.opts.diarize and repeatedList(remaining) != 0))) return self.decodeRegion(remaining, base + pos);
            const allow_turn = replyTurns(self.opts.use_vad, self.model.hparams.n_audio_ctx, self.model.tokenizer.special.is_multilingual);
            const isolated = if (allow_turn) isolatedTurn(remaining) else null;
            const auto_opening = base == 0 and pos == 0 and self.windows.preserve_faint and
                self.opts.temperature == 0 and self.opts.temperature_fallback and self.opts.best_of == 1 and
                self.opts.beam_size == 1 and self.opts.recovery_beam >= 3 and self.opts.allow_expansion and
                self.opts.prompt == null and self.hw_trie == null and self.draft == null and
                !self.opts.without_timestamps;
            if (auto_opening and isolated != null and faintLead(remaining, isolated.?))
                return self.decodeRegion(remaining, base);
            const cut = isolated orelse (if (allow_turn) shortTurn(remaining, self.opts.diarize, pos > 0) else null) orelse
                findAcousticTurn(remaining, self.opts.diarize or self.model.hparams.n_audio_ctx < 1000, !self.model.tokenizer.special.is_multilingual);
            // The whole region may already occupy level.scratch. Only
            // borrow that storage when the source is still the raw PCM.
            const opening = if (auto_opening and pcm_16k.ptr == raw.ptr)
                try self.level.prepareOpening(self.allocator, remaining, cut)
            else
                null;
            if (opening != null) {
                self.stats.quiet_regions += 1;
                self.stats.level_scratch_bytes = self.level.scratch.capacity * @sizeOf(f32);
            }
            const part = opening orelse if (cut) |n| remaining[0..n] else return self.decodeRegion(remaining, base + pos);
            std.debug.assert(part.len > 0 and part.len < remaining.len);
            try self.decodeRegion(part, base + pos);
            pos += part.len;
            if (!self.first_decode) self.prev_tokens.clearRetainingCapacity();
        }
    }

    // Inspect an isolated beat or closing phrase without reusing the
    // sentence prompt. The original cross-attention cache still belongs to
    // the whole recording and is needed for verification and word alignment.
    fn readPiece(self: *Session, pcm: []const f32, options: decoder.DecodeOptions, budget: usize) !decoder.DecodedChunk {
        const ctx = @min(self.model.hparams.n_audio_ctx, @max(@as(usize, 150), pcm.len / 320 + 100));
        var greedy = options;
        greedy.beam_size = 1;
        return self.readAtContext(pcm, greedy, budget, ctx);
    }

    fn readAtContext(self: *Session, pcm: []const f32, options: decoder.DecodeOptions, budget: usize, ctx: usize) !decoder.DecodedChunk {
        try self.check();
        const a = self.allocator;
        const model = self.model;
        const h = model.hparams;
        const tm = monotonicNs();
        self.stats.decoded_samples += pcm.len;
        self.stats.retry_count +|= 1;
        const mel = try model.logMel(a, pcm, ctx * 2, options.n_threads);
        defer mel.deinit(a);
        self.t_mel_ns += monotonicNs() -| tm;
        const te = monotonicNs();
        const enc = try engine.encodeMelWithWorkspace(a, &self.shared_enc_ws, model, mel.data, mel.n_frames, ctx, options.n_threads);
        defer enc.deinit(a);
        self.t_enc_ns += monotonicNs() -| te;
        const tk = monotonicNs();
        if (self.piece_cross_kv == null or self.piece_cross_kv.?.max_enc_len < enc.enc_len) {
            const cache = try kv_mod.CrossKVCache.init(a, h.n_text_layer, enc.enc_len, h.n_text_state);
            if (self.piece_cross_kv) |*previous| previous.deinit(a);
            self.piece_cross_kv = cache;
        }
        const cross = &self.piece_cross_kv.?;
        engine.precomputeCrossKVWithScratch(model, &enc, cross, self.shared_enc_ws.q8_scratch, options.n_threads);
        self.t_ckv_ns += monotonicNs() -| tk;
        var local = options;
        local.temperature_fallback = false;
        local.max_tokens = @min(options.max_tokens, budget);
        local.prompt_tokens = &.{};
        return self.timedSearch(cross, @intCast(pcm.len / 16), local);
    }

    // A complete sequence can fail the compression test solely because
    // distinct captions contain the same words. Verify each timestamped
    // interval with a fresh encoder and no preceding text. Keep the
    // original timing and quality warning only on unanimous agreement.
    fn confirmClauses(self: *Session, pcm: []const f32, original: decoder.DecodedChunk, search: decoder.DecodeOptions) !bool {
        if (original.temperature_used != 0 or original.compression_ratio <= search.compression_ratio_threshold or
            original.avg_logprob < @max(search.logprob_threshold, -0.5)) return false;
        const words = SentenceWords.parse(original.text) orelse return false;
        const clause = wholeCopies(original.text, &words) orelse return false;
        const copies = words.len / clause.width;
        if (copies < 3 or copies > 5) return false;
        const a = self.allocator;
        const sp = self.model.tokenizer.special;
        const ms: u32 = @intCast(pcm.len / 16);
        const ranges = try splitTimestampSubSegments(a, sp, original.tokens, 0, ms);
        defer a.free(ranges);
        if (!separateClauses(ranges, copies, ms)) return false;
        // Use a lexical search to avoid conditioning the confirmation on
        // another set of timestamp choices at the same cuts.
        var plain = search;
        plain.without_timestamps = true;
        for (ranges) |r| {
            const text = try self.model.tokenizer.decode(a, original.tokens[r.tok_start..r.tok_end]);
            defer a.free(text);
            if (!sameWords(text, clause.first)) return false;
            const part = pcm[@as(usize, r.start_ms) * 16 .. @as(usize, r.end_ms) * 16];
            if (!clauseActivity(part)) return false;
            self.stats.quality_checks += 1;
            var local = try self.readPiece(part, plain, 32);
            defer local.deinit(a);
            // Dynamic context can itself produce a token loop. A partial
            // reading never counts as a vote. Retry only that interval.
            if (local.stopped_on_loop) {
                self.stats.quality_checks += 1;
                const full = try self.readAtContext(part, plain, 32, self.model.hparams.n_audio_ctx);
                local.deinit(a);
                local = full;
            }
            if (local.incomplete() or local.failed_quality or local.no_speech_prob >= search.no_speech_threshold or
                !sameWords(text, local.text) or (lexicalScore(local.tokens, local.token_probs, sp.eot) orelse return false) < -0.45)
                return false;
        }
        return true;
    }

    // The first word of a run conditions every following copy. Inspect
    // individual beats without the run as a prompt, stopping immediately
    // after the first text token. Return only single English word pieces.
    const BeatVote = struct { word: []const u8, probability: f32 };

    fn beatWord(self: *Session, raw: []const f32, pulse: PulseFrames, search: decoder.DecodeOptions, anchor: bool) !?BeatVote {
        const part = raw[pulse.start * 160 -| 1440..@min(raw.len, pulse.end * 160 + 1440)];
        var pad: [18400]f32 = undefined;
        const audio = if (anchor) anchorCommand(commandAudio(part), &pad) else part;
        const result = try self.readPiece(audio, search, if (search.without_timestamps) 1 else 2);
        defer result.deinit(self.allocator);
        const tokenizer = &self.model.tokenizer;
        for (result.tokens, result.token_probs) |id, probability| {
            if (id >= tokenizer.special.eot) continue;
            const word = std.mem.trim(u8, tokenizer.tokenBytes(id), " ");
            if (!(probability >= 0.12) or !plainWord(word)) return null;
            return .{ .word = word, .probability = probability };
        }
        return null;
    }

    fn corroboratedBeats(first: BeatVote, second: BeatVote) bool {
        return std.ascii.eqlIgnoreCase(first.word, second.word) and
            @max(first.probability, second.probability) >= 0.2;
    }

    fn openingEvidence(self: *Session, pcm: []const f32, beats: []const PulseFrames, search: decoder.DecodeOptions, original: []const u8) !?[2]u32 {
        // An interior beat has context on both sides. Require the first
        // beat to agree, with at least one substantial vote. Restoring
        // the original attack timing can expose an unstable spelling.
        const second = try self.beatWord(pcm, beats[1], search, true) orelse return null;
        if (std.ascii.eqlIgnoreCase(second.word, original)) return null;
        const first = try self.beatWord(pcm, beats[0], search, true) orelse return null;
        if (!corroboratedBeats(first, second)) return null;
        if (try self.beatWord(pcm, beats[1], search, false)) |natural| {
            if (!std.ascii.eqlIgnoreCase(natural.word, second.word)) return null;
        }
        var buf: [17]u8 = undefined;
        buf[0] = ' ';
        const piece = buf[0 .. second.word.len + 1];
        _ = std.ascii.lowerString(piece[1..], second.word);
        const vocab = &self.model.tokenizer.piece_to_id;
        const lower = vocab.get(piece);
        piece[1] = std.ascii.toUpper(piece[1]);
        const title = vocab.get(piece);
        const token = lower orelse title orelse return null;
        return .{ token, title orelse token };
    }

    fn timedSearch(self: *Session, cross: *const kv_mod.CrossKVCache, ms: u32, options: decoder.DecodeOptions) !decoder.DecodedChunk {
        const start = monotonicNs();
        defer {
            // Scratch counters are reset by the next search, including
            // the recheck when the first hypothesis was discarded.
            self.t_dec_ns += (monotonicNs() -| start) -| self.dec_scratch.retry_ns;
            self.t_retry_ns += self.dec_scratch.retry_ns;
        }
        return decoder.decodeWithScratch(self.allocator, self.model, cross, ms, options, &self.dec_scratch);
    }

    fn usableSpelling(self: *Session, original: decoder.DecodedChunk, candidate: decoder.DecodedChunk, ms: u32, focused: bool) bool {
        if (candidate.incomplete() or candidate.failed_quality or decoder.suspicious(candidate.text, ms)) return false;
        const sp = self.model.tokenizer.special;
        const end = candidate.lastBoundary(sp, ms) orelse if (focused) focusedEnd(sp, candidate.tokens, ms) else null;
        return compatibleEnd(original.lastBoundary(sp, ms), end);
    }

    // Reuse the acoustic features. Only timed hypotheses can supply
    // text or boundaries, and a window costs at most two extra searches.
    fn reviewNames(self: *Session, cross: *const kv_mod.CrossKVCache, ms: u32, original: decoder.DecodedChunk, options: decoder.DecodeOptions) !?decoder.DecodedChunk {
        const names = self.opts.hotwords;
        if (!possibleName(names, original.text)) return null;
        const a = self.allocator;
        var hinted = options;
        hinted.temperature_fallback = false;
        self.stats.spelling_checks += 1;
        const candidate = try self.timedSearch(cross, ms, hinted);
        var keep = false;
        defer if (!keep) candidate.deinit(a);
        if (!self.usableSpelling(original, candidate, ms, false)) return null;
        if (nameRevision(names, original.text, candidate.text)) {
            keep = true;
            return candidate;
        }
        if (nearbyName(names, original.text, candidate.text)) {
            hinted.without_timestamps = true;
            self.stats.spelling_checks += 1;
            const plain = try self.timedSearch(cross, ms, hinted);
            defer plain.deinit(a);
            if (plain.incomplete() or plain.failed_quality or !sameWords(candidate.text, plain.text)) return null;
            keep = true;
            return candidate;
        }

        // A competing hint may have changed an unrelated word. Isolate
        // one close spelling. If it never surfaced, also try it as local
        // context, without modifying the caller's prompt or history.
        if (options.prompt_tokens.len != 0 or self.opts.hotword_boost < 2.5) return null;
        const match = focusName(names, original.text) orelse return null;
        const tok = &self.model.tokenizer;
        if (!weakSpelling(tok, original.text, original.tokens, original.token_probs, match.start, match.end)) return null;
        const name = match.name;
        var trie = try hotwords_mod.HotwordTrie.init(a, tok, &.{name}, self.opts.hotword_boost);
        defer trie.deinit(a);
        hinted.hotwords = &trie;
        var buf: [33]u8 = undefined;
        const cue = if (containsName(candidate.text, name)) null else tok.encode(a, try std.fmt.bufPrint(&buf, "{s}.", .{name})) catch |err| switch (err) {
            error.UnmappedByte => return null,
            else => return err,
        };
        defer if (cue) |tokens| a.free(tokens);
        if (cue) |tokens| hinted.prompt_tokens = tokens;
        self.stats.spelling_checks += 1;
        const focused = try self.timedSearch(cross, ms, hinted);
        if (self.usableSpelling(original, focused, ms, true) and focusedRevision(names, name, original.text, focused.text)) return focused;
        focused.deinit(a);
        return null;
    }

    // A prompt can lead greedy timestamp search directly to end-of-text.
    // Ask a wider search with the prompt and a separate one without
    // prompt or timestamps. A disputed spelling needs a third reading.
    fn recoverPrompted(self: *Session, cross: *const kv_mod.CrossKVCache, ms: u32, search: *decoder.DecodeOptions) !?decoder.DecodedChunk {
        var timed = search.*;
        timed.temperature_fallback = false;
        timed.beam_size = 3;
        self.stats.quality_checks += 1;
        const candidate = try self.timedSearch(cross, ms, timed);
        var keep = false;
        defer if (!keep) candidate.deinit(self.allocator);
        const sp = self.model.tokenizer.special;
        if (!credibleSentence(candidate, ms, sp.eot, search.no_speech_threshold)) return null;
        // A complete ending without a closing timestamp uses the full window.
        if (candidate.lastBoundary(sp, ms)) |end| {
            if (ms - end.ms > 300) return null;
        }
        var vote = timed;
        vote.without_timestamps = true;
        vote.prompt_tokens = &.{};
        self.stats.quality_checks += 1;
        const plain = try self.timedSearch(cross, ms, vote);
        defer plain.deinit(self.allocator);
        if (!credibleSentence(plain, ms, sp.eot, search.no_speech_threshold)) return null;
        if (sameWordsSeparatedBy(candidate.text, plain.text, " \t\r\n")) {
            keep = true;
            search.* = timed;
            self.stats.confirmed_recoveries += 1;
            return candidate;
        }

        // Scores with and without a prompt have different conditioning.
        // Check the weakest position, then require both unprompted beams
        // to agree on the full sentence, including all quantities.
        const evidence = wordEvidence(&self.model.tokenizer, candidate.tokens, candidate.token_probs) orelse return null;
        const original = SentenceWords.split(candidate.text, true) orelse return null;
        const proposed = SentenceWords.split(plain.text, true) orelse return null;
        if (!original.promptEdit(&proposed, evidence, self.opts.prompt orelse return null)) return null;

        vote.without_timestamps = false;
        self.stats.quality_checks += 1;
        const confirmed = try self.timedSearch(cross, ms, vote);
        var accepted = false;
        defer if (!accepted) confirmed.deinit(self.allocator);
        if (!credibleSentence(confirmed, ms, sp.eot, search.no_speech_threshold)) return null;
        const end = confirmed.lastBoundary(sp, ms) orelse return null;
        if (ms - end.ms > 300 or !proposed.matches(confirmed.text)) return null;
        accepted = true;
        search.* = vote;
        self.stats.confirmed_recoveries += 1;
        return confirmed;
    }

    // Compare token scores only between timed readings. The additional
    // untimed reading votes on wording, never on the caption boundaries.
    fn reviewSentence(self: *Session, cross: *const kv_mod.CrossKVCache, ms: u32, greedy: decoder.DecodedChunk, search: decoder.DecodeOptions, allow_local: bool) !?decoder.DecodedChunk {
        const sp = self.model.tokenizer.special;
        const original = greedy.lastBoundary(sp, ms) orelse return null;
        if (ms - original.ms > 800) return null;
        const score = lexicalScore(greedy.tokens, greedy.token_probs, sp.eot) orelse return null;
        // A long run of easy words can hide one uncertain word in the mean.
        // Restrict that search to the weakest word in the unprompted reading.
        const local = score >= -0.30;
        const words = SentenceWords.split(greedy.text, local) orelse return null;
        const weak_index: ?usize = if (local) blk: {
            if (!allow_local) return null;
            const evidence = wordEvidence(&self.model.tokenizer, greedy.tokens, greedy.token_probs) orelse return null;
            if (evidence.count != words.len or evidence.lowest >= 0.25) return null;
            break :blk evidence.weakest;
        } else null;

        var beam = search;
        beam.temperature_fallback = false;
        beam.beam_size = 3;
        self.stats.lexical_checks += 1;
        const candidate = try self.timedSearch(cross, ms, beam);
        var keep = false;
        defer if (!keep) candidate.deinit(self.allocator);
        if (candidate.incomplete() or candidate.failed_quality or decoder.suspicious(candidate.text, ms)) return null;
        const end = candidate.lastBoundary(sp, ms) orelse return null;
        const gap = @max(original.ms, end.ms) - @min(original.ms, end.ms);
        if (gap > 300 or ms - end.ms > 800) return null;
        const improved = lexicalScore(candidate.tokens, candidate.token_probs, sp.eot) orelse return null;
        if (weak_index) |index| {
            if (!words.supportsLocal(candidate.text, index, improved - score)) return null;
        } else if (improved < score + 0.06 or !words.supports(candidate.text)) return null;

        beam.without_timestamps = true;
        self.stats.lexical_checks += 1;
        const plain = try self.timedSearch(cross, ms, beam);
        defer plain.deinit(self.allocator);
        if (plain.incomplete() or plain.failed_quality or !sameWords(candidate.text, plain.text)) return null;
        if (weak_index) |index| {
            // sameWords ignores decimal separators. Check the original
            // quantities and the edit position in the untimed vote too.
            if (!words.supportsLocal(plain.text, index, improved - score)) return null;
        }
        keep = true;
        self.stats.lexical_revisions += 1;
        return candidate;
    }

    // The acoustic pattern authorizes a search, not a word count edit.
    // Keep the ordinary result when the full-context search is hesitant,
    // invents a longer phrase, or leaves part of the reply unresolved.
    fn reviewPair(self: *Session, pcm: []const f32, original: decoder.DecodedChunk, search: decoder.DecodeOptions) !?decoder.DecodedChunk {
        const sp = self.model.tokenizer.special;
        const ms: u32 = @intCast(pcm.len / 16);
        const original_score = lexicalScore(original.tokens, original.token_probs, sp.eot);
        if (!original.incomplete() and !original.failed_quality and (original_score orelse -1) >= -0.35) return null;
        self.stats.context_checks += 1;
        var timed = search;
        timed.beam_size = 3;
        const candidate = try self.readAtContext(pcm, timed, search.max_tokens, self.model.hparams.n_audio_ctx);
        var keep = false;
        defer if (!keep) candidate.deinit(self.allocator);
        if (candidate.incomplete() or candidate.failed_quality or candidate.no_speech_prob >= search.no_speech_threshold or
            repeatEdges(candidate.text).n != 2 or (lexicalScore(candidate.tokens, candidate.token_probs, sp.eot) orelse return null) < -0.8) return null;
        if (candidate.lastBoundary(sp, ms)) |end| {
            if (ms - end.ms > 400) return null;
        }
        if (!original.incomplete() and !original.failed_quality and sameWords(original.text, candidate.text)) return null;
        keep = true;
        self.stats.context_revisions += 1;
        return candidate;
    }

    const ContextReview = union(enum) {
        reading: decoder.DecodedChunk,
        closing: usize,
        disputed_closing: usize,
    };

    // Compare DTW on the same tokens with and without the closing cut.
    // A genuine repeat should already have time for the first copy.
    fn displacedEnding(self: *Session, cross: *const kv_mod.CrossKVCache, pcm: []const f32, original: decoder.DecodedChunk, closed: u32, search: decoder.DecodeOptions, suffix: EndingWords) !bool {
        const ms: u32 = @intCast(pcm.len / 16);
        const a = self.allocator;
        const started = monotonicNs();
        defer self.t_align_ns += monotonicNs() -| started;
        const ranges = try splitTimestampSubSegments(a, self.model.tokenizer.special, original.tokens, 0, closed);
        defer a.free(ranges);
        if (ranges.len != 1 or ranges[0].start_ms > 100 or ranges[0].end_ms != closed) return false;
        for ([_]u32{ closed, ms }) |end| {
            ranges[0].end_ms = end;
            const alignment = try self.alignment.compute(a, self.model, cross, original.tokens, original.token_probs, ranges, 0, end, original.language, search.task, search.n_threads);
            defer {
                for (alignment) |word| word.deinit(a);
                a.free(alignment);
            }
            if (!suffix.supports(alignment, closed, end)) return false;
        }
        return true;
    }

    // The last word can be almost entirely outside the caption.
    // Preserve the wording unless the longer encoding also resolves
    // one weak interior word while leaving the ending intact.
    fn reviewDisplaced(self: *Session, cross: *const kv_mod.CrossKVCache, pcm: []const f32, original: decoder.DecodedChunk, search: decoder.DecodeOptions, closing: *?usize) !?ContextReview {
        if (original.failed_quality) return null;
        const ms: u32 = @intCast(pcm.len / 16);
        const sp = self.model.tokenizer.special;
        const closed = (original.lastBoundary(sp, ms) orelse return null).ms;
        const gap = ms - closed;
        if (closed < 900 or gap < 220 or gap > 2000) return null;
        const cut = @as(usize, closed) * 16;
        if (trailingRelease(pcm, cut) != null or activityCount(pcm[cut..]) == 0) return null;
        const crossing = crossingSyllable(pcm, cut);
        const suffix = EndingWords.parse(original.text, gap, crossing != null) orelse return null;
        if (!try self.displacedEnding(cross, pcm, original, closed, search, suffix)) return null;
        // If the original needed sampling, the shortened encoding is
        // unreliable. Run both untimed checks on the fresh encoding.
        const fallback = original.temperature_used != 0;
        const tokenizer = &self.model.tokenizer;
        const weak = if (suffix.crossing and !fallback) wordEvidence(tokenizer, original.tokens, original.token_probs) else null;
        var review = InteriorReview.init(weak, suffix.count);
        const scope: Continuation = if (review) |*r| .{ .interior = r } else .sentence;
        if (!fallback and !try self.confirmContinuation(cross, ms, original.text, search, scope)) return null;
        self.stats.context_checks += 1;
        var timed = search;
        timed.beam_size = 2;
        const candidate = try self.readAtContext(pcm, timed, search.max_tokens, self.model.hparams.n_audio_ctx);
        var keep = false;
        defer if (!keep) candidate.deinit(self.allocator);
        const minimum: f32 = if (suffix.count == 2) -0.55 else -0.45;
        const score = lexicalScore(candidate.tokens, candidate.token_probs, sp.eot) orelse return null;
        if (candidate.incomplete() or candidate.failed_quality or candidate.no_speech_prob >= search.no_speech_threshold or
            score < minimum) return null;
        const end = candidate.lastBoundary(sp, ms) orelse return null;
        const revised = !suffix.sameSentence(original.text, candidate.text);
        const contested = revised or (review != null and review.?.disputed);
        if (contested) {
            // Do not spend a second round of votes unless the timed
            // reading actually resolves the cut and keeps both edges.
            if (review == null or end.ms < closed + 300 or ms - end.ms > 160 or
                candidate.temperature_used != 0 or !singleCaption(sp, candidate.tokens) or
                decoder.suspicious(candidate.text, ms) or !review.?.accepts(original.text, candidate.text)) return null;
        }
        // Two encoder lengths can choose the same early timestamp on a
        // stop. Only use the acoustic release if both encodings also
        // independently agree on all the words without timestamps.
        const stopped = suffix.crossing and !fallback and end.ms == closed and score >= -0.25 and
            suffix.endsInStop() and crossing.?.release != null;
        const release = if (stopped) crossing.?.release.? else blk: {
            const extended = end.ms >= closed + 300 and ms - end.ms <= 300;
            if (!extended and !(suffix.crossing and end.ms >= closed + 200 and ms - end.ms <= 220)) return null;
            break :blk settledEnding(pcm, end.ms, original.text) orelse return null;
        };
        if (contested) {
            // The original alignment already spans the cut. A disagreement
            // confined to one weak word need not force another decode of
            // the final syllable. Changing that word needs stronger proof.
            const prior = lexicalScore(original.tokens, original.token_probs, sp.eot) orelse return null;
            if (score < prior or score < -0.35) return null;
            review.?.disputed = false;
            if (!try self.confirmContinuation(&self.piece_cross_kv.?, ms, candidate.text, search, scope)) return null;
            const strong = wordEvidence(tokenizer, candidate.tokens, candidate.token_probs) orelse return null;
            const words = SentenceWords.parse(original.text) orelse return null;
            if (review.?.disputed or !words.supportsDisplacedEdit(candidate.text, weak.?, strong, score - prior))
                return .{ .disputed_closing = release };
        } else if ((fallback or stopped) and !try self.confirmContinuation(&self.piece_cross_kv.?, ms, original.text, search, .sentence)) return null;
        closing.* = release;
        keep = true;
        self.stats.context_revisions += 1;
        return .{ .reading = candidate };
    }

    // A timestamp can fall a whole word early. Two untimed readings of
    // the original encoding must agree before we pay for another encoder
    // pass. Never publish the untimed text or change an earlier spelling.
    fn reviewLongTail(self: *Session, cross: *const kv_mod.CrossKVCache, pcm: []const f32, greedy: decoder.DecodedChunk, closed: u32, search: decoder.DecodeOptions) !?ContextReview {
        const ms: u32 = @intCast(pcm.len / 16);
        if (ms > 8000 or closed < 1400 or ms - closed < 550 or ms - closed > 1200 or
            earlySentence(greedy.text, closed, ms) or !connectedTail(pcm, @as(usize, closed) * 16)) return null;
        // A fading last syllable can be confirmed without another encoding.
        if (fadingWordEnd(pcm, @as(usize, closed) * 16) != null) return null;
        const sp = self.model.tokenizer.special;
        const a = self.allocator;
        var vote = search;
        vote.temperature_fallback = false;
        vote.without_timestamps = true;
        self.stats.boundary_checks += 1;
        const first = try self.timedSearch(cross, ms, vote);
        defer first.deinit(a);
        if (first.incomplete() or first.failed_quality or first.no_speech_prob >= search.no_speech_threshold) return null;
        // Sampling fallback can suggest a cut to recheck, never new words.
        const added = greedy.temperature_used == 0 and oneFinalWord(greedy.text, first.text);
        if (!added and !agreesOnEnding(greedy.text, first.text)) return null;
        vote.beam_size = 3;
        self.stats.boundary_checks += 1;
        const second = try self.timedSearch(cross, ms, vote);
        defer second.deinit(a);
        if (second.incomplete() or second.failed_quality or second.no_speech_prob >= search.no_speech_threshold or
            !sameWords(first.text, second.text)) return null;

        self.stats.context_checks += 1;
        var timed = search;
        timed.beam_size = 2;
        const candidate = try self.readAtContext(pcm, timed, search.max_tokens, self.model.hparams.n_audio_ctx);
        var keep = false;
        defer if (!keep) candidate.deinit(a);
        if (candidate.incomplete() or candidate.failed_quality or candidate.no_speech_prob >= search.no_speech_threshold or
            decoder.suspicious(candidate.text, ms) or
            (lexicalScore(candidate.tokens, candidate.token_probs, sp.eot) orelse return null) < -0.45) return null;
        const end = candidate.lastBoundary(sp, ms) orelse return null;
        if (added) {
            if (end.ms < closed + 300 or ms - end.ms > 250) return null;
            if (!sameWords(candidate.text, first.text)) return null;
            keep = true;
            self.stats.context_revisions += 1;
            return .{ .reading = candidate };
        }
        if (!agreesOnEnding(greedy.text, candidate.text)) return null;
        const extended = verifiedTailEnd(pcm, closed, end.ms) orelse return null;
        return .{ .closing = extended };
    }

    // A verified extension fixes the closing time, but the early cut
    // excluded this sentence from the usual full-context word check.
    // Reconsider only a single weak interior word. Both new readings
    // must agree on the split, and the verified ending stays in place.
    fn reviewSplit(self: *Session, pcm: []const f32, original: decoder.DecodedChunk, search: decoder.DecodeOptions, release: usize) !?decoder.DecodedChunk {
        const ms: u32 = @intCast(pcm.len / 16);
        const sp = self.model.tokenizer.special;
        const released: u32 = @intCast(release / 16);
        const score = lexicalScore(original.tokens, original.token_probs, sp.eot) orelse return null;
        const words = SentenceWords.parse(original.text) orelse return null;
        if (!words.needsContext(ms, released, score)) return null;
        const weak = wordEvidence(&self.model.tokenizer, original.tokens, original.token_probs) orelse return null;
        const index = words.splitIndex(weak) orelse return null;
        const end = original.lastBoundary(sp, ms) orelse return null;
        if (end.ms >= released or !singleCaption(sp, original.tokens)) return null;

        self.stats.context_checks += 1;
        const candidate = try self.readAtContext(pcm, search, search.max_tokens, self.model.hparams.n_audio_ctx);
        var keep = false;
        defer if (!keep) candidate.deinit(self.allocator);
        if (candidate.incomplete() or candidate.failed_quality or candidate.no_speech_prob >= search.no_speech_threshold or
            decoder.suspicious(candidate.text, ms) or !singleCaption(sp, candidate.tokens)) return null;
        const closing = candidate.lastBoundary(sp, ms) orelse return null;
        if (closing.ms < end.ms or closing.ms > released + 120) return null;
        const improved = lexicalScore(candidate.tokens, candidate.token_probs, sp.eot) orelse return null;
        const evidence = wordEvidence(&self.model.tokenizer, candidate.tokens, candidate.token_probs) orelse return null;
        if (improved < score + 0.06 or improved < -0.35 or evidence.lowest < weak.lowest + 0.05 or
            evidence.count != words.len + 1 or !words.supportsSplit(candidate.text, index)) return null;

        var verify = search;
        verify.beam_size = 3;
        verify.temperature_fallback = false;
        verify.without_timestamps = true;
        const vote = try self.timedSearch(&self.piece_cross_kv.?, ms, verify);
        defer vote.deinit(self.allocator);
        if (vote.incomplete() or vote.failed_quality or vote.no_speech_prob >= search.no_speech_threshold or
            !sameWords(candidate.text, vote.text) or
            (lexicalScore(vote.tokens, vote.token_probs, sp.eot) orelse return null) < -0.35) return null;
        keep = true;
        self.stats.context_revisions += 1;
        return candidate;
    }

    // Some brief sentences remain uncertain after a wider search on
    // the trimmed encoder output. Re-encode the same PCM at full context.
    // A wider untimed search votes on the words, never the boundaries.
    fn reviewContext(self: *Session, cross: *const kv_mod.CrossKVCache, pcm: []const f32, greedy: decoder.DecodedChunk, search: decoder.DecodeOptions) !?ContextReview {
        const h = self.model.hparams;
        const ms: u32 = @intCast(pcm.len / 16);
        const sp = self.model.tokenizer.special;
        const end = greedy.lastBoundary(sp, ms);
        const score = lexicalScore(greedy.tokens, greedy.token_probs, sp.eot) orelse return null;
        const words = SentenceWords.parse(greedy.text) orelse return null;
        const closed = if (end) |b| b.ms else ms;
        // A fallback can suggest a loop but cannot authorize a rewrite.
        // Keep longer continuations on their existing verification path.
        const fallback = greedy.temperature_used != 0 or greedy.failed_quality;
        if (fallback and (end == null or ms - closed > 300)) {
            if (greedy.failed_quality) return null;
            return self.reviewLongTail(cross, pcm, greedy, closed, search);
        }
        const compressed = try self.compressedText(cross, pcm, greedy, &words, closed, search);
        if (fallback and compressed == null) return null;
        if (compressed == null and (end == null or !words.needsContext(ms, closed, score)))
            return self.reviewLongTail(cross, pcm, greedy, closed, search);

        const a = self.allocator;
        if (compressed) |target| {
            if (target.len == greedy.text.len) {
                // Ordinary continuations have their own cheaper check.
                // Retry at full context only after a whole-sentence loop.
                var plain = search;
                plain.without_timestamps = true;
                plain.temperature_fallback = false;
                self.stats.boundary_checks += 1;
                const probe = try self.timedSearch(cross, ms, plain);
                defer probe.deinit(a);
                if (!probe.stopped_on_loop or !loopsSentence(&words, probe.text)) return null;
            }
        }
        self.stats.context_checks += 1;
        var timed = search;
        timed.beam_size = 2;
        const candidate = try self.readAtContext(pcm, timed, search.max_tokens, h.n_audio_ctx);
        var keep = false;
        defer if (!keep) candidate.deinit(a);
        if (candidate.incomplete() or candidate.failed_quality or candidate.no_speech_prob >= search.no_speech_threshold or
            decoder.suspicious(candidate.text, ms)) return null;
        const second = candidate.lastBoundary(sp, ms) orelse return null;
        // A pause between real copies can add silence to this window.
        // Only relax the limit after a compressed copy when the tail
        // has no sustained sound and the next attack is outside it.
        if (ms - second.ms > 300) {
            if (compressed == null or compressed.?.len == greedy.text.len) return null;
            const cut = @as(usize, second.ms) * 16;
            if (!quietClauseTail(pcm, cut) and !(words.len == 6 and steadyBackground(pcm, cut, .clause))) return null;
        }
        const improved = lexicalScore(candidate.tokens, candidate.token_probs, sp.eot) orelse return null;
        if (compressed) |target| {
            if (improved < -0.45 or !sameWords(target, candidate.text)) return null;
            if (fallback and (improved < score + 0.05 or ms - second.ms > 300 or !compatibleEnd(end, second))) return null;
            if (target.len == greedy.text.len) {
                if (second.ms < closed + 180) return null;
            }
        } else if (!compatibleEnd(end, second) or
            sameWordsSeparatedBy(greedy.text, candidate.text, delimiters ++ "-") or
            !words.supportsContext(candidate.text, improved - score)) return null;

        var verify = search;
        verify.temperature_fallback = false;
        verify.beam_size = 3;
        verify.without_timestamps = true;
        const vote = try self.timedSearch(&self.piece_cross_kv.?, ms, verify);
        defer vote.deinit(a);
        if (vote.incomplete() or vote.failed_quality or !sameWords(vote.text, candidate.text)) return null;
        if (compressed != null and (vote.no_speech_prob >= search.no_speech_threshold or
            (lexicalScore(vote.tokens, vote.token_probs, sp.eot) orelse return null) < -0.45)) return null;
        keep = true;
        self.stats.context_revisions += 1;
        return .{ .reading = candidate };
    }

    // Check the original alignment before authorizing a shorter
    // reading or a later end for the same words.
    fn compressedText(self: *Session, cross: *const kv_mod.CrossKVCache, pcm: []const f32, original: decoder.DecodedChunk, parsed: *const SentenceWords, end: u32, search: decoder.DecodeOptions) !?[]const u8 {
        const ms: u32 = @intCast(pcm.len / 16);
        if (ms > 8000 or end < 1000 or ms - end > 800) return null;
        const cut = @as(usize, end) * 16;
        const fallback = original.temperature_used != 0 or original.failed_quality;
        const clause = if (fallback) exactClause(original.text, parsed, end) orelse return null else crowdedClause(original.text, parsed, end);
        if (clause == null) {
            const last = parsed.words[parsed.len - 1];
            // The existing early-boundary retry already expands fast
            // sentences. Avoid a redundant encoding and warning.
            if (ms - end < 350 or last.len < 6 or !plainWord(last) or earlySentence(original.text, end, ms) or
                trailingRelease(pcm, cut) != null or continuedWordEnd(pcm, cut) == null) return null;
        } else if (clause.?.exact) {
            // A loop can fill the pause after a clause. Never discard
            // a later attack on the strength of the text alone.
            if (ms - end > 80 and !steadyBackground(pcm, cut, .clause)) return null;
        } else if (clause.?.width == 3) {
            // A short repeat is common in real speech. Only review two
            // adjoining captions with a quiet tail and an aligned copy.
            if (!steadyBackground(pcm, cut, .clause)) return null;
        } else if (ms - end > 80 and endingExtent(pcm, cut, .verify) == null and
            finalConsonant(pcm, cut) == null and continuedWordEnd(pcm, cut) == null) return null;

        const a = self.allocator;
        const started = monotonicNs();
        defer self.t_align_ns += monotonicNs() -| started;
        const ranges = try splitTimestampSubSegments(a, self.model.tokenizer.special, original.tokens, 0, end);
        defer a.free(ranges);
        const split = clause != null and !clause.?.exact and clause.?.width == 3;
        if (split) {
            if (ranges.len != 2 or ranges[0].end_ms != ranges[1].start_ms) return null;
        } else if (ranges.len != 1) return null;
        if (ranges[0].start_ms > 100) return null;
        const alignment = try self.alignment.compute(a, self.model, cross, original.tokens, original.token_probs, ranges, 0, end, original.language, search.task, search.n_threads);
        defer {
            for (alignment) |w| w.deinit(a);
            a.free(alignment);
        }
        if (alignment.len != parsed.len) return null;
        for (alignment, parsed.words[0..parsed.len]) |w, token| {
            if (!sameWords(w.text, token)) return null;
        }
        if (split and (alignment[2].end_ms > ranges[0].end_ms or alignment[3].start_ms < ranges[1].start_ms)) return null;
        if (clause) |copy| return if (compressedCopy(alignment, copy)) copy.first else null;
        const last = alignment[alignment.len - 1];
        if (last.approximate or last.end_ms <= last.start_ms or last.end_ms - last.start_ms > 120) return null;
        return original.text;
    }

    // An early timestamp can split a final syllable. Extending the
    // caption also consumes the rest of this window, so require two
    // complete readings to agree independently on its last words.
    fn confirmContinuation(self: *Session, cross: *const kv_mod.CrossKVCache, ms: u32, text: []const u8, search: decoder.DecodeOptions, scope: Continuation) !bool {
        var verify = search;
        verify.without_timestamps = true;
        verify.temperature_fallback = false;
        for ([_]usize{ if (scope == .ending) 1 else 2, 3 }) |width| {
            verify.beam_size = width;
            self.stats.boundary_checks += 1;
            const vote = try self.timedSearch(cross, ms, verify);
            defer vote.deinit(self.allocator);
            if (vote.incomplete() or vote.failed_quality or vote.no_speech_prob >= search.no_speech_threshold) return false;
            const matches = switch (scope) {
                .sentence => sameWords(text, vote.text),
                .interior => |review| review.accepts(text, vote.text),
                .ending => agreesOnEnding(text, vote.text),
            };
            if (!matches) return false;
        }
        return true;
    }

    // A closing timestamp can fall inside the next phrase. Keep it
    // in context if a wider search preserves the preceding words and
    // transcribes an extension across the observed onset.
    fn reviewRestart(self: *Session, cross: *const kv_mod.CrossKVCache, pcm: []const f32, original: decoder.DecodedChunk, search: decoder.DecodeOptions) !?decoder.DecodedChunk {
        const ms: u32 = @intCast(pcm.len / 16);
        const sp = self.model.tokenizer.special;
        const boundary = original.lastBoundary(sp, ms) orelse return null;
        const onset = phraseOnset(pcm, @as(usize, boundary.ms) * 16) orelse return null;
        var verify = search;
        verify.beam_size = 3;
        verify.temperature_fallback = false;
        self.stats.boundary_checks += 1;
        const vote = try self.timedSearch(cross, ms, verify);
        var keep = false;
        defer if (!keep) vote.deinit(self.allocator);
        if (vote.incomplete() or vote.failed_quality or vote.no_speech_prob >= search.no_speech_threshold or
            decoder.suspicious(vote.text, ms)) return null;
        const end = vote.lastBoundary(sp, ms) orelse return null;
        if (end.ms < onset / 16 + 750 or ms - end.ms > 900 or
            !continuesPhrase(original.text, vote.text)) return null;
        const score = lexicalScore(vote.tokens, vote.token_probs, sp.eot) orelse return null;
        if (score < -0.45) return null;
        keep = true;
        self.stats.resumed_phrases += 1;
        return vote;
    }

    fn decodeRegion(self: *Session, pcm_16k: []const f32, base: usize) !void {
        const entered = monotonicNs();
        defer self.t_region_ns += monotonicNs() -| entered;
        const allocator = self.allocator;
        const model = self.model;
        const opts = self.opts;
        const h = model.hparams;
        if (opts.use_vad and h.n_audio_ctx >= 1000 and vad_mod.singleCarrier(pcm_16k)) return;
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
        var retry = false;
        var sample_retry = false;
        const RetryCommand = enum { none, uncertain, empty };
        var check_command: RetryCommand = .none;
        var disputed_command = false;
        // A failed joint search may cause a split. Its children still belong
        // to the same rhythmic phrase, including the closing instruction.
        var joint_end: usize = 0;
        var detached_tail: ?usize = null;
        var opening_count: usize = 0;
        var retain_timestamps = false;
        var expand_tail = false;
        var resumed_tail: ?usize = null;
        var cursor = bounds.start_sample;
        var limit = bounds.end_sample;
        while (cursor < bounds.end_sample) {
            // A disputed short opening can also collapse the first word of
            // the remaining phrase. Decode that suffix once at full context.
            const expanded = retry or (expand_tail and cursor == detached_tail);
            if (expanded and !retry) self.recovery.detached_tail_expansions += 1;
            const alternative_command = check_command != .none;
            const empty_retry = check_command == .empty;
            // Only the immediately retried command inherits its competing
            // vote. A later span starts with independent evidence.
            const prior_disagreement = disputed_command;
            disputed_command = false;
            check_command = .none;
            var joint_region = cursor < joint_end;
            if (cursor == detached_tail) self.prev_tokens.clearRetainingCapacity();
            const encode_before = self.t_enc_ns;
            const decode_before = self.t_dec_ns + self.t_retry_ns;
            const pass_start = if (expanded) monotonicNs() else 0;
            defer if (expanded) {
                self.expanded_passes += 1;
                self.recovery.expanded_encode_ms += @as(f64, @floatFromInt(self.t_enc_ns - encode_before)) / 1e6;
                self.recovery.expanded_decode_ms += @as(f64, @floatFromInt(self.t_dec_ns + self.t_retry_ns - decode_before)) / 1e6;
                self.expanded_ns += monotonicNs() -| pass_start;
            };
            const keep_timing = retry and retain_timestamps;
            retain_timestamps = false;
            retry = false;
            var span = vad_mod.SpeechSpan{ .start_sample = cursor, .end_sample = limit };
            cursor = limit;
            limit = bounds.end_sample;
            if (opts.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
            const raw = pcm_16k[span.start_sample - base .. span.end_sample - base];
            const end = speechEnd(raw, span.start_sample > base and segments.items.len != 0);
            const chunk_pcm = raw[0..end];
            span.end_sample = span.start_sample + chunk_pcm.len;
            if (chunk_pcm.len < 400) continue;
            const chunk_dur_ms: u32 = @intCast((chunk_pcm.len * 1000) / 16_000);

            var scratch: [18400]f32 = undefined;
            const deterministic = h.n_audio_ctx >= 1000 and opts.temperature == 0 and self.draft == null and opts.best_of == 1;
            // Keep the search that recovered the closing phrase for
            // its remainder. Command anchoring here can make the end
            // of an already transcribed word sound like a new command.
            const beam_size: usize = if (span.start_sample == resumed_tail) 3 else opts.beam_size;
            resumed_tail = null;
            const automatic = deterministic and opts.temperature_fallback and beam_size == 1;
            var pulses: [8]PulseFrames = undefined;
            const envelope = if (deterministic) measurePulses(raw, &pulses) else null;
            const command = if (deterministic) commandAudio(chunk_pcm) else chunk_pcm;
            const short = command.len <= 16800;
            const anchored = automatic and !alternative_command and short;
            const input = if (empty_retry) chunk_pcm else if (anchored) anchorCommand(command, &scratch) else if (alternative_command) command else chunk_pcm;
            const enc_ctx = encoderContext(h, input.len, opts.dynamic_audio_ctx and !expanded);

            // Compute exact 400-pt Log-Mel spectrogram ONLY for needed `enc_ctx * 2` frames (skips wasted 30s FFTs!)
            const tm0 = monotonicNs();
            self.features.advance(span.start_sample - origin);
            origin = span.start_sample;
            self.stats.decoded_samples += input.len;
            if (expanded or alternative_command) self.stats.retry_count +|= 1;
            const mel = if (anchored or alternative_command or model.mel_ranges.len == 0) try model.logMel(allocator, input, enc_ctx * 2, opts.n_threads) else try mel_mod.computeCached(allocator, input, model.mel_filters, model.mel_ranges, enc_ctx * 2, opts.n_threads, &self.features);
            self.t_mel_ns += monotonicNs() -| tm0;
            defer mel.deinit(allocator);

            const rhythm = if (envelope) |r| refineOpening(r, pulses[0..r.count], mel) else null;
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
            var cross_kv = &self.shared_cross_kv.?;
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
                .beam_size = if (expanded) 1 else beam_size,
                .best_of = if (expanded) 1 else opts.best_of,
                .seed = opts.seed,
                .window_offset = span.start_sample,
                .max_tokens = opts.max_tokens,
                .cancelled = opts.cancelled,
                .patience = if (expanded) 1 else opts.patience,
                .repetition_penalty = opts.repetition_penalty,
                .temperature = if (expanded) 0 else opts.temperature,
                .temperature_fallback = if (expanded) sample_retry else opts.temperature_fallback,
                .compression_ratio_threshold = opts.compression_ratio_threshold,
                .logprob_threshold = opts.logprob_threshold,
                .no_speech_threshold = opts.no_speech_threshold,
                .without_timestamps = opts.without_timestamps,
                // Retry without prior hypotheses. The caller's prompt still
                // describes the first command when we expand its audio context.
                .prompt_tokens = if ((self.first_decode and (!expanded or (short and opts.prompt != null))) or
                    (!expanded and opts.condition_on_previous_text)) self.prev_tokens.items else &.{},
                .hotwords = if (self.hw_trie) |*t| t else null,
                .draft_model = self.draft,
                .draft_cross_kv = if (self.shared_draft_cross_kv) |*dckv| dckv else null,
                .n_threads = opts.n_threads,
            };

            // An isolated short command or a regular list has little language
            // context. Sampling after a weak greedy score can invent a continuation.
            // Use deterministic searches, keeping the original beam budget
            // when the caller explicitly requested greedy decoding.

            var search = dec_opts;
            if (alternative_command) search.beam_size = if (empty_retry) 2 else @min(opts.recovery_beam, 3);
            const list_size = if (automatic and !opts.diarize) repeatedList(raw) else 0;
            if (rhythm == null and automatic and (pairedEnding(raw) or list_size != 0)) {
                // A regular prefix with two matching final phrases can
                // acquire a third copy under greedy timestamp decoding.
                joint_region = true;
                joint_end = span.end_sample;
                search.beam_size = @min(2, @max(1, opts.recovery_beam));
                self.recovery.joint_searches += 1;
                self.recovery.joint_beam_size = @max(self.recovery.joint_beam_size, search.beam_size);
            }
            if (rhythm != null and rhythm.?.count >= 3) {
                joint_region = true;
                joint_end = span.end_sample;
                self.recovery.joint_searches += 1;
                if (automatic) search.beam_size = @min(if (rhythm.?.count == 4 or envelope.?.count == 4) @as(usize, 3) else 2, @max(1, opts.recovery_beam)) else if (expanded) {
                    // On a repeated phrase, preserve the caller's search width.
                    // A timestamp-free candidate avoids replaying a closing
                    // clause at two successive timestamp boundaries.
                    search.beam_size = beam_size;
                    search.without_timestamps = true;
                }
                if (automatic and expanded and !keep_timing and rhythm.?.count == 4 and rhythm.?.tail >= 4 * 10400 and search.beam_size == 3) search.without_timestamps = true;
                self.recovery.joint_beam_size = @max(self.recovery.joint_beam_size, search.beam_size);
            }
            if (joint_region or (!expanded and h.n_audio_ctx >= 1000 and chunk_dur_ms <= 1050 and opts.temperature == 0 and beam_size == 1 and opts.best_of == 1)) {
                search.temperature_fallback = false;
            }
            if (expanded) self.recovery.expanded_beam_size = @max(self.recovery.expanded_beam_size, search.beam_size);
            // A spelling hint can boost a common word fragment without
            // ever producing the requested name. Establish the unhinted
            // sentence first so unrelated words retain ordinary recovery.
            const spellings = automatic and opts.allow_expansion and opts.recovery_beam > 1 and
                !joint_region and !opts.diarize and !model.tokenizer.special.is_multilingual and
                rhythm == null and opts.prompt == null and !search.without_timestamps and
                search.hotwords != null and nameList(opts.hotwords);
            // A short suffix left by a closing timestamp is not a new
            // standalone command. Don't reintroduce bias on that fragment.
            if (spellings and (!short or (span.start_sample > base and segments.items.len != 0))) search.hotwords = null;
            var decoded = try self.timedSearch(cross_kv, if (anchored) @intCast(input.len / 16) else chunk_dur_ms, search);
            defer decoded.deinit(allocator);
            // A sequence of distinct beats followed by one short phrase
            // cannot support two complete copies of the list. Recheck using
            // the same acoustic features, never delete a repeated instruction.
            if (rhythm != null and search.beam_size > 1 and (openingMismatch(rhythm, raw.len, decoded.text) or listReplay(decoded.text, rhythm.?.count, (raw.len - rhythm.?.tail) / 16))) {
                search.beam_size -= 1;
                self.recovery.joint_searches += 1;
                const alternative = try self.timedSearch(cross_kv, chunk_dur_ms, search);
                if (!alternative.incomplete() and alternative.text.len != 0 and !openingMismatch(rhythm, raw.len, alternative.text) and (!repeatedOpening(decoded.text) or repeatedOpening(alternative.text)) and !listReplay(alternative.text, rhythm.?.count, (raw.len - rhythm.?.tail) / 16)) {
                    decoded.deinit(allocator);
                    decoded = alternative;
                } else alternative.deinit(allocator);
            }
            // A timestamp-free pass may have skipped an entire pulse. Compare
            // the timestamp-constrained candidate on the same encoder output.
            // Never override an explicit request to suppress timestamps.
            if (expanded and rhythm != null and !opts.without_timestamps and search.without_timestamps and
                openingMismatch(rhythm, raw.len, decoded.text))
            {
                search.without_timestamps = false;
                search.beam_size = if (automatic) @min(3, opts.recovery_beam) else beam_size;
                self.recovery.joint_searches += 1;
                const candidate = try self.timedSearch(cross_kv, chunk_dur_ms, search);
                if (!candidate.incomplete() and repeatedOpening(candidate.text) and !openingMismatch(rhythm, raw.len, candidate.text)) {
                    decoded.deinit(allocator);
                    decoded = candidate;
                } else candidate.deinit(allocator);
            }
            // When timestamp decoding fails the compression limit on a long
            // run, try one pass without timestamp tokens on the same audio.
            // Only accept a shorter, complete run with the same word and
            // unchanged instruction. Keep excess copies for DTW verification.
            if (expanded and automatic and opts.recovery_beam >= 2 and !search.without_timestamps and
                decoded.failed_quality and decoded.compression_ratio > opts.compression_ratio_threshold and
                rhythm != null and rhythm.?.count >= 4)
            {
                const run = repeatEdges(decoded.text);
                if (run.first > rhythm.?.count and run.n > run.first) {
                    var other = search;
                    other.beam_size = 2;
                    other.without_timestamps = true;
                    self.recovery.joint_searches += 1;
                    const candidate = try self.timedSearch(cross_kv, chunk_dur_ms, other);
                    const alt = repeatEdges(candidate.text);
                    if (!candidate.incomplete() and !candidate.failed_quality and
                        alt.first >= rhythm.?.count and alt.first < run.first and
                        sameFirst(decoded.text, candidate.text) and
                        sameWords(afterRun(decoded.text, run.first), afterRun(candidate.text, alt.first)))
                    {
                        decoded.deinit(allocator);
                        decoded = candidate;
                        search = other;
                    } else candidate.deinit(allocator);
                }
            }
            // When one short island yields a complete word in a loop,
            // require a second search to independently agree on that word.
            // Compare independent searches on the same encoder output. A
            // second search may narrow an explicit beam but never widen it.
            var disagreement = false;
            var missing_closing = false;
            var weak_baseline = false;
            var margin: ?f32 = null;
            if (automatic and !expanded and !short and !joint_region and rhythm == null and
                opts.allow_expansion and opts.recovery_beam >= 3 and self.windows.preserve_faint and
                opts.prompt == null and dec_opts.hotwords == null and search.prompt_tokens.len == 0 and
                !search.without_timestamps and enc_ctx < h.n_audio_ctx and h.n_audio_ctx <= 1500 and
                h.n_audio_state <= 512 and h.n_text_state <= 512 and h.n_audio_layer <= 6 and
                h.n_text_layer <= 6 and fricativePair(input))
            {
                if (try self.reviewPair(input, decoded, search)) |candidate| {
                    self.recovery.search_disagreements += 1;
                    disagreement = true;
                    decoded.deinit(allocator);
                    decoded = candidate;
                    cross_kv = &self.piece_cross_kv.?;
                    search.beam_size = 3;
                    search.temperature_fallback = false;
                    joint_region = true;
                    joint_end = span.end_sample;
                }
            }
            const first_run = repeatEdges(decoded.text);
            if (short or first_run.first >= 2 or rhythm != null or joint_region) self.stats.observe(decoded, model.tokenizer.special.eot, search.beam_size, span.startMs(), @intCast(input.len / 16));
            if (rhythm) |r| {
                if (r.count >= 3 and self.stats.opening_end_ms == null) {
                    self.stats.opening_end_ms = span.startMs() +| @as(u32, @intCast(r.tail / 16));
                    for (decoded.tokens, decoded.token_probs) |token, prob| {
                        if (token < model.tokenizer.special.eot) {
                            if (std.math.isFinite(prob)) self.stats.opening_probability = prob;
                            break;
                        }
                    }
                }
            }
            const echo = deterministic and short and first_run.first >= 2 and
                (first_run.first == first_run.n or (first_run.n == first_run.first + 1 and decoded.avg_logprob < -0.7)) and activityCount(command) == 1;
            var corroborated = false;
            const compare_opening = if (rhythm) |r| r.count >= 3 and first_run.first >= 2 and first_run.n > first_run.first else false;
            const width = if (automatic) opts.recovery_beam else beam_size;
            if (((!expanded and (echo or compare_opening)) or (deterministic and short and first_run.n == 1)) and width > 1) {
                var compare = search;
                compare.temperature_fallback = false;
                // A hint can inflate agreement on the wrong homophone.
                // Use an unboosted vote when estimating uncertainty.
                if (short) compare.hotwords = null;
                compare.beam_size = if (search.beam_size > 1) 1 else @min(2, width);
                self.recovery.command_retries += 1;
                const candidate = try self.timedSearch(cross_kv, if (anchored) @intCast(input.len / 16) else chunk_dur_ms, compare);
                self.stats.observe(candidate, model.tokenizer.special.eot, compare.beam_size, span.startMs(), @intCast(input.len / 16));
                const alt = repeatEdges(candidate.text);
                const valid = !candidate.incomplete() and alt.n != 0;
                // An incomplete candidate has no usable score or wording,
                // but it can still expose a run that lost its entire suffix.
                missing_closing = candidate.incomplete() and lostClosing(first_run, alt);
                disagreement = valid and !sameWords(decoded.text, candidate.text);
                if (valid and std.math.isFinite(candidate.avg_logprob) and std.math.isFinite(decoded.avg_logprob))
                    margin = @abs(candidate.avg_logprob - decoded.avg_logprob);
                if (disagreement) self.recovery.search_disagreements += 1;
                if (short and valid and search.hotwords != null and alt.n == 1) {
                    // Compare lexical evidence. Timestamp and EOS probabilities
                    // are particularly variable on isolated words.
                    for (candidate.tokens, candidate.token_probs) |token, prob| {
                        if (token >= model.tokenizer.special.eot) continue;
                        weak_baseline = prob < 0.55;
                        break;
                    }
                }
                if (valid and ((echo and alt.n == 1 and sameFirst(decoded.text, candidate.text)) or
                    (compare_opening and first_run.first != rhythm.?.count and alt.first == rhythm.?.count and
                        alt.n > alt.first and sameWords(afterRun(candidate.text, alt.first), afterRun(decoded.text, first_run.first)) and sameFirst(decoded.text, candidate.text))))
                {
                    // A completed one-word vote can corroborate a loop
                    // before the loop-specific retry below sees it. Preserve
                    // this evidence even if the chosen spelling ends in an
                    // ellipsis. Confidence warnings still report the dispute.
                    corroborated = anchored and !expanded and decoded.stopped_on_loop and
                        chunk_dur_ms < 1000 and first_run.n >= 3 and first_run.first == first_run.n and
                        echo and alt.n == 1;
                    decoded.deinit(allocator);
                    decoded = candidate;
                } else candidate.deinit(allocator);
            }
            if (anchored and !expanded and opts.recovery_beam >= 2 and decoded.stopped_on_loop and chunk_dur_ms < 1000) {
                const run = repeatEdges(decoded.text);
                if (run.n >= 3 and run.first == run.n) {
                    search.beam_size = 2;
                    self.recovery.joint_searches += 1;
                    self.recovery.joint_beam_size = @max(2, self.recovery.joint_beam_size);
                    const candidate = try self.timedSearch(cross_kv, @intCast(input.len / 16), search);
                    var tokens = std.mem.tokenizeAny(u8, decoded.text, " \r\n\t.,!?:;");
                    const word = std.mem.trim(u8, candidate.text, " \r\n\t.,!?:;");
                    if (!candidate.incomplete() and word.len > 0 and std.ascii.eqlIgnoreCase(tokens.next() orelse "", word)) {
                        decoded.deinit(allocator);
                        decoded = candidate;
                        corroborated = true;
                    } else candidate.deinit(allocator);
                }
            }
            if (anchored and !expanded and !alternative_command and !corroborated and opts.recovery_beam > 1 and (uncertainCommand(decoded.text) or (repeatEdges(decoded.text).n == 1 and decoded.avg_logprob < -0.8))) {
                self.recovery.command_retries += 1;
                check_command = .uncertain;
                disputed_command = prior_disagreement or disagreement;
                cursor = span.start_sample;
                limit = span.end_sample;
                continue;
            }
            const pieces_allowed = automatic and opts.allow_expansion and opts.dynamic_audio_ctx and
                !opts.diarize and !model.tokenizer.special.is_multilingual and opts.prompt == null and
                search.hotwords == null and search.prompt_tokens.len == 0 and !short and detached_tail == null;
            if (pieces_allowed and width >= 2 and rhythm != null and rhythm.?.count >= 4 and
                rhythm.?.count == envelope.?.count and !decoded.incomplete() and !decoded.failed_quality and
                raw.len - rhythm.?.tail <= 24000 and decoded.temperature_used == 0)
            {
                const count = rhythm.?.count;
                // A single weak token cannot overturn two agreeing whole
                // readings. On expansion require an actual change of count
                // between contexts before reconsidering the run's spelling.
                const contested = if (expanded) opening_count != count else disagreement or missing_closing;
                if (uncertainRun(decoded, count, model.tokenizer.special.eot, contested)) |word| {
                    if (try self.openingEvidence(raw, pulses[0..count], search, word)) |tokens| {
                        var compare = search;
                        compare.opening_tokens = tokens;
                        compare.temperature_fallback = false;
                        self.recovery.joint_searches += 1;
                        const alternative = try self.timedSearch(cross_kv, chunk_dur_ms, compare);
                        self.stats.observe(alternative, model.tokenizer.special.eot, compare.beam_size, span.startMs(), chunk_dur_ms);
                        const other = repeatEdges(alternative.text);
                        const cue = model.tokenizer.tokenBytes(tokens[0]);
                        if (!alternative.incomplete() and !alternative.failed_quality and other.first == count and
                            sameFirst(cue, alternative.text) and sameWords(afterRun(decoded.text, count), afterRun(alternative.text, count)))
                        {
                            if (!disagreement) self.recovery.search_disagreements += 1;
                            disagreement = true;
                            margin = null;
                            decoded.deinit(allocator);
                            decoded = alternative;
                        } else alternative.deinit(allocator);
                    }
                }
            }
            const small_context_model = h.n_audio_ctx <= 1500 and h.n_audio_state <= 512 and h.n_text_state <= 512 and
                h.n_audio_layer <= 6 and h.n_text_layer <= 6;
            const can_expand_context = small_context_model and dec_opts.hotwords == null and
                opts.dynamic_audio_ctx and enc_ctx < h.n_audio_ctx;
            var quiet_clause_tail = false;
            var confirmed_closing: ?usize = null;
            // A complete greedy reading can still contain low-probability
            // words. Reuse the encoder output only on unprompted sentences
            // and leave short replies, rhythmic commands and caller-selected
            // search schedules alone.
            if (automatic and width >= 3 and opts.allow_expansion and !short and !expanded and !joint_region and
                !opts.diarize and !model.tokenizer.special.is_multilingual and rhythm == null and
                opts.prompt == null and search.hotwords == null and search.prompt_tokens.len == 0 and
                search.beam_size == 1 and !search.without_timestamps and
                !decoded.incomplete() and decoded.no_speech_prob < opts.no_speech_threshold and
                chunk_dur_ms <= 15000 and first_run.n >= 2 and first_run.n <= 32)
            {
                const sentence = if (first_run.n >= 6 and !decoded.failed_quality and decoded.temperature_used == 0)
                    try self.reviewSentence(cross_kv, chunk_dur_ms, decoded, search, dec_opts.hotwords == null)
                else
                    null;
                if (sentence) |candidate| {
                    self.recovery.search_disagreements += 1;
                    disagreement = true;
                    margin = null;
                    decoded.deinit(allocator);
                    decoded = candidate;
                    search.beam_size = 3;
                    search.temperature_fallback = false;
                } else if (can_expand_context) {
                    const normal = if (first_run.n >= 6) try self.reviewContext(cross_kv, input, decoded, search) else null;
                    const reviewed = normal orelse try self.reviewDisplaced(cross_kv, input, decoded, search, &confirmed_closing);
                    if (reviewed) |review| switch (review) {
                        .closing => |sample| confirmed_closing = sample,
                        .disputed_closing => |sample| {
                            confirmed_closing = sample;
                            self.recovery.search_disagreements += 1;
                            disagreement = true;
                            margin = null;
                        },
                        .reading => |candidate| {
                            if (candidate.lastBoundary(model.tokenizer.special, chunk_dur_ms)) |b| {
                                quiet_clause_tail = chunk_dur_ms - b.ms > 300;
                            }
                            self.recovery.search_disagreements += 1;
                            disagreement = true;
                            margin = null;
                            decoded.deinit(allocator);
                            decoded = candidate;
                            // Ending verification and DTW must see the same
                            // encoder output as the accepted reading.
                            cross_kv = &self.piece_cross_kv.?;
                            search.beam_size = 2;
                            search.temperature_fallback = false;
                        },
                    };
                }
            }
            if (spellings and !short and !expanded and !decoded.incomplete() and !decoded.failed_quality and decoded.temperature_used == 0 and
                decoded.no_speech_prob < opts.no_speech_threshold)
            {
                if (try self.reviewNames(cross_kv, chunk_dur_ms, decoded, dec_opts)) |candidate| {
                    self.stats.spelling_revisions += 1;
                    self.recovery.search_disagreements += 1;
                    disagreement = true;
                    margin = null;
                    decoded.deinit(allocator);
                    decoded = candidate;
                    // Verify the ending independently without bias. A
                    // spelling change can still leave a clipped final word.
                    search.beam_size = 1;
                    search.temperature_fallback = false;
                }
            }
            // Failed timestamp searches sometimes repeat the start of
            // a sentence after its last word. Require two complete
            // timestamp-free searches to agree before replacing one.
            const check_failure = deterministic and opts.temperature_fallback and width >= 2 and
                opts.allow_expansion and !joint_region and !opts.diarize and !model.tokenizer.special.is_multilingual and
                opts.prompt == null and search.hotwords == null and search.prompt_tokens.len == 0 and
                !search.without_timestamps and decoded.failed_quality and !decoded.incomplete() and
                decoded.no_speech_prob < opts.no_speech_threshold and chunk_dur_ms <= 8000;
            const replay_candidate = check_failure and !short and !expanded and first_run.n >= 6 and
                decoded.lastBoundary(model.tokenizer.special, chunk_dur_ms) == null;
            // A failed full-context greedy retry would reject an entire
            // recording, even for a disputed first word in a short reply.
            // Keep the last word fixed and require agreement between a
            // timestamp-free greedy pass and a complete timed beam.
            const reply_candidate = check_failure and expanded and beam_size > 1 and
                search.beam_size == 1 and chunk_dur_ms <= 2000 and first_run.n == 2 and
                first_run.first == 1 and decoded.lastBoundary(model.tokenizer.special, chunk_dur_ms) != null;
            if (replay_candidate or reply_candidate) {
                var other = search;
                other.temperature_fallback = false;
                other.without_timestamps = true;
                other.beam_size = 1;
                other.patience = 1;
                self.stats.quality_checks += 1;
                const plain = try self.timedSearch(cross_kv, chunk_dur_ms, other);
                defer plain.deinit(allocator);
                if (!plain.incomplete() and !plain.failed_quality and !decoder.suspicious(plain.text, chunk_dur_ms) and
                    (if (reply_candidate) sameReplyEnding(decoded.text, plain.text) else replayedStart(decoded.text, plain.text)))
                {
                    other.beam_size = 2;
                    other.without_timestamps = !reply_candidate;
                    if (expanded) self.recovery.expanded_beam_size = @max(self.recovery.expanded_beam_size, other.beam_size);
                    self.stats.quality_checks += 1;
                    const confirmed = try self.timedSearch(cross_kv, chunk_dur_ms, other);
                    if (!confirmed.incomplete() and !confirmed.failed_quality and sameWords(plain.text, confirmed.text) and
                        (!reply_candidate or confirmed.lastBoundary(model.tokenizer.special, chunk_dur_ms) != null))
                    {
                        self.stats.confirmed_recoveries += 1;
                        if (!disagreement) self.recovery.search_disagreements += 1;
                        disagreement = true;
                        margin = null;
                        decoded.deinit(allocator);
                        decoded = confirmed;
                        search = other;
                    } else confirmed.deinit(allocator);
                }
            }
            if (self.first_decode and opts.prompt != null and search.prompt_tokens.len != 0 and
                automatic and width >= 3 and search.beam_size == 1 and opts.allow_expansion and
                !short and !expanded and !joint_region and rhythm == null and !opts.diarize and
                !model.tokenizer.special.is_multilingual and !search.without_timestamps and search.hotwords == null and
                chunk_dur_ms >= 1800 and chunk_dur_ms <= 15000 and !decoded.incomplete() and
                decoded.no_speech_prob < opts.no_speech_threshold and std.mem.trim(u8, decoded.text, " \r\n\t").len == 0)
            {
                if (try self.recoverPrompted(cross_kv, chunk_dur_ms, &search)) |candidate| {
                    self.recovery.search_disagreements += 1;
                    disagreement = true;
                    margin = null;
                    decoded.deinit(allocator);
                    decoded = candidate;
                }
            }
            const can_verify_ending = automatic and width >= 3 and opts.allow_expansion and
                !short and !joint_region and !opts.diarize and !model.tokenizer.special.is_multilingual and
                opts.prompt == null and dec_opts.hotwords == null and search.prompt_tokens.len == 0 and
                search.beam_size == 1 and !search.without_timestamps and rhythm == null and
                !decoded.incomplete() and !decoded.failed_quality and decoded.temperature_used == 0 and
                decoded.no_speech_prob < opts.no_speech_threshold;
            const review_boundary = can_verify_ending and !expanded;
            var resumed = false;
            if (confirmed_closing == null and review_boundary and first_run.n >= 6 and detached_tail == null) {
                if (try self.reviewRestart(cross_kv, chunk_pcm, decoded, search)) |candidate| {
                    resumed = true;
                    self.recovery.search_disagreements += 1;
                    disagreement = true;
                    margin = null;
                    decoded.deinit(allocator);
                    decoded = candidate;
                    search.beam_size = 3;
                    search.temperature_fallback = false;
                }
            }
            const closing = decoded.lastBoundary(model.tokenizer.special, chunk_dur_ms);
            // A fluent short sentence ending well before the audio does can
            // strand part of that same sentence in the next decoder window.
            const early = if (closing) |b| earlySentence(decoded.text, b.ms, chunk_dur_ms) else false;
            const supported = if (rhythm) |r| supportedRun(decoded.text, r.count, (raw.len - r.tail) / 16) else false;
            const runs = repeatEdges(decoded.text);
            // If a distinct beat is already followed by a full instruction,
            // an extra copy of the opening can be checked by word alignment
            // below. A new search can instead lose the word change entirely.
            const align_excess = if (rhythm) |r| envelope.?.count > r.count and
                runs.first == r.count + 1 and runs.n >= runs.first + 3 and
                chunk_dur_ms <= 6500 and !decoded.incomplete() and !decoded.failed_quality and
                supportedRun(decoded.text, runs.first, (raw.len - r.tail) / 16) else false;
            const replay = if (rhythm) |r| (r.count >= 3 and runs.first >= 2 and ((!supported and !align_excess) or repeatedIntrusion(decoded.text, r.count) or (runs.n > r.count + 1 and runs.last >= 2))) or
                (r.count == 2 and runs.first > 3 and runs.n > runs.first) or listReplay(decoded.text, r.count, (raw.len - r.tail) / 16) else false;
            const phrase_replay = deterministic and chunk_dur_ms <= 4000 and repeatedPhrase(decoded.text) > activityCount(command);
            // An isolated short attack with several long, low-confidence
            // tokens often receives two mutually inconsistent names.
            const crowded_command = deterministic and short and (command.len > 12800 or (runs.n >= 3 and runs.first >= 2)) and runs.n >= 2 and
                std.mem.trim(u8, decoded.text, " \t\r\n").len >= 13 and activityCount(command) == 1 and decoded.avg_logprob < -0.75;
            const broken = if (rhythm) |r| pieces_allowed and !expanded and enc_ctx < h.n_audio_ctx and
                r.count == envelope.?.count and brokenOpening(r, raw.len, decoded.text, decoded.avg_logprob) else false;
            const implausible = broken or crowded_command or phrase_replay or replay or (!supported and (early or decoder.suspicious(decoded.text, chunk_dur_ms))) or
                (!opts.use_vad and decoded.failed_quality and chunk_dur_ms < 8000);
            // Short, uncertain decodes can alternate between fragments
            // without triggering the exact token-loop or compression gates.
            // At a high word rate give them one full-context decode. Avoid
            // retrying a verified rhythm or a user-selected search schedule.
            const fragmented = automatic and !short and !joint_region and enc_ctx < h.n_audio_ctx and
                chunk_dur_ms < 8000 and runs.n >= 6 and runs.n * 1000 > 4 * chunk_dur_ms;
            const exhausted = decoded.failed_quality and (fragmented or beam_size > 1 or decoded.compression_ratio > opts.compression_ratio_threshold);
            if (opts.allow_expansion and !expanded and h.n_audio_ctx >= 1000 and (implausible or exhausted or (decoded.stopped_on_loop and chunk_dur_ms < 10000))) {
                retain_timestamps = broken;
                opening_count = runs.first;
                if (early) self.recovery.early_boundary_retries += 1 else if (implausible) self.recovery.implausible_text_retries += 1 else if (exhausted) self.recovery.quality_retries += 1 else self.recovery.loop_retries += 1;
                // On very short, collapsed text the first full-context greedy
                // answer can still be incomplete. Allow the bounded schedule.
                sample_retry = !joint_region and rhythm == null and opts.temperature_fallback and chunk_dur_ms < 4000 and decoder.collapsedWord(decoded.text, chunk_dur_ms);
                if (sample_retry) self.recovery.expanded_sampling_schedules += 1;
                retry = true;
                disputed_command = short and (prior_disagreement or disagreement);
                cursor = span.start_sample;
                limit = span.end_sample;
                continue;
            }
            // The detector found this voice below its adaptive noise floor.
            // Never publish a fragment or a weak spelling from this pass.
            const reply = self.windows.reply == .decoding;
            if (reply and !supportedReply(decoded, model.tokenizer.special.eot, runs.n, opts.no_speech_threshold)) {
                self.stats.discard(.empty, span.start_sample, chunk_pcm.len);
                return;
            }
            // Two very different counts can mean a lost first word in
            // the instruction, even if the retry fits the opening pulses.
            var disputed = if (rhythm) |r| runs.n == runs.first + 2 and
                ((opening_count < 2 and runs.first == r.count + 1) or
                    (opening_count >= 2 * r.count and runs.first == r.count)) else false;
            // An earlier loop can trigger a split even after the full
            // recording yielded exactly one word per beat. Check the
            // closing words independently before losing that intact run.
            if (disputed and expanded and pieces_allowed and width > 1 and !decoded.incomplete() and
                !decoded.failed_quality and runs.first == rhythm.?.count and runs.first >= 3 and
                runs.first == envelope.?.count and raw.len - envelope.?.tail <= 24000)
            {
                const tail = raw[envelope.?.tail -| 1440..];
                const reading = try self.readPiece(tail, search, 16);
                defer reading.deinit(allocator);
                if (!reading.incomplete() and !reading.failed_quality and
                    sameWords(reading.text, afterRun(decoded.text, runs.first))) disputed = false;
            }
            // When the expanded search misses a copy before a distinct
            // final beat, keep its decoded prefix. Retrying short fragments
            // alone can change their spelling. Leave three beats with the
            // instruction so the retry still has a regular opening.
            var keep_opening: ?usize = null;
            if (automatic and width > 1 and expanded and detached_tail == null and !decoded.incomplete() and
                rhythm != null and rhythm.?.count >= 5 and envelope.?.count > rhythm.?.count and
                runs.first + 1 == rhythm.?.count and runs.n > runs.first and
                raw.len - envelope.?.tail <= 24000)
            {
                keep_opening = wordPrefixEnd(&model.tokenizer, decoded.tokens, rhythm.?.count - 3);
            }
            // When the joint searches disagree with the audio, decode the
            // two sides of the measured pause once, without synthesizing
            // words. Keep their sample coordinates on the recording clock.
            if (keep_opening == null and expanded and detached_tail == null and rhythm != null and rhythm.?.count >= 3 and
                (disputed or (runs.first >= 2 and runs.first + 1 == rhythm.?.count and runs.n > runs.first) or
                    (rhythm.?.count >= 5 and decoded.incomplete() and runs.first >= 2)) and
                raw.len - envelope.?.tail <= 24000)
            {
                cursor = span.start_sample;
                // Keep the first group short to avoid the token loop limit.
                // Preserve three repeats before a change when possible.
                const r = rhythm.?;
                const split = if (envelope.?.count > r.count and r.count >= 5)
                    pulses[r.count - 3].start * 160
                else if (r.count >= 4 and !(disputed and opening_count < 2))
                    r.last_pair
                else
                    r.tail;
                limit = cursor + split - 1440;
                if (width == 1 or runs.first != r.count) {
                    self.recovery.count_disagreements += 1;
                    self.low_confidence_windows += 1;
                    self.stats.warn(&self.last_warning, span.startMs(), span.endMs());
                }
                detached_tail = limit;
                expand_tail = r.count == 4 and runs.first < r.count;
                sample_retry = false;
                continue;
            }
            if ((expanded or h.n_audio_ctx < 1000) and !decoded.incomplete() and exhausted) {
                if (!check_failure or !expanded or closing == null) return error.LowQualityTranscript;
                if (runs.n == 1) {
                    // Timestamp scores can dominate an isolated reply. Keep
                    // the original word, times and quality warning only when
                    // an unprompted lexical search passes the same thresholds.
                    if (chunk_dur_ms > 2000 or decoded.compression_ratio > opts.compression_ratio_threshold or
                        !plainWord(std.mem.trim(u8, decoded.text, delimiters))) return error.LowQualityTranscript;
                    var other = search;
                    other.temperature_fallback = false;
                    other.without_timestamps = true;
                    self.stats.quality_checks += 1;
                    const plain = try self.timedSearch(cross_kv, chunk_dur_ms, other);
                    defer plain.deinit(allocator);
                    if (plain.incomplete() or plain.failed_quality or !sameWords(decoded.text, plain.text)) return error.LowQualityTranscript;
                } else if (!automatic or !small_context_model or !opts.dynamic_audio_ctx or
                    opts.compression_ratio_threshold < (TranscribeOptions{}).compression_ratio_threshold or
                    !try self.confirmClauses(chunk_pcm, decoded, search))
                {
                    return error.LowQualityTranscript;
                }
                self.stats.confirmed_recoveries += 1;
            }
            var advanced = false;
            var published = decoded.tokens.len;
            if (keep_opening) |cut| {
                span.end_sample = span.start_sample + pulses[rhythm.?.count - 3].start * 160 - 1440;
                cursor = span.end_sample;
                detached_tail = cursor;
                advanced = true;
                published = cut;
                self.recovery.command_retries += 1;
            }
            // A preceding number series can bias the next speaker's
            // instruction toward another number. Retain the decoded
            // prefix and retry only the disputed speaker's own audio.
            if (detached_tail == null and opts.diarize and opts.diarize_opts.num_speakers != 1 and
                deterministic and !decoded.incomplete())
            {
                var pair: PairedBeats = .{};
                if (groupedBeats(raw, true, &pair) and numericCarry(decoded.text, pair.count)) {
                    if (numericPrefixEnd(model, decoded.tokens, pair.count)) |cut| {
                        if (try diarize_mod.registerChange(allocator, raw, pair.start)) {
                            span.end_sample = span.start_sample + pair.start;
                            cursor = span.end_sample;
                            detached_tail = cursor;
                            advanced = true;
                            published = cut;
                            self.recovery.command_retries += 1;
                        }
                    }
                }
            }
            var release_end: ?usize = null;
            var continued_ending = false;
            var verified_ending = false;
            // Nothing follows a single closing timestamp on a multilingual model.
            // Decoding the leftover audio again repeats the sentence. English-only
            // models can close early, so the checks below verify their endings.
            const whole = model.tokenizer.special.is_multilingual and decoded.closedWindow(model.tokenizer.special);
            if (if (whole) null else closing) |boundary| {
                const consumed = @as(usize, boundary.ms) * 16;
                if (!advanced and !supported and !(joint_region and !decoded.incomplete()) and (!short or decoded.incomplete() or h.n_audio_ctx < 1000) and
                    consumed >= 400 and consumed + 400 <= chunk_pcm.len)
                {
                    if (!decoded.incomplete() and h.n_audio_ctx >= 1000)
                        release_end = if (quiet_clause_tail) consumed else trailingRelease(chunk_pcm, consumed);
                    if (confirmed_closing) |sample| {
                        release_end = sample;
                        continued_ending = true;
                    }
                    // Whisper can round the closing time down while still
                    // emitting the entire sentence. Check the ending against
                    // a timestamp-free reading of the same encoder output.
                    if (release_end == null and deterministic and opts.temperature_fallback and width > 1 and opts.allow_expansion and
                        !expanded and !short and !joint_region and !opts.diarize and
                        !model.tokenizer.special.is_multilingual and opts.prompt == null and
                        search.hotwords == null and !decoded.incomplete() and !decoded.failed_quality and
                        decoded.temperature_used == 0 and runs.n >= 3 and runs.last == 1)
                    {
                        const continuous = endingExtent(chunk_pcm, consumed, .verify);
                        if (continuous orelse finalConsonant(chunk_pcm, consumed)) |end_sample| {
                            var verify = search;
                            verify.beam_size = 1;
                            verify.patience = 1;
                            verify.temperature_fallback = false;
                            verify.without_timestamps = true;
                            self.stats.ending_checks += 1;
                            const other = try self.timedSearch(cross_kv, chunk_dur_ms, verify);
                            defer other.deinit(allocator);
                            if (!other.incomplete() and !other.failed_quality and
                                agreesOnEnding(decoded.text, other.text))
                            {
                                release_end = end_sample;
                                verified_ending = true;
                                self.stats.confirmed_endings += 1;
                            }
                        }
                    }
                    if (release_end == null and can_verify_ending and search.beam_size == 1 and runs.n >= 3 and runs.last == 1) {
                        const continued = if (expanded) null else continuedWordEnd(chunk_pcm, consumed) orelse sibilantEnd(chunk_pcm, consumed, decoded.text);
                        const release = continued orelse fadingWordEnd(chunk_pcm, consumed) orelse
                            if (!expanded and runs.n >= 4 and steadyBackground(chunk_pcm, consumed, .ending)) consumed else null;
                        if (release) |end_sample| {
                            if (try self.confirmContinuation(cross_kv, chunk_dur_ms, decoded.text, search, .ending)) {
                                release_end = end_sample;
                                continued_ending = true;
                            }
                        }
                    }
                    if (release_end == null) {
                        span.end_sample = span.start_sample + consumed;
                        cursor = span.end_sample;
                        if (resumed) resumed_tail = cursor;
                        advanced = true;
                        published = boundary.tokens;
                    }
                }
            }
            if (continued_ending) self.stats.continued_endings += 1;
            if (review_boundary and can_expand_context and !resumed and confirmed_closing == null and
                (verified_ending or continued_ending) and runs.n >= 6 and runs.n <= 12 and chunk_dur_ms <= 5000)
            {
                if (try self.reviewSplit(chunk_pcm, decoded, search, release_end.?)) |candidate| {
                    self.recovery.search_disagreements += 1;
                    disagreement = true;
                    margin = null;
                    decoded.deinit(allocator);
                    decoded = candidate;
                    published = decoded.tokens.len;
                    cross_kv = &self.piece_cross_kv.?;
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
            const trimmed = std.mem.trim(u8, decoded.text, " \t\r\n");
            if (trimmed.len == 0) {
                // An isolated attack can yield only timestamps when anchored.
                // Try the original audio once with a second beam, within budget.
                if (!alternative_command and !expanded and automatic and opts.recovery_beam > 1 and self.windows.recovered_short and command.len < 8000) {
                    check_command = .empty;
                    self.recovery.command_retries += 1;
                    cursor = span.start_sample;
                    limit = span.end_sample;
                }
                continue;
            }
            const count_error = if (rhythm) |r| r.count >= 3 and (runs.first != r.count or runs.n <= r.count) else phrase_replay;
            if (count_error) self.recovery.count_disagreements += 1;
            // A capped greedy search cannot give an independent vote on
            // repeated openings. Keep these visible to confidence consumers.
            const split_unverified = runs.first >= 3 and margin == null and (expanded or (joint_region and span.end_sample < joint_end));
            const unverified = (compare_opening or joint_region and runs.first >= 2) and width == 1;
            var acoustic_warning = reply or weak_baseline;
            var weak = reply or empty_retry or prior_disagreement or weak_baseline or disagreement or count_error or unverified or decoded.failed_quality or (short and (decoded.avg_logprob < -0.8 or decoder.suspicious(decoded.text, chunk_dur_ms))) or openingMismatch(rhythm, raw.len, decoded.text);
            const prompted = self.first_decode and opts.prompt != null;
            self.first_decode = false;

            var changed_history = false;
            var history = accepted;

            // Split Whisper's emitted `<|ts_start|> ... <|ts_end|>` pairs into crisp sentence-level sub-segments!
            const sub_ranges = try splitTimestampSubSegments(allocator, model.tokenizer.special, accepted, span.startMs(), span.endMs());
            defer allocator.free(sub_ranges);
            if (release_end) |sample| {
                // Keep the last syllable inside the caption and DTW window.
                if (sub_ranges.len != 0) {
                    const last = &sub_ranges[sub_ranges.len - 1];
                    last.end_ms = @max(last.end_ms, @min(span.endMs(), span.startMs() +| @as(u32, @intCast(sample / 16))));
                }
            }
            // Timestamp tokens can dominate the score of a single word.
            // Use the same text-token evidence reported by the segment.
            const repeated_attack = compare_opening or (joint_region and runs.first >= 2);
            if (sub_ranges.len > 0 and (repeated_attack or (short and runs.n == 1))) {
                // Measure the attack separately. The posterior of repeated
                // words is strongly influenced by the preceding tokens.
                const begin = sub_ranges[0].tok_start;
                // A matched count alone cannot establish word identity.
                // Require a second search to agree on the whole phrase.
                const verified = repeated_attack and supported and margin != null and !disagreement and !count_error and !decoded.failed_quality;
                const attack_floor: f32 = if (verified) 0.45 else if (repeated_attack) 0.65 else 0.55;
                if (begin < decoded.token_probs.len and decoded.token_probs[begin] < attack_floor) {
                    weak = true;
                    acoustic_warning = true;
                }
            }
            if (short and sub_ranges.len == 1 and runs.n == 1) {
                const range = sub_ranges[0];
                const score = segmentScore(decoded.token_probs[range.tok_start..range.tok_end]);
                // Very short tokens have little context to resolve near
                // homophones. A longer name needs stronger negative evidence.
                // A hint changes the selected token's posterior. Do not
                // let it suppress the warning on a marginal retry.
                const floor = if (expanded) @max(commandThreshold(command.len), if (search.hotwords != null) @as(f32, -0.55) else -0.25) else commandThreshold(command.len);
                const insufficient = score < floor;
                acoustic_warning = acoustic_warning or insufficient;
                weak = weak or insufficient;
            } else if (short and runs.first == runs.n and runs.n > 1) {
                weak = true;
            }
            if (acoustic_warning) self.recovery.uncertain_commands += 1;
            const capped = unverified or (width == 1 and deterministic and short and runs.n == 1);
            if (capped) self.stats.capped_searches +|= 1;
            // Only report a context conflict when a single-word result
            // disagrees with the final word of an explicit short cue.
            const conflict = if (opts.prompt) |hint| prompted and short and runs.n == 1 and search.prompt_tokens.len != 0 and
                !endsWithCue(hint, trimmed) else false;
            weak = weak or conflict or split_unverified;
            var flags: u16 = 0;
            if (empty_retry or split_unverified) flags |= Warning.retry;
            if (acoustic_warning) flags |= Warning.acoustic;
            if (prior_disagreement or disagreement) flags |= Warning.disagreement;
            if (count_error or openingMismatch(rhythm, raw.len, decoded.text) or (short and runs.first == runs.n and runs.n > 1)) flags |= Warning.rhythm;
            if (unverified) flags |= Warning.capped;
            if (conflict) flags |= Warning.context;
            if (decoded.failed_quality or (weak and flags == 0)) flags |= Warning.quality;
            if (weak) {
                self.low_confidence_windows += 1;
                self.stats.warn(&self.last_warning, span.startMs(), span.endMs());
            }

            if (opts.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
            // Optional exact Cross-Attention DTW word-level timestamps across the chunk!
            var chunk_words: []align_mod.WordTiming = &.{};
            const edges = repeatEdges(trimmed);
            const excess_pair = rhythm != null and rhythm.?.count == 2 and edges.first == 3 and edges.n >= 6;
            const replayed_list = if (rhythm) |r| listReplay(trimmed, r.count, (raw.len - r.tail) / 16) else false;
            const third_copy = list_size != 0 and edges.n == list_size * 3 / 2;
            const isolated_copies = deterministic and edges.n >= 2 and edges.first == edges.n and edges.n <= 12 and
                ((command.len <= 13600 and activityCount(command) == 1) or (joint_region and span.end_sample < joint_end and activityCount(command) >= 2));
            const check_repeats = isolated_copies or third_copy or replayed_list or (chunk_dur_ms <= 6500 and (edges.any() or excess_pair));
            if ((opts.word_timestamps or opts.diarize or check_repeats) and decoded.tokens.len > 0) {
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
            var warned_window = weak;
            for (sub_ranges, 0..) |sr, sr_idx| {
                // A rejected caption leaves its words owned by chunk_words.
                // Advance past them so later captions still receive their alignments.
                while (word_cursor < chunk_words.len and chunk_words[word_cursor].segment_index < sr_idx) word_cursor += 1;
                const sub_raw = try model.tokenizer.decode(allocator, decoded.tokens[sr.tok_start..sr.tok_end]);
                defer allocator.free(sub_raw);
                const sub_trim = std.mem.trim(u8, sub_raw, " \t\r\n");
                if (sub_trim.len == 0) continue;
                // A final multi-word caption compressed into a silent tail
                // has no independent acoustic support. Keep brief real speech.
                const lo = @min(chunk_pcm.len, @as(usize, sr.start_ms -| span.startMs()) * 16);
                const hi = @min(chunk_pcm.len, @as(usize, sr.end_ms -| span.startMs()) * 16);
                const audio = chunk_pcm[lo..@max(lo, hi)];
                // A timestamp can also move that caption to a new decoder
                // window. Compare with the preceding second in this region
                // so a dying consonant cannot become its own loudest frame.
                if (segments.items.len != 0 and sr_idx + 1 == sub_ranges.len and sr.end_ms -| sr.start_ms <= 320 and
                    std.mem.indexOfScalar(u8, sub_trim, ' ') != null)
                {
                    const onset = span.start_sample - base + lo;
                    const context = pcm_16k[onset -| 16000 .. onset + audio.len];
                    if (!supportedTail(context, audio)) {
                        history = accepted[0..sr.tok_start];
                        continue;
                    }
                }
                if (segments.items.len != 0 and sr_idx == 0 and sub_ranges.len == 1) {
                    const prev = &segments.items[segments.items.len - 1];
                    if (prev.end_ms == sr.start_ms and isDecayingEcho(prev.text, sub_trim, audio)) {
                        prev.end_ms = sr.end_ms;
                        if (prev.words.len != 0) prev.words[prev.words.len - 1].end_ms = sr.end_ms;
                        changed_history = true;
                        continue;
                    }
                }
                if (self.segment_count == 0 and segments.items.len == 0) {
                    self.detected_lang = decoded.language;
                    self.detected_lang_prob = decoded.language_prob;
                }

                var seg_text = try allocator.dupe(u8, sub_trim);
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
                if (check_repeats) {
                    if (isolated_copies and sub_ranges.len == 1 and seg_words.len == edges.n) {
                        const attacks = activityCount(command);
                        if (attacks > 0 and attacks < edges.n) {
                            var skip: [12]bool = @splat(false);
                            @memset(skip[attacks..edges.n], true);
                            const last_ms = seg_words[edges.n - 1].end_ms;
                            try removeAligned(allocator, &seg_text, &seg_words, skip[0..edges.n], edges.n - attacks);
                            seg_words[attacks - 1].end_ms = last_ms;
                        }
                    } else if (third_copy and sub_ranges.len == 1) {
                        try trimListEcho(allocator, list_size, &seg_text, &seg_words);
                    } else if (replayed_list and sub_ranges.len == 1) {
                        try trimAlignedReplay(allocator, &seg_text, &seg_words);
                    } else if (rhythm != null and (rhythm.?.count >= 3 or excess_pair) and sub_ranges.len == 1) {
                        const tail_ms = span.startMs() +| @as(u32, @intCast(envelope.?.tail / 16));
                        const count = alignedOpeningCount(rhythm.?.count, envelope.?.count, tail_ms, seg_text, seg_words);
                        try reconcileRhythm(allocator, count, tail_ms, &seg_text, &seg_words);
                    } else try reconcileRepeats(allocator, audio, &seg_text, &seg_words);
                }
                if (segments.items.len != 0) {
                    const prev = &segments.items[segments.items.len - 1];
                    if (try trimCompressedEcho(allocator, prev, seg_text, sr.start_ms, sr.end_ms)) changed_history = true;
                }
                var segment_end = sr.end_ms;
                if (sub_ranges.len == 1 and list_size != 0 and list_size == seg_words.len and !advanced) {
                    if (fitListIslands(chunk_pcm, seg_words, span.startMs(), sr.start_ms)) |last| segment_end = @max(segment_end, last);
                }
                const edited = !std.mem.eql(u8, seg_text, sub_trim);
                // A weak word in one retained caption does not implicate its
                // neighbors. Existing window-wide warnings already cover it.
                const lexical = !short and !edited and h.n_audio_ctx >= 1000 and
                    !model.tokenizer.special.is_multilingual and
                    weakWording(
                        &model.tokenizer,
                        accepted[sr.tok_start..sr.tok_end],
                        decoded.token_probs[sr.tok_start..sr.tok_end],
                        continued_ending and sr_idx + 1 == sub_ranges.len,
                    );
                if (lexical and !weak) {
                    if (!warned_window) self.low_confidence_windows += 1;
                    warned_window = true;
                    self.stats.warn(&self.last_warning, sr.start_ms, segment_end);
                }
                // A detached opening and its suffix form one search. Keep
                // the original conditioning until the suffix is decoded,
                // even when compressed repeats were dropped from display.
                const joint_prefix = isolated_copies and joint_region and span.end_sample < joint_end;
                changed_history = changed_history or (edited and !joint_prefix);
                if (!opts.word_timestamps and !opts.diarize and seg_words.len != 0) {
                    for (seg_words) |w| w.deinit(allocator);
                    allocator.free(seg_words);
                    seg_words = &.{};
                }
                try segments.append(allocator, .{
                    .id = @intCast(segments.items.len),
                    .start_ms = sr.start_ms,
                    .end_ms = segment_end,
                    .text = seg_text,
                    .warning_flags = if (lexical) flags | Warning.lexical else flags,
                    .candidate_margin = margin,
                    .confidence_available = !edited,
                    .avg_logprob = segmentScore(decoded.token_probs[sr.tok_start..sr.tok_end]),
                    .no_speech_prob = decoded.no_speech_prob,
                    .compression_ratio = decoder.compressionRatio(allocator, seg_text),
                    .words = seg_words,
                });
            }
            // Carry forward only the accepted prefix of a reliable window.
            if (opts.condition_on_previous_text) {
                if (changed_history or decoded.discardHistory()) {
                    self.prev_tokens.clearRetainingCapacity();
                } else {
                    for (history) |tid| {
                        if (tid < model.tokenizer.special.eot) try self.prev_tokens.append(allocator, tid);
                    }
                    if (self.prev_tokens.items.len > 224) {
                        const drop = self.prev_tokens.items.len - 224;
                        std.mem.copyForwards(u32, self.prev_tokens.items[0..224], self.prev_tokens.items[drop..]);
                        self.prev_tokens.items.len = 224;
                    }
                }
            }
        }
        try self.check();
        if (opts.diarize and segments.items.len > 0) {
            const start = monotonicNs();
            var config = opts.diarize_opts;
            config.n_threads = opts.n_threads;
            try splitTurns(allocator, pcm_16k, &segments, config, opts.word_timestamps, &self.speakers, @intCast(base / 16));
            const prior = self.visible_speakers.items.len;
            try self.visible_speakers.resize(allocator, self.speakers.sums.items.len);
            @memset(self.visible_speakers.items[prior..], false);
            for (segments.items) |seg| {
                if (seg.speaker) |id| self.visible_speakers.items[id] = true else self.unlabeled_segment_ms += seg.end_ms -| seg.start_ms;
            }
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
        self.stats.active_frames = self.windows.active_frames;
        self.stats.faint_frames = self.windows.faint_frames;
        self.stats.copied_bytes = self.windows.copied_bytes;
        self.stats.peak_pcm_bytes = self.windows.peak_pcm_bytes;
        self.stats.relocated_pcm_bytes = self.windows.relocated_pcm_bytes;
        self.stats.score_copy_bytes = self.windows.score_copy_bytes;
        self.stats.flag_copy_bytes = self.windows.flag_copy_bytes;
        self.stats.recovered_short = self.windows.recovered_short;
        self.stats.activity_without_text = self.segment_count == 0 and self.windows.active_frames >= 3;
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
                .expanded_ms = @as(f64, @floatFromInt(self.expanded_ns)) / 1e6,
                .expanded_passes = self.expanded_passes,
                .expanded_beam_size = self.recovery.expanded_beam_size,
                .command_retries = self.recovery.command_retries,
                .search_disagreements = self.recovery.search_disagreements,
                .count_disagreements = self.recovery.count_disagreements,
                .uncertain_commands = self.recovery.uncertain_commands,
                .joint_searches = self.recovery.joint_searches,
                .joint_beam_size = self.recovery.joint_beam_size,
                .expanded_encode_ms = self.recovery.expanded_encode_ms,
                .expanded_decode_ms = self.recovery.expanded_decode_ms,
                .early_boundary_retries = self.recovery.early_boundary_retries,
                .implausible_text_retries = self.recovery.implausible_text_retries,
                .quality_retries = self.recovery.quality_retries,
                .loop_retries = self.recovery.loop_retries,
                .detached_tail_expansions = self.recovery.detached_tail_expansions,
                .expanded_sampling_schedules = self.recovery.expanded_sampling_schedules,

                .windows = self.stats,
                .low_confidence_windows = self.low_confidence_windows,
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
            .speaker_stats = if (opts.diarize) .{
                .requested = opts.diarize_opts.num_speakers,
                .usable_windows = self.speakers.usable_windows,
                .ambiguous_windows = self.speakers.ambiguous_windows,
                .clusters = self.speakers.sums.items.len,
                .assigned = std.mem.countScalar(bool, self.visible_speakers.items, true),
                .unlabeled_segment_ms = self.unlabeled_segment_ms,
            } else null,
            .segment_count = self.segment_count,
        };
    }
};

const CrossingSyllable = struct {
    // Only a distinct release after a closure supplies its own end.
    release: ?usize,
};

// A partial last syllable can straddle the cut even on a longer
// sentence. Require sound on both sides and reject a new voiced onset.
// A stop can have a short closure followed by a weak, noisy release.
fn crossingSyllable(pcm: []const f32, cut: usize) ?CrossingSyllable {
    const frame = 160;
    if (cut < 16000 or cut >= pcm.len or pcm.len - cut < 22 * frame or pcm.len - cut > 60 * frame) return null;
    const peak = peakEnergy(pcm[cut - 16000 .. cut]);
    if (peak < frame * 0.003 * 0.003) return null;
    const gate = peak * 0.04 * 0.04;
    if (peakEnergy(pcm[cut - 5 * frame .. cut]) < peak * 0.01 or
        peakEnergy(pcm[cut .. cut + 5 * frame]) < peak * 0.01) return null;

    var quiet: usize = 0;
    var floor = peak;
    var burst: usize = 0;
    var rising: usize = 0;
    var last = cut;
    var i = cut - 3 * frame;
    while (i + frame <= pcm.len) : (i += frame) {
        const block = pcm[i..][0..frame];
        const energy = frameEnergy(block);
        if (energy < gate) {
            // A softer answer may never cross the preceding voice's gate.
            if (quiet >= 5 and energy > @max(frame * 0.001 * 0.001, floor * 25)) {
                rising += 1;
                if (rising >= 3) return null;
            } else rising = 0;
            floor = @min(floor, energy);
            quiet += 1;
            continue;
        }
        if (energy > peak * 3) return null;
        if (quiet >= 5 or burst != 0) {
            const crossings = zeroCrossings(block);
            if (burst == 0) {
                if (quiet > 10 or i < cut + 7 * frame or crossings < 24) return null;
            } else if (quiet >= 3) return null;
            if (energy > peak * 0.16 * 0.16 or burst >= 8) return null;
            // Allow the short initial transient and a DC decay. A
            // sustained low-frequency oscillation could be a new vowel.
            if (burst >= 3 and crossings > 2 and crossings < 16) return null;
            burst += 1;
            last = i + frame;
        }
        floor = peak;
        rising = 0;
        quiet = 0;
    }
    if (burst != 0 and quiet < 4) return null;
    if (i < pcm.len and frameEnergy(pcm[i..]) >= gate) return null;
    return .{ .release = if (burst >= 2 and last >= cut + 20 * frame) last else null };
}

const Continuation = union(enum) {
    ending,
    sentence,
    interior: *InteriorReview,
};

// Keep the disputed position fixed across all five readings. The last
// three words must agree, including the one that straddles the cut.
const InteriorReview = struct {
    index: usize,
    count: usize,
    disputed: bool = false,

    fn init(evidence: ?WordEvidence, count: usize) ?InteriorReview {
        const e = evidence orelse return null;
        if (count < 6 or count != e.count or e.weakest < 2 or e.weakest >= count - 3 or
            !(e.lowest < 0.5 and e.second >= e.lowest + 0.05)) return null;
        return .{ .index = e.weakest, .count = count };
    }

    fn accepts(self: *InteriorReview, text: []const u8, vote: []const u8) bool {
        if (sameWords(text, vote)) return true;
        const a = SentenceWords.parse(text) orelse return false;
        const b = SentenceWords.parse(vote) orelse return false;
        if (a.len != self.count or b.len != self.count) return false;
        for (a.words[0..a.len], b.words[0..b.len], 0..) |x, y, i| {
            if (i != self.index) {
                if (!std.ascii.eqlIgnoreCase(x, y)) return false;
            } else if (!plainWord(x) or !plainWord(y)) return false;
        }
        self.disputed = true;
        return true;
    }
};

const EndingWords = struct {
    count: usize,
    last: []const u8,
    prev: []const u8,
    pair: bool,
    crossing: bool,

    fn sameSentence(self: EndingWords, original: []const u8, candidate: []const u8) bool {
        // A fresh reading can close quoted speech before a reporting
        // clause. Keep apostrophes and hyphens significant.
        return if (self.crossing)
            sameWordsSeparatedBy(original, candidate, delimiters ++ "\"")
        else
            sameWords(original, candidate);
    }

    fn endsInStop(self: EndingWords) bool {
        return switch (std.ascii.toLower(self.last[self.last.len - 1])) {
            'p', 't', 'k', 'b', 'd', 'g' => true,
            else => false,
        };
    }

    fn parse(text: []const u8, gap: u32, continuous: bool) ?EndingWords {
        var prev: []const u8 = "";
        var last: []const u8 = "";
        var n: usize = 0;
        var it = std.mem.tokenizeAny(u8, text, delimiters);
        while (it.next()) |word| {
            if (std.ascii.eqlIgnoreCase(word, last)) return null;
            for (word) |c| if (std.ascii.isDigit(c)) return null;
            prev = last;
            last = word;
            n += 1;
        }
        if (n < 2 or n > 32 or !plainWord(last) or repeatedPhrase(text) != 0) return null;
        const pair = gap > 1000;
        const crossing = continuous and gap <= 600 and n >= 4 and n <= 24;
        if (pair) {
            if (n < 6 or !plainWord(prev) or prev.len < 4 or last.len < 4 or prev.len + last.len < 12) return null;
        } else if (!crossing and (gap < 400 or n > 8 or (last.len < 3 and n > 2))) return null;
        return .{ .count = n, .last = last, .prev = prev, .pair = pair, .crossing = crossing };
    }

    fn supports(self: EndingWords, alignment: []const align_mod.WordTiming, closed: u32, end: u32) bool {
        if (self.count < 2 or alignment.len != self.count or end < closed) return false;
        const a = alignment[alignment.len - 2];
        const b = alignment[alignment.len - 1];
        if (a.approximate or b.approximate or a.start_ms >= a.end_ms or a.end_ms > b.start_ms or
            b.start_ms >= b.end_ms or b.end_ms > end or !sameWords(a.text, self.prev) or !sameWords(b.text, self.last)) return false;
        if (end == closed) {
            if (self.pair) return closed - a.start_ms <= 120;
            if (self.crossing) return closed - b.start_ms <= @min(240, self.last.len * 40);
            return closed - b.start_ms <= @max(80, @min(200, self.last.len * 25));
        }
        if (self.crossing and end - b.end_ms <= 160 and b.end_ms >= closed +| 200 and
            b.start_ms +| 160 >= closed and b.end_ms - b.start_ms >= 220) return true;
        if (end - b.end_ms > 300 or b.end_ms < closed +| 300) return false;
        if (!self.pair) return b.start_ms +| 100 >= closed and b.end_ms - b.start_ms >= 160;
        return a.start_ms >= closed and a.end_ms - a.start_ms >= 100 and b.end_ms - b.start_ms >= 100 and
            b.end_ms - a.start_ms >= 500;
    }
};

// A fresh timestamp can still cut through the release. Inspect up
// to 100 ms of decay and require a stable floor for the rest. Reject
// any renewed speech after a pause, even inside that short interval.
fn settledEnding(pcm: []const f32, end: u32, text: []const u8) ?usize {
    const cut = @as(usize, end) * 16;
    if (cut > pcm.len) return null;
    if (end == pcm.len / 16 or finalFrication(pcm, cut, text)) return pcm.len;
    if (trailingRelease(pcm, cut)) |release| return release;
    if (cut < 16000 or pcm.len - cut > 4800) return null;
    const peak = peakEnergy(pcm[cut - 16000 .. cut]);
    var quiet: usize = 0;
    var i = cut;
    while (i <= cut + 1600 and i + 1600 <= pcm.len) : (i += 160) {
        if (steadyBackground(pcm, i, .clause)) return i;
        const energy = frameEnergy(pcm[i..][0..160]);
        if (quiet >= 4 and energy > peak * 0.01) return null;
        if (energy < peak * 0.0025) quiet += 1 else quiet = 0;
    }
    return null;
}

// A closing s or z can begin just after the new timestamp. Require a
// short high-frequency release without room for a following vowel.
fn finalFrication(pcm: []const f32, cut: usize, text: []const u8) bool {
    const sentence = std.mem.trimEnd(u8, text, delimiters);
    if (cut >= pcm.len or sentence.len == 0) return false;
    const last = std.ascii.toLower(sentence[sentence.len - 1]);
    if (last != 's' and last != 'z') return false;
    const tail = pcm[cut..];
    if (tail.len < 6 * 160 or tail.len > 12 * 160) return false;
    var i: usize = 0;
    while (i + 160 <= tail.len) : (i += 160) {
        const crossings = zeroCrossings(tail[i..][0..160]);
        const minimum: usize = if (i < 320) 16 else 90;
        if (crossings < minimum) return false;
    }
    return i == tail.len or frameEnergy(tail[i..]) <= frameEnergy(tail[i - 160 .. i]);
}

fn verifiedTailEnd(pcm: []const f32, closed: u32, end: u32) ?usize {
    const ms = pcm.len / 16;
    if (end <= closed or end > ms) return null;
    // lastBoundary clamps a closing timestamp to the window duration.
    // At that limit there is no release left to inspect, even when the
    // final millisecond contains fewer than sixteen samples.
    const cut = @as(usize, end) * 16;
    const extended = if (end == ms) pcm.len else trailingRelease(pcm, cut) orelse
        if (steadyBackground(pcm, cut, .ending)) cut else return null;
    if (extended / 16 - closed < 300 or ms - extended / 16 > 250) return null;
    return extended;
}

// Closing timestamps can fall inside the last syllable. Re-encoding a
// fraction of that word on its own often produces a spurious new word.
// A fresh onset, a quiet reply or sustained speech must still be decoded.
fn trailingRelease(pcm: []const f32, boundary: usize) ?usize {
    return endingExtent(pcm, boundary, .release);
}

// A short release needs no second search. For a longer continuous
// sound, require a full second of context and independent text agreement
// before including it. Both paths protect a new onset after 50 ms.
fn endingExtent(pcm: []const f32, boundary: usize, mode: enum { release, verify }) ?usize {
    const frame = 160;
    const pause = 5 * frame;
    if (boundary < pause or boundary >= pcm.len or pcm.len - boundary > 14400) return null;
    if (mode == .release and pcm.len - boundary > 12800) return null;
    if (mode == .verify and boundary < 16000) return null;
    const context = pcm[boundary -| 16000..boundary];
    const peak = std.mem.max(f32, context) - std.mem.min(f32, context);
    if (peak < 0.001) return null;
    const gate = @max(0.0001, peak * 0.02);
    var quiet: usize = 0;
    var floor: f32 = peak;
    var end = boundary;
    var i = boundary - pause;
    while (i < pcm.len) : (i += frame) {
        const block = pcm[i..@min(i + frame, pcm.len)];
        const swing = std.mem.max(f32, block) - std.mem.min(f32, block);
        // Do not normalize a new, much softer voice against the first.
        if (quiet >= pause and swing >= @max(0.0001, floor * 4)) return null;
        if (swing < gate) {
            quiet += block.len;
            floor = @min(floor, swing);
            continue;
        }
        if (quiet >= pause or (mode == .release and i >= boundary and i - boundary >= 4000)) return null;
        quiet = 0;
        floor = peak;
        end = @max(end, i + block.len);
    }
    return if (mode == .verify and end == boundary) null else end;
}

// A stop or fricative can follow a brief closure inside the last
// syllable. Require substantial energy across the timestamp and at
// least 100 ms of continuation before considering a closure. A new
// sustained voiced onset must still be decoded separately.
fn finalConsonant(pcm: []const f32, boundary: usize) ?usize {
    const frame = 160;
    if (boundary < 16000 or boundary >= pcm.len or pcm.len - boundary > 120 * frame) return null;
    const long_tail = pcm.len - boundary > 65 * frame;
    var frication: usize = 0;
    const context = pcm[boundary - 16000 .. boundary];
    const peak = std.mem.max(f32, context) - std.mem.min(f32, context);
    if (peak < 0.001) return null;
    const gate = @max(0.0001, peak * 0.02);
    var quiet: usize = 0;
    var strong: usize = 0;
    var floor = peak;
    var last = boundary;
    var i = boundary - 2 * frame;
    while (i < pcm.len) : (i += frame) {
        const block = pcm[i..@min(i + frame, pcm.len)];
        const swing = std.mem.max(f32, block) - std.mem.min(f32, block);
        if (i < boundary and swing < gate) return null;
        if (swing < gate) {
            // A sustained rise below the main gate may be a softer
            // speaker. Only tolerate a small fluctuation in the final
            // frame, with no room for a continuation.
            if (quiet >= 5 * frame and swing >= @max(0.0001, floor * 4)) {
                if (long_tail or i + block.len != pcm.len or swing >= floor * 6) return null;
                break;
            }
            quiet += block.len;
            floor = @min(floor, swing);
            continue;
        }
        if (quiet >= 5 * frame) break;
        if (i >= boundary and swing >= peak * 0.1) strong += 1;
        if (long_tail and i >= boundary and zeroCrossings(block) >= 60) frication += 1;
        last = i + block.len;
        quiet = 0;
        floor = peak;
    }
    if (strong < 6 or last < boundary + 10 * frame or i >= pcm.len or floor < gate * 0.05) return null;

    // For a longer tail, require a sibilant followed by an isolated
    // weak frame and at least 300 ms of uninterrupted background.
    if (long_tail and (frication < 6 or quiet > 10 * frame or pcm.len - i < 31 * frame)) return null;

    // Ignore a single near-floor fluctuation. Otherwise require a
    // compact noisy burst after at most 100 ms of closure. A long
    // burst must be dominated by high-frequency frication.
    const onset = i;
    var burst: usize = 0;
    var noisy: usize = 0;
    var high: usize = 0;
    var max_swing: f32 = 0;
    while (i < pcm.len) : (i += frame) {
        const block = pcm[i..@min(i + frame, pcm.len)];
        const swing = std.mem.max(f32, block) - std.mem.min(f32, block);
        if (swing < gate) {
            if (burst == 0) return last;
            // A burst can have a short decay of its own. Start a
            // fresh noise estimate after it, preserving later onsets.
            if (i >= onset + (burst + 5) * frame and swing >= @max(0.0001, floor * 4)) return null;
            floor = @min(floor, swing);
            continue;
        }
        if (i != onset + burst * frame or burst >= 14) return null;
        const crossings = zeroCrossings(block);
        noisy += @intFromBool(crossings >= 16);
        high += @intFromBool(crossings >= 60);
        max_swing = @max(max_swing, swing);
        burst += 1;
    }
    if (long_tail) return if (burst == 1 and max_swing < gate * 2) last else null;
    if (burst == 1 and max_swing < gate * 1.5 and max_swing < floor * 4) return last;
    if (quiet > 10 * frame or max_swing > peak * 0.6 or noisy != burst) return null;
    if (burst > 3 and high * 4 < burst * 3) return null;
    return onset + @min(pcm.len - onset, burst * frame);
}

fn zeroCrossings(block: []const f32) usize {
    var crossings: usize = 0;
    for (block[1..], block[0 .. block.len - 1]) |v, prev| crossings += @intFromBool((v < 0) != (prev < 0));
    return crossings;
}

// Track the two least certain word positions without running alignment.
// Several pieces of the same name contribute only one observation.
const WordEvidence = struct {
    current: ?f32 = null,
    lowest: f32 = 1,
    second: f32 = 1,
    count: usize = 0,
    weakest: usize = 0,

    fn finishWord(self: *WordEvidence) void {
        const p = self.current orelse return;
        self.current = null;
        if (p < self.lowest) self.weakest = self.count;
        self.count += 1;
        self.second = @min(self.second, @max(self.lowest, p));
        self.lowest = @min(self.lowest, p);
    }

    fn observe(self: *WordEvidence, piece: []const u8, p: f32) void {
        if (piece.len == 0) return;
        if (std.ascii.isWhitespace(piece[0])) self.finishWord();
        for (piece) |c| {
            if (!std.ascii.isAlphanumeric(c)) continue;
            self.current = @min(self.current orelse 1, p);
            break;
        }
    }

    fn weak(self: WordEvidence, continued: bool) bool {
        var evidence = self;
        evidence.finishWord();
        // Agreement on where a word ends can remove a spurious caption
        // and its warning. It does not establish the earlier wording of
        // the caption we kept. Check that caption with a higher cutoff.
        // Longer captions have more chances to contain two low scores.
        // Keep the ordinary 0.40 cutoff everywhere else.
        const brief: f32 = 0.65;
        const product: f32 = if (!continued) 0.16 else if (evidence.count <= 8) brief * brief else 0.25;
        return evidence.count >= 3 and evidence.lowest * evidence.second < product;
    }
};

fn weakWording(tokenizer: *const @import("../model/tokenizer.zig").Tokenizer, ids: []const u32, probs: []const f32, continued: bool) bool {
    const evidence = wordEvidence(tokenizer, ids, probs) orelse return false;
    return evidence.weak(continued);
}

fn wordEvidence(tokenizer: *const @import("../model/tokenizer.zig").Tokenizer, ids: []const u32, probs: []const f32) ?WordEvidence {
    if (ids.len != probs.len) return null;
    var evidence = WordEvidence{};
    for (ids, probs) |id, p| {
        if (id >= tokenizer.special.eot) continue;
        if (!(p >= 0 and p <= 1)) return null;
        evidence.observe(tokenizer.tokenBytes(id), p);
    }
    evidence.finishWord();
    return evidence;
}

test "weakest lexical position follows words across pieces and timestamp tokens" {
    const tok = @import("../model/tokenizer.zig");
    var tokenizer: tok.Tokenizer = undefined;
    tokenizer.special = tok.SpecialTokens.fromVocabSize(51_864);
    tokenizer.tokens = &.{ "This", " spell", "ing", ",", " matters" };
    const eot = tokenizer.special.eot;
    const ids = &[_]u32{ eot + 1, 0, 1, 2, 3, eot + 2, 4, eot };
    const evidence = wordEvidence(&tokenizer, ids, &.{ 0, 0.9, 0.7, 0.17, 0, 0, 0.6, 0 }).?;
    const expect = std.testing.expect;
    try expect(evidence.count == 3 and evidence.weakest == 1);
    try expect(evidence.lowest == 0.17 and evidence.second == 0.6);
    const final = wordEvidence(&tokenizer, ids, &.{ 0, 0.5, 0.4, 0.4, 0, 0, 0.1, 0 }).?;
    try expect(final.weakest == 2 and final.second == 0.4);
    try expect(wordEvidence(&tokenizer, ids, &.{0.1}) == null);
    try expect(wordEvidence(&tokenizer, ids, &.{ 0, 1, 1, 1, 1, 0, std.math.nan(f32), 0 }) == null);
}

test "local review changes only the weakest word and retains numeric tokens" {
    const expect = std.testing.expect;
    const original = SentenceWords.split("Bring the black box to gate 10.", true).?;
    const changed = "Bring the block box to gate 10.";
    try expect(!original.supportsLocal("Bring the brown box to gate 10.", 2, 0.08));
    try expect(original.supportsLocal(changed, 2, 0.015));
    try expect(!original.supportsLocal(changed, 2, 0.014));
    try expect(!original.supportsLocal(changed, 2, std.math.nan(f32)));
    try expect(!original.supportsLocal(changed, 1, 0.2));
    try expect(!original.supportsLocal(changed, original.len, 0.2));
    try expect(!original.supportsLocal("Bring the black box to gate 10!", 2, 0.2));
    try expect(!original.supportsLocal("Bring the block bag to gate 10.", 2, 0.2));
    try expect(!original.supportsLocal("Bring the red box to gate 10.", 2, 0.2));
    try expect(!original.supportsLocal("Bring the block box to gate 11.", 2, 0.2));
    try expect(!original.supportsLocal("Bring the black box to gate ten.", 6, 0.2));
    try expect(!original.supportsLocal("Bring the 1234 box to gate 10.", 2, 0.2));
    try expect(!original.supportsLocal("Bring the block block box to gate 10.", 2, 0.2));
    try expect(SentenceWords.parse("Bring the black box to gate 10.") == null);
    const decimal = SentenceWords.split("The black package weighs 1.2 pounds.", true).?;
    try expect(!decimal.supportsLocal("The block package weighs 1,2 pounds.", 1, 0.1));
    const amount = SentenceWords.split("The black package weighs .5 pounds.", true).?;
    try expect(!amount.supportsLocal("The block package weighs 5 pounds.", 1, 0.1));
    try expect(SentenceWords.split("Take the Black, black box home.", true) == null);
}

test "a disputed prompted word needs local evidence and cannot replace a supplied spelling" {
    const expect = std.testing.expect;
    const before = SentenceWords.split("Bring the black box to gate 10.", true).?;
    const after = SentenceWords.split("Bring the block box to gate 10.", true).?;
    var evidence = WordEvidence{ .lowest = 0.15, .second = 0.7, .weakest = 2, .count = 7 };
    try expect(before.promptEdit(&after, evidence, "Delivery instructions."));
    try expect(!before.promptEdit(&after, evidence, "Colour: BLACK."));
    try expect(!before.promptEdit(&after, evidence, "Use a black-box label."));
    try expect(after.matches("Bring the block box, to gate 10."));
    try expect(!after.matches("Bring the block box to gate 1.0."));
    try expect(!after.matches("Bring the block to gate 10."));
    try expect(!after.matches("Bring the black box to gate 10."));
    evidence.second = 0.15;
    try expect(!before.promptEdit(&after, evidence, "Delivery."));
    evidence.second = 0.7;
    evidence.lowest = 0.25;
    try expect(!before.promptEdit(&after, evidence, "Delivery."));
    evidence.lowest = 0.15;
    evidence.weakest = 0;
    try expect(!before.promptEdit(&after, evidence, "Delivery."));
    evidence.weakest = 2;
    evidence.count = 8;
    try expect(!before.promptEdit(&after, evidence, "Delivery."));
}

test "joining final fragments needs evidence from both and a stable prefix" {
    const expect = std.testing.expect;
    const original = SentenceWords.split("They left the tools on the work bench.", true).?;
    const joined = "They left the tools on the workbench.";
    try expect(original.supportsLocal(joined, 6, 0.06));
    try expect(original.supportsLocal(joined, 7, 0.06));
    try expect(!original.supportsLocal(joined, 5, 0.06));
    try expect(!original.supportsLocal(joined, 7, 0.059));
    try expect(!original.supportsLocal("They left the tools on the workshop.", 6, 0.1));
    try expect(!original.supportsLocal("They left the tools on the bench.", 7, 0.1));
    try expect(!original.supportsLocal("They left the books on the workbench.", 7, 0.1));
    try expect(!original.supportsLocal("They left the tools on the workbench today.", 7, 0.1));
}

test "continued captions review uncertain words without warning on timing alone" {
    const tok = @import("../model/tokenizer.zig");
    var tokenizer: tok.Tokenizer = undefined;
    tokenizer.special = tok.SpecialTokens.fromVocabSize(51_864);
    tokenizer.tokens = &.{ "The", " new", "s", " today", "." };
    const ids = &[_]u32{ 0, 1, 2, 3, 4 };
    const uncertain = &[_]f32{ 0.55, 0.72, 0.84, 0.96, 0 };
    const expect = std.testing.expect;
    try expect(!weakWording(&tokenizer, ids, uncertain, false));
    try expect(weakWording(&tokenizer, ids, uncertain, true));
    try expect(!weakWording(&tokenizer, ids, &.{ 0.65, 0.65, 1, 1, 0 }, true));
    try expect(!weakWording(&tokenizer, ids, &.{ 1, 0.55, 0.54, 1, 0 }, true));
    try expect(!weakWording(&tokenizer, ids[0..3], &.{ 0.1, 0.1, 0.1 }, true));
    try expect(!weakWording(&tokenizer, ids, &.{ 0.3, 0.4, 0.5 }, true));
    try expect(!weakWording(&tokenizer, ids, &.{ 0.1, 0.1, 1, std.math.nan(f32), 0 }, true));
}

test "two moderately uncertain words carry less weight in longer continued captions" {
    const expect = std.testing.expect;
    var evidence = WordEvidence{};
    for (0..6) |_| evidence.observe(" word", 0.95);
    evidence.observe(" seventh", 0.50);
    evidence.observe(" eighth", 0.50);
    try expect(evidence.weak(true));
    try expect(!evidence.weak(false));
    evidence.observe(" ninth", 0.95);
    try expect(!evidence.weak(true));
    evidence.observe(" tenth", 0.40);
    try expect(evidence.weak(true));
    try expect(!evidence.weak(false));
}

test "weak wording counts separate word positions and ignores nonlexical pieces" {
    const tok = @import("../model/tokenizer.zig");
    var tokenizer: tok.Tokenizer = undefined;
    tokenizer.special = tok.SpecialTokens.fromVocabSize(51_864);
    tokenizer.tokens = &.{ "Begin", " play", "ing", ",", " now", " 2", "", " again" };
    const eot = tokenizer.special.eot;
    const expect = std.testing.expect;
    // Two weak pieces in one word only count once. Timing, punctuation
    // and empty pieces cannot supply the second weak position.
    try expect(!weakWording(&tokenizer, &.{ eot + 1, 0, 1, 2, 3, 6, 4, eot }, &.{ 0, 1, 0.3, 0.3, 0, 0, 1, 0 }, false));
    try expect(weakWording(&tokenizer, &.{ 0, 1, 2, 3, 4 }, &.{ 1, 1, 0.3, 0, 0.3 }, false));
    try expect(weakWording(&tokenizer, &.{ 0, 5, 5, 7 }, &.{ 1, 0.3, 0.3, 1 }, false));
    try expect(!weakWording(&tokenizer, &.{ 0, 1, 4 }, &.{ 1, 0.4, 0.4 }, false));
    try expect(!weakWording(&tokenizer, &.{ 0, 4 }, &.{ 0, 0 }, false));
    try expect(!weakWording(&tokenizer, &.{ 0, 1, 4 }, &.{ 0, 0 }, false));
    for ([_]f32{ -0.1, 1.1, std.math.nan(f32), std.math.inf(f32) }) |p|
        try expect(!weakWording(&tokenizer, &.{ 0, 1, 4 }, &.{ 0, 0, p }, false));
}

fn credibleSentence(chunk: decoder.DecodedChunk, ms: u32, eot: u32, silence: f32) bool {
    if (chunk.incomplete() or chunk.failed_quality or !(chunk.no_speech_prob < silence) or
        chunk.temperature_used != 0 or decoder.suspicious(chunk.text, ms)) return false;
    const words = SentenceWords.split(chunk.text, true) orelse return false;
    if (words.len * 1000 > 4 * ms or repeatedPhrase(chunk.text) > 1) return false;
    return (lexicalScore(chunk.tokens, chunk.token_probs, eot) orelse return false) >= -0.4;
}

test "prompted silence needs a complete, well-supported sentence" {
    var ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var probs = [_]f32{ 0.9, 0.9, 0.9, 0.9, 0.9, 0.9 };
    var chunk = decoder.DecodedChunk{
        .tokens = &ids,
        .token_probs = &probs,
        .text = @constCast("Take the green bag to the station."),
        .language = "en",
        .language_prob = 1,
        .avg_logprob = -0.2,
        .no_speech_prob = 0.12,
        .compression_ratio = 1,
        .temperature_used = 0,
        .fallback_triggered = false,
    };
    const expect = std.testing.expect;
    try expect(credibleSentence(chunk, 2500, 100, 0.6));
    try expect(!credibleSentence(chunk, 1000, 100, 0.6));
    try expect(!credibleSentence(chunk, 2500, 100, 0.12));
    chunk.failed_quality = true;
    try expect(!credibleSentence(chunk, 2500, 100, 0.6));
    chunk.failed_quality = false;
    chunk.reached_limit = true;
    try expect(!credibleSentence(chunk, 2500, 100, 0.6));
    chunk.reached_limit = false;
    probs[1] = 0.01;
    try expect(!credibleSentence(chunk, 2500, 100, 0.6));
    probs[1] = 0.9;
    chunk.text = @constCast("Take it. Take it. Take it.");
    try expect(!credibleSentence(chunk, 2500, 100, 0.6));
    chunk.text = @constCast("Thanks for watching.");
    try expect(!credibleSentence(chunk, 2500, 100, 0.6));
}

fn supportedReply(decoded: decoder.DecodedChunk, eot: u32, words: usize, silence: f32) bool {
    if (!(decoded.no_speech_prob < silence) or words != 1 or decoded.incomplete() or decoded.failed_quality or decoded.temperature_used != 0) return false;
    const score = lexicalScore(decoded.tokens, decoded.token_probs, eot) orelse return false;
    return score >= -0.8;
}

// Ignore timestamp probabilities and the end token when estimating
// confidence in the emitted words. Refuse empty or invalid evidence.
fn lexicalScore(ids: []const u32, probs: []const f32, eot: u32) ?f32 {
    var total: f64 = 0;
    var count: usize = 0;
    for (ids, probs) |id, p| {
        if (id >= eot) continue;
        if (!(p > 0 and p <= 1)) return null;
        total += @log(p);
        count += 1;
    }
    return if (count == 0) null else @floatCast(total / @as(f64, @floatFromInt(count)));
}

fn earlySentence(text: []const u8, end: u32, ms: u32) bool {
    if (ms > 10000 or ms -| end <= 400) return false;
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n");
    var count: usize = 0;
    while (it.next() != null) count += 1;
    return count >= 6 and count * 1000 > 4 * end;
}

// Suppress replay only over near-silence after a corroborated caption.
// The signal may return to the recording floor after digital silence.
fn quietClauseTail(pcm: []const f32, cut: usize) bool {
    if (cut < 16000 or cut >= pcm.len or pcm.len - cut > 8000) return false;
    const context = pcm[cut - 16000 .. cut];
    const peak = std.mem.max(f32, context) - std.mem.min(f32, context);
    if (peak < 0.05) return false;
    const tail = pcm[cut..];
    const swing = std.mem.max(f32, tail) - std.mem.min(f32, tail);
    return swing < @min(0.0015, 0.002 * peak);
}

fn loopsSentence(sentence: *const SentenceWords, text: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, text, delimiters);
    var count: usize = 0;
    while (it.next()) |word| : (count += 1) {
        if (!std.ascii.eqlIgnoreCase(sentence.words[count % sentence.len], word)) return false;
    }
    return count >= 2 * sentence.len;
}

const ClauseCopy = struct {
    first: []const u8,
    width: usize,
    total: usize,
    exact: bool = false,
};

// Ignore an isolated attack that happens to lie at a timestamp cut.
// Each third must contain both measurable and locally significant energy.
fn clauseActivity(pcm: []const f32) bool {
    const n = pcm.len / 3;
    const floor = @max(0.00016, peakEnergy(pcm) * 0.005);
    return peakEnergy(pcm[0..n]) >= floor and peakEnergy(pcm[n .. 2 * n]) >= floor and
        peakEnergy(pcm[2 * n ..]) >= floor;
}

fn separateClauses(ranges: []const SubSegmentRange, copies: usize, ms: u32) bool {
    if (ranges.len != copies or copies < 3) return false;
    var end: u32 = 0;
    for (ranges) |r| {
        if (r.start_ms < end or r.start_ms - end > 200 or r.end_ms > ms or
            r.end_ms -| r.start_ms < 800 or r.end_ms - r.start_ms > 3000) return false;
        end = r.end_ms;
    }
    return ms - end <= 200;
}

// Find the shortest exact unit. Two-word commands cannot supply a
// longer clause, even if repeated an even number of times.
fn exactClause(text: []const u8, parsed: *const SentenceWords, end_ms: u32) ?ClauseCopy {
    if (end_ms < 1000 or parsed.len * 1000 < 3 * @as(u64, end_ms)) return null;
    return wholeCopies(text, parsed);
}

fn wholeCopies(text: []const u8, parsed: *const SentenceWords) ?ClauseCopy {
    periods: for (2..parsed.len / 2 + 1) |width| {
        if (parsed.len % width != 0) continue;
        for (parsed.words[width..parsed.len], 0..) |word, i| {
            if (!std.ascii.eqlIgnoreCase(word, parsed.words[i])) continue :periods;
        }
        if (width == 2) return null;
        return .{
            .first = text[0 .. text.len - afterRun(text, width).len],
            .width = width,
            .total = parsed.len,
            .exact = true,
        };
    }
    return null;
}

// A whole clause repeated in one window, possibly with a conjunction
// between copies, or one changed opening word. Never shorten a list of
// digits or a run of commands. The prefix is a check, not output text.
fn crowdedClause(text: []const u8, parsed: *const SentenceWords, end_ms: u32) ?ClauseCopy {
    const width = parsed.len / 2;
    if (width < 3 or (width == 3 and parsed.len != 6)) return null;
    if (end_ms < 1000 or parsed.len * 1000 < 4 * @as(u64, end_ms)) return null;
    if (repeatedPhrase(text) != 0) return null;
    if (wholeCopies(text, parsed)) |copy| {
        if (copy.total >= 3 * copy.width) return copy;
    }
    const second = parsed.len - width;
    if (second != width) {
        const link = parsed.words[width];
        if (!std.ascii.eqlIgnoreCase(link, "and") and !std.ascii.eqlIgnoreCase(link, "but") and
            !std.ascii.eqlIgnoreCase(link, "or")) return null;
    }
    for (parsed.words[0..width], parsed.words[second..parsed.len], 0..) |a, b, i| {
        if (std.ascii.eqlIgnoreCase(a, b)) continue;
        if (width == 3 or i != 0 or second != width or a.len < 3 or b.len < 3 or
            !std.ascii.eqlIgnoreCase(a[0..2], b[0..2]) or
            std.ascii.toLower(a[a.len - 1]) != std.ascii.toLower(b[b.len - 1])) return null;
    }
    return .{ .first = text[0 .. text.len - afterRun(text, width).len], .width = width, .total = parsed.len };
}

fn compressedCopy(alignment: []const align_mod.WordTiming, clause: ClauseCopy) bool {
    if (alignment.len != clause.total) return false;
    var previous: u32 = 0;
    for (alignment) |w| {
        if (w.approximate or w.start_ms < previous or w.end_ms <= w.start_ms) return false;
        previous = w.end_ms;
    }
    const second = alignment[clause.width].start_ms;
    const first_ms = alignment[clause.width - 1].end_ms - alignment[0].start_ms;
    const second_ms = previous - second;
    if (!clause.exact) return second_ms <= 60 * (clause.total - clause.width) and second_ms <= first_ms / 2;
    if (second_ms > first_ms / 2) return false;
    // A closing timestamp can stretch the last word of a short copy.
    // Require the preceding words to collapse into the same instant.
    if (clause.total == 2 * clause.width) {
        const last = alignment[clause.total - 1];
        return second_ms <= first_ms / 3 and second_ms <= 120 * clause.width and
            last.start_ms - second <= 40 * (clause.width - 1) and last.end_ms - last.start_ms <= 300;
    }
    // A plausible second repetition followed by several short ones
    // must survive. Inspect each extra copy as well as their total.
    if (second_ms > 60 * (clause.total - clause.width)) return false;
    for (1..clause.total / clause.width) |i| {
        const start = i * clause.width;
        const end = alignment[start + clause.width - 1].end_ms;
        if (end - alignment[start].start_ms > 60 * clause.width) return false;
    }
    return true;
}

const SentenceWords = struct {
    words: [32][]const u8 = undefined,
    len: usize = 0,

    fn parse(text: []const u8) ?SentenceWords {
        return split(text, false);
    }

    // For a local correction use the same spaces as WordEvidence. Keep
    // internal punctuation intact so "1.2" and "1,2" cannot compare equal.
    fn split(text: []const u8, local: bool) ?SentenceWords {
        var result = SentenceWords{};
        var it = std.mem.tokenizeAny(u8, text, if (local) " \t\r\n" else delimiters);
        while (it.next()) |piece| {
            if (result.len == result.words.len) return null;
            var word = if (local) std.mem.trim(u8, piece, ".,!?:;") else piece;
            if (word.len == 0) return null;
            for (word) |c| {
                if (!std.ascii.isDigit(c)) continue;
                if (!local) return null;
                // Preserve even a leading decimal point on a quantity.
                word = piece;
                break;
            }
            if (result.len > 0 and std.ascii.eqlIgnoreCase(word, result.words[result.len - 1])) return null;
            result.words[result.len] = word;
            result.len += 1;
        }
        return if (result.len >= 6) result else null;
    }

    fn matches(self: *const SentenceWords, text: []const u8) bool {
        const other = split(text, true) orelse return false;
        if (self.len != other.len) return false;
        for (self.words[0..self.len], other.words[0..other.len]) |a, b| {
            if (!std.ascii.eqlIgnoreCase(a, b)) return false;
        }
        return true;
    }

    fn promptEdit(self: *const SentenceWords, other: *const SentenceWords, evidence: WordEvidence, prompt: []const u8) bool {
        if (self.len != evidence.count or !(evidence.lowest < 0.25 and evidence.lowest < evidence.second)) return false;
        if (!self.oneLetter(other, evidence.weakest)) return false;
        // Never replace a spelling the caller actually supplied.
        return std.ascii.findIgnoreCase(prompt, self.words[evidence.weakest]) == null;
    }

    fn oneLetter(self: *const SentenceWords, other: *const SentenceWords, index: usize) bool {
        if (self.len != other.len or index >= self.len) return false;
        for (self.words[0..self.len], other.words[0..other.len], 0..) |left, right, i| {
            if (i != index) {
                if (!std.ascii.eqlIgnoreCase(left, right)) return false;
                continue;
            }
            // A more familiar but unrelated word can win both searches.
            // Limit a substitution to a single letter of a longer word.
            if (left.len < 4 or left.len != right.len or !plainWord(left) or !plainWord(right)) return false;
            var changes: usize = 0;
            for (left, right) |a, b| changes += @intFromBool(std.ascii.toLower(a) != std.ascii.toLower(b));
            if (changes != 1) return false;
        }
        return true;
    }

    fn supportsLocal(self: *const SentenceWords, text: []const u8, index: usize, gain: f32) bool {
        if (!(gain >= 0.015) or index >= self.len) return false;
        const other = split(text, true) orelse return false;
        if (self.len == other.len) return self.oneLetter(&other, index);

        // Join two final fragments only with the full sentence gain and
        // the same opening letters. Never drop an unrelated last word.
        if (gain < 0.06 or self.len != other.len + 1 or index < self.len - 2) return false;
        const prefix = self.len - 2;
        for (self.words[0..prefix], other.words[0..prefix]) |a, b| if (!std.ascii.eqlIgnoreCase(a, b)) return false;
        const a = self.words[prefix];
        const b = self.words[prefix + 1];
        const joined = other.words[prefix];
        return plainWord(a) and plainWord(b) and plainWord(joined) and
            b.len >= 3 and joined.len > @max(a.len, b.len) and
            std.ascii.startsWithIgnoreCase(joined, a) and
            std.ascii.startsWithIgnoreCase(joined[a.len..], b[0..3]);
    }

    fn supports(self: *const SentenceWords, text: []const u8) bool {
        const other = parse(text) orelse return false;
        const longer = @max(self.len, other.len);
        if (longer - @min(self.len, other.len) > 2 or
            !std.ascii.eqlIgnoreCase(self.words[self.len - 1], other.words[other.len - 1])) return false;
        const common = self.commonCount(&other);
        return common < longer and 3 * common >= 2 * longer;
    }

    fn needsContext(self: *const SentenceWords, ms: u32, end: u32, score: f32) bool {
        return ms >= 1800 and ms <= 5000 and end <= ms and ms - end <= 300 and
            self.len <= 12 and score < -0.32;
    }

    fn splitIndex(self: *const SentenceWords, evidence: WordEvidence) ?usize {
        const i = evidence.weakest;
        if (evidence.count != self.len or i < 2 or i >= self.len - 2 or
            !(evidence.lowest < 0.40 and evidence.lowest < evidence.second)) return null;
        const word = self.words[i];
        if (word.len < 5 or !lettersOnly(word)) return null;
        for (word[1..]) |c| if (!std.ascii.isLower(c)) return null;
        return i;
    }

    fn supportsSplit(self: *const SentenceWords, text: []const u8, index: usize) bool {
        const other = parse(text) orelse return false;
        if (other.len != self.len + 1 or index < 2 or index >= self.len - 2) return false;
        for (self.words[0..self.len], 0..) |word, i| {
            if (i == index) continue;
            const j = if (i < index) i else i + 1;
            if (!std.ascii.eqlIgnoreCase(word, other.words[j])) return false;
        }
        const merged = self.words[index];
        const first = other.words[index];
        const extra = other.words[index + 1];
        if (merged.len < 5 or first.len < 3 or extra.len > 3 or !lettersOnly(first) or
            std.ascii.eqlIgnoreCase(merged, first)) return false;
        for (extra) |c| if (!std.ascii.isLower(c)) return false;
        // A shared stem must leave at most two uncertain letters on
        // either side. Reject a pure insertion after an intact word.
        const stem = @max(merged.len, first.len) - 2;
        return stem <= @min(merged.len, first.len) and std.mem.eql(u8, merged[0..stem], first[0..stem]);
    }

    // After a split syllable, keep both the opening and the last
    // three words fixed. Only the weakest interior word can change.
    fn supportsDisplacedEdit(self: *const SentenceWords, text: []const u8, weak: WordEvidence, strong: WordEvidence, gain: f32) bool {
        const index = weak.weakest;
        if (InteriorReview.init(weak, self.len) == null or self.len != strong.count or
            !(gain >= 0.025 and strong.second >= 0.5 and strong.lowest >= 0.3 and strong.lowest >= weak.lowest + 0.025)) return false;
        const other = parse(text) orelse return false;
        if (self.len != other.len) return false;
        for (self.words[0..self.len], other.words[0..other.len], 0..) |left, right, i| {
            if (i != index and !std.ascii.eqlIgnoreCase(left, right)) return false;
        }
        const left = self.words[index];
        const right = other.words[index];
        if (!plainWord(left) or !plainWord(right)) return false;
        for (left) |c| if (!std.ascii.isLower(c)) return false;
        for (right) |c| if (!std.ascii.isLower(c)) return false;
        // Retain the onset. Require a single substitution, or the same
        // letters in order with at most two additions. A missing suffix
        // alone could be a genuine change in number or tense.
        if (!std.mem.eql(u8, left[0..2], right[0..2])) return false;
        if (left.len == right.len) return self.oneLetter(&other, index);
        const shorter = if (left.len < right.len) left else right;
        const longer = if (left.len < right.len) right else left;
        if (shorter.len < 3 or longer.len - shorter.len > 2 or std.mem.startsWith(u8, longer, shorter)) return false;
        var matched: usize = 0;
        for (longer) |c| {
            if (shorter[matched] != c) continue;
            matched += 1;
            if (matched == shorter.len) return true;
        }
        return false;
    }

    fn supportsContext(self: *const SentenceWords, text: []const u8, gain: f32) bool {
        if (!(gain >= 0.05)) return false;
        const other = parse(text) orelse return false;
        const longer = @max(self.len, other.len);
        if (longer - @min(self.len, other.len) > 1) return false;
        const common = self.commonCount(&other);
        // A different padding length alone is weak evidence for
        // inserting or dropping a word from an otherwise intact phrase.
        if (common == @min(self.len, other.len)) return false;
        const strong = gain >= 0.15;
        if (other.len > self.len and !strong) return false;
        if (other.len == self.len) {
            var changed_long_word = false;
            for (self.words[0..self.len], other.words[0..other.len], 0..) |left, right, i| {
                if (std.ascii.eqlIgnoreCase(left, right)) continue;
                // At corresponding word positions, don't replace a
                // possible name with a more probable spelling. Initial
                // capitalization alone is not name evidence.
                const root = nameRoot(left);
                if (i != 0 and root.len > 1 and std.ascii.isUpper(root[0]) and lettersOnly(root)) return false;
                if (@max(left.len, right.len) > 3) changed_long_word = true;
            }
            // A small sentence-level gain can come from punctuation.
            if (!strong and !changed_long_word) return false;
        }
        // Keep a pair of consecutive words at one edge. If the ending
        // itself changes, demand a much larger gain and stable opening.
        if (3 * common >= 2 * longer and
            std.ascii.eqlIgnoreCase(self.words[self.len - 2], other.words[other.len - 2]) and
            std.ascii.eqlIgnoreCase(self.words[self.len - 1], other.words[other.len - 1])) return true;
        return strong and 5 * common >= 2 * longer and
            std.ascii.eqlIgnoreCase(self.words[0], other.words[0]) and
            std.ascii.eqlIgnoreCase(self.words[1], other.words[1]);
    }

    fn commonCount(self: *const SentenceWords, other: *const SentenceWords) usize {
        // A single row bounds the common-subsequence scratch.
        var row: [33]u8 = @splat(0);
        for (self.words[0..self.len]) |word| {
            var diagonal: u8 = 0;
            for (other.words[0..other.len], 1..) |next, j| {
                const previous = row[j];
                row[j] = if (std.ascii.eqlIgnoreCase(word, next)) diagonal + 1 else @max(previous, row[j - 1]);
                diagonal = previous;
            }
        }
        return row[other.len];
    }
};

// A short list of individually capitalized English words can be
// checked as alternative spellings. Other lists keep prefix boosting.
fn nameList(names: []const []const u8) bool {
    if (names.len < 2 or names.len > 32) return false;
    for (names) |name| {
        if (name.len < 4 or name.len > 32 or !std.ascii.isUpper(name[0])) return false;
        for (name[1..]) |c| if (!std.ascii.isLower(c)) return false;
    }
    return true;
}

// A completed timed search can leave its final phrase open. Caption
// splitting then ends it at the window edge. Use that same boundary
// for a single focused substitution only, and only for ordered times
// with room for the remaining speech. Never infer an untimed start.
fn focusedEnd(sp: @import("../model/tokenizer.zig").SpecialTokens, tokens: []const u32, ms: u32) ?decoder.DecodedChunk.Boundary {
    var last: ?u32 = null;
    var pending = false;
    for (tokens) |id| {
        if (sp.isTimestamp(id)) {
            const t = sp.timestampMs(id);
            if (t < (last orelse 0) or t > ms) return null;
            last = t;
            pending = false;
        } else if (id < sp.eot) {
            if (last == null) return null;
            pending = true;
        }
    }
    if (!pending or ms - (last orelse return null) < 80) return null;
    return .{ .tokens = tokens.len, .ms = ms };
}

test "a split requires the unique weakest word between stable pairs" {
    const expect = std.testing.expect;
    const words = SentenceWords.parse("They found painted noon beside the river.").?;
    var evidence = WordEvidence{ .count = 7, .weakest = 2, .lowest = 0.39, .second = 0.5 };
    try expect(words.splitIndex(evidence) == 2);
    evidence.count -= 1;
    try expect(words.splitIndex(evidence) == null);
    evidence.count += 1;
    evidence.second = evidence.lowest;
    try expect(words.splitIndex(evidence) == null);
    evidence.second = 0.5;
    evidence.lowest = 0.4;
    try expect(words.splitIndex(evidence) == null);
    evidence.lowest = std.math.nan(f32);
    try expect(words.splitIndex(evidence) == null);
    evidence.lowest = 0.2;
    for ([_]usize{ 0, 1, 3, 5, 6, 7 }) |i| {
        evidence.weakest = i;
        try expect(words.splitIndex(evidence) == null);
    }
    evidence.weakest = 2;
    for ([_][]const u8{ "They found PAINTED noon beside the river.", "They found McKay noon beside the river.", "They found Pat's noon beside the river." }) |text| {
        const protected = SentenceWords.parse(text).?;
        try expect(protected.splitIndex(evidence) == null);
    }
}

test "splitting a word preserves surrounding words and rejects unrelated insertions" {
    const expect = std.testing.expect;
    const words = SentenceWords.parse("They found painted noon beside the river.").?;
    const revised = "They found paint at noon beside the river.";
    try expect(words.supportsSplit(revised, 2));
    try expect(!words.supportsSplit(revised, 3));
    for ([_][]const u8{
        "They found painted at noon beside the river.",
        "They found paintings at noon beside the river.",
        "They found lunch at noon beside the river.",
        "They found paint at noon beside a river.",
        "We found paint at noon beside the river.",
        "They found paint at 5 beside the river.",
        "They found paint then noon beside the river.",
        "They found paint to to noon beside the river.",
        "They found paint At noon beside the river.",
        "They found paint at noon beside the river tonight.",
        "They found paint noon beside the river.",
        "They found painted noon beside the river.",
    }) |text| try expect(!words.supportsSplit(text, 2));
    const joined = SentenceWords.parse("We will pickup the books after class.").?;
    try expect(joined.supportsSplit("We will pick up the books after class.", 2));
}

test "split review keeps one ordered pair of caption boundaries" {
    const sp = @import("../model/tokenizer.zig").SpecialTokens.fromVocabSize(51_864);
    const t = sp.timestamp_begin;
    const expect = std.testing.expect;
    try expect(singleCaption(sp, &.{ t, 12, 23, t + 90 }));
    try expect(!singleCaption(sp, &.{}));
    try expect(!singleCaption(sp, &.{ t, t + 10 }));
    try expect(!singleCaption(sp, &.{ 12, 23, t + 90 }));
    try expect(!singleCaption(sp, &.{ t, 12, 23 }));
    try expect(!singleCaption(sp, &.{ t + 30, 12, t + 30 }));
    try expect(!singleCaption(sp, &.{ t + 31, 12, t + 30 }));
    try expect(!singleCaption(sp, &.{ t, 12, t + 30, t + 31, 23, t + 90 }));
    try expect(!singleCaption(sp, &.{ t, sp.eot, t + 30 }));
}

test "only a timed open phrase can use the window edge for spelling review" {
    const sp = @import("../model/tokenizer.zig").SpecialTokens.fromVocabSize(51_864);
    const t = sp.timestamp_begin;
    const expect = std.testing.expect;
    const open = focusedEnd(sp, &.{ t, 12, t + 20, t + 21, 44 }, 500);
    try expect(compatibleEnd(.{ .tokens = 5, .ms = 200 }, open));
    try expect(!compatibleEnd(.{ .tokens = 5, .ms = 199 }, open));
    try expect(focusedEnd(sp, &.{ 10, 11 }, 500) == null);
    try expect(focusedEnd(sp, &.{ t, 10, t + 22, 11 }, 500) == null);
    try expect(focusedEnd(sp, &.{ t, 10, t + 21, t + 20, 11 }, 500) == null);
    try expect(focusedEnd(sp, &.{ t, 10, t + 26, 11 }, 500) == null);
    try expect(focusedEnd(sp, &.{ t, 10, t + 10 }, 500) == null);
}

fn singleCaption(sp: @import("../model/tokenizer.zig").SpecialTokens, tokens: []const u32) bool {
    if (tokens.len < 3 or !sp.isTimestamp(tokens[0]) or !sp.isTimestamp(tokens[tokens.len - 1])) return false;
    for (tokens[1 .. tokens.len - 1]) |id| if (id >= sp.eot) return false;
    return tokens[0] < tokens[tokens.len - 1];
}

fn compatibleEnd(a: ?decoder.DecodedChunk.Boundary, b: ?decoder.DecodedChunk.Boundary) bool {
    const first = (a orelse return false).ms;
    const second = (b orelse return false).ms;
    return @max(first, second) - @min(first, second) <= 300;
}

fn listed(names: []const []const u8, word: []const u8) bool {
    for (names) |name| if (std.ascii.eqlIgnoreCase(name, word)) return true;
    return false;
}

// Skip a second decoder pass unless a word shares at least half
// its letters with a supplied spelling. Count each letter only once
// per occurrence. Both sides are bounded ASCII words.
fn overlapsName(before: []const u8, after: []const u8) bool {
    if (before.len < 3 or before.len > 32) return false;
    const required = @max(3, (@max(before.len, after.len) + 1) / 2);
    if (@min(before.len, after.len) < required) return false;
    var counts: [26]u8 = @splat(0);
    for (before) |c| {
        if (!std.ascii.isAlphabetic(c)) return false;
        counts[std.ascii.toLower(c) - 'a'] += 1;
    }
    var shared: usize = 0;
    for (after) |c| {
        const count = &counts[std.ascii.toLower(c) - 'a'];
        if (count.* > 0) {
            count.* -= 1;
            shared += 1;
        }
    }
    return shared >= required;
}

fn resemblesName(before: []const u8, after: []const u8) bool {
    if (!overlapsName(before, after)) return false;
    for (1..after.len) |i| {
        if (std.ascii.findIgnoreCase(before, after[i - 1 .. i + 1]) != null) return true;
    }
    return false;
}

// A name may have split into two words with the same combined
// length. Require agreement at the outer edges and at least three
// quarters of letter positions before allowing the join.
fn joinedName(first: []const u8, second: []const u8, name: []const u8) bool {
    if (first.len < 2 or second.len < 2 or first.len + second.len != name.len or
        std.ascii.toLower(first[0]) != std.ascii.toLower(name[0]) or
        std.ascii.toLower(second[second.len - 1]) != std.ascii.toLower(name[name.len - 1])) return false;
    var errors: usize = 0;
    for (name, 0..) |c, i| {
        const original = if (i < first.len) first[i] else second[i - first.len];
        if (!std.ascii.isAlphabetic(original)) return false;
        if (std.ascii.toLower(original) != std.ascii.toLower(c)) errors += 1;
    }
    return errors * 4 <= name.len;
}

// After a joined name, require the remaining letters and punctuation
// to agree. The model may re-space or hyphenate a later word.
fn nextLetter(text: []const u8, index: *usize) ?u8 {
    while (index.* < text.len) {
        const i = index.*;
        index.* += 1;
        const c = text[i];
        if ((c == ' ' or c == '-') and i > 0 and i + 1 < text.len and
            std.ascii.isAlphabetic(text[i - 1]) and std.ascii.isAlphabetic(text[i + 1])) continue;
        return std.ascii.toLower(c);
    }
    return null;
}

fn sameRemainder(a: []const u8, b: []const u8) bool {
    var x: usize = 0;
    var y: usize = 0;
    while (nextLetter(a, &x)) |c| if (c != nextLetter(b, &y)) return false;
    return nextLetter(b, &y) == null;
}

fn nameRoot(word: []const u8) []const u8 {
    return if (std.ascii.endsWithIgnoreCase(word, "'s")) word[0 .. word.len - 2] else word;
}

fn containsName(text: []const u8, name: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, text, delimiters);
    while (it.next()) |word| if (std.ascii.eqlIgnoreCase(nameRoot(word), name)) return true;
    return false;
}

fn lettersOnly(word: []const u8) bool {
    for (word) |c| if (!std.ascii.isAlphabetic(c)) return false;
    return word.len != 0;
}

// Compare a capitalized token with a single supplied spelling. Allow
// one inserted or deleted letter, or up to two letter substitutions.
// The last letter may also be an extra ending on a longer word.
fn closeSpelling(word: []const u8, name: []const u8) bool {
    if (word.len < 5 or word.len > 32 or name.len < 5 or !std.ascii.isUpper(word[0]) or !lettersOnly(word)) return false;
    const longer = if (word.len >= name.len) word else name;
    const shorter = if (word.len >= name.len) name else word;
    const gap = longer.len - shorter.len;
    // A cue can supply a suffix with no acoustic evidence. If one
    // spelling already contains the other in full, trust the first pass.
    if (gap > 1 or std.ascii.startsWithIgnoreCase(longer, shorter)) return false;
    var errors: usize = gap;
    for (shorter, 0..) |c, i| {
        if (std.ascii.toLower(c) == std.ascii.toLower(longer[i])) continue;
        if (gap == 1 and errors == 1 and std.ascii.eqlIgnoreCase(shorter[i..], longer[i + 1 ..])) return true;
        errors += 1;
    }
    return errors <= (if (shorter.len >= 6) @as(usize, 2) else 1);
}

// Check only the original, unboosted tokens that produced the word.
// Fail closed if text repair changed the relationship to token offsets.
fn weakSpelling(tokenizer: anytype, text: []const u8, ids: []const u32, probs: []const f32, start: usize, end: usize) bool {
    if (ids.len != probs.len or start >= end or end > text.len) return false;
    var pos: usize = 0;
    var sum: f32 = 0;
    var count: usize = 0;
    for (ids, probs) |id, p| {
        if (id >= tokenizer.special.eot) continue;
        const piece = tokenizer.tokenBytes(id);
        if (!std.mem.startsWith(u8, text[pos..], piece)) return false;
        pos += piece.len;
        if (pos <= start or piece.len == 0) continue;
        if (!(p >= 0 and p <= 1)) return false;
        sum += p;
        count += 1;
        if (pos >= end) return sum < 0.75 * @as(f32, @floatFromInt(count));
    }
    return false;
}

const SpellingMatch = struct { name: []const u8, start: usize, end: usize };

fn focusName(names: []const []const u8, text: []const u8) ?SpellingMatch {
    var selection: ?SpellingMatch = null;
    var it = std.mem.tokenizeAny(u8, text, delimiters);
    while (it.next()) |word| {
        const root = nameRoot(word);
        if (listed(names, root)) continue;
        for (names) |name| {
            if (!closeSpelling(root, name)) continue;
            const start = it.index - word.len;
            if (selection) |prior| {
                if (prior.start != start or !std.mem.eql(u8, prior.name, name)) return null;
            }
            selection = .{ .name = name, .start = start, .end = start + root.len };
        }
    }
    return selection;
}

fn focusedRevision(names: []const []const u8, name: []const u8, original: []const u8, proposed: []const u8) bool {
    var a = std.mem.tokenizeAny(u8, original, delimiters);
    var b = std.mem.tokenizeAny(u8, proposed, delimiters);
    var changed = false;
    var shared: usize = 0;
    while (a.next()) |left| {
        const right = b.next() orelse return false;
        if (std.ascii.eqlIgnoreCase(left, right)) {
            shared += 1;
            continue;
        }
        const root = nameRoot(left);
        if (changed or listed(names, root) or !closeSpelling(root, name) or
            !std.ascii.eqlIgnoreCase(nameRoot(right), name) or
            left.len - root.len != right.len - name.len) return false;
        changed = true;
    }
    return changed and shared >= 2 and b.next() == null;
}

fn matchingStart(word: []const u8, name: []const u8) bool {
    return word.len >= 4 and name.len >= 7 and std.ascii.eqlIgnoreCase(word[0..4], name[0..4]) and lettersOnly(word);
}

fn possibleName(names: []const []const u8, text: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, text, delimiters);
    while (it.next()) |word| {
        const root = nameRoot(word);
        if (root.len < 2 or listed(names, root)) continue;
        var next = it;
        const second = next.next() orelse "";
        for (names) |name| {
            if (joinedName(word, second, name) or matchingStart(root, name)) return true;
            if (std.ascii.isUpper(root[0])) {
                if (overlapsName(root, name) or closeSpelling(root, name)) return true;
            } else if (root.len == name.len and lettersOnly(root)) {
                var errors: usize = 0;
                for (root, name) |c, d| {
                    if (std.ascii.toLower(c) != std.ascii.toLower(d)) errors += 1;
                }
                if (errors == 1) return true;
            }
        }
    }
    return false;
}

// A misplaced word boundary can affect the next onset or split a
// long name into fragments. Require an unchanged context on top of
// the timed and untimed agreement checked by reviewNames.
fn nearbyName(names: []const []const u8, original: []const u8, proposed: []const u8) bool {
    var a = std.mem.tokenizeAny(u8, original, delimiters);
    var b = std.mem.tokenizeAny(u8, proposed, delimiters);
    var shared: usize = 0;
    while (a.next()) |left| {
        const right = b.next() orelse return false;
        if (std.ascii.eqlIgnoreCase(left, right)) {
            shared += 1;
            continue;
        }
        if (!listed(names, right) or listed(names, left) or !lettersOnly(left) or
            std.ascii.toLower(left[0]) != std.ascii.toLower(right[0])) return false;
        const split = a.index;
        const second = a.next() orelse return false;
        if (!lettersOnly(second) or listed(names, second) or
            std.mem.trim(u8, original[split .. a.index - second.len], " \t").len != 0) return false;
        if (std.ascii.isUpper(left[0]) and overlapsName(left, right) and second.len >= 4) {
            const boundary = b.index;
            const following = b.next() orelse return false;
            if (listed(names, following) or !lettersOnly(following) or
                std.mem.trim(u8, proposed[boundary .. b.index - following.len], " \t").len != 0 or
                std.ascii.toLower(second[0]) == std.ascii.toLower(following[0]) or
                !std.ascii.eqlIgnoreCase(second[1..], following[1..])) return false;
        } else {
            if (second.len > 3 or !matchingStart(left, right) or std.ascii.eqlIgnoreCase(left, second)) return false;
            const end = a.index;
            const last = a.next() orelse return false;
            if (last.len < 2 or !lettersOnly(last) or listed(names, last) or
                std.mem.trim(u8, original[end .. a.index - last.len], " \t").len != 0 or
                left.len + second.len + last.len > 2 * right.len or
                std.ascii.eqlIgnoreCase(last, second) or std.ascii.eqlIgnoreCase(last, left)) return false;
            // The last fragment must account for the final consonants.
            var hits: usize = 0;
            var tail = last;
            for (right[4..]) |c| {
                if (std.mem.findScalar(u8, "aeiou", std.ascii.toLower(c)) != null) continue;
                const i = std.ascii.findIgnoreCase(tail, &.{c}) orelse return false;
                tail = tail[i + 1 ..];
                hits += 1;
            }
            if (hits < 2) return false;
        }
        while (a.next()) |word| {
            if (!std.ascii.eqlIgnoreCase(word, b.next() orelse return false)) return false;
            shared += 1;
        }
        return shared >= 2 and b.next() == null;
    }
    return false;
}

// Apart from a verified join, preserve the word count and possessives.
// Never use one supplied name to displace another.
fn nameRevision(names: []const []const u8, original: []const u8, proposed: []const u8) bool {
    var a = std.mem.tokenizeAny(u8, original, delimiters);
    var b = std.mem.tokenizeAny(u8, proposed, delimiters);
    var shared: usize = 0;
    var changed: usize = 0;
    while (a.next()) |left| {
        const right = b.next() orelse return false;
        if (std.ascii.eqlIgnoreCase(left, right)) {
            shared += 1;
            continue;
        }
        const suffix: usize = if (std.ascii.endsWithIgnoreCase(right, "'s")) 2 else 0;
        if ((suffix == 2) != std.ascii.endsWithIgnoreCase(left, "'s")) return false;
        const before = left[0 .. left.len - suffix];
        const after = right[0 .. right.len - suffix];
        if (!listed(names, after) or listed(names, before)) return false;
        if (suffix == 0 and changed == 0) {
            var rest = a;
            if (rest.next()) |second| {
                if (joinedName(left, second, after) and !listed(names, second) and
                    std.mem.trim(u8, original[a.index .. rest.index - second.len], " \t").len == 0 and
                    sameRemainder(original[rest.index..], proposed[b.index..])) return true;
            }
        }
        if (!resemblesName(before, after)) return false;
        changed += 1;
    }
    return b.next() == null and changed != 0 and (shared >= 2 * changed or (shared < 2 and changed == 1));
}

test "name spelling changes leave surrounding words and possessives intact" {
    const expect = std.testing.expect;
    const names = &[_][]const u8{ "Laurence", "Karen", "Karin" };
    try expect(nameList(names));
    try expect(!nameList(&.{}));
    try expect(!nameList(&.{"Karen"}));
    try expect(!nameList(&.{ "Karen", "Oxford Road" }));
    try expect(!nameList(&.{ "Karen", "stop" }));
    try expect(!nameList(&.{ "Karen", "REST" }));
    try expect(!nameList(&.{ "Karen", "One" }));
    try expect(!nameList(&.{ "Karen", "North2" }));
    try expect(!nameList(&.{ "Karen", "Émile" }));
    try expect(nameRevision(names, "Meet Lawrence at noon.", "Meet Laurence at noon!"));
    try expect(nameRevision(names, "Find Lawrence's bag", "find LAURENCE'S bag"));
    try expect(!nameRevision(names, "Meet Lawrence at noon", "Meet Laurence at night"));
    try expect(!nameRevision(names, "Meet Lawrence at noon", "Meet Lawrence at noon"));
    try expect(!nameRevision(names, "Meet Karen at noon", "Meet Karin at noon"));
    try expect(!nameRevision(names, "Find Lawrence's bag", "Find Laurence bag"));
    try expect(!nameRevision(names, "Meet at noon", "Meet Laurence at noon"));
    try expect(!nameRevision(names, "Meet Lawrence at noon", "Meet Laurence at noon Laurence"));
    try expect(nameRevision(names, "Call Lawrence", "Call Laurence"));
    try expect(nameRevision(names, "Lawrence", "Laurence"));
    try expect(!nameRevision(names, "Call anyone", "Call Laurence"));
    try expect(!possibleName(names, "Karin went by."));
    try expect(possibleName(names, "Lawrence's bag"));
    try expect(!resemblesName("aaaaaa", "Karen"));
    try expect(!resemblesName("eknra", "Karen"));
    try expect(possibleName(names, "Lau rence came here."));
    try expect(nameRevision(names, "Lau rence came to-day.", "Laurence came today."));
    try expect(!nameRevision(names, "Lau, rence came here.", "Laurence came here."));
    try expect(!nameRevision(names, "Lau rence came here.", "Laurence went here."));
    try expect(!nameRevision(names, "Lau rence came here.", "Laurence came."));
    try expect(!nameRevision(names, "Lau rence", "Laurence alone"));
    try expect(!nameRevision(names, "Lau rence owes -12", "Laurence owes 12"));
    try expect(!nameRevision(names, "Meet 333 at noon", "Meet Laurence at noon"));
    try expect(!compatibleEnd(null, null));
    try expect(compatibleEnd(.{ .ms = 2300, .tokens = 7 }, .{ .ms = 2000, .tokens = 9 }));
    try expect(!compatibleEnd(.{ .ms = 2301, .tokens = 7 }, .{ .ms = 2000, .tokens = 9 }));
}

test "spelling confidence uses the unprompted word's tokens only" {
    const tok = @import("../model/tokenizer.zig");
    var tokenizer: tok.Tokenizer = undefined;
    tokenizer.special = tok.SpecialTokens.fromVocabSize(51_864);
    tokenizer.tokens = &.{ "Hi", " Law", "rence", "!" };
    const ids = &[_]u32{ tokenizer.special.eot + 1, 0, 1, 2, 3 };
    const text = "Hi Lawrence!";
    const expect = std.testing.expect;
    try expect(weakSpelling(&tokenizer, text, ids, &.{ 0, 1, 0.4, 0.9, 1 }, 3, 11));
    try expect(!weakSpelling(&tokenizer, text, ids, &.{ 0, 0, 0.6, 0.9, 0 }, 3, 11));
    try expect(!weakSpelling(&tokenizer, text, ids, &.{ 0, 0, 0.7, 0.9, 0 }, 3, 11));
    try expect(!weakSpelling(&tokenizer, text, ids, &.{ 0, 0, std.math.nan(f32), 0, 0 }, 3, 11));
    try expect(!weakSpelling(&tokenizer, text, ids, &.{ 0, 0 }, 3, 11));
    try expect(!weakSpelling(&tokenizer, "Hi Laurance!", ids, &.{ 0, 0, 0.2, 0.2, 0 }, 3, 11));
}

test "a focused spelling needs one unambiguous match and two unchanged words" {
    const expect = std.testing.expect;
    const names = &[_][]const u8{ "Laurence", "Karen", "Karin", "Josiah" };
    try std.testing.expectEqualStrings("Laurence", focusName(names, "I met Lawrence's family").?.name);
    try std.testing.expectEqualStrings("Laurence", focusName(names, "We saw Laurennce").?.name);
    try std.testing.expectEqualStrings("Laurence", focusName(names, "I saw Lauence").?.name);
    try expect(focusName(names, "Lawrence and Lawrence") == null);
    try expect(!closeSpelling("Peters", "Peter"));
    try expect(!closeSpelling("Peter", "Peters"));
    try expect(!closeSpelling("PETER", "Peters"));
    try expect(closeSpelling("Peeter", "Peter"));
    try expect(focusName(names, "Meet Karon here") == null);
    try expect(focusName(names, "Lawrence and Josaih") == null);
    try expect(focusName(names, "Meet laurence and Karen") == null);
    try expect(focusName(names, "See Laur3nce tomorrow") == null);
    try expect(!possibleName(names, "they learned to read"));
    try expect(possibleName(names, "we saw karan yesterday"));
    try expect(containsName("My friend Lawrence's family", "Lawrence"));
    try expect(!containsName("My friend Lawrenceville", "Lawrence"));
    try expect(focusedRevision(names, "Laurence", "I met Lawrence's family", "I met Laurence's family"));
    try expect(!focusedRevision(names, "Laurence", "I met Lawrence's family", "I met Laurence family"));
    try expect(!focusedRevision(names, "Laurence", "I met Lawrence's family", "I met Laurence's friends"));
    try expect(!focusedRevision(names, "Laurence", "I met Lawrence", "I met Laurence twice"));
    try expect(!focusedRevision(names, "Laurence", "Meet Lawrence", "Meet Laurence"));
    try expect(!focusedRevision(names, "Laurence", "I met Lawrence and Lawrence", "I met Laurence and Laurence"));
    try expect(!focusedRevision(names, "Karen", "I met Karin", "I met Karen"));
    try expect(!focusedRevision(names, "Laurence", "We saw houses in Lawrence", "We saw Laurence in Lawrence"));
}

test "a boundary correction stays local and protects existing names and numbers" {
    const expect = std.testing.expect;
    const names = &[_][]const u8{ "Alfred", "Woodstock", "Daniel", "Mary" };
    try expect(nearbyName(names, "Did you see Albert fall?", "Did you see Alfred call?"));
    try expect(!nearbyName(names, "Did you see Albert fall?", "Did you see Alfred jump?"));
    try expect(!nearbyName(names, "Did you see Albert fall?", "Did you see Alfred call later?"));
    try expect(!nearbyName(names, "Did you see Albert. Fall?", "Did you see Alfred call?"));
    try expect(!nearbyName(names, "Did you see Albert fall?", "Did you see Alfred. Call?"));
    try expect(!nearbyName(names, "Did you see Albert Mary?", "Did you see Alfred vary?"));
    try expect(!nearbyName(names, "Did you see Albert 1999?", "Did you see Alfred 2999?"));
    try expect(!nearbyName(names, "Albert fall", "Alfred call"));
    try expect(nearbyName(names, "We heard wood a stock today", "We heard Woodstock today"));
    try expect(!nearbyName(names, "We heard wood. A stock today", "We heard Woodstock today"));
    try expect(!nearbyName(names, "We heard wood a. Stock today", "We heard Woodstock today"));
    try expect(!nearbyName(names, "We heard wood a Daniel today", "We heard Woodstock today"));
    try expect(!nearbyName(names, "We heard wood 2 stock today", "We heard Woodstock today"));
    try expect(!nearbyName(names, "We heard wood a stone today", "We heard Woodstock today"));
    try expect(!nearbyName(names, "We heard wood a stock tomorrow", "We heard Woodstock today"));
}

test "zero boost validates hints and leaves normal recovery enabled" {
    const a = std.testing.allocator;
    var m = try wm_mod.initSynthetic(a, .{ .n_vocab = 256, .n_audio_ctx = 128, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    var disabled = try Session.init(a, &m, .{ .hotwords = &.{"Laurence"}, .hotword_boost = 0 });
    defer disabled.deinit();
    try std.testing.expect(disabled.hw_trie == null);
    var enabled = try Session.init(a, &m, .{ .hotwords = &.{"Laurence"} });
    defer enabled.deinit();
    try std.testing.expect(enabled.hw_trie != null);
    try std.testing.expectError(error.InvalidUtf8, Session.init(a, &m, .{ .hotwords = &.{"\xff"}, .hotword_boost = 0 }));
}

fn sameReplyEnding(failed: []const u8, candidate: []const u8) bool {
    const run = repeatEdges(candidate);
    return run.n == 2 and run.first == 1 and sameWords(afterRun(failed, 1), afterRun(candidate, 1));
}

// The shorter reading must retain most words at the same positions
// and the entire rejected suffix must replay its first words.
fn replayedStart(failed: []const u8, candidate: []const u8) bool {
    const run = repeatEdges(candidate);
    if (run.n < 4 or run.first != 1 or run.last != 1 or !sameFirst(failed, candidate)) return false;
    const total = repeatEdges(failed).n;
    if (total <= run.n or total > run.n + 3) return false;
    var suffix = std.mem.tokenizeAny(u8, afterRun(failed, run.n), delimiters);
    var prefix = std.mem.tokenizeAny(u8, candidate, delimiters);
    while (suffix.next()) |word| {
        if (!std.ascii.eqlIgnoreCase(word, prefix.next() orelse return false)) return false;
    }
    var a = std.mem.tokenizeAny(u8, failed, delimiters);
    var b = std.mem.tokenizeAny(u8, candidate, delimiters);
    var matches: usize = 0;
    while (b.next()) |word| matches += @intFromBool(std.ascii.eqlIgnoreCase(word, a.next() orelse return false));
    return matches * 3 >= 2 * run.n;
}

// Earlier spellings can vary. Require the same word count and at
// least three consecutive matching words at the end of both readings.
fn agreesOnEnding(first: []const u8, other: []const u8) bool {
    var a = std.mem.tokenizeAny(u8, first, delimiters);
    var b = std.mem.tokenizeAny(u8, other, delimiters);
    var matches: usize = 0;
    while (a.next()) |word| {
        matches = if (std.ascii.eqlIgnoreCase(word, b.next() orelse return false)) matches + 1 else 0;
    }
    return matches >= 3 and b.next() == null;
}

fn frameEnergy(block: []const f32) f32 {
    var sum: f32 = 0;
    for (block) |sample| sum += sample * sample;
    return sum;
}

fn peakEnergy(pcm: []const f32) f32 {
    var peak: f32 = 0;
    var i: usize = 0;
    while (i + 160 <= pcm.len) : (i += 160) peak = @max(peak, frameEnergy(pcm[i..][0..160]));
    return peak;
}

// A single vowel can extend across a rounded timestamp, with a noisy
// release. Compare energy in 10 ms frames against the preceding second.
// Stop at a fresh attack, including a quiet answer after a pause.
fn continuedWordEnd(pcm: []const f32, boundary: usize) ?usize {
    const frame = 160;
    if (boundary < 16000 or boundary >= pcm.len) return null;
    const tail = pcm.len - boundary;
    if (tail < 10 * frame or tail > 85 * frame) return null;
    const peak = peakEnergy(pcm[boundary - 16000 .. boundary]);
    if (peak < frame * 0.001 * 0.001) return null;
    const gate = peak * 0.04 * 0.04;
    const strong = peak * 0.1 * 0.1;
    var last = boundary;
    var quiet: usize = 0;
    var floor = peak;
    var voiced: usize = 0;
    var i = boundary - frame;
    while (i < pcm.len) : (i += frame) {
        const block = pcm[i..@min(i + frame, pcm.len)];
        const energy = frameEnergy(block);
        if (i < boundary and energy < gate) return null;
        if (quiet >= 5 and energy > @max(frame * 0.0001 * 0.0001, floor * 16)) return null;
        if (energy < gate) {
            quiet += 1;
            floor = @min(floor, energy);
            continue;
        }
        // A few final frames of steady background can cross the gate.
        // Never bridge a sharp rise or a sustained second sound.
        if (quiet >= 5) {
            if (pcm.len - i > 6 * frame or energy > 4 * gate) return null;
            continue;
        }
        if (energy > peak * 3) return null;
        if (i >= boundary and energy >= strong) {
            if (voiced == 0 and i > boundary + 15 * frame) return null;
            voiced += 1;
        }
        last = i + block.len;
        floor = peak;
        quiet = 0;
    }
    if (voiced < 4 or last < boundary + 10 * frame or last > boundary + 55 * frame) return null;
    return last;
}

// Require sustained energy on both sides of the timestamp. Allow a
// brief consonant closure, but reject a pause followed by another attack.
fn connectedTail(pcm: []const f32, boundary: usize) bool {
    const frame = 160;
    if (boundary < 16000 or boundary >= pcm.len) return false;
    const peak = peakEnergy(pcm[boundary - 16000 .. boundary]);
    if (peak < frame * 0.002 * 0.002 or peakEnergy(pcm[boundary - 5 * frame .. boundary]) < peak * 0.04 * 0.04) return false;
    var strong: usize = 0;
    var quiet: usize = 0;
    var last = boundary;
    var i = boundary - 5 * frame;
    while (i + frame <= pcm.len) : (i += frame) {
        const energy = frameEnergy(pcm[i..][0..frame]);
        if (energy < peak * 0.03 * 0.03) {
            quiet += 1;
            continue;
        }
        if (energy > peak * 3 or quiet >= 10) return false;
        quiet = 0;
        if (i >= boundary and energy >= peak * 0.01) {
            if (strong == 0 and i > boundary + 10 * frame) return false;
            strong += 1;
            last = i + frame;
        }
    }
    return strong >= 16 and last >= boundary + 30 * frame and pcm.len - last <= 30 * frame;
}

fn oneFinalWord(text: []const u8, other: []const u8) bool {
    const original = SentenceWords.parse(text) orelse return false;
    const longer = SentenceWords.parse(other) orelse return false;
    if (longer.len != original.len + 1) return false;
    const last = longer.words[original.len];
    if (last.len < 4 or !plainWord(last)) return false;
    for (original.words[0..original.len], longer.words[0..original.len]) |a, b| {
        if (!std.ascii.eqlIgnoreCase(a, b) or std.ascii.eqlIgnoreCase(a, last)) return false;
    }
    return true;
}

// A quiet recording floor can have large jumps between individual
// samples. Check the RMS of overlapping 50 ms blocks instead. Reject
// a fresh attack even if the new voice is much softer than the first.
// Callers must separately confirm the words before skipping this audio.
fn steadyBackground(pcm: []const f32, cut: usize, mode: enum { ending, clause }) bool {
    const frame = 160;
    const window = 5 * frame;
    if (cut < 16000 or cut >= pcm.len or pcm.len - cut < 2 * window or pcm.len - cut > 80 * frame) return false;
    const peak = peakEnergy(pcm[cut - 16000 .. cut]);
    // An older loud phrase must not set the floor for a much
    // quieter reply already in progress at the timestamp.
    if (peak < frame * 0.02 * 0.02 or peakEnergy(pcm[cut - 40 * frame .. cut]) < peak * 0.1 * 0.1) return false;
    // Only a compressed clause with full-context confirmation can
    // tolerate the higher floor, and only for half a second.
    if (mode == .clause and pcm.len - cut > 50 * frame) return false;
    const limit = switch (mode) {
        .ending => @min(frame * 0.002 * 0.002, peak * 0.015 * 0.015),
        .clause => @min(frame * 0.004 * 0.004, peak * 0.03 * 0.03),
    };
    var floor = limit;
    var i = cut;
    while (true) {
        const mean = frameEnergy(pcm[i..][0..window]) / 5;
        if (mean > limit or mean > @max(frame * 0.0001 * 0.0001, floor * 25)) return false;
        floor = @min(floor, mean);
        if (i == pcm.len - window) return true;
        i = @min(i + frame, pcm.len - window);
    }
}

// A short vowel or fricative can fade into uneven room tone. Measure
// that floor over several frames so a single dip is not a new onset.
// The existing two decoder votes must still confirm the entire ending.
fn fadingWordEnd(pcm: []const f32, boundary: usize) ?usize {
    const frame = 160;
    if (boundary < 16000 or boundary >= pcm.len) return null;
    const tail = pcm.len - boundary;
    if (tail < 12 * frame or tail > 120 * frame) return null;
    const peak = peakEnergy(pcm[boundary - 16000 .. boundary]);
    if (peak < frame * 0.002 * 0.002) return null;
    const gate = peak * 0.04 * 0.04;
    if (frameEnergy(pcm[boundary - frame .. boundary]) < gate) return null;

    var end = boundary;
    var strong: usize = 0;
    var loud: f32 = 0;
    var floor = peak;
    var i = boundary;
    while (i + frame <= pcm.len) : (i += frame) {
        const energy = frameEnergy(pcm[i..][0..frame]);
        if (energy > peak * 3) return null;
        if (energy >= gate) {
            if (i - end >= 5 * frame) return null;
            if (energy >= peak * 0.01) strong += 1;
            loud = @max(loud, energy);
            end = i + frame;
        } else if (i + frame - end >= 5 * frame) {
            const mean = frameEnergy(pcm[i + frame - 5 * frame .. i + frame]) / 5;
            if (mean > @max(frame * 0.0001 * 0.0001, floor * 16)) return null;
            floor = @min(floor, mean);
        }
    }
    if (strong < 6 or end - boundary < 8 * frame or end - boundary > 55 * frame or
        pcm.len - end < 5 * frame or loud < peak * 0.04) return null;
    if (i < pcm.len and frameEnergy(pcm[i..]) > gate) return null;
    return end;
}

// A final sibilant may follow a low-energy nasal or stop. Require
// a sustained high-frequency release and reject a second voiced onset.
// This only authorizes a review, never an extension by itself.
fn sibilantEnd(pcm: []const f32, boundary: usize, text: []const u8) ?usize {
    const frame = 160;
    if (boundary < 16000 or boundary >= pcm.len or pcm.len - boundary > 80 * frame) return null;
    const sentence = std.mem.trimEnd(u8, text, delimiters);
    if (sentence.len == 0) return null;
    const final = std.ascii.toLower(sentence[sentence.len - 1]);
    if (final != 's' and final != 'z') return null;
    const peak = peakEnergy(pcm[boundary - 16000 .. boundary]);
    if (peak < frame * 0.001 * 0.001) return null;
    const gate = peak * 0.04 * 0.04;
    var voiced: usize = 0;
    var burst: usize = 0;
    var end: usize = 0;
    var i = boundary - frame;
    while (i + frame <= pcm.len) : (i += frame) {
        const block = pcm[i..][0..frame];
        const energy = frameEnergy(block);
        if (energy < gate) {
            if (i < boundary) return null;
            continue;
        }
        if (zeroCrossings(block) < 90) {
            if (burst != 0 or i > boundary + 15 * frame) return null;
            voiced += 1;
            continue;
        }
        if (voiced < 6 or (burst == 0 and (i < boundary + 15 * frame or i > boundary + 35 * frame)) or
            (burst != 0 and i != end)) return null;
        burst += 1;
        end = i + frame;
    }
    if (burst < 8 or burst > 20 or end + 5 * frame > pcm.len) return null;
    return end;
}

// A pause of at least 240 ms followed by 50–300 ms of the next
// utterance. Report its onset relative to this window.
fn phraseOnset(pcm: []const f32, boundary: usize) ?usize {
    const frame = 160;
    if (boundary < 32000 or boundary >= pcm.len) return null;
    const tail = pcm.len - boundary;
    if (tail < 16000 or tail > 4 * 16000) return null;
    const start = boundary - 16000;
    const peak = peakEnergy(pcm[start..boundary]);
    if (peak < frame * 0.001 * 0.001) return null;
    const gate = peak * 0.1 * 0.1;
    var pause: usize = 0;
    var heard = false;
    var i = start;
    while (i + 5 * frame <= boundary) : (i += frame) {
        const energy = frameEnergy(pcm[i..][0..frame]);
        if (energy < gate) {
            pause += 1;
            continue;
        }
        if (heard and pause >= 24 and i + 30 * frame >= boundary) {
            var leading: usize = 0;
            var following: usize = 0;
            var j = i;
            while (j < boundary + 30 * frame) : (j += frame) {
                if (frameEnergy(pcm[j..][0..frame]) < peak * 0.12 * 0.12) continue;
                if (j < boundary) leading += 1 else following += 1;
            }
            if (leading >= 4 and following >= 8) return i;
        }
        if (energy >= peak * 0.4 * 0.4) heard = true;
        pause = 0;
    }
    return null;
}

fn continuesPhrase(text: []const u8, wider: []const u8) bool {
    const first = SentenceWords.parse(text) orelse return false;
    const other = SentenceWords.parse(wider) orelse return false;
    if (other.len < first.len + 3 or other.len > first.len + 10) return false;
    var differences: usize = 0;
    for (first.words[0..first.len], other.words[0..first.len], 0..) |a, b, i| {
        if (std.ascii.eqlIgnoreCase(a, b)) continue;
        if (i + 3 >= first.len or differences != 0) return false;
        differences += 1;
    }
    // Don't authorize an echo of the preceding phrase.
    for (first.words[first.len - 3 .. first.len], other.words[first.len..][0..3]) |a, b| {
        if (!std.ascii.eqlIgnoreCase(a, b)) return true;
    }
    return false;
}

fn supportedTail(chunk: []const f32, tail: []const f32) bool {
    if (chunk.len == 0) return false;
    // A decaying fricative can have substantial peak-to-peak swing but
    // contributes little energy. Compare 10 ms RMS against the loudest
    // frame in the same chunk, preserving recordings at low overall gain.
    const peak = peakEnergy(chunk);
    const floor = @max(160 * 0.0001 * 0.0001, peak * 0.025 * 0.025);
    var i: usize = 0;
    var voiced: usize = 0;
    while (i + 160 <= tail.len) : (i += 160) {
        if (frameEnergy(tail[i..][0..160]) > floor) voiced += 1;
    }
    // A short decaying vowel can extend beyond the previous boundary.
    // For a multiword phrase require at least 90 ms of active frames.
    return voiced >= 9;
}

fn isDecayingEcho(previous: []const u8, text: []const u8, audio: []const f32) bool {
    if (audio.len < 1600 or audio.len > 8000 or repeatEdges(previous).n < 4) return false;
    const trim = " =.,!?-:\t\r\n";
    const sentence = std.mem.trimEnd(u8, previous, trim);
    const space = std.mem.lastIndexOfScalar(u8, sentence, ' ') orelse return false;
    if (!std.ascii.eqlIgnoreCase(sentence[space + 1 ..], std.mem.trim(u8, text, trim))) return false;
    // A sustained vowel at the start, falling away to silence, has no
    // second onset. Keep an actual repeated word after a breath.
    const peak = std.mem.max(f32, audio) - std.mem.min(f32, audio);
    if (peak < 0.01 or std.mem.max(f32, audio[0..320]) - std.mem.min(f32, audio[0..320]) < peak * 0.5) return false;
    var quiet: usize = 0;
    var i: usize = 0;
    while (i + 160 <= audio.len) : (i += 160) {
        const frame = audio[i..][0..160];
        if (std.mem.max(f32, frame) - std.mem.min(f32, frame) < 0.045 * peak) quiet += 1 else {
            if (quiet >= 4) return false;
            quiet = 0;
        }
    }
    return quiet >= 6;
}

// An early decoder timestamp can squeeze the end of a sentence into
// its first second, then transcribe that same phrase in the next window.
// Only prefer the second alignment for a complete multi-word suffix when
// the first segment is implausibly dense and the two windows touch.
fn trimCompressedEcho(a: std.mem.Allocator, prev: *Segment, next: []const u8, start: u32, end: u32) !bool {
    if (start != prev.end_ms or end <= start or prev.end_ms <= prev.start_ms) return false;
    const duration = prev.end_ms - prev.start_ms;
    var words: [48][]const u8 = undefined;
    var it = std.mem.tokenizeAny(u8, prev.text, " \n\r\t");
    var n: usize = 0;
    while (it.next()) |w| {
        if (n == words.len) return false;
        words[n] = w;
        n += 1;
    }
    if (n < 6 or n * 1000 < 6 * @as(u64, duration)) return false;
    const m = repeatEdges(next).n;
    if (m < 3 or m >= n or end - start < m * 140) return false;
    var tail = std.mem.tokenizeAny(u8, next, " \n\r\t");
    for (words[n - m .. n]) |w| {
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, w, ".,!?;:"), std.mem.trim(u8, tail.next().?, ".,!?;:"))) return false;
    }
    const cut = n - m;
    if (prev.words.len != 0) {
        if (prev.words.len != n or prev.end_ms -| prev.words[cut].start_ms >= m * 100) return false;
    }
    const remaining = std.mem.trimEnd(u8, prev.text[0 .. @intFromPtr(words[cut].ptr) - @intFromPtr(prev.text.ptr)], " \r\n\t");
    const text = try a.dupe(u8, remaining);
    errdefer a.free(text);
    if (prev.words.len != 0) {
        const kept = try a.dupe(align_mod.WordTiming, prev.words[0..cut]);
        for (prev.words[cut..]) |w| w.deinit(a);
        a.free(prev.words);
        prev.words = kept;
    }
    a.free(prev.text);
    prev.text = text;
    prev.candidate_margin = null;
    prev.confidence_available = false;
    return true;
}

test "a compressed suffix yields to a full neighboring phrase only" {
    const a = std.testing.allocator;
    var prev = Segment{ .id = 0, .start_ms = 0, .end_ms = 1000, .text = try a.dupe(u8, "Please call me back on Friday morning.") };
    defer prev.deinit(a);
    try std.testing.expect(!try trimCompressedEcho(a, &prev, "Back on Friday morning", 1300, 2500));
    try std.testing.expect(!try trimCompressedEcho(a, &prev, "Back on Monday morning", 1000, 2500));
    try std.testing.expect(try trimCompressedEcho(a, &prev, "Back on Friday morning", 1000, 2500));
    try std.testing.expectEqualStrings("Please call me", prev.text);
    try std.testing.expect(!prev.confidence_available);
}

const EdgeRuns = struct {
    first: usize = 0,
    last: usize = 0,
    n: usize = 0,
    fn any(self: EdgeRuns) bool {
        return self.n > 4 and (self.first >= 4 or self.last >= 4);
    }
};
fn repeatEdges(text: []const u8) EdgeRuns {
    var it = std.mem.tokenizeAny(u8, text, delimiters);
    var prev: []const u8 = "";
    var runs = EdgeRuns{};
    while (it.next()) |raw| {
        const w = std.mem.trim(u8, raw, ".,!?:;");
        if (w.len == 0) return .{};
        runs.last = if (std.ascii.eqlIgnoreCase(prev, w)) runs.last + 1 else 1;
        runs.n += 1;
        if (runs.last == runs.n) runs.first = runs.n;
        prev = w;
    }
    return runs;
}

// Compare a short repeated edge with independently separated syllables.
// Require a regular rhythm and a longer, connected phrase on the inside.
// Do not shorten uninterrupted runs or four distinct acoustic pulses.
fn reconcileRepeats(a: std.mem.Allocator, pcm: []const f32, text: *[]u8, words: *[]align_mod.WordTiming) !void {
    const runs = repeatEdges(text.*);
    if (!runs.any() or runs.n != words.len or runs.n > 48 or pcm.len < 16000) return;
    const Pulse = struct { start: usize, end: usize };
    var pulses: [48]Pulse = undefined;
    var n: usize = 0;
    const peak = @max(@abs(std.mem.max(f32, pcm)), @abs(std.mem.min(f32, pcm)));
    var i: usize = 0;
    while (i + 160 <= pcm.len) : (i += 160) {
        var energy: f32 = 0;
        for (pcm[i..][0..160]) |x| energy += x * x;
        if (energy <= 160 * 0.015 * 0.015 * peak * peak) continue;
        if (n == 0 or i - pulses[n - 1].end >= 1280) {
            if (n == pulses.len) return;
            pulses[n] = .{ .start = i, .end = i };
            n += 1;
        }
        pulses[n - 1].end = i + 160;
    }
    if (n < 3 or n >= runs.n) return;
    var skip: [48]bool = @splat(false);
    var drop: usize = 0;
    for ([_]bool{ false, true }) |tail| {
        const run = if (tail) runs.last else runs.first;
        if (run < 4 or run > n + @as(usize, @intFromBool(tail))) continue;
        const isolated = run - 1 - @as(usize, @intFromBool(tail));
        var min: usize = pcm.len;
        var max: usize = 0;
        for (0..isolated) |j| {
            const pulse = pulses[if (tail) n - 1 - j else j];
            min = @min(min, pulse.end - pulse.start);
            max = @max(max, pulse.end - pulse.start);
        }
        const inside = pulses[if (tail) n - 1 - isolated else isolated];
        if (min < 1600 or max * 4 > min * 5 or (inside.end - inside.start) * 2 < 3 * max) continue;
        // Prefer retaining the punctuation and end timestamp of the last word.
        const index = if (tail) runs.n - 2 else run - 2;
        if (words.*[index].approximate) continue;
        skip[index] = true;
        drop += 1;
    }
    if (drop == 0) return;
    return removeAligned(a, text, words, skip[0..runs.n], drop);
}

// Only edit a complete aligned run followed by distinct speech. Never infer
// missing words or shorten a repeated instruction in the connected phrase.
// Two corresponding sets of pauses and three identical lexical lists.
// Only discard a third list compressed against the recording endpoint.
fn trimListEcho(a: std.mem.Allocator, beats: usize, text: *[]u8, words: *[]align_mod.WordTiming) !void {
    const n = words.len;
    if (beats < 6 or beats > 12 or beats % 2 != 0 or n != beats * 3 / 2 or repeatEdges(text.*).n != n) return;
    const width = beats / 2;
    const first = words.*[width - 1].end_ms -| words.*[0].start_ms;
    const last = words.*[n - 1].end_ms -| words.*[beats].start_ms;
    if (last >= width * 180 or @as(u64, last) * 3 >= first) return;
    for (words.*[width..], 0..) |w, i| {
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, w.text, " .,!?"), std.mem.trim(u8, words.*[i].text, " .,!?"))) return;
    }
    var skip: [18]bool = @splat(false);
    @memset(skip[beats..n], true);
    try removeAligned(a, text, words, skip[0..n], n - beats);
}

fn trimAlignedReplay(a: std.mem.Allocator, text: *[]u8, words: *[]align_mod.WordTiming) !void {
    const n = words.len;
    if (n < 8 or n > 48 or n % 2 != 0 or repeatEdges(text.*).n != n) return;
    const mid = n / 2;
    const first = words.*[mid - 1].end_ms -| words.*[0].start_ms;
    const second = words.*[n - 1].end_ms -| words.*[mid].start_ms;
    // Only remove an exact second copy when DTW assigns it less than
    // 80 ms per word and less than a third of the time of the first.
    if (second >= mid * 80 or @as(u64, second) * 3 >= first) return;
    for (words.*[0..mid], words.*[mid..]) |l, r| {
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, l.text, " .,!?"), std.mem.trim(u8, r.text, " .,!?"))) return;
    }
    var skip: [48]bool = @splat(false);
    @memset(skip[mid..n], true);
    try removeAligned(a, text, words, skip[0..n], mid);
}

// A change in emphasis can look like a different final word. Shorten a
// repeated run only if the next decoded word starts before the connected
// clause by at least the minimum pause used to separate the beats (100 ms).
fn alignedOpeningCount(refined: usize, beats: usize, tail_ms: u32, text: []const u8, words: []const align_mod.WordTiming) usize {
    if (refined == beats) return beats;
    const run = repeatEdges(text);
    if (run.n != words.len or run.first >= words.len) return beats;
    return if (words[run.first].start_ms +| 100 <= tail_ms) refined else beats;
}

fn reconcileRhythm(a: std.mem.Allocator, count: usize, tail_ms: u32, text: *[]u8, words: *[]align_mod.WordTiming) !void {
    const run = repeatEdges(text.*);
    if (run.n != words.len or run.n > 48 or run.first <= count or run.first == run.n or count < 2) return;
    if (count == 2 and (run.first != 3 or run.n < 6)) return;
    // The closing instruction may itself start with the repeated word.
    // Protect it when its aligned span covers the new attack.
    var retain = count;
    if (count >= 3) {
        const last = words.*[run.first - 1];
        // DTW can compress one or more earlier copies. Check whether the
        // final copy actually covers the onset, independently of those.
        const covers_onset = last.start_ms <= tail_ms +| 240 and last.start_ms +| 240 >= tail_ms and last.end_ms >= tail_ms +| 100;
        // In a two-word remainder the last attack may be the first
        // word of a three-word clause. A longer remainder already fills
        // the release. Require uncompressed timing throughout in that case.
        const compact_clause = run.n == run.first + 2;
        const well_spaced = for (words.*[0..count]) |w| {
            if (w.end_ms -| w.start_ms < 100) break false;
        } else true;
        if (compact_clause and covers_onset and last.probability >= 0.25) {
            retain += 1;
        } else if (run.first == count + 1 and well_spaced and last.start_ms +| 200 >= tail_ms and last.start_ms <= tail_ms +| 240 and last.end_ms >= tail_ms +| 200) {
            retain += 1;
        }
    }
    if (run.first <= retain) return;
    var skip: [48]bool = @splat(false);
    @memset(skip[retain - 1 .. run.first - 1], true);
    return removeAligned(a, text, words, skip[0..run.n], run.first - retain);
}

fn removeAligned(a: std.mem.Allocator, text: *[]u8, words: *[]align_mod.WordTiming, skip: []const bool, drop: usize) !void {
    const kept = try a.alloc(align_mod.WordTiming, skip.len - drop);
    errdefer a.free(kept);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var it = std.mem.tokenizeAny(u8, text.*, " \r\n\t");
    var j: usize = 0;
    for (words.*, 0..) |w, k| {
        const token = it.next().?;
        if (skip[k]) continue;
        if (j != 0) try out.append(a, ' ');
        try out.appendSlice(a, token);
        kept[j] = w;
        if (k > 0 and skip[k - 1]) kept[j].start_ms = if (j == 0) words.*[0].start_ms else kept[j - 1].end_ms;
        j += 1;
    }
    const cleaned = try out.toOwnedSlice(a);
    for (words.*, 0..) |w, k| if (skip[k]) w.deinit(a);
    a.free(words.*);
    a.free(text.*);
    words.* = kept;
    text.* = cleaned;
}

fn speakerAt(labels: []const u32, offset: u32, start: u32, end: u32) ?u32 {
    // Weight evidence by intersection with the word. Ambiguous turns
    // (including ties) remain unknown.
    const lo = start -| offset;
    const hi = @max(lo +| 1, end -| offset);
    // Weighted majority vote and one verification pass. Unknown time
    // counts against a candidate, including at fractional cell boundaries.
    var best: u32 = diarize_mod.unknown_speaker;
    var weight: u32 = 0;
    const first = @min(lo / 250, labels.len);
    const last = @min((hi +| 249) / 250, labels.len);
    for (first..last) |i| {
        const cell: u32 = @intCast(i * 250);
        const ms = @min(hi, cell +| 250) -| @max(lo, cell);
        if (labels[i] == best) weight += ms else if (ms > weight) {
            best = labels[i];
            weight = ms - weight;
        } else weight -= ms;
    }
    if (best == diarize_mod.unknown_speaker) return null;
    weight = 0;
    for (first..last) |i| if (labels[i] == best) {
        const cell: u32 = @intCast(i * 250);
        weight += @min(hi, cell +| 250) -| @max(lo, cell);
    };
    return if (weight > (hi - lo) / 2) best else null;
}

// If the transcript has one aligned word per leading pulse followed by
// two identical requests, use the measured attack between those groups.
// Keep the cut inside the two neighboring words, never cross another word.
fn adjustHandoff(segments: []Segment, prefix: usize, boundary: u32) void {
    var words: [32]*align_mod.WordTiming = undefined;
    var n: usize = 0;
    var left: ?*Segment = null;
    var right: ?*Segment = null;
    for (segments) |*seg| {
        if (seg.words.len == 0) return;
        for (seg.words) |*w| {
            if (n == words.len) return;
            if (n + 1 == prefix) left = seg;
            if (n == prefix) right = seg;
            words[n] = w;
            n += 1;
        }
    }
    if (prefix == 0 or n <= prefix or (n - prefix) % 2 != 0) return;
    const mid = prefix + (n - prefix) / 2;
    for (words[prefix..mid], words[mid..n]) |l, r| {
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, l.text, " .,!?"), std.mem.trim(u8, r.text, " .,!?"))) return;
    }
    const before = words[prefix - 1];
    const after = words[prefix];
    if (boundary <= before.start_ms or boundary >= after.end_ms or
        boundary > after.start_ms +| 400 or after.start_ms > boundary +| 400) return;
    before.end_ms = boundary;
    after.start_ms = boundary;
    if (left != right) {
        left.?.end_ms = boundary;
        right.?.start_ms = boundary;
    }
}

// Automatic clustering needs enough context to avoid splitting a voice
// on individual phones. A known count allows narrower, faster turn cuts.
fn splitTurns(a: std.mem.Allocator, pcm: []const f32, segments: *std.ArrayList(Segment), opts: diarize_mod.DiarizeOptions, keep_words: bool, speakers: ?*diarize_mod.Speakers, offset: u32) !void {
    if (segments.items.len == 0) return;
    const count = @max(1, (pcm.len + 3999) / 4000);
    const spans = try a.alloc(diarize_mod.SegmentSpan, count);
    defer a.free(spans);
    // Short pause-delimited utterances have little context at either edge.
    // Use a fixed amount of *speech*, shifting edge windows inward.
    const level = @max(0.00008, @min(0.00085, (std.mem.max(f32, pcm) - std.mem.min(f32, pcm)) * 0.002));
    var audible_end = pcm.len;
    while (audible_end >= 160) {
        const frame = pcm[audible_end - 160 .. audible_end];
        if (std.mem.max(f32, frame) - std.mem.min(f32, frame) > level) break;
        audible_end -= 160;
    }
    var audible_start: usize = 0;
    while (audible_start + 160 <= audible_end) {
        const frame = pcm[audible_start..][0..160];
        if (std.mem.max(f32, frame) - std.mem.min(f32, frame) > level) break;
        audible_start += 160;
    }
    var pair: PairedBeats = .{};
    const rhythmic = groupedBeats(pcm, false, &pair) or rhythmicPhrase(pcm);
    const pair_start = pair.start;
    const handoff = pair_start > 0 and opts.num_speakers != 1 and try diarize_mod.registerChange(a, pcm, pair_start);
    var local = opts;
    if (handoff) local.merge_threshold = @max(local.merge_threshold, 0.98);
    const pad: usize = if (opts.num_speakers == 0) 625 else 125;
    const last_word_ms = segments.items[segments.items.len - 1].end_ms -| offset;
    for (spans, 0..) |*span, i| {
        // At a cut, extend toward available context instead of averaging
        // a final syllable against trailing silence. Interior turns stay local.
        const cell = i * 250;
        const lo = audible_start / 16;
        const hi = audible_end / 16;
        if (cell + 250 <= lo or cell >= hi + 125) {
            span.* = .{ .start_ms = 0, .end_ms = 0 };
            continue;
        }
        if (handoff) {
            const cut = pair_start / 16;
            span.* = if (cell + 125 < cut) .{ .start_ms = @intCast(lo), .end_ms = @intCast(cut) } else .{ .start_ms = @intCast(cut), .end_ms = @intCast(hi) };
            continue;
        }
        if (speakers != null and (rhythmic or hi - lo <= 4200)) {
            const width = if (rhythmic) hi - lo else @min(hi - lo, 2200);
            const start = std.math.clamp((cell + 125) -| width / 2, lo, hi - width);
            span.* = .{ .start_ms = @intCast(start), .end_ms = @intCast(start + width) };
            continue;
        }
        const end_cell = i * 250 + 750 >= last_word_ms;
        const left = if (end_cell) @max(pad, 625) else pad;
        const right = if (i < 2 or end_cell) @max(pad, 625) else pad;
        span.* = .{ .start_ms = @intCast(i * 250 -| left), .end_ms = @intCast(@min(pcm.len / 16, i * 250 + 250 + right)) };
    }
    // Identical edge windows are one acoustic observation. Reusing the
    // label avoids repeatedly computing an FFT for the same samples.
    var unique: usize = 0;
    const positions = try a.alloc(usize, count);
    defer a.free(positions);
    for (spans, positions) |span, *position| {
        if (unique == 0 or !std.meta.eql(spans[unique - 1], span)) {
            spans[unique] = span;
            unique += 1;
        }
        position.* = unique - 1;
    }
    const compact = try diarize_mod.diarizeWindow(a, pcm, spans[0..unique], local, speakers);
    defer a.free(compact);
    const labels = try a.alloc(u32, count);
    for (positions, labels) |position, *id| id.* = compact[position];
    defer a.free(labels);
    var output: std.ArrayList(Segment) = .empty;
    errdefer {
        for (output.items) |seg| seg.deinit(a);
        output.deinit(a);
    }
    const boundary = offset +| @as(u32, @intCast(pair_start / 16));
    if (handoff) adjustHandoff(segments.items, pair.count, boundary);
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
            var speaker = if (words.len == 0) speakerAt(labels, offset, seg.start_ms, seg.end_ms) else null;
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
            if (words.len != 0 and (first != 0 or next != words.len)) {
                var score: f32 = 0;
                for (words[first..next]) |word| score += @log(@max(1e-8, word.probability));
                part.avg_logprob = score / @as(f32, @floatFromInt(next - first));
                part.compression_ratio = decoder.compressionRatio(a, part.text);
            }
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
    ids: std.ArrayList(u32) = .empty,
    probabilities: std.ArrayList(f32) = .empty,
    intervals: std.ArrayList(usize) = .empty,
    pub fn deinit(self: *AlignmentScratch, a: std.mem.Allocator) void {
        if (self.kv) |*kv| kv.deinit(a);
        self.ws.deinit(a);
        self.scores.deinit(a);
        self.ids.deinit(a);
        self.probabilities.deinit(a);
        self.intervals.deinit(a);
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
        const text_toks = &self.ids;
        const text_probs = &self.probabilities;
        text_toks.clearRetainingCapacity();
        text_probs.clearRetainingCapacity();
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

        try self.intervals.resize(allocator, 2 * (n_toks + 1));
        const tok_starts = self.intervals.items[0 .. n_toks + 1];
        const tok_ends = self.intervals.items[n_toks + 1 ..];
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
    sp: @import("../model/tokenizer.zig").SpecialTokens,
    tokens: []const u32,
    span_start_ms: u32,
    span_end_ms: u32,
) ![]SubSegmentRange {
    var out: std.ArrayList(SubSegmentRange) = .empty;
    errdefer out.deinit(allocator);

    var seg_start_ms: u32 = span_start_ms;
    var tok_start: usize = 0;
    var has_text = false;

    for (tokens, 0..) |tid, i| {
        if (sp.isTimestamp(tid)) {
            const ts_ms = @min(span_end_ms, span_start_ms +| sp.timestampMs(tid));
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
    try std.testing.expectEqual(400, session.windows.pendingSamples());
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

test "faint background stays with speech but a quiet voiced word keeps its turn" {
    const expect = std.testing.expect;
    const cut = 6400;
    var samples: [cut + 16000]f32 = @splat(0);
    const lead = samples[0..cut];
    const next = samples[cut..];
    @memset(lead, 0.0004);
    try expect(!faintLead(&samples, cut));
    @memset(next[0..160], 0.2);
    try expect(!faintLead(&samples, cut));
    @memset(next, 0.2);
    try expect(faintLead(&samples, cut));
    try expect(!faintLead(&samples, 0));
    try expect(!faintLead(&samples, samples.len));
    try expect(!faintLead(samples[0 .. samples.len - 1], cut));
    @memset(lead[0 .. cut / 2], 0.00001);
    try expect(!faintLead(&samples, cut));
    @memset(lead, 0.0004);
    lead[100] = 0.01;
    try expect(!faintLead(&samples, cut));
    @memset(lead, 0.003);
    try expect(!faintLead(&samples, cut));
    @memset(lead, 0.001);
    @memset(next, 0.05);
    try expect(!faintLead(&samples, cut));
    @memset(next, 0.2);
    for (lead, 0..) |*v, i| {
        const phase = @as(f32, @floatFromInt(i % 100)) * (2 * std.math.pi / 100.0);
        v.* = (8 * @sin(phase) + 6 * @sin(phase * 2)) / 32768.0;
    }
    try expect(!faintLead(&samples, cut));
}

test "a zero token budget fails before touching the model or input" {
    const m: wm_mod.WhisperModel = undefined;
    try std.testing.expectError(error.InvalidArgument, Session.init(std.testing.allocator, &m, .{ .max_tokens = 0 }));
}

/// Encoder frames (20 ms each) to run for a chunk. Dynamic context trims
/// the 30 s window to the speech plus 2 s of silence, and keeps the full
/// window from 26 s on.
///
/// Multilingual Whisper only stops after a short phrase when it sees enough
/// silence behind it: with 3 s of context, `small` read a 0.9 s "They were
/// sweet." three times and then fell back to invented text, and 5 s still
/// repeated a short phrase, so a chunk never gets less than 8 s. Models with
/// a shallow decoder (under 12 layers: tiny, base and large-v3-turbo) still
/// invent text after trimmed audio, even with 10 s: tiny lost 3 points of
/// FLEURS WER and turbo wrote Greek into a Cebuano clip, so they always see
/// the full window.
///
/// English-only models keep at least 3 s. Their recovery checks compare the
/// trimmed reading with a full-context one before accepting a doubtful result.
pub fn encoderContext(h: wm_mod.HParams, samples: usize, dynamic: bool) usize {
    if (!dynamic or samples >= 26 * 16_000) return h.n_audio_ctx;
    const multilingual = @import("../model/tokenizer.zig").SpecialTokens.fromVocabSize(h.n_vocab).is_multilingual;
    if (multilingual and h.n_text_layer < 12) return h.n_audio_ctx;
    return @min(h.n_audio_ctx, @max(@as(usize, if (multilingual) 400 else 150), samples / 320 + 100));
}

test "English-only models trim to three seconds at any decoder depth" {
    var h: wm_mod.HParams = .{ .n_vocab = 51_864 };
    for ([_]u32{ 4, 6, 12, 24 }) |layers| {
        h.n_text_layer = layers;
        try std.testing.expectEqual(150, encoderContext(h, 400, true));
        try std.testing.expectEqual(200, encoderContext(h, 2 * 16_000, true));
        try std.testing.expectEqual(600, encoderContext(h, 10 * 16_000, true));
        try std.testing.expectEqual(1500, encoderContext(h, 26 * 16_000, true));
        try std.testing.expectEqual(1500, encoderContext(h, 400, false));
    }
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

// A little room tone followed by a pause can look like an isolated
// command. Keep these samples in the sentence instead of decoding the
// opening alone. Protect voiced words even at a very low level.
fn faintLead(pcm: []const f32, cut: usize) bool {
    if (cut < 4000 or cut > 9600 or pcm.len > 15 * 16000 or pcm.len < cut + 16000) return false;
    const lead = pcm[0..cut];
    const peak = @max(std.mem.max(f32, lead), -std.mem.min(f32, lead));
    if (peak > 0.006) return false;
    const energy = peakEnergy(lead);
    if (energy > 160 * 0.002 * 0.002) return false;
    const next = pcm[cut..][0..16000];
    const voice = peakEnergy(next);
    if (voice < 160 * 0.02 * 0.02 or energy > voice * 0.01 * 0.01) return false;
    // A brief, softly spoken word can have too few pitched frames
    // for a voice decision. A distinct attack and decay still need
    // their own turn. Require sound spread across most of the lead.
    var quiet: usize = 0;
    const frames = lead.len / 160;
    for (0..frames) |i| {
        if (frameEnergy(lead[i * 160 ..][0..160]) < energy * 0.01) quiet += 1;
    }
    if (quiet * 4 > frames) return false;
    // A single click is insufficient evidence of a louder speaker.
    var strong: usize = 0;
    for (0..100) |i| {
        if (frameEnergy(next[i * 160 ..][0..160]) >= voice * 0.04) strong += 1;
    }
    return strong >= 5 and !@import("../audio/level.zig").hasVoicing(lead, peak);
}

// Look for AC energy to avoid conditioning the decoder on room tone,
// residual DC, or the decaying end of an already timestamped syllable.
// Use a bounded noise floor so quiet speech can still form its own
// turn after a strong one. A long pause is required for short utterances.
fn shortTurn(pcm: []const f32, diarize: bool, after_cut: bool) ?usize {
    if (pcm.len < 16000) return null;
    var peak: f32 = 0;
    var gap: usize = 0;
    var earlier_pauses: usize = 0;
    var i: usize = 0;
    while (i + 5600 <= pcm.len) : (i += 160) {
        const b = pcm[i..][0..160];
        const level = std.mem.max(f32, b) - std.mem.min(f32, b);
        if (level < @max(0.00085, @min(0.006, peak * 0.012))) {
            gap += 160;
            continue;
        }
        if (peak > 0.01 and i - gap >= 4000 and ((earlier_pauses == 0 and gap >= 2240 and i >= 44000 and pcm.len - i < 40000) or
            (diarize and (gap >= 5600 or (after_cut and i < 18000 and gap >= 1920)))))
        {
            const next = pcm[i..][0..5600];
            // Keep one frame of pre-roll after a long pause. The first
            // consonant can start inside the last below-threshold frame.
            if (std.mem.max(f32, next) - std.mem.min(f32, next) > 0.012) return if (gap >= 5600) i - 160 else i - @min(gap / 2, 1600);
        }
        if (peak > 0.01 and gap >= 1760) earlier_pauses += 1;
        gap = 0;
        peak = @max(peak, level);
    }
    return null;
}

// A bounded run of similarly sized pulses followed by a longer connected phrase.
// Do not guess the spoken words from the rhythm. It only constrains search
// and whether a decoder timestamp can safely end the phrase early.
const Rhythm = struct { count: usize, tail: usize, last_pair: usize };
fn plainWord(word: []const u8) bool {
    if (word.len < 2 or word.len > 16) return false;
    for (word) |c| if (!std.ascii.isAlphabetic(c)) return false;
    return true;
}

fn lostClosing(full: EdgeRuns, partial: EdgeRuns) bool {
    return full.first >= 4 and full.n > full.first and
        partial.first == full.first and partial.n == partial.first;
}

fn uncertainRun(decoded: decoder.DecodedChunk, count: usize, eot: u32, contested: bool) ?[]const u8 {
    if (!contested) return null;
    const run = repeatEdges(decoded.text);
    if (run.first != count or run.n < count + 2 or run.n > count + 3) return null;
    var it = std.mem.tokenizeAny(u8, decoded.text, delimiters);
    const word = it.next() orelse return null;
    if (!plainWord(word)) return null;
    for (decoded.tokens, decoded.token_probs) |id, p| {
        if (id < eot) return if (p < 0.55) word else null;
    }
    return null;
}

// Four or more regular beats can be emitted as one stuttered spelling
// or acquire a second repeated pair in a very short closing clause.
// Both warrant more context. Neither authorizes editing the words.
fn brokenOpening(r: Rhythm, samples: usize, text: []const u8, score: f32) bool {
    if (r.count < 4 or samples < r.tail) return false;
    const run = repeatEdges(text);
    if (run.first == 1 and score < -0.8) {
        var tokens = std.mem.tokenizeAny(u8, text, delimiters);
        const first = tokens.next() orelse return false;
        if (first.len < 6 or first[1] != '-' or !std.ascii.isAlphabetic(first[0])) return false;
        for ([_]usize{ 2, 4 }) |i| {
            if (std.ascii.toLower(first[i]) != std.ascii.toLower(first[0]) or first[i + 1] != '-') return false;
        }
        return true;
    }
    if (run.first != r.count or run.n < r.count + 4 or (samples - r.tail) / 16 >= (run.n - r.count) * 300) return false;
    return repeatedOpening(afterRun(text, run.first));
}

fn listReplay(text: []const u8, count: usize, following_ms: usize) bool {
    if (count < 3 or following_ms >= count * 300) return false;
    var words: [48][]const u8 = undefined;
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n.,!?:;");
    var n: usize = 0;
    while (it.next()) |token| {
        if (n == words.len) return false;
        words[n] = token;
        n += 1;
    }
    if (n % 2 != 0 or n / 2 <= count) return false;
    for (words[0 .. n / 2], words[n / 2 .. n]) |left, right| if (!std.ascii.eqlIgnoreCase(left, right)) return false;
    return true;
}

// A repeated opening that resurfaces after a single intervening token
// needs a second acoustic check before its timestamp can move the cursor.
fn repeatedIntrusion(text: []const u8, count: usize) bool {
    var it = std.mem.tokenizeAny(u8, text, delimiters);
    const first = std.mem.trim(u8, it.next() orelse return false, ".,!?:;");
    for (0..count) |_| _ = it.next() orelse return false;
    const resumed = std.mem.trim(u8, it.next() orelse return false, ".,!?:;");
    return std.ascii.eqlIgnoreCase(first, resumed);
}
fn supportedRun(text: []const u8, count: usize, following_ms: usize) bool {
    const run = repeatEdges(text);
    if (run.first != count or run.n <= count or (run.n - count) * 1000 > following_ms * 6) return false;
    var it = std.mem.tokenizeAny(u8, text, delimiters);
    for (0..count) |_| _ = it.next();
    var words: [32][]const u8 = undefined;
    var n: usize = 0;
    while (it.next()) |w| {
        if (n == words.len) return false;
        words[n] = std.mem.trim(u8, w, ".,!?:;");
        n += 1;
    }
    // Multiple repeated words inside a very short tail warrant another
    // search, even when the entire suffix is not an exact duplicate.
    if (n >= 4 and following_ms < n * 300) {
        for (1..n) |i| {
            if (i >= 2 and std.ascii.eqlIgnoreCase(words[i], words[i - 1]) and std.ascii.eqlIgnoreCase(words[i], words[i - 2])) return false;
            if (i >= 3 and std.ascii.eqlIgnoreCase(words[i], words[i - 2]) and std.ascii.eqlIgnoreCase(words[i - 1], words[i - 3])) return false;
        }
    }
    if (n >= 4 and n % 2 == 0 and following_ms < n * 300) {
        for (words[0 .. n / 2], words[n / 2 .. n]) |l, r| {
            if (!std.ascii.eqlIgnoreCase(l, r)) break;
        } else return false;
    }
    return true;
}
pub fn repeatedOpening(text: []const u8) bool {
    return repeatEdges(text).first >= 2;
}
pub fn uncertainCommand(text: []const u8) bool {
    if (repeatEdges(text).n != 1) return false;
    const word = std.mem.trim(u8, text, " .!?\n\t");
    // Short acronyms and truncated names often compete for the same sound.
    return std.mem.endsWith(u8, text, "...") or (word.len >= 3 and std.mem.indexOfNone(u8, word, "ABCDEFGHIJKLMNOPQRSTUVWXYZ") == null);
}
pub fn rhythmMismatch(pcm: []const f32, text: []const u8) bool {
    return openingMismatch(regularPulses(pcm), pcm.len, text);
}
fn openingMismatch(rhythm: ?Rhythm, samples: usize, text: []const u8) bool {
    const r = rhythm orelse return false;
    const edge = repeatEdges(text);
    return r.count >= 3 and edge.first >= 2 and (!supportedRun(text, r.count, (samples - r.tail) / 16) or repeatedIntrusion(text, r.count));
}
/// Connected speech may never fall below the silence floor between
/// repeated syllables. A regular envelope is weak evidence only. Never
/// use this estimate to insert, remove or retime a decoded word.
pub fn connectedRunWarning(pcm: []const f32, text: []const u8) bool {
    return connectedCount(pcm, text) != null;
}
fn connectedCount(pcm: []const f32, text: []const u8) ?usize {
    const run = repeatEdges(text);
    if (run.first < 4 or run.first > 9 or run.n <= run.first or pcm.len < 16000) return null;
    const frame = 160;
    var levels: [500]f32 = undefined;
    const n = @min(levels.len, pcm.len / frame);
    var peak: f32 = 0;
    var last: usize = 0;
    var following = false;
    for (levels[0..n], 0..) |*level, i| {
        const b = pcm[i * frame ..][0..frame];
        level.* = std.mem.max(f32, b) - std.mem.min(f32, b);
        if (level.* < 0.0012) continue;
        if (last != 0 and i - last >= 15) {
            following = true;
            break;
        }
        last = i + 1;
        peak = @max(peak, level.*);
    }
    // Require a real pause and a following phrase, not trailing zeros.
    if (last < 60 or !following) return null;
    var starts: [8]usize = undefined;
    var count: usize = 0;
    var onset: usize = 0;
    var end: usize = 0;
    for (levels[0..last], 0..) |level, i| {
        if (level < peak * 0.3) continue;
        if (end == 0 or i - end >= 6) {
            if (end - onset >= 6) {
                if (count == starts.len) return null;
                starts[count] = onset;
                count += 1;
            }
            onset = i;
        }
        end = i + 1;
    }
    if (end - onset < 6 or count == starts.len) return null;
    starts[count] = onset;
    count += 1;
    if (count < 3 or count >= run.first) return null;
    const period = (onset - starts[0]) / (count - 1);
    if (period < 18 or period > 60) return null;
    for (starts[1..count], starts[0 .. count - 1]) |next, prev| {
        const gap = next - prev;
        if (gap * 5 < period * 4 or gap * 5 > period * 6) return null;
    }
    return count;
}

/// Only accept a complete independent reading with one fewer copy,
/// identical first word and unchanged following phrase.
pub fn supportedCorrection(pcm: []const f32, original: []const u8, other: []const u8) bool {
    const a = repeatEdges(original);
    const b = repeatEdges(other);
    return b.first >= 3 and a.first == b.first + 1 and sameFirst(original, other) and sameWords(afterRun(original, a.first), afterRun(other, b.first)) and connectedCount(pcm, original) == b.first;
}
test "connected peaks can flag an extra token without requiring silent gaps" {
    var samples: [32000]f32 = @splat(0);
    for (0..136) |i| samples[i * 160] = if (i % 34 < 12) 0.5 else 0.05;
    const excess = "on on on on on go home";
    try std.testing.expect(!connectedRunWarning(&samples, excess));
    samples[160 * 160] = 0.2;
    try std.testing.expect(connectedRunWarning(&samples, excess));
    try std.testing.expect(supportedCorrection(&samples, excess, "on on on on go home"));
    try std.testing.expect(!supportedCorrection(&samples, excess, "on on on on go away"));
    try std.testing.expect(!supportedCorrection(&samples, excess, "in in in in go home"));
    try std.testing.expect(!connectedRunWarning(&samples, "on on on on go home"));
    @memset(samples[34 * 160 .. 46 * 160], 0.05);
    try std.testing.expect(!connectedRunWarning(&samples, excess));
}

pub fn rhythmicPhrase(samples: []const f32) bool {
    const r = regularPulses(samples) orelse return false;
    return r.count >= 3;
}

fn commandThreshold(len: usize) f32 {
    // At half a second or less, even a strong token can be a
    // confusable command. Relax the length penalty gradually as acoustic
    // evidence accumulates. The separate onset test ignores punctuation.
    const fraction = @as(f32, @floatFromInt(@min(1600, len -| 8000))) / 1600.0;
    return -0.25 - fraction * 0.45;
}
const delimiters = " \t\r\n.,!?:;";
fn sameFirst(l: []const u8, r: []const u8) bool {
    var a = std.mem.tokenizeAny(u8, l, delimiters);
    var b = std.mem.tokenizeAny(u8, r, delimiters);
    return std.ascii.eqlIgnoreCase(a.next() orelse return false, b.next() orelse return false);
}
fn sameWords(l: []const u8, r: []const u8) bool {
    return sameWordsSeparatedBy(l, r, delimiters);
}
fn sameWordsSeparatedBy(l: []const u8, r: []const u8, separators: []const u8) bool {
    var a = std.mem.tokenizeAny(u8, l, separators);
    var b = std.mem.tokenizeAny(u8, r, separators);
    while (a.next()) |w| if (!std.ascii.eqlIgnoreCase(w, b.next() orelse return false)) return false;
    return b.next() == null;
}
fn endsWithCue(prompt: []const u8, text: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, prompt, delimiters);
    var last = it.next() orelse return true;
    while (it.next()) |w| last = w;
    return sameFirst(last, text);
}
fn afterRun(t: []const u8, n: usize) []const u8 {
    var it = std.mem.tokenizeAny(u8, t, delimiters);
    for (0..n) |_| _ = it.next();
    return it.rest();
}
fn repeatedPhrase(t: []const u8) usize {
    var it = std.mem.tokenizeAny(u8, t, delimiters);
    const a = it.next() orelse return 0;
    const b = it.next() orelse return 0;
    if (std.ascii.eqlIgnoreCase(a, b)) return 0;
    var n: usize = 1;
    while (it.next()) |w| {
        if (!std.ascii.eqlIgnoreCase(w, a) or !std.ascii.eqlIgnoreCase(it.next() orelse return 0, b)) return 0;
        n += 1;
    }
    return if (n >= 3) n else 0;
}
fn activityCount(pcm: []const f32) usize {
    var last: usize = 0;
    var count: usize = 0;
    var i: usize = 0;
    while (i + 160 <= pcm.len) : (i += 160) {
        const b = pcm[i..][0..160];
        if (std.mem.max(f32, b) - std.mem.min(f32, b) < 0.0012) continue;
        if (last == 0 or i - last >= 1600) count += 1;
        last = i + 160;
    }
    return count;
}
pub fn boundedOpening(pcm: []const f32, text: []const u8) []const u8 {
    const r = regularPulses(pcm) orelse return text;
    const run = repeatEdges(text);
    if (r.count < 3 or run.first <= r.count + 1 or run.n <= run.first) return text;
    return afterRun(text, run.first - r.count - 1);
}

// Ignore sample-accurate digital padding around short commands.
// Preserve the onset and up to 160 ms of release. Low-level audio stays intact.
fn commandAudio(pcm: []const f32) []const f32 {
    var start: usize = 0;
    while (start < pcm.len and pcm[start] == 0) start += 1;
    if (start == pcm.len) return pcm;
    const part = pcm[start..];
    if (part.len > 20000 and !std.mem.allEqual(f32, part[20000..], 0)) return pcm;
    var end: usize = 0;
    var i: usize = 0;
    while (i + 160 <= @min(part.len, 20000)) : (i += 160) {
        const frame = part[i..][0..160];
        if (std.mem.max(f32, frame) - std.mem.min(f32, frame) >= 0.0006) end = i + 160;
    }
    if (end == 0) return pcm;
    end = @min(part.len, end + 2560);
    return if (end <= 16800) part[0..end] else pcm;
}

pub fn anchorCommand(part: []const f32, scratch: *[18400]f32) []const f32 {
    if (part.len > 16800) return part;
    var onset: usize = 0;
    while (onset + 16 <= part.len and onset < 4800) : (onset += 16) {
        const b = part[onset..][0..16];
        if (std.mem.max(f32, b) - std.mem.min(f32, b) < 0.004) continue;
        // Leave more pre-roll for a gradual attack. Preserve the attack
        // position when the stream already has ample leading context.
        const pad: usize = if (onset >= 256 and onset < 1360) 1760 else 1360;
        const start = onset -| pad;
        const extra = @min(pad -| onset, scratch.len - part.len);
        @memset(scratch[0..extra], 0);
        @memcpy(scratch[extra..][0 .. part.len - start], part[start..]);
        const end = extra + part.len - start;
        // A gradual attack can leave the end of a short VAD clip too close
        // to the last timestamp. Keep a small release margin in that case.
        const release = if (pad > 1360 and part.len <= 10400) @min(1280, scratch.len - end) else 0;
        @memset(scratch[end..][0..release], 0);
        return scratch[0 .. end + release];
    }
    return part;
}

pub fn hasPulsedOpening(pcm: []const f32) bool {
    return regularPulses(pcm) != null;
}

// Matching duration patterns across two short lists supply context for
// decoding. Do not join arbitrary sequences of isolated replies.
pub fn repeatedList(pcm: []const f32) usize {
    return listIslands(pcm, null);
}

const Island = struct { start: usize, end: usize };

fn listIslands(pcm: []const f32, islands: ?*[12]Island) usize {
    if (pcm.len < 32000 or pcm.len > 128000) return 0;
    var widths: [12]usize = undefined;
    var peaks: [12]f32 = @splat(0);
    var start: usize = 0;
    var end: usize = 0;
    var n: usize = 0;
    var i: usize = 0;
    while (i + 160 <= pcm.len) : (i += 160) {
        const b = pcm[i..][0..160];
        if (std.mem.max(f32, b) - std.mem.min(f32, b) < 0.0012) continue;
        if (end == 0 or i - end >= 1600) {
            if (n == widths.len or (end != 0 and i - end > 5600)) return 0;
            start = i;
            n += 1;
        }
        end = i + 160;
        widths[n - 1] = end - start;
        if (islands) |dst| dst[n - 1] = .{ .start = start, .end = end };
        peaks[n - 1] = @max(peaks[n - 1], std.mem.max(f32, b) - std.mem.min(f32, b));
    }
    if (n < 6 or n % 2 != 0) return 0;
    // Equal lengths alone are weak evidence for identical content.
    if (std.mem.max(usize, widths[0..n]) - std.mem.min(usize, widths[0..n]) <= 320) {
        for (peaks[0 .. n / 2], peaks[n / 2 .. n]) |l, r| if (@max(l, r) > 1.5 * @min(l, r)) return 0;
    }
    for (widths[0 .. n / 2], widths[n / 2 .. n]) |l, r| {
        if (@min(l, r) < 2400 or @max(l, r) > 11200 or @max(l, r) * 5 > @min(l, r) * 6) return 0;
    }
    return n;
}

// DTW can assign most of an intervening silence to the preceding
// numeral. Refine only if every word and both complete lists agree.
fn listToken(raw: []const u8) []const u8 {
    const name = std.mem.trim(u8, raw, delimiters);
    const names = [_][]const u8{ "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine" };
    if (name.len == 1 and std.ascii.isDigit(name[0])) return names[name[0] - '0'];
    return name;
}
fn fitListIslands(pcm: []const f32, words: []align_mod.WordTiming, base_ms: u32, start_ms: u32) ?u32 {
    if (words.len < 6 or words.len > 12 or words.len % 2 != 0) return null;
    const half = words.len / 2;
    for (words[0..half], words[half..]) |l, r| {
        const name = listToken(l.text);
        if (name.len == 0 or !std.ascii.eqlIgnoreCase(name, listToken(r.text))) return null;
    }
    var islands: [12]Island = undefined;
    if (listIslands(pcm, &islands) != words.len or base_ms +| @as(u32, @intCast(islands[0].start / 16)) < start_ms) return null;
    if (islands[words.len - 1].end / 16 > std.math.maxInt(u32) - base_ms) return null;
    for (words, islands[0..words.len]) |*word, bounds| {
        word.start_ms = base_ms +| @as(u32, @intCast(bounds.start / 16));
        word.end_ms = base_ms +| @as(u32, @intCast(bounds.end / 16));
        word.approximate = true;
    }
    return words[words.len - 1].end_ms;
}

const PulseFrames = struct {
    start: usize,
    end: usize,
};

fn pulseDistance(mel: mel_mod.MelSpectrogram, a: PulseFrames, b: PulseFrames) f32 {
    // Compare the spectral shapes of the attack, middle and release.
    // Center each difference across frequencies to discount level changes.
    var total: f32 = 0;
    const bins: f32 = @floatFromInt(mel.n_mels);
    for (0..3) |part| {
        var sum: f32 = 0;
        var sq: f32 = 0;
        for (0..mel.n_mels) |m| {
            const row = mel.data[m * mel.n_frames ..][0..mel.n_frames];
            const delta = pulseLevel(row, a, part) - pulseLevel(row, b, part);
            sum += delta;
            sq += delta * delta;
        }
        total += sq - sum * sum / bins;
    }
    return total / (3 * bins);
}

fn pulseLevel(row: []const f32, pulse: PulseFrames, part: usize) f32 {
    const len = pulse.end - pulse.start;
    const frames = row[pulse.start + part * len / 3 .. pulse.start + (part + 1) * len / 3];
    var sum: f32 = 0;
    for (frames) |x| sum += x;
    return sum / @as(f32, @floatFromInt(frames.len));
}

fn refineOpening(r: Rhythm, pulses: []const PulseFrames, mel: mel_mod.MelSpectrogram) Rhythm {
    // A new command may occupy the last beat of an otherwise regular
    // sequence. Require three similar examples and a clear spectral
    // separation from every one of them before moving the boundary.
    if (r.count < 4 or mel.n_mels == 0 or pulses[r.count - 1].end > mel.n_frames) return r;
    const last = pulses[r.count - 1];
    var within: f32 = 0;
    var between: f32 = 1;
    for (pulses[0 .. r.count - 1], 0..) |pulse, i| {
        between = @min(between, pulseDistance(mel, pulse, last));
        for (pulses[0..i]) |prev| within = @max(within, pulseDistance(mel, pulse, prev));
        // Require an RMS difference of at least 0.1 in normalized
        // log-Mel units and twice the largest difference in the run.
        if (between < 0.01 or between < 4 * within) return r;
    }
    return .{ .count = r.count - 1, .tail = last.start * 160, .last_pair = pulses[r.count - 3].start * 160 };
}

fn regularPulses(pcm: []const f32) ?Rhythm {
    return measurePulses(pcm, null);
}
fn measurePulses(pcm: []const f32, pulses: ?*[8]PulseFrames) ?Rhythm {
    return scanPulses(pcm, pulses, false);
}

// The last sound at a live endpoint can be another short beat, without
// the longer closing phrase required by regularPulses.
pub fn isolatedBeats(pcm: []const f32) usize {
    const run = scanPulses(pcm, null, true) orelse return 0;
    return run.count;
}

pub fn similarBeats(pcm: []const f32, mel: mel_mod.MelSpectrogram) bool {
    var pulses: [8]PulseFrames = undefined;
    const run = scanPulses(pcm, &pulses, true) orelse return false;
    if (mel.n_mels == 0 or pulses[run.count - 1].end > mel.n_frames) return false;
    // Require all attacks, vowels and releases to be close. Even one
    // dissimilar pair can indicate a deliberate change of command.
    for (pulses[0..run.count], 0..) |beat, i| {
        for (pulses[0..i]) |prev| {
            if (!(pulseDistance(mel, beat, prev) <= 0.06 * 0.06)) return false;
        }
    }
    return true;
}

// Require one plain word per isolated turn, including any reused
// turns. An omitted word in one turn and two in another could otherwise
// add up to the expected count. Ties never supply a candidate.
pub fn disputedBeat(text: []const u8, ends: []const usize) ?[]const u8 {
    if (ends.len < 4 or ends.len > 8 or ends[ends.len - 1] != text.len) return null;
    var words: [8][]const u8 = undefined;
    var start: usize = 0;
    for (ends, 0..) |end, i| {
        if (end <= start or end > text.len) return null;
        words[i] = std.mem.trim(u8, text[start..end], delimiters);
        if (!plainWord(words[i])) return null;
        start = end;
    }
    // With only one outlier, the common word must occur at least
    // twice in the first three turns.
    const word = if (std.ascii.eqlIgnoreCase(words[0], words[1])) words[0] else words[2];
    var different: usize = 0;
    for (words[0..ends.len]) |w| different += @intFromBool(!std.ascii.eqlIgnoreCase(w, word));
    return if (different == 1) word else null;
}

// Once all shorter-span retries have failed, two complete readings
// must agree on the run and the following instruction. Another bare
// run is insufficient evidence that decoding escaped the loop.
pub fn confirmsLoopRecovery(loop: []const u8, timed: []const u8, untimed: []const u8) bool {
    const old = repeatEdges(loop);
    const next = repeatEdges(timed);
    return old.first >= 4 and old.first == old.n and next.first >= 3 and
        next.first <= old.first and next.n >= next.first + 2 and
        sameFirst(loop, timed) and sameWords(timed, untimed);
}

test "a failed loop needs agreement on both the count and the closing words" {
    const loop = "go go go go go";
    const full = "Go, go, go, go. Start now.";
    try std.testing.expect(confirmsLoopRecovery(loop, full, "go go go go start now"));
    try std.testing.expect(!confirmsLoopRecovery(loop, full, "go go go start now"));
    try std.testing.expect(!confirmsLoopRecovery(loop, full, "go go go go stop now"));
    try std.testing.expect(!confirmsLoopRecovery(loop, loop, loop));
    try std.testing.expect(!confirmsLoopRecovery("no no no no", full, full));
    try std.testing.expect(!confirmsLoopRecovery("go go go go wait", full, full));
}

pub fn confirmsBeats(text: []const u8, count: usize, word: []const u8) bool {
    const runs = repeatEdges(text);
    return runs.first == count and runs.n == count and sameFirst(text, word);
}

fn scanPulses(pcm: []const f32, pulses: ?*[8]PulseFrames, include_last: bool) ?Rhythm {
    if (pcm.len < 22000 or pcm.len > 128000) return null;
    const threshold = @max(0.00015, @min(0.0012, (std.mem.max(f32, pcm) - std.mem.min(f32, pcm)) * 0.01));
    var start: usize = 0;
    var last: usize = 0;
    var n: usize = 0;
    var width: usize = 0;
    var prior: usize = 0;
    var last_pair: usize = 0;
    var i: usize = 0;
    while (i + 160 <= pcm.len) : (i += 160) {
        const b = pcm[i..][0..160];
        if (std.mem.max(f32, b) - std.mem.min(f32, b) < threshold) continue;
        if (last == 0) start = i else if (i - last >= 1600) {
            const w = last - start;
            if (n == 8 or w < 2400 or w > 12160 or i - last > 6400) return null;
            if (n == 0) width = w else if (w * 3 < width * 2 or w * 2 > width * 3) return null;
            if (pulses) |bounds| bounds[n] = .{ .start = start / 160, .end = last / 160 };
            n += 1;
            last_pair = prior;
            prior = start;
            start = i;
        }
        last = i + 160;
    }
    if (include_last) {
        const w = last - start;
        if (n < 3 or n >= 8 or w < 2400 or w > 12160 or w * 3 < width * 2 or w * 2 > width * 3) return null;
        if (pulses) |bounds| bounds[n] = .{ .start = start / 160, .end = last / 160 };
        return .{ .count = n + 1, .tail = last, .last_pair = prior };
    }
    if (n < 2 or last - start < width * 5 / 4) return null;
    return .{ .count = n, .tail = start, .last_pair = last_pair };
}

// Return a token boundary before the next word, never a byte offset
// inside a subword token. Timestamp tokens also separate words.
fn wordPrefixEnd(tokenizer: anytype, ids: []const u32, count: usize) ?usize {
    var fields: usize = 0;
    var inside = false;
    for (ids, 0..) |id, i| {
        if (id >= tokenizer.special.eot) {
            inside = false;
            continue;
        }
        var continued = false;
        for (tokenizer.tokenBytes(id)) |byte| {
            if (std.mem.indexOfScalar(u8, delimiters, byte) != null) {
                inside = false;
                continue;
            }
            if (!inside) {
                if (fields == count) return if (continued or i == 0) null else i;
                fields += 1;
            }
            continued = true;
            inside = true;
        }
    }
    return null;
}

// Keep two short lists joined by a longer phrase together. The similar
// trailing beats are part of one utterance rather than new speakers.
fn numericPrefixEnd(model: *const wm_mod.WhisperModel, ids: []const u32, count: usize) ?usize {
    var fields: usize = 0;
    var inside = false;
    var cut: usize = 0;
    for (ids, 0..) |id, i| {
        if (id >= model.tokenizer.special.eot) {
            inside = false;
            continue;
        }
        for (model.tokenizer.tokenBytes(id)) |byte| {
            if (std.ascii.isDigit(byte)) {
                if (!inside) fields += 1;
                if (fields > count) return if (cut != 0 and cut <= i) cut else null;
                inside = true;
                cut = i + 1;
            } else if (std.mem.indexOfScalar(u8, delimiters, byte) != null) {
                inside = false;
            } else return null;
        }
    }
    return null;
}

fn numericCarry(text: []const u8, prefix_len: usize) bool {
    var it = std.mem.tokenizeAny(u8, text, delimiters);
    for (0..prefix_len) |_| {
        const tok = it.next() orelse return false;
        if (std.mem.indexOfNone(u8, tok, "0123456789") != null) return false;
    }
    const number = it.next() orelse return false;
    const word = it.next() orelse return false;
    return std.mem.indexOfNone(u8, number, "0123456789") == null and std.ascii.isAlphabetic(word[0]) and
        std.mem.eql(u8, number, it.next() orelse return false) and
        std.ascii.eqlIgnoreCase(word, it.next() orelse return false) and it.next() == null;
}

test "only recheck matched numeric commands after a number series" {
    try std.testing.expect(numericCarry("1, 2, 3, 10 ride, 10 Ride.", 3));
    try std.testing.expect(!numericCarry("1, 2, 3, turn right, turn right.", 3));
    try std.testing.expect(!numericCarry("1, 2, 3, 4 5 4 5", 3));
    try std.testing.expect(!numericCarry("1, 2, 3, 10 m, 11 m", 3));
}

// Two short words beginning with sustained frication can lose both
// onsets when the encoder padding is trimmed. Require two distinct
// bursts, each followed by a vowel, before selecting a joint search.
fn fricativePair(pcm: []const f32) bool {
    const frame = 160;
    if (pcm.len < 110 * frame or pcm.len > 250 * frame) return false;
    const peak = peakEnergy(pcm);
    if (peak < frame * 0.002 * 0.002) return false;
    var first: usize = 0;
    var count: usize = 0;
    var run: usize = 0;
    var i: usize = 0;
    while (i + frame <= pcm.len) : (i += frame) {
        const block = pcm[i..][0..frame];
        if (zeroCrossings(block) >= 80 and frameEnergy(block) >= peak * 0.001) {
            run += 1;
            continue;
        }
        defer run = 0;
        if (run < 6) continue;
        const start = i - run * frame;
        if (run > 25 or count == 2) return false;
        if (count == 0) {
            if (start > 70 * frame or peakEnergy(pcm[0..start]) >= peak * 0.25) return false;
            first = start;
        } else if (start - first < 30 * frame or start - first > 110 * frame or pcm.len - start > 110 * frame) return false;
        var voiced: usize = 0;
        var j = i;
        while (j + frame <= @min(pcm.len, i + 34 * frame)) : (j += frame) {
            const next = pcm[j..][0..frame];
            if (frameEnergy(next) >= peak * 0.04 and zeroCrossings(next) < 48) {
                voiced += 1;
                if (voiced == 5) break;
            } else voiced = 0;
        }
        if (voiced < 5) return false;
        count += 1;
    }
    return count == 2 and run < 6;
}

fn pairedEnding(pcm: []const f32) bool {
    return groupedBeats(pcm, true, null);
}

fn groupedSpeech(pcm: []const f32) bool {
    return groupedBeats(pcm, false, null);
}

const PairedBeats = struct { start: usize = 0, count: usize = 0 };
fn groupedBeats(pcm: []const f32, require_pair: bool, paired_start: ?*PairedBeats) bool {
    var prior: usize = 0;
    if (pcm.len < 32000 or pcm.len > 128000) return false;
    var spans: [12]usize = undefined;
    var n: usize = 0;
    var last: usize = 0;
    var start: usize = 0;
    var i: usize = 0;
    while (i + 160 <= pcm.len) : (i += 160) {
        const b = pcm[i..][0..160];
        if (std.mem.max(f32, b) - std.mem.min(f32, b) < 0.0012) continue;
        if (last == 0 or i - last >= 1600) {
            if (n == spans.len or (last != 0 and i - last > 10400)) return false;
            prior = start;
            start = i;
            n += 1;
        }
        last = i + 160;
        spans[n - 1] = last - start;
    }
    if (n < 4) return false;
    const tail = spans[n - 1];
    const prev = spans[n - 2];
    if (tail < 3200 or tail > 14400 or prev * 4 < tail * 3 or prev * 3 > tail * 4) return false;
    for (spans[0 .. n - 2]) |width| if (width > 16000) return false;
    // A counted list can also lead into two matching longer instructions.
    const prefix = spans[0 .. n - 2];
    const widest = std.mem.max(usize, prefix);
    const shortest = std.mem.min(usize, prefix);
    var sum: usize = 0;
    for (prefix) |width| sum += width;
    if (n >= 5 and shortest >= 2080 and widest * 4 <= shortest * 7 and @min(tail, prev) * 5 * prefix.len >= sum * 6) {
        if (paired_start) |pos| pos.* = .{ .start = prior, .count = prefix.len };
        return true;
    }
    return !require_pair and widest * 2 >= tail * 3;
}

/// Standalone replies were measured only on English-only checkpoints.
/// FLEURS Cebuano and Filipino read a short phrase between pauses inside
/// a sentence, and splitting it there drops the context on both sides.
pub fn replyTurns(use_vad: bool, n_audio_ctx: usize, multilingual: bool) bool {
    return use_vad and n_audio_ctx >= 1000 and !multilingual;
}

/// Return a boundary just before the next onset when one side is a
/// standalone response. Require sustained quiet and a second voiced island.
pub fn isolatedTurn(pcm: []const f32) ?usize {
    return isolatedTurnWithPad(pcm, 1360);
}

pub fn isolatedTurnWithPad(pcm: []const f32, pad: usize) ?usize {
    if (pcm.len < 12000 or groupedSpeech(pcm)) return null;
    if (regularPulses(pcm)) |r| {
        if (r.count > 2 or pcm.len - r.tail < 32000) return null;
    }
    const swing = std.mem.max(f32, pcm) - std.mem.min(f32, pcm);
    const floor = @max(0.0001, @min(0.0012, swing * 0.01));
    var start: usize = 0;
    var last: usize = 0;
    var i: usize = 0;
    while (i + 4000 <= pcm.len) : (i += 160) {
        const b = pcm[i..][0..160];
        if (std.mem.max(f32, b) - std.mem.min(f32, b) < floor) continue;
        if (last == 0) start = i else if (i - last >= 1920 and last - start >= 3600) {
            const short = last - start <= 12800;
            const long = last - start >= 38400;
            const future = pcm[i..][0..4000];
            if ((short or (long and (pcm.len - i < 18000 or i - last >= 2560))) and std.mem.max(f32, future) - std.mem.min(f32, future) > @min(0.003, floor * 3)) {
                if (pad <= 160) return i -| pad;
                // Refine the onset to a millisecond. A release click before
                // the new voice must not determine its mel frame phase.
                var onset = i;
                while (onset < i + 800) : (onset += 16) {
                    const frame = pcm[onset..][0..16];
                    if (std.mem.max(f32, frame) - std.mem.min(f32, frame) >= @min(0.004, floor * 4)) break;
                }
                if (onset == i + 800) onset = i;
                if (long and pcm.len - i >= 18000) {
                    // An ordinary pause between two long phrases is not an
                    // isolated response. Require a second gap around it.
                    var quiet: usize = 0;
                    var j = i + 3200;
                    while (j + 160 <= @min(i + 16000, pcm.len)) : (j += 160) {
                        const block = pcm[j..][0..160];
                        quiet = if (std.mem.max(f32, block) - std.mem.min(f32, block) < floor) quiet + 160 else 0;
                        if (quiet >= 1920) break;
                    }
                    if (quiet < 1920) {
                        if (last - start >= 43200 and i - last >= 2560) return onset - @min(pad, onset - last);
                        last = i + 160;
                        continue;
                    }
                }
                // A small release before the next attack can be part of
                // the preceding word. Keep it on that side of the cut.
                return onset - @min(pad, onset - last);
            }
        }
        last = i + 160;
    }
    return null;
}

pub fn acousticTurn(pcm: []const f32) ?usize {
    return findAcousticTurn(pcm, true, true);
}

// Within connected speech a short breath is a poor boundary. Keep both
// phrases in context unless we need separate speakers or the level changes.
// The 400 ms pause rule was measured only on English-only checkpoints.
// Read Filipino and Cebuano pause that long inside a sentence, and each
// half then decodes without the other, so multilingual models skip it.
fn findAcousticTurn(pcm: []const f32, separate_phrases: bool, long_pauses: bool) ?usize {
    const frame = 160;
    if (pcm.len < 2 * 16000) return null;
    var peak: f32 = 0;
    var pause: usize = 0;
    var floor: f32 = 1;
    var pause_peak: f32 = 0;
    var pos: usize = 0;
    while (pos + 16000 <= pcm.len) : (pos += frame) {
        const b = pcm[pos..][0..frame];
        const swing = std.mem.max(f32, b) - std.mem.min(f32, b);
        // A nonzero background can sit just above the peak-relative gate.
        // Only lift it for a low floor well below a strong local speaker.
        floor = @min(floor, swing);
        const noise_gate = if (floor < 0.006 and peak > floor * 40) floor * 1.2 else 0;
        if (swing < @max(noise_gate, 0.00085, @min(0.006, peak * 0.012))) {
            pause += frame;
            pause_peak = @max(pause_peak, swing);
            continue;
        }
        if (pos >= 16000 and peak > 0.0006 and pause >= 1280) {
            // A pause that settles at a steady, nonzero noise floor can
            // separate speakers even when their peak levels match. Keep
            // the second onset independent of the preceding sentence.
            const steady_background = noise_gate > 0.00085 and pause_peak <= floor * 1.25;
            if ((separate_phrases or steady_background or (long_pauses and pause >= 6400)) and
                ((pause >= 2240 and pos >= 44000 and pcm.len - pos >= 40000) or (pause >= 4000 and pos >= 32000 and pcm.len - pos >= 64000))) return pos - @min(pause / 2, 1600);
            const future = pcm[pos..][0..12000];
            const next = std.mem.max(f32, future) - std.mem.min(f32, future);
            if (next > 0.001 and (peak > 10 * next or next > 10 * peak)) return pos - @min(pause / 2, 1600);
        }
        peak = @max(peak, swing);
        pause = 0;
        pause_peak = 0;
    }
    return quietTurn(pcm);
}

/// Split at a pause only when sustained activity resumes at a very
/// different level. Independent windows avoid normalizing the quiet turn
/// against the loud one. Frame variation rejects a constant noise floor.
pub fn quietTurn(pcm: []const f32) ?usize {
    const frame = 320;
    if (pcm.len < 2 * 16000) return null;
    var loud: f32 = 0;
    var pause: usize = 0;
    var quiet: usize = 0;
    var first: usize = 0;
    var blocks: usize = 0;
    var peak: f32 = 0;
    var floor: f32 = 1;
    var pos: usize = 0;
    while (pos + frame <= pcm.len) : (pos += frame) {
        const chunk = pcm[pos..][0..frame];
        const level = std.mem.max(f32, chunk) - std.mem.min(f32, chunk);
        loud = @max(loud, level);
        if (level > loud * 0.055 or loud < 0.025) {
            pause = 0;
            quiet = 0;
            blocks = 0;
            peak = 0;
            floor = 1;
            continue;
        }
        if (quiet == 0 and level < @max(0.0001, loud * 0.0008)) {
            pause += 1;
            continue;
        }
        if (pause < 2 or pos < 16000) continue;
        if (quiet == 0) first = pos;
        quiet += 1;
        if (level > 0.0003) {
            peak = @max(peak, level);
            floor = @min(floor, level);
            blocks += 1;
        }
        if (quiet >= 45 and blocks >= 16 and peak >= floor * 3 and peak >= 0.001) return first - @min(pause * frame / 2, 1600);
    }
    return null;
}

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

test "one final word requires an intact prefix and a new lexical item" {
    const expect = std.testing.expect;
    const prefix = "They carried the box through the";
    try expect(oneFinalWord(prefix, prefix ++ " doorway."));
    try expect(!oneFinalWord(prefix, prefix ++ " box."));
    try expect(!oneFinalWord(prefix, prefix ++ " two doors."));
    try expect(!oneFinalWord(prefix, prefix ++ " 1000."));
    try expect(!oneFinalWord(prefix, "They carried a box through the doorway."));
    try expect(!oneFinalWord(prefix, prefix));
}

test "terminal speech must cross the cut without a gap to a new reply" {
    const expect = std.testing.expect;
    const frame = 160;
    const cut = 16000;
    var pcm: [cut + 90 * frame]f32 = @splat(0.1);
    @memset(pcm[cut + 70 * frame ..], 0);
    try expect(connectedTail(&pcm, cut));
    try expect(!connectedTail(&pcm, cut - 1));
    try expect(!connectedTail(&pcm, pcm.len));
    @memset(pcm[cut + 8 * frame .. cut + 14 * frame], 0);
    try expect(connectedTail(&pcm, cut));
    @memset(pcm[cut + 8 * frame .. cut + 26 * frame], 0);
    try expect(!connectedTail(&pcm, cut));
    @memset(pcm[cut..], 0);
    try expect(!connectedTail(&pcm, cut));
}

test "quiet background review protects soft replies and partial last frames" {
    const expect = std.testing.expect;
    const frame = 160;
    const cut = 16000;
    var pcm: [cut + 81 * frame]f32 = @splat(0.1);
    @memset(pcm[cut..], 0.001);
    pcm[cut + 10 * frame] = 0;
    try expect(steadyBackground(pcm[0 .. cut + 20 * frame + 7], cut, .ending));
    try expect(!steadyBackground(&pcm, cut, .ending));
    try expect(!steadyBackground(&pcm, pcm.len, .ending));
    try expect(!steadyBackground(&pcm, 0, .ending));
    try expect(!steadyBackground(pcm[0 .. cut + 9 * frame], cut, .ending));
    @memset(pcm[cut - 40 * frame .. cut], 0.005);
    try expect(!steadyBackground(pcm[0 .. cut + 20 * frame], cut, .ending));
    try expect(!steadyBackground(pcm[0 .. cut + 20 * frame], cut, .clause));
    @memset(pcm[cut - 40 * frame .. cut], 0.1);
    @memset(pcm[cut..], 0.0025);
    try expect(steadyBackground(pcm[0 .. cut + 50 * frame], cut, .clause));
    try expect(!steadyBackground(pcm[0 .. cut + 50 * frame + 1], cut, .clause));
    try expect(!steadyBackground(pcm[0 .. cut + 50 * frame], cut, .ending));
    @memset(pcm[cut..], 0.001);
    @memset(pcm[cut .. cut + 8 * frame], 0.0001);
    try expect(!steadyBackground(pcm[0 .. cut + 24 * frame], cut, .ending));
    @memset(pcm[cut .. cut + 8 * frame], 0);
    try expect(!steadyBackground(pcm[0 .. cut + 24 * frame], cut, .ending));
    @memset(pcm[cut..], 0.001);
    pcm[cut + 20 * frame] = 0.5;
    try expect(!steadyBackground(pcm[0 .. cut + 20 * frame + 1], cut, .ending));
    @memset(pcm[0..cut], 0.001);
    try expect(!steadyBackground(pcm[0 .. cut + 20 * frame], cut, .ending));
}

test "extended fading word needs a settled floor through the entire tail" {
    const expect = std.testing.expect;
    const frame = 160;
    const cut = 16000;
    const release = cut + 20 * frame;
    var pcm: [cut + 121 * frame]f32 = @splat(0.1);
    @memset(pcm[release..], 0.0002);
    const longest = pcm[0 .. cut + 120 * frame];
    try expect(fadingWordEnd(longest, cut) == release);
    try expect(fadingWordEnd(&pcm, cut) == null);
    @memset(pcm[cut + 110 * frame ..], 0.001);
    try expect(fadingWordEnd(longest, cut) == null);
}

test "a fading end tolerates a single dip but not a softer answer" {
    const expect = std.testing.expect;
    const frame = 160;
    const cut = 16000;
    var pcm: [cut + 50 * frame]f32 = @splat(0.1);
    try expect(fadingWordEnd(&pcm, cut) == null);
    const finish = cut + 15 * frame;
    @memset(pcm[finish..], 0.001);
    @memset(pcm[finish + 6 * frame .. finish + 7 * frame], 0);
    try expect(fadingWordEnd(&pcm, cut).? == finish);
    try expect(fadingWordEnd(&pcm, 0) == null);
    try expect(fadingWordEnd(&pcm, pcm.len) == null);
    @memset(pcm[finish + 8 * frame .. finish + 20 * frame], 0);
    @memset(pcm[finish + 20 * frame ..], 0.002);
    try expect(fadingWordEnd(&pcm, cut) == null);
    @memset(pcm[finish + 20 * frame ..], 0.05);
    try expect(fadingWordEnd(&pcm, cut) == null);
    @memset(pcm[cut..], 0.001);
    try expect(fadingWordEnd(&pcm, cut) == null);
}

test "paired frication requires two separate voiced cores" {
    const expect = std.testing.expect;
    const frame = 160;
    var pcm: [160 * frame]f32 = @splat(0);
    try expect(!fricativePair(&pcm));
    for ([_]usize{ 20, 90 }) |start| {
        const attack = pcm[start * frame ..][0 .. 9 * frame];
        for (attack, 0..) |*x, i| x.* = if (i % 2 == 0) 0.04 else -0.04;
        try expect(!fricativePair(&pcm));
        for (pcm[(start + 14) * frame ..][0 .. 12 * frame], 0..) |*x, i| x.* = if (i % 80 < 40) 0.1 else -0.1;
    }
    try expect(fricativePair(&pcm));
    try expect(!fricativePair(pcm[0 .. 100 * frame]));
    @memset(pcm[20 * frame .. 29 * frame], 0);
    try expect(!fricativePair(&pcm));
}

test "crossing syllable needs a sustained onset near the cut and a limited tail" {
    const expect = std.testing.expect;
    const frame = 160;
    const cut = 16000;
    var pcm: [cut + 61 * frame]f32 = @splat(0);
    @memset(pcm[0 .. cut + 7 * frame], 0.1);
    try expect(crossingSyllable(pcm[0 .. cut + 22 * frame], cut).?.release == null);
    try expect(crossingSyllable(pcm[0 .. cut + 21 * frame], cut) == null);
    try expect(crossingSyllable(pcm[0 .. cut + 60 * frame], cut) != null);
    try expect(crossingSyllable(&pcm, cut) == null);
    try expect(crossingSyllable(&pcm, 0) == null);
    try expect(crossingSyllable(&pcm, pcm.len) == null);
    @memset(pcm[cut - 5 * frame .. cut], 0);
    try expect(crossingSyllable(pcm[0 .. cut + 35 * frame], cut) == null);
    @memset(pcm[0..cut], 0.1);
    @memset(pcm[cut .. cut + 5 * frame], 0);
    try expect(crossingSyllable(pcm[0 .. cut + 35 * frame], cut) == null);
}

test "crossing syllable distinguishes a stop from a soft reply or another burst" {
    const expect = std.testing.expect;
    const frame = 160;
    const cut = 16000;
    var pcm: [cut + 40 * frame]f32 = @splat(0);
    @memset(pcm[0 .. cut + 14 * frame], 0.1);
    const attack = cut + 20 * frame;
    const release = attack + 3 * frame;
    for (pcm[attack..release], 0..) |*v, i| v.* = if (i % 4 < 2) -0.009 else 0.009;
    try std.testing.expectEqual(@as(?usize, release), crossingSyllable(&pcm, cut).?.release);
    try expect(crossingSyllable(pcm[0 .. release + 3 * frame], cut) == null);
    @memset(pcm[release + 6 * frame .. release + 10 * frame], 0.002);
    try expect(crossingSyllable(&pcm, cut) == null);
    @memset(pcm[release..], 0);
    @memcpy(pcm[release + 6 * frame .. release + 9 * frame], pcm[attack..release]);
    try expect(crossingSyllable(&pcm, cut) == null);
    @memset(pcm[release..], 0);
    for (pcm[attack..release], 0..) |*v, i| v.* = if (i % 40 < 20) -0.009 else 0.009;
    try expect(crossingSyllable(&pcm, cut) == null);
    for (pcm[attack .. attack + 10 * frame], 0..) |*v, i| v.* = if (i % 4 < 2) -0.009 else 0.009;
    try expect(crossingSyllable(&pcm, cut) == null);
}

test "crossing syllable keeps words through quoted speech and limits short commands" {
    const expect = std.testing.expect;
    const line = "Did she find the map?";
    const suffix = EndingWords.parse(line, 240, true).?;
    try expect(suffix.endsInStop());
    try expect(suffix.sameSentence(line, "Did she find the map?\""));
    try expect(!suffix.sameSentence(line, "Did he find the map?"));
    try expect(!suffix.sameSentence(line, "Did she find the map? Yep."));
    try expect(!suffix.sameSentence("We can't go back.", "We cant go back."));
    try expect(!suffix.sameSentence("A well-made fine map.", "A well made fine map."));
    try expect(EndingWords.parse(line, 240, false) == null);
    try expect(EndingWords.parse("Go right now.", 240, true) == null);
    try expect(EndingWords.parse("Keep the card for me.", 300, true).?.endsInStop() == false);
    try expect(EndingWords.parse("Try again. Try again. Try again.", 300, true) == null);
}

test "crossing syllable must gain substantial exact time beyond the original close" {
    const expect = std.testing.expect;
    const suffix = EndingWords.parse("Please take the map.", 240, true).?;
    var prev = "the".*;
    var last = "map.".*;
    var alignment: [4]align_mod.WordTiming = @splat(.{ .text = &.{}, .start_ms = 0, .end_ms = 40, .probability = 1 });
    alignment[2] = .{ .text = &prev, .start_ms = 600, .end_ms = 870, .probability = 1 };
    alignment[3] = .{ .text = &last, .start_ms = 880, .end_ms = 980, .probability = 1 };
    try expect(suffix.supports(&alignment, 1000, 1000));
    alignment[3].start_ms = 879;
    try expect(!suffix.supports(&alignment, 1000, 1000));
    alignment[3].start_ms = 980;
    alignment[3].end_ms = 1200;
    try expect(suffix.supports(&alignment, 1000, 1240));
    alignment[3].start_ms = 981;
    try expect(!suffix.supports(&alignment, 1000, 1240));
    alignment[3].start_ms = 880;
    alignment[3].end_ms = 1199;
    try expect(!suffix.supports(&alignment, 1000, 1240));
    alignment[3].end_ms = 1200;
    alignment[3].approximate = true;
    try expect(!suffix.supports(&alignment, 1000, 1240));
}

test "displaced endings require a distinct word or substantial pair" {
    const expect = std.testing.expect;
    try expect(EndingWords.parse("Ready for the weekend.", 500, false) != null);
    try expect(EndingWords.parse("Ready for the weekend.", 1200, false) == null);
    try expect(EndingWords.parse("I have packed the weekend luggage.", 1200, false).?.pair);
    try expect(EndingWords.parse("I have packed the wet bag.", 1200, false) == null);
    try expect(EndingWords.parse("Next.", 500, false) == null);
    try expect(EndingWords.parse("Take the last 2 items.", 500, false) == null);
    try expect(EndingWords.parse("Hurry hurry please.", 500, false) == null);
    try expect(EndingWords.parse("Try again. Try again. Try again.", 500, false) == null);
    try expect(EndingWords.parse("Have a seat by the door before we start.", 500, false) == null);
}

test "displaced ending requires a squeezed cut and a later exact alignment" {
    const expect = std.testing.expect;
    const suffix = EndingWords.parse("Travel safely.", 600, false).?;
    var first = "Travel".*;
    var last = "safely!".*;
    var aligned = [_]align_mod.WordTiming{
        .{ .text = &first, .start_ms = 0, .end_ms = 840, .probability = 0.8 },
        .{ .text = &last, .start_ms = 850, .end_ms = 980, .probability = 0.9 },
    };
    try expect(suffix.supports(&aligned, 1000, 1000));
    aligned[1].start_ms -= 1;
    try expect(!suffix.supports(&aligned, 1000, 1000));
    aligned[1].start_ms = 900;
    aligned[1].end_ms = 1500;
    try expect(suffix.supports(&aligned, 1000, 1600));
    try expect(!suffix.supports(&aligned, 1000, 1499));
    try expect(!suffix.supports(&aligned, 1000, 1801));
    try expect(!suffix.supports(aligned[0..1], 1000, 1600));
    aligned[1].approximate = true;
    try expect(!suffix.supports(&aligned, 1000, 1600));
    aligned[1].approximate = false;
    aligned[0].end_ms = 901;
    try expect(!suffix.supports(&aligned, 1000, 1600));
    aligned[0].end_ms = 900;
    last[0] = 'b';
    try expect(!suffix.supports(&aligned, 1000, 1600));
}

test "both displaced words must move past the original timestamp" {
    const expect = std.testing.expect;
    const suffix = EndingWords.parse("We met at the station entrance.", 1200, false).?;
    var first = "station".*;
    var last = "entrance.".*;
    var aligned: [6]align_mod.WordTiming = @splat(.{ .text = &.{}, .start_ms = 0, .end_ms = 20, .probability = 1 });
    aligned[4] = .{ .text = &first, .start_ms = 1880, .end_ms = 1940, .probability = 0.9 };
    aligned[5] = .{ .text = &last, .start_ms = 1940, .end_ms = 2000, .probability = 0.9 };
    try expect(suffix.supports(&aligned, 2000, 2000));
    aligned[4].start_ms -= 1;
    try expect(!suffix.supports(&aligned, 2000, 2000));
    aligned[4].end_ms = 2420;
    aligned[5].start_ms = 2420;
    aligned[5].end_ms = 2980;
    try expect(!suffix.supports(&aligned, 2000, 3200));
    aligned[4].start_ms = 2040;
    try expect(suffix.supports(&aligned, 2000, 3200));
    aligned[4].approximate = true;
    try expect(!suffix.supports(&aligned, 2000, 3200));
}

test "displaced sibilant ends before a fresh vowel" {
    const expect = std.testing.expect;
    const frame = 160;
    var pcm: [13 * frame]f32 = undefined;
    for (&pcm, 0..) |*v, i| v.* = if (i % 2 == 0) -0.01 else 0.01;
    try expect(finalFrication(&pcm, frame, "Books."));
    try expect(!finalFrication(&pcm, frame, "Book."));
    try expect(!finalFrication(&pcm, frame, " ."));
    try expect(!finalFrication(&pcm, 0, "Books."));
    try expect(!finalFrication(&pcm, pcm.len, "Books."));
    try expect(!finalFrication(&pcm, 8 * frame, "Books."));
    @memset(pcm[10 * frame ..], 0.2);
    try expect(!finalFrication(&pcm, frame, "Books."));
}

test "displaced release stops on a new attack after a pause" {
    const expect = std.testing.expect;
    const frame = 160;
    const at = 16000;
    var pcm: [at + 30 * frame]f32 = @splat(0);
    for (pcm[0 .. at + 4 * frame], 0..) |*v, i| v.* = if (i % 12 < 6) -0.1 else 0.1;
    try std.testing.expectEqual(@as(?usize, at + 4 * frame), settledEnding(&pcm, 1000, "Late."));
    try std.testing.expectEqual(@as(?usize, pcm.len), settledEnding(&pcm, 1300, "Late."));
    try expect(settledEnding(&pcm, 1301, "Late.") == null);
    for (pcm[at + 10 * frame .. at + 20 * frame], 0..) |*v, i| v.* = if (i % 8 < 4) -0.05 else 0.05;
    try expect(settledEnding(&pcm, 1000, "Late.") == null);
}

test "a clipped word needs evidence of a complete loop without new wording" {
    const expect = std.testing.expect;
    const phrase = "She saw the birds in flight.";
    const first = SentenceWords.parse(phrase).?;
    try expect(loopsSentence(&first, phrase ++ " " ++ phrase ++ " She saw"));
    try expect(!loopsSentence(&first, phrase ++ " She saw the birds"));
    try expect(!loopsSentence(&first, phrase ++ " " ++ phrase ++ " Then"));
    try expect(!loopsSentence(&first, phrase ++ " She saw the birds at home."));
}

test "a quiet clause tail requires low absolute and relative levels" {
    var pcm: [24001]f32 = @splat(0);
    const expect = std.testing.expect;
    try expect(!quietClauseTail(&pcm, 16001));
    pcm[14000] = 0.8;
    pcm[16001] = 0.0005;
    try expect(quietClauseTail(&pcm, 16001));
    try expect(!quietClauseTail(&pcm, 16000));
    try expect(!quietClauseTail(&pcm, pcm.len));
    pcm[18000] = -0.002;
    try expect(!quietClauseTail(&pcm, 16001));
    pcm[18000] = 0;
    pcm[14000] = 0.1;
    try expect(!quietClauseTail(&pcm, 16001));
}

test "fast early endings use the existing expansion threshold" {
    const text = "The doors will close at the next station.";
    try std.testing.expect(earlySentence(text, 1900, 2400));
    try std.testing.expect(!earlySentence(text, 2000, 2600));
    try std.testing.expect(!earlySentence(text, 1900, 2300));
    try std.testing.expect(!earlySentence("The doors will close.", 800, 2300));
    try std.testing.expect(!earlySentence(text, 1900, 10001));
}

fn testClause(text: []const u8, end: u32) ?ClauseCopy {
    const parsed = SentenceWords.parse(text) orelse return null;
    return crowdedClause(text, &parsed, end);
}

test "whole clause review requires crowded matching phrases" {
    const expect = std.testing.expect;
    const first = "Please stay near the gate";
    const doubled = first ++ ", and please stay near the gate.";
    const clause = testClause(doubled, 2500).?;
    try expect(sameWords(first, clause.first));
    try expect(!sameWords(first ++ " and", clause.first));
    try expect(clause.width == 5 and clause.total == 11);
    try expect(testClause("There in the garden. These in the garden.", 1900) != null);
    try expect(testClause("Wait by the gate. Wait by the gate.", 2000) != null);
    try expect(testClause("Wait by me. Wait by me.", 1500) != null);
    try expect(testClause("Wait by me. Wait by me.", 1501) == null);
    try expect(testClause(doubled, 2751) == null);
    try expect(testClause(doubled, 999) == null);
    for ([_][]const u8{
        "Wait by me. And wait by me.",
        "There we go. These we go.",
        "Wait by the gate. Wait by the door.",
        "Keep the door open. Leave the door open.",
        "Wait by the gate. Don't wait by the gate.",
        "Wait by the gate. And leave by the gate.",
        "Wait by gate 4. Wait by gate 4.",
        "Go go to the gate. Go go to the gate.",
        "Wait by the gate. Wait by the gate. Please.",
    }) |text| try expect(testClause(text, 1500) == null);
}

test "clause alignment preserves a plausible second copy and rejects uncertain timing" {
    const expect = std.testing.expect;
    const clause = testClause("Wait by the door. Wait by the door.", 1900).?;
    var aligned: [8]align_mod.WordTiming = undefined;
    for (&aligned, 0..) |*word, i| {
        const start: u32 = @intCast(if (i < 4) i * 200 else 800 + (i - 4) * 40);
        word.* = .{ .text = &.{}, .probability = 0.9, .start_ms = start, .end_ms = start + @as(u32, if (i < 4) 200 else 40) };
    }
    try expect(compressedCopy(&aligned, clause));
    try expect(!compressedCopy(aligned[0..7], clause));
    aligned[6].approximate = true;
    try expect(!compressedCopy(&aligned, clause));
    aligned[6].approximate = false;
    aligned[7].end_ms = 1200;
    try expect(!compressedCopy(&aligned, clause));
    aligned[7].end_ms = aligned[7].start_ms;
    try expect(!compressedCopy(&aligned, clause));
    aligned[7].end_ms = 960;
    aligned[7].start_ms -= 1;
    try expect(!compressedCopy(&aligned, clause));
}

test "crowded clauses use the shortest whole repeated unit" {
    const expect = std.testing.expect;
    const triple = testClause("Bring the map, bring the map. Bring the map!", 2250).?;
    try expect(triple.width == 3 and triple.total == 9 and triple.exact and sameWords(triple.first, "Bring the map"));
    try expect(testClause("Bring the map, bring the map. Bring the map!", 2251) == null);
    const line = "We saw the lake. ";
    const four = testClause(line ++ line ++ line ++ line, 4000).?;
    try expect(four.width == 4 and four.total == 16 and four.exact and sameWords(four.first, line));
    try expect(testClause(line ++ line ++ "We saw a lake.", 2600) == null);
    try expect(testClause(line ++ line ++ line ++ "Today.", 2600) == null);
    const command = "Turn left. Turn left. Turn left. Turn left.";
    const commands = SentenceWords.parse(command).?;
    try expect(exactClause(command, &commands, 2000) == null);
    try expect(testClause(command, 2000) == null);
    try expect(testClause("Read page 5. " ++ "Read page 5. " ++ "Read page 5. ", 2000) == null);
}

test "clause activity rejects a missing middle or a lone attack" {
    const expect = std.testing.expect;
    var pcm: [3 * 1600]f32 = @splat(0);
    try expect(!clauseActivity(&pcm));
    @memset(pcm[0..160], 0.5);
    try expect(!clauseActivity(&pcm));
    @memset(pcm[3200..3360], 0.3);
    @memset(pcm[1600..1760], 0.002);
    try expect(!clauseActivity(&pcm));
    @memset(pcm[1600..1760], 0.1);
    try expect(clauseActivity(&pcm));
}

test "separate clauses must cover the window without short or overlapping copies" {
    const expect = std.testing.expect;
    var ranges: [3]SubSegmentRange = undefined;
    for (&ranges, 0..) |*r, i| {
        const start: u32 = @intCast(i * 1000);
        r.* = .{ .tok_start = 0, .tok_end = 3, .start_ms = start, .end_ms = start + 900 };
    }
    try expect(separateClauses(&ranges, 3, 3100));
    try expect(!separateClauses(&ranges, 4, 3100));
    try expect(!separateClauses(&ranges, 3, 3101));
    try expect(!separateClauses(&ranges, 3, 2800));
    ranges[1].start_ms = 899;
    try expect(!separateClauses(&ranges, 3, 3100));
    ranges[1].start_ms = 1101;
    try expect(!separateClauses(&ranges, 3, 3100));
    ranges[1].start_ms = 1000;
    ranges[1].end_ms = 1799;
    try expect(!separateClauses(&ranges, 3, 3100));
    ranges[1].end_ms = 900;
    try expect(!separateClauses(&ranges, 3, 3100));
}

test "fallback clause needs an exact dense copy with a collapsed opening" {
    const expect = std.testing.expect;
    const doubled = "See you tomorrow. See you tomorrow!";
    const parsed = SentenceWords.parse(doubled).?;
    const clause = exactClause(doubled, &parsed, 2000).?;
    try expect(clause.exact and clause.width == 3 and clause.total == 6);
    try expect(exactClause(doubled, &parsed, 2001) == null);
    try expect(exactClause(doubled, &parsed, 999) == null);
    for ([_][]const u8{ "See you tomorrow. See me tomorrow!", doubled ++ " Again.", "Please come here. And please come here." }) |text| {
        const p = SentenceWords.parse(text).?;
        try expect(exactClause(text, &p, 1500) == null);
    }
    const edges = [_]u32{ 220, 940, 1380, 1560, 1580, 1600, 1900 };
    var aligned: [6]align_mod.WordTiming = undefined;
    for (&aligned, 0..) |*word, i|
        word.* = .{ .text = &.{}, .probability = 0.9, .start_ms = edges[i], .end_ms = edges[i + 1] };
    try expect(compressedCopy(&aligned, clause));
    aligned[5].end_ms += 1;
    try expect(!compressedCopy(&aligned, clause));
    aligned[5].end_ms = 1900;
    aligned[5].start_ms = 1641;
    try expect(!compressedCopy(&aligned, clause));
    aligned[5].start_ms = 1600;
    aligned[4].approximate = true;
    try expect(!compressedCopy(&aligned, clause));
    aligned[4].approximate = false;
    aligned[0].start_ms = 600;
    try expect(!compressedCopy(&aligned, clause));
}

test "each extra clause must be compressed and exactly aligned" {
    const expect = std.testing.expect;
    const clause = testClause("We saw the lake. " ++ "We saw the lake. " ++ "We saw the lake. ", 3000).?;
    var aligned: [12]align_mod.WordTiming = undefined;
    for (&aligned, 0..) |*word, i| {
        const start: u32 = @intCast(if (i < 4) i * 300 else 1200 + (i - 4) * 40);
        word.* = .{ .text = &.{}, .probability = 0.9, .start_ms = start, .end_ms = start + @as(u32, if (i < 4) 300 else 40) };
    }
    try expect(compressedCopy(&aligned, clause));
    aligned[9].approximate = true;
    try expect(!compressedCopy(&aligned, clause));
    aligned[9].approximate = false;
    // The two extra clauses together still average under 60 ms per word.
    aligned[11].end_ms = 1600;
    try expect(compressedCopy(&aligned, clause));
    aligned[11].end_ms += 1;
    try expect(!compressedCopy(&aligned, clause));
    aligned[11].end_ms = 1520;
    for (aligned[8..]) |*word| {
        word.start_ms += 300;
        word.end_ms += 300;
    }
    try expect(!compressedCopy(&aligned, clause));
}

test "a sibilant must follow continuous speech and end without another attack" {
    const frame = 160;
    const at = 16000;
    const expect = std.testing.expect;
    var pcm: [at + 60 * frame]f32 = @splat(0);
    @memset(pcm[at - frame .. at + 8 * frame], 0.1);
    try expect(sibilantEnd(&pcm, at, "Last words") == null);
    for (pcm[at + 20 * frame .. at + 32 * frame], 0..) |*v, i| v.* = if (i % 2 == 0) 0.02 else -0.02;
    try std.testing.expectEqual(@as(?usize, at + 32 * frame), sibilantEnd(&pcm, at, "Last words."));
    try expect(sibilantEnd(&pcm, at, "Last word.") == null);
    try expect(sibilantEnd(&pcm, at - 1, "words") == null);
    try expect(sibilantEnd(&pcm, pcm.len, "words") == null);
    try expect(sibilantEnd(pcm[0 .. at + 35 * frame], at, "words") == null);
    @memset(pcm[at + 45 * frame .. at + 49 * frame], 0.01);
    try expect(sibilantEnd(&pcm, at, "words") == null);
}

test "a continuing final word needs energy across the timestamp without a new attack" {
    const frame = 160;
    const at = 100 * frame;
    var pcm: [at + 86 * frame]f32 = @splat(0);
    const audio = pcm[0 .. at + 60 * frame];
    @memset(pcm[at - 10 * frame .. at], 0.25);
    try std.testing.expect(continuedWordEnd(audio, at) == null);
    @memset(pcm[at..][0 .. 24 * frame], 0.125);
    try std.testing.expectEqual(@as(?usize, at + 24 * frame), continuedWordEnd(audio, at));
    try std.testing.expect(continuedWordEnd(&pcm, at) == null);
    try std.testing.expect(continuedWordEnd(audio, at - 1) == null);
    try std.testing.expect(continuedWordEnd(audio, audio.len + 1) == null);
    // Even a much quieter response is separate after 50 ms of silence.
    @memset(pcm[at + 29 * frame ..][0..frame], 0.001);
    try std.testing.expect(continuedWordEnd(audio, at) == null);
    @memset(pcm[at + 24 * frame ..], 0);
    @memset(pcm[at - 2 * frame .. at], 0);
    try std.testing.expect(continuedWordEnd(audio, at) == null);
    @memset(pcm[at - 2 * frame ..], 0.2);
    try std.testing.expect(continuedWordEnd(audio, at) == null);
}

test "a new phrase must straddle the timestamp and follow a sustained pause" {
    const frame = 160;
    const at = 200 * frame;
    const onset = at - 15 * frame;
    var pcm: [at + 150 * frame]f32 = @splat(0);
    const expect = std.testing.expect;
    @memset(pcm[0 .. onset - 25 * frame], 0.25);
    @memset(pcm[onset..at], 0.125);
    try expect(phraseOnset(&pcm, at) == null);
    @memset(pcm[at..], 0.11);
    try std.testing.expectEqual(@as(?usize, onset), phraseOnset(&pcm, at));
    try expect(phraseOnset(&pcm, at - 1) == null);
    try expect(phraseOnset(&pcm, pcm.len) == null);
    try expect(phraseOnset(pcm[0 .. at + 15999], at) == null);
    @memset(pcm[onset - 25 * frame .. onset - 22 * frame], 0.125);
    try expect(phraseOnset(&pcm, at) == null);
    @memset(pcm[0..onset], 0);
    try expect(phraseOnset(&pcm, at) == null);
    @memset(pcm[0 .. onset - 25 * frame], 0.00001);
    @memset(pcm[onset..], 0.00001);
    try expect(phraseOnset(&pcm, at) == null);
}

test "a wider reading needs a matching sentence ending followed by new words" {
    const first = "We left the bags in the hall.";
    try std.testing.expect(continuesPhrase(first, "We left the bags in the hall. Then we went outside."));
    try std.testing.expect(continuesPhrase(first, "We put the bags in the hall. Then we went outside."));
    for ([_][]const u8{
        "We left the bags in the hall.",
        "We left the bags in the hall. Thank you.",
        "We left the bags in the hall. In the hall.",
        "We left the bags in the room. Then we went outside.",
        "We put our bags in the hall. Then we went outside.",
        "We left the bags in the hall. Then we went out and out and went back inside again.",
        "We left the bags in the hall. Wait wait wait.",
    }) |other| try std.testing.expect(!continuesPhrase(first, other));
}

test "a corroborated end at the window limit needs no trailing audio" {
    const expect = std.testing.expect;
    var pcm: [2000 * 16 + 7]f32 = @splat(0);
    try expect(verifiedTailEnd(pcm[0 .. 2000 * 16], 1400, 2000) == 2000 * 16);
    try expect(verifiedTailEnd(&pcm, 1400, 2000) == pcm.len);
    try expect(verifiedTailEnd(&pcm, 1701, 2000) == null);
    try expect(verifiedTailEnd(&pcm, 1400, 2001) == null);
    try expect(verifiedTailEnd(&pcm, 1400, 1400) == null);
    pcm[1700 * 16] = 0.5;
    try expect(verifiedTailEnd(&pcm, 1400, 1800) == 1800 * 16);
    pcm[1900 * 16] = 0.5;
    try expect(verifiedTailEnd(&pcm, 1400, 1800) == null);
}

test "finished timestamps include releases but retain fresh and sustained speech" {
    var pcm: [16000]f32 = @splat(0);
    const at = 8000;
    for (0..65) |i| pcm[160 * i] = if (i < 50) 0.8 else 0.04;
    try std.testing.expectEqual(@as(?usize, 10400), trailingRelease(&pcm, at));
    // A much softer answer after 50 ms of silence.
    pcm[11200] = 0.0005;
    try std.testing.expect(trailingRelease(&pcm, at) == null);
    pcm[11200] = 0;
    for (65..76) |i| pcm[160 * i] = 0.06;
    try std.testing.expect(trailingRelease(&pcm, at) == null);
    try std.testing.expect(trailingRelease(&pcm, 1600) == null);
    @memset(pcm[7200..], 0);
    pcm[at] = 0.4;
    try std.testing.expect(trailingRelease(&pcm, at) == null);
}

test "only a continuous ending can qualify for a second reading" {
    const at = 16000;
    var pcm: [at + 14401]f32 = @splat(0);
    for (0..140) |i| pcm[160 * i] = 0.5;
    try std.testing.expect(trailingRelease(pcm[0 .. at + 12000], at) == null);
    try std.testing.expectEqual(@as(?usize, 22400), endingExtent(pcm[0 .. pcm.len - 1], at, .verify));
    try std.testing.expect(endingExtent(&pcm, at, .verify) == null);
    try std.testing.expect(endingExtent(pcm[0 .. at + 12000], at - 1, .verify) == null);
    try std.testing.expect(endingExtent(&pcm, pcm.len + 1, .verify) == null);
    pcm[23200] = 0.0005;
    try std.testing.expect(endingExtent(pcm[0 .. at + 12000], at, .verify) == null);
    @memset(pcm[at..], 0);
    try std.testing.expect(endingExtent(pcm[0 .. at + 12000], at, .verify) == null);
    @memset(pcm[at - 800 .. at], 0);
    pcm[at] = 0.1;
    try std.testing.expect(endingExtent(pcm[0 .. at + 12000], at, .verify) == null);
}

test "a terminal burst must be short or predominantly unvoiced" {
    const frame = 160;
    const at = 16000;
    var pcm: [at + 44 * frame]f32 = @splat(0);
    for (0..112) |i| pcm[i * frame] = 0.5;
    // Nonzero background in the closure. Digital silence followed
    // by a sudden attack should leave a separate turn intact.
    for (112..118) |i| pcm[i * frame] = 0.003;
    const start = 118 * frame;
    try std.testing.expect(finalConsonant(&pcm, at) == null);
    for (pcm[start..][0 .. 2 * frame], 0..) |*v, i| v.* = if (i % 10 < 5) 0.04 else -0.04;
    try std.testing.expectEqual(@as(?usize, start + 2 * frame), finalConsonant(&pcm, at));
    // No new attack after the burst, including a soft one.
    pcm[start + 10 * frame] = 0.0005;
    try std.testing.expect(finalConsonant(&pcm, at) == null);
    pcm[start + 10 * frame] = 0;
    for (pcm[start..][0 .. 10 * frame], 0..) |*v, i| v.* = if (i % 2 == 0) 0.04 else -0.04;
    try std.testing.expectEqual(@as(?usize, start + 10 * frame), finalConsonant(&pcm, at));
    for (pcm[start..][0 .. 10 * frame], 0..) |*v, i| v.* = if (i % 60 < 30) 0.04 else -0.04;
    try std.testing.expect(finalConsonant(&pcm, at) == null);
    @memset(pcm[112 * frame .. start], 0);
    try std.testing.expect(finalConsonant(&pcm, at) == null);
    try std.testing.expect(finalConsonant(&pcm, at - 1) == null);
    try std.testing.expect(finalConsonant(&pcm, pcm.len + 1) == null);
}

test "lexical scores exclude timing and empty or invalid evidence" {
    const score = lexicalScore(&.{ 11, 1, 2, 12 }, &.{ 0.001, 0.25, 1, 0.9 }, 10);
    try std.testing.expectApproxEqAbs(@as(f32, @log(0.5)), score.?, 0.00001);
    try std.testing.expect(lexicalScore(&.{ 10, 11 }, &.{ 1, 1 }, 10) == null);
    for ([_]f32{ 0, -1, 2, std.math.nan(f32), std.math.inf(f32) }) |invalid|
        try std.testing.expect(lexicalScore(&.{1}, &.{invalid}, 10) == null);
}

test "full context review is reserved for short uncertain sentences" {
    const expect = std.testing.expect;
    const words = SentenceWords.parse("Please bring the green bag back today.") orelse return error.TestUnexpectedResult;
    try expect(words.needsContext(1800, 1500, -0.33));
    try expect(words.needsContext(5000, 5000, -0.4));
    try expect(!words.needsContext(1799, 1799, -0.4));
    try expect(!words.needsContext(5001, 5000, -0.4));
    try expect(!words.needsContext(3000, 2699, -0.4));
    try expect(!words.needsContext(3000, 3001, -0.4));
    try expect(!words.needsContext(3000, 3000, -0.32));
    try expect(!words.needsContext(3000, 3000, std.math.nan(f32)));
    const long = SentenceWords.parse("Please bring the green bag back today and stop by the store first.") orelse return error.TestUnexpectedResult;
    try expect(!long.needsContext(4200, 4100, -0.5));
}

test "full context comparison requires stable words and protects the ending" {
    const expect = std.testing.expect;
    const words = SentenceWords.parse("Please bring the green bag back today.") orelse return error.TestUnexpectedResult;
    try expect(words.supportsContext("Please bring the clean bag back today.", 0.05));
    try expect(!words.supportsContext("Please bring the clean bag back today.", 0.049));
    try expect(!words.supportsContext("Please bring the clean bag back today.", std.math.nan(f32)));
    try expect(!words.supportsContext("Please bring the green bag back tonight.", 0.14));
    try expect(words.supportsContext("Please bring the green bag back tonight.", 0.15));
    try expect(!words.supportsContext("Please bring the green bag back today!", 0.4));
    try expect(!words.supportsContext("Please bring a different parcel here instead.", 0.4));
    try expect(!words.supportsContext("Please bring the the bag back today.", 0.4));
    try expect(!words.supportsContext("Please bring the green bag back at 2 today.", 0.4));
    try expect(!words.supportsContext("Please bring the green bag and box back today.", 0.4));
    try expect(!words.supportsContext("Today back bag green the bring please.", 0.4));
}

test "context review resists insertions and small changes to short words" {
    const expect = std.testing.expect;
    const words = SentenceWords.parse("Please bring the green bag back today.") orelse return error.TestUnexpectedResult;
    try expect(!words.supportsContext("Please bring a green bag back today.", 0.14));
    try expect(words.supportsContext("Please bring a green bag back today.", 0.15));
    try expect(!words.supportsContext("Please bring the bright blue bag back today.", 0.14));
    try expect(words.supportsContext("Please bring the bright blue bag back today.", 0.15));
    try expect(!words.supportsContext("Please bring the bright green bag back today.", 0.4));
    try expect(!words.supportsContext("Please bring the bag back today.", 0.4));
    try expect(words.supportsContext("Please bring the backpack back today.", 0.1));
}

test "context review preserves apparent names and ignores rehyphenation" {
    const expect = std.testing.expect;
    const words = SentenceWords.parse("We read Morgan's poem by the lake.") orelse return error.TestUnexpectedResult;
    try expect(!words.supportsContext("We read Megan's poem by the lake.", 0.3));
    try expect(!words.supportsContext("They read more poems by the lake.", 0.4));
    try expect(words.supportsContext("They read Morgan's poem by the lake.", 0.1));
    try expect(words.supportsContext("We read morgan's poems by the lake.", 0.1));
    const prefix = SentenceWords.parse("Warm days are coming to the valley.") orelse return error.TestUnexpectedResult;
    try expect(prefix.supportsContext("Long days are coming to the valley.", 0.2));
    const a = "The well-known family came home today.";
    const b = "The well known family came home today!";
    try expect(!sameWords(a, b));
    try expect(sameWordsSeparatedBy(a, b, delimiters ++ "-"));
    try expect(!sameWordsSeparatedBy(a, "The well-known family left home today!", delimiters ++ "-"));
}

test "sentence review keeps word order, length and ending" {
    const original = SentenceWords.parse("We took the fast train back home.") orelse return error.TestUnexpectedResult;
    try std.testing.expect(original.supports("We took the last train back home."));
    try std.testing.expect(original.supports("We took the last train straight back home."));
    try std.testing.expect(!original.supports("we took the FAST train back home!"));
    try std.testing.expect(!original.supports("We took the fast train back there."));
    try std.testing.expect(!original.supports("Back train fast the took we home."));
    try std.testing.expect(!original.supports("We took the fast train and then walked back home."));
    try std.testing.expect(!original.supports("We took the fast fast train back home."));
    try std.testing.expect(!original.supports("We took the 6:15 train back home."));
    try std.testing.expect(SentenceWords.parse("Go go.") == null);
    try std.testing.expect(SentenceWords.parse("one two three one two three one two three one two three one two three one two three one two three one two three one two three one two three one two three") == null);
}

test "a longer tail requires frication and quiet after an isolated fluctuation" {
    const frame = 160;
    const at = 16000;
    var pcm: [at + 100 * frame]f32 = @splat(0);
    for (0..120) |i| pcm[i * frame] = 0.5;
    for (120..200) |i| pcm[i * frame] = 0.002;
    pcm[127 * frame] = 0.018;
    try std.testing.expect(finalConsonant(&pcm, at) == null);
    for (pcm[112 * frame .. 120 * frame], 0..) |*v, i| v.* = if (i % 2 == 0) 0.03 else -0.03;
    try std.testing.expectEqual(@as(?usize, 120 * frame), finalConsonant(&pcm, at));
    pcm[128 * frame] = 0.018;
    try std.testing.expect(finalConsonant(&pcm, at) == null);
    pcm[128 * frame] = 0.002;
    pcm[184 * frame] = 0.009;
    try std.testing.expect(finalConsonant(&pcm, at) == null);
    pcm[184 * frame] = 0.002;
    pcm[127 * frame] = 0.03;
    try std.testing.expect(finalConsonant(&pcm, at) == null);
}

test "a short reply retry preserves the closing word and count" {
    try std.testing.expect(sameReplyEnding("They left.", "He left!"));
    try std.testing.expect(!sameReplyEnding("They left.", "He stayed!"));
    try std.testing.expect(!sameReplyEnding("They left.", "He just left!"));
    try std.testing.expect(!sameReplyEnding("They left.", "Left left!"));
    try std.testing.expect(!sameReplyEnding("They left.", "Left!"));
}

test "one weak final frame cannot authorize swallowing a softer reply" {
    const at = 16000;
    var pcm: [at + 4800]f32 = @splat(0);
    for (0..112) |i| pcm[i * 160] = 0.5;
    for (112..130) |i| pcm[i * 160] = 0.002;
    pcm[129 * 160] = 0.009;
    try std.testing.expectEqual(@as(?usize, 112 * 160), finalConsonant(&pcm, at));
    pcm[128 * 160] = 0.009;
    try std.testing.expect(finalConsonant(&pcm, at) == null);
    pcm[128 * 160] = 0.002;
    pcm[129 * 160] = 0.04;
    try std.testing.expect(finalConsonant(&pcm, at) == null);
    @memset(pcm[at..], 0);
    try std.testing.expect(finalConsonant(&pcm, at) == null);
}

test "failed sentence must replay the entire prefix without changing a number" {
    const candidate = "Part 4 on the road to Rome.";
    try std.testing.expect(replayedStart("Part IV on the road to Rome. Part 4", candidate));
    try std.testing.expect(!replayedStart("Part IV on the road to Rome. Part 5", candidate));
    try std.testing.expect(!replayedStart("Part IV at the coast near Nice. Part 4", candidate));
    try std.testing.expect(!replayedStart("Part IV on the road to Rome.", candidate));
    try std.testing.expect(!replayedStart("Go on go on", "Go on"));
    try std.testing.expect(!replayedStart("Go go go go go", "Go go go go"));
}

test "ending agreement preserves extra words and requires a matching suffix" {
    const sentence = "The parcel arrived in time.";
    try std.testing.expect(agreesOnEnding(sentence, "A package arrived, in TIME!"));
    try std.testing.expect(!agreesOnEnding(sentence, "The parcel arrived in time. Time."));
    try std.testing.expect(!agreesOnEnding(sentence, "A parcel arrives in time."));
    try std.testing.expect(!agreesOnEnding(sentence, "Arrived in time."));
    try std.testing.expect(!agreesOnEnding("All right.", "All right."));
    try std.testing.expect(!agreesOnEnding(sentence, ""));
}

test "multilingual models keep a sentence across a long pause" {
    // FLEURS ceb_ph readers pause 430 to 680 ms inside a sentence. Each
    // half decoded alone lost words and gained a period at the cut.
    var pcm: [128000]f32 = @splat(0);
    for (0..800) |i| pcm[160 * i] = if (i < 300 or i >= 340) 0.5 else 0;
    try std.testing.expectEqual(@as(?usize, 52800), findAcousticTurn(&pcm, false, true));
    try std.testing.expectEqual(@as(?usize, null), findAcousticTurn(&pcm, false, false));
    // Separate speakers still split on any model.
    try std.testing.expectEqual(@as(?usize, 52800), findAcousticTurn(&pcm, true, false));
    try std.testing.expect(replyTurns(true, 1500, false));
    try std.testing.expect(!replyTurns(true, 1500, true));
    try std.testing.expect(!replyTurns(false, 1500, false));
    try std.testing.expect(!replyTurns(true, 750, false));
}

test "connected speech tolerates a breath but splits at a sustained pause or gain change" {
    var pcm: [96000]f32 = @splat(0);
    for (0..600) |i| pcm[160 * i] = if (i < 280 or i >= 300) 0.5 else 0;
    try std.testing.expect(findAcousticTurn(&pcm, false, true) == null);
    try std.testing.expectEqual(@as(?usize, 46400), acousticTurn(&pcm));
    for (280..300) |i| pcm[160 * i] = 0.004;
    try std.testing.expectEqual(@as(?usize, 46400), findAcousticTurn(&pcm, false, true));
    // A varying low-level breath does not settle at the noise floor.
    pcm[290 * 160] = 0.0058;
    try std.testing.expect(findAcousticTurn(&pcm, false, true) == null);
    @memset(pcm[280 * 160 .. 300 * 160], 0);
    for (300..600) |i| pcm[160 * i] = 0.012;
    try std.testing.expectEqual(@as(?usize, 46400), findAcousticTurn(&pcm, false, true));
    @memset(pcm[260 * 160 .. 280 * 160], 0);
    for (300..600) |i| pcm[160 * i] = 0.5;
    try std.testing.expectEqual(@as(?usize, 46400), findAcousticTurn(&pcm, false, true));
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

test "quiet activity after a pause gets its own acoustic window" {
    var pcm: [48000]f32 = @splat(0);
    for (0..16000) |i| pcm[i] = if (i % 2 == 0) 0.5 else -0.5;
    try std.testing.expect(quietTurn(&pcm) == null);
    for (17000..pcm.len) |i| pcm[i] = if (i % 2 == 0) 0 else if ((i / 320) % 2 == 0) 0.001 else 0.005;
    const cut = quietTurn(&pcm).?;
    try std.testing.expect(cut >= 16000 and cut <= 17000);
}

test "separate weak residual energy from a fresh closing phrase" {
    var pcm: [16000]f32 = @splat(0.1);
    const end = pcm[12800..];
    @memset(end, 0.001);
    try std.testing.expect(!supportedTail(&pcm, end));
    @memset(end[0..1120], 0.03);
    try std.testing.expect(!supportedTail(&pcm, end));
    @memset(end[0..320], 0.001);
    @memset(end[320..1920], 0.03);
    try std.testing.expect(supportedTail(&pcm, end));
}

test "aligned repeated commands retain a genuine fourth pulse" {
    const a = std.testing.allocator;
    for ([_]usize{ 3, 4 }) |repeats| {
        var pcm: [64000]f32 = @splat(0);
        @memset(pcm[0..14080], 0.1);
        for (1..repeats) |i| @memset(pcm[17600 + (i - 1) * 9600 ..][0..6080], 0.1);
        var text = try a.dupe(u8, "say go go go go");
        defer a.free(text);
        var words = try a.alloc(align_mod.WordTiming, 5);
        defer {
            for (words) |w| w.deinit(a);
            a.free(words);
        }
        for (words, 0..) |*word, i| word.* = .{ .text = try a.dupe(u8, if (i == 0) "say" else "go"), .start_ms = @intCast(i * 400), .end_ms = @intCast(i * 400 + 400), .probability = 1 };
        try reconcileRepeats(a, &pcm, &text, &words);
        try std.testing.expectEqual(repeats, std.mem.count(u8, text, "go"));
        try std.testing.expectEqual(repeats + 1, words.len);
    }
}

test "four acoustic islands license one connected instruction" {
    try std.testing.expect(listReplay("1, 2, 3, 4, turn right. 1, 2, 3, 4, turn right.", 4, 930));
    try std.testing.expect(!listReplay("now now now now turn left turn left", 4, 1600));
    try std.testing.expect(!listReplay("1 2 3 4 turn right 1 2 3 4 turn right", 4, 3400));
    try std.testing.expect(supportedRun("wait wait wait wait I said go", 4, 1000));
    try std.testing.expect(!supportedRun("now now now now turn left turn left", 4, 1100));
    try std.testing.expect(!supportedRun("now now now turn left", 4, 1100));
    const a = std.testing.allocator;
    const samples = try a.alloc(f32, 64000);
    defer a.free(samples);
    @memset(samples, 0);
    for (0..5) |i| {
        for (samples[i * 9600 ..][0..if (i == 4) @as(usize, 14400) else 6400], 0..) |*v, j| v.* = if (j % 32 < 16) 0.2 else -0.2;
    }
    try std.testing.expect(regularPulses(samples) != null);
    for ([_]usize{ 8000, 11200 }) |period| {
        @memset(samples, 0);
        for (0..5) |i| {
            for (samples[i * period ..][0..if (i == 4) @as(usize, 14400) else 5200], 0..) |*v, j| v.* = if (j % 32 < 16) 0.004 else -0.004;
        }
        try std.testing.expectEqual(@as(usize, 4), regularPulses(samples).?.count);
    }
    @memset(samples[44800..48000], 0);
    try std.testing.expectEqual(null, regularPulses(samples));
}

test "a repeated final word needs a decaying tail with no renewed onset" {
    var pcm: [6400]f32 = @splat(0);
    for (pcm[0..2400], 0..) |*v, i| v.* = if (i % 2 == 0) 0.1 else -0.1;
    try std.testing.expect(isDecayingEcho("Jump over the dog.", "== Dog ==", &pcm));
    try std.testing.expect(!isDecayingEcho("Jump over the dog.", "Stop", &pcm));
    @memcpy(pcm[3520..4480], pcm[0..960]);
    try std.testing.expect(!isDecayingEcho("Jump over the dog.", "Dog.", &pcm));
}

test "an interrupted second search can lose the entire closing instruction" {
    const full = repeatEdges("Go go go go start again");
    try std.testing.expect(lostClosing(full, repeatEdges("Go go go go")));
    for ([_][]const u8{ "", "Go go go", "Go go go now", "Go go go go start", "Go go go go start again" }) |other| {
        try std.testing.expect(!lostClosing(full, repeatEdges(other)));
    }
    try std.testing.expect(!lostClosing(repeatEdges("Go go go go"), repeatEdges("Go go go go")));
}

test "two weak or conflicting isolated beats cannot change the phrase" {
    const a = Session.BeatVote{ .word = "Walk", .probability = 0.15 };
    const b = Session.BeatVote{ .word = "walk", .probability = 0.3 };
    try std.testing.expect(Session.corroboratedBeats(a, b));
    try std.testing.expect(!Session.corroboratedBeats(a, a));
    try std.testing.expect(!Session.corroboratedBeats(b, .{ .word = "talk", .probability = 0.8 }));
}

test "only a weak first word in a complete repeated phrase can use beat evidence" {
    const label = "one one one one go now";
    var text = label.*;
    var ids = [_]u32{ 40, 3, 4, 3, 4, 3 };
    var probabilities = [_]f32{ 0.9, 0.3, 0.9, 0.9, 0.9, 0.9 };
    var decoded: decoder.DecodedChunk = undefined;
    decoded.tokens = &ids;
    decoded.token_probs = &probabilities;
    decoded.text = &text;
    try std.testing.expectEqualStrings("one", uncertainRun(decoded, 4, 32, true).?);
    try std.testing.expect(uncertainRun(decoded, 4, 32, false) == null);
    try std.testing.expect(uncertainRun(decoded, 3, 32, true) == null);
    probabilities[1] = 0.55;
    probabilities[3] = 0.1;
    try std.testing.expect(uncertainRun(decoded, 4, 32, true) == null);
    probabilities[1] = 0.3;
    decoded.text = text[0..18];
    try std.testing.expect(uncertainRun(decoded, 4, 32, true) == null);
    try std.testing.expect(!plainWord("3"));
    try std.testing.expect(!plainWord("an-"));
    try std.testing.expect(!plainWord("1234"));
    try std.testing.expect(!plainWord("extraordinarilylong"));
}

test "a malformed run or a crowded second pair can request more context" {
    const four = Rhythm{ .count = 4, .tail = 40000, .last_pair = 16000 };
    const end = four.tail + 16000;
    try std.testing.expect(brokenOpening(four, end, "B-b-b-b-o start again", -1.1));
    try std.testing.expect(!brokenOpening(four, end, "B-b-b-b-o start again", -0.1));
    try std.testing.expect(!brokenOpening(four, end, "A-b-c-d start again", -1.1));
    try std.testing.expect(!brokenOpening(four, end, "A-a-a start again", -1.1));
    try std.testing.expect(!brokenOpening(four, end, "Go go go go only once", -0.3));
    try std.testing.expect(!brokenOpening(four, end, "Go go go go wait then start again", -0.6));
    const crowded = "Go go go go wait wait start again";
    try std.testing.expect(brokenOpening(four, end, crowded, -0.6));
    try std.testing.expect(!brokenOpening(four, four.tail + 19200, crowded, -0.6));
    try std.testing.expect(!brokenOpening(four, four.tail - 1, crowded, -0.6));
    var three = four;
    three.count = 3;
    try std.testing.expect(!brokenOpening(three, end, crowded, -0.6));
}

test "only a time-compressed exact second list is removed" {
    const a = std.testing.allocator;
    for ([_]u32{ 40, 350 }) |step| {
        const tokens = [_][]const u8{ "One", "two", "turn", "left." };
        var text = try a.dupe(u8, "One two turn left. One two turn left.");
        defer a.free(text);
        var words = try a.alloc(align_mod.WordTiming, 8);
        defer {
            for (words) |w| w.deinit(a);
            a.free(words);
        }
        for (words, 0..) |*w, i| {
            const k: u32 = @intCast(i);
            const start = if (k < 4) k * 350 else 1400 + (k - 4) * step;
            w.* = .{ .text = try a.dupe(u8, tokens[i % 4]), .start_ms = start, .end_ms = start + (if (k < 4) @as(u32, 350) else step), .probability = 1 };
        }
        try trimAlignedReplay(a, &text, &words);
        try std.testing.expectEqual(@as(usize, if (step == 40) 4 else 8), words.len);
        try std.testing.expectEqualStrings(if (step == 40) "One two turn left." else "One two turn left. One two turn left.", text);
    }
}

test "a disputed beat needs one word per turn and independent confirmation" {
    const ends = [_]usize{ 3, 6, 9, 12 };
    for ([_][]const u8{ "no GO go Go.", "Go no go Go.", "Go GO no Go.", "Go GO go no." }) |text| {
        const vote = disputedBeat(text, &ends).?;
        try std.testing.expect(confirmsBeats("go, go, go, go!", ends.len, vote));
        try std.testing.expect(!confirmsBeats("no no no no", ends.len, vote));
        try std.testing.expect(!confirmsBeats("go go go go go", ends.len, vote));
        try std.testing.expect(!confirmsBeats("go go go now", ends.len, vote));
    }
    for ([_][]const u8{ "Go go go Go.", "Go go no no.", "Go no go on.", "Go 12 go Go." }) |text| {
        try std.testing.expect(disputedBeat(text, &ends) == null);
    }
    try std.testing.expect(disputedBeat("go go no go.", &.{ 3, 3, 9, 12 }) == null);
    try std.testing.expect(disputedBeat("go go no go.", &.{ 3, 6, 12 }) == null);
    try std.testing.expect(disputedBeat("go go no go.", &.{ 3, 6, 9, 11 }) == null);
}

test "isolated beats exclude dissimilar spectra and longer closing phrases" {
    var pcm: [360 * 160]f32 = @splat(0);
    for (0..9) |i| {
        for (0..24) |j| pcm[(i * 40 + j) * 160 + 1] = 0.05;
    }
    const four = pcm[0 .. 160 * 160];
    try std.testing.expectEqual(0, isolatedBeats(pcm[0 .. 120 * 160]));
    try std.testing.expectEqual(4, isolatedBeats(four));
    try std.testing.expectEqual(8, isolatedBeats(pcm[0 .. 320 * 160]));
    try std.testing.expectEqual(0, isolatedBeats(&pcm));
    try std.testing.expect(!rhythmicPhrase(four));
    var data: [4 * 160]f32 = @splat(0);
    var mel = mel_mod.MelSpectrogram{ .data = &data, .n_frames = 160, .n_mels = 4 };
    try std.testing.expect(similarBeats(four, mel));
    for (0..4) |i| {
        @memset(data[i * 40 ..][0..24], 0.5);
        try std.testing.expect(!similarBeats(four, mel));
        @memset(data[i * 40 ..][0..24], 0);
    }
    mel.n_frames = 143;
    try std.testing.expect(!similarBeats(four, mel));
    for (144..160) |j| four[j * 160 + 1] = 0.05;
    try std.testing.expectEqual(0, isolatedBeats(four));
    try std.testing.expect(rhythmicPhrase(four));
}

test "spectral change moves the opening boundary only after three similar pulses" {
    // Alternating bands distinguish two spectra. Per-pulse gain changes
    // in log space alone must leave the measured count intact.
    var data: [4 * 80]f32 = @splat(0);
    const mel = mel_mod.MelSpectrogram{ .data = &data, .n_frames = 80, .n_mels = 4 };
    const r = Rhythm{ .count = 4, .tail = 80 * 160, .last_pair = 40 * 160 };
    const pulses = [_]PulseFrames{
        .{ .start = 0, .end = 15 },  .{ .start = 20, .end = 35 },
        .{ .start = 40, .end = 55 }, .{ .start = 60, .end = 75 },
    };
    for (0..4) |m| @memset(data[m * 80 + 60 ..][0..15], 0.8);
    try std.testing.expectEqualDeep(r, refineOpening(r, &pulses, mel));
    @memset(data[60..75], 0.2);
    const changed = refineOpening(r, &pulses, mel);
    try std.testing.expectEqual(3, changed.count);
    try std.testing.expectEqual(60 * 160, changed.tail);
    try std.testing.expectEqual(20 * 160, changed.last_pair);
    try std.testing.expect(!openingMismatch(changed, 32000, "go go go stop and wait"));
    try std.testing.expect(openingMismatch(r, 32000, "go go go stop and wait"));
    @memset(data[20..35], -0.6);
    try std.testing.expectEqualDeep(r, refineOpening(r, &pulses, mel));
    const pair = Rhythm{ .count = 3, .tail = 60 * 160, .last_pair = 20 * 160 };
    try std.testing.expectEqualDeep(pair, refineOpening(pair, pulses[0..3], mel));
    var short = mel;
    short.n_frames = 70;
    try std.testing.expectEqualDeep(r, refineOpening(r, &pulses, short));
}

test "retaining an opening never cuts inside a subword token" {
    const Tokens = struct {
        special: struct { eot: u32 = 10 } = .{},
        fn tokenBytes(_: @This(), id: u32) []const u8 {
            return ([_][]const u8{ " Tu", "rn", ",", " turn", " now", "rn now", " turn now" })[id];
        }
    };
    const tok = Tokens{};
    try std.testing.expectEqual(6, wordPrefixEnd(tok, &.{ 10, 0, 1, 2, 3, 2, 4 }, 2).?);
    try std.testing.expectEqual(5, wordPrefixEnd(tok, &.{ 0, 1, 2, 3, 10, 4 }, 2).?);
    try std.testing.expectEqual(null, wordPrefixEnd(tok, &.{ 3, 0, 5 }, 2));
    try std.testing.expectEqual(null, wordPrefixEnd(tok, &.{ 3, 6 }, 2));
    try std.testing.expectEqual(null, wordPrefixEnd(tok, &.{ 3, 3 }, 2));
}

test "a spectral change alone cannot remove the final repetition" {
    var words: [6]align_mod.WordTiming = undefined;
    const text = "no no no no please listen";
    words[4].start_ms = 2480;
    try std.testing.expectEqual(4, alignedOpeningCount(3, 4, 2500, text, &words));
    words[4].start_ms = 2400;
    try std.testing.expectEqual(3, alignedOpeningCount(3, 4, 2500, text, &words));
    try std.testing.expectEqual(4, alignedOpeningCount(3, 4, 2500, text, words[0..5]));
    try std.testing.expectEqual(4, alignedOpeningCount(3, 4, 2500, "no no no no no no", &words));
    try std.testing.expectEqual(4, alignedOpeningCount(4, 4, 2500, text, &words));
}

test "distinct beat before the connected clause cannot justify another copy" {
    const a = std.testing.allocator;
    for ([_]u32{ 1600, 2200 }) |clause_start| {
        var text = try a.dupe(u8, "hold hold hold hold go on now");
        defer a.free(text);
        var words = try a.alloc(align_mod.WordTiming, 7);
        defer {
            for (words) |w| w.deinit(a);
            a.free(words);
        }
        var tokens = std.mem.tokenizeScalar(u8, text, ' ');
        for (words, 0..) |*word, i| word.* = .{
            .text = try a.dupe(u8, tokens.next().?),
            .start_ms = @intCast(i * 500),
            .end_ms = @intCast(i * 500 + 500),
            .probability = 0.9,
        };
        try reconcileRhythm(a, 3, clause_start, &text, &words);
        const keep = clause_start == 1600;
        try std.testing.expectEqualStrings(if (keep) "hold hold hold hold go on now" else "hold hold hold go on now", text);
        try std.testing.expectEqual(@as(usize, if (keep) 7 else 6), words.len);
        for (words[1..], words[0 .. words.len - 1]) |next, prior| try std.testing.expect(next.start_ms >= prior.end_ms);
        try std.testing.expectEqualStrings("go", words[words.len - 3].text);
    }
}

test "pulse frame spans exclude the pauses and connected instruction" {
    var pcm: [42000]f32 = @splat(0);
    for (0..4) |i| {
        for (0..20) |j| pcm[1600 + i * 8000 + j * 160] = 0.2;
    }
    for (0..40) |j| pcm[33600 + j * 160] = 0.2;
    var bounds: [8]PulseFrames = undefined;
    const envelope = measurePulses(&pcm, &bounds).?;
    try std.testing.expectEqual(4, envelope.count);
    try std.testing.expectEqual(33600, envelope.tail);
    for (bounds[0..4], 0..) |pulse, i| {
        try std.testing.expectEqual(10 + 50 * i, pulse.start);
        try std.testing.expectEqual(pulse.start + 20, pulse.end);
    }
}

test "a five-pulse retry starts within the pause before the final pair" {
    var samples: [64000]f32 = @splat(0);
    for (0..6) |i| {
        const len: usize = if (i == 5) 12800 else 6400;
        for (samples[i * 9600 ..][0..len], 0..) |*s, j| s.* = if (j % 2 == 0) 0.2 else -0.2;
    }
    const rhythm = regularPulses(&samples).?;
    try std.testing.expectEqual(5, rhythm.count);
    try std.testing.expectEqual(28800, rhythm.last_pair);
    try std.testing.expectEqual(48000, rhythm.tail);
    try std.testing.expect(rhythmMismatch(&samples, "go go go go go go home"));
    try std.testing.expect(!rhythmMismatch(&samples, "go go go go go come home"));
    try std.testing.expectEqual(0, repeatedList(&samples));
    @memset(samples[54400..], 0);
    try std.testing.expectEqual(6, repeatedList(&samples));
    @memset(samples[9600..16000], 0);
    try std.testing.expectEqual(0, repeatedList(&samples));
}

test "command activity preserves weak input and removes only edge padding" {
    var samples: [48000]f32 = @splat(0);
    const original = samples[16000..30000];
    for (original[0..9600], 0..) |*s, i| s.* = if (i % 2 == 0) 0.1 else -0.1;
    try std.testing.expectEqualSlices(f32, commandAudio(original), commandAudio(&samples));
    @memset(original, 0.000001);
    try std.testing.expectEqual(samples.len, commandAudio(&samples).len);
}

test "aligned third list requires a compressed echo with identical words" {
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |compressed| {
        var text = try a.dupe(u8, "a b c a b c a b c");
        defer a.free(text);
        var words = try a.alloc(align_mod.WordTiming, 9);
        defer {
            for (words) |w| w.deinit(a);
            a.free(words);
        }
        var time: u32 = 0;
        for (words, 0..) |*word, i| {
            const start = time;
            time += if (compressed and i >= 6) @as(u32, 40) else 500;
            word.* = .{ .text = try a.dupe(u8, text[2 * i ..][0..1]), .start_ms = start, .end_ms = time, .probability = 1 };
        }
        try trimListEcho(a, 6, &text, &words);
        try std.testing.expectEqual(if (compressed) @as(usize, 6) else 9, words.len);
        try std.testing.expectEqualStrings(if (compressed) "a b c a b c" else "a b c a b c a b c", text);
    }
}

test "sample padding and smooth confidence preserve activity across arbitrary offsets" {
    var data: [64001]f32 = @splat(0);
    for ([_]usize{ 1, 79, 159, 161, 16000 }) |offset| {
        @memset(&data, 0);
        for (data[offset..][0..8000], 0..) |*v, i| v.* = if (i % 2 == 0) 0.2 else -0.2;
        for ([_]usize{ 63999, 64000, 64001 }) |n| try std.testing.expectEqualSlices(f32, data[offset..][0..10560], commandAudio(data[0..n]));
    }
    try std.testing.expect(@abs(commandThreshold(9601) - commandThreshold(9599)) < 0.001);
    try std.testing.expectEqual(3, repeatedPhrase("Turn right. Turn right. Turn right."));
    try std.testing.expectEqual(0, repeatedPhrase("Turn right. Turn left. Turn right."));
}

test "list activity refinement requires two matching sets and preserves gaps" {
    var pcm: [57000]f32 = @splat(0);
    var words: [6]align_mod.WordTiming = undefined;
    for ([_][]const u8{ "One,", "two", "three.", "one", "two,", "three" }, 0..) |word, i| {
        words[i] = .{ .text = @constCast(word), .start_ms = 0, .end_ms = 1, .probability = 0.9 };
        for (pcm[i * 9600 ..][0..6400], 0..) |*v, k| v.* = if (k % 2 == 0) 0.125 else -0.125;
    }
    try std.testing.expectEqual(6, repeatedList(&pcm));
    try std.testing.expectEqual(null, fitListIslands(&pcm, &words, 200, 300));
    try std.testing.expectEqual(3600, fitListIslands(&pcm, &words, 200, 200).?);
    try std.testing.expectEqual(600, words[0].end_ms);
    try std.testing.expectEqual(800, words[1].start_ms);
    try std.testing.expect(words[1].approximate);
    try std.testing.expectEqual(2, repeatEdges("wait,wait. please listen").first);
    try std.testing.expectEqualStrings("please listen", afterRun("wait,wait. please listen", 2));
    words[5].text = @constCast("3.");
    try std.testing.expectEqual(3600, fitListIslands(&pcm, &words, 200, 200).?);
    try std.testing.expectEqual(null, fitListIslands(&pcm, &words, std.math.maxInt(u32) - 1000, 0));
    words[5].text = @constCast("four");
    try std.testing.expectEqual(null, fitListIslands(&pcm, &words, 0, 0));
    try std.testing.expectEqual(800, words[1].start_ms);
}

test "timestamps at the end of a long session saturate at the session limit" {
    const sp = @import("../model/tokenizer.zig").SpecialTokens.fromVocabSize(51864);
    const ids = [_]u32{ sp.timestamp_begin, 42, sp.timestamp_begin + 50 };
    const top = std.math.maxInt(u32);
    const ranges = try splitTimestampSubSegments(std.testing.allocator, sp, &ids, top - 1, top);
    defer std.testing.allocator.free(ranges);
    try std.testing.expectEqual(top, ranges[0].end_ms);
}

test "quiet reply confidence excludes timestamps and needs one complete word" {
    var ids = [_]u32{ 110, 5, 6, 120 };
    var probs = [_]f32{ 0.001, 0.9, 0.8, 0.001 };
    var chunk = decoder.DecodedChunk{
        .tokens = &ids,
        .token_probs = &probs,
        .text = @constCast(" Fine."),
        .language = "en",
        .language_prob = 1,
        .avg_logprob = -0.2,
        .no_speech_prob = 0.12,
        .compression_ratio = 1,
        .temperature_used = 0,
        .fallback_triggered = false,
    };
    const expect = std.testing.expect;
    try expect(supportedReply(chunk, 100, 1, 0.6));
    try expect(!supportedReply(chunk, 100, 2, 0.6));
    try expect(!supportedReply(chunk, 100, 1, 0.12));
    chunk.failed_quality = true;
    try expect(!supportedReply(chunk, 100, 1, 0.6));
    chunk.failed_quality = false;
    chunk.temperature_used = 0.2;
    try expect(!supportedReply(chunk, 100, 1, 0.6));
    chunk.temperature_used = 0;
    chunk.reached_limit = true;
    try expect(!supportedReply(chunk, 100, 1, 0.6));
    chunk.reached_limit = false;
    probs = .{ 1, 0.2, 0.4, 1 };
    try expect(!supportedReply(chunk, 100, 1, 0.6));
    try expect(!supportedReply(chunk, 1, 1, 0.6));
}

test "a displaced ending permits only a supported interior correction" {
    const expect = std.testing.expect;
    const weak = WordEvidence{ .count = 7, .weakest = 3, .lowest = 0.35, .second = 0.7 };
    const strong = WordEvidence{ .count = 7, .lowest = 0.65, .second = 0.8 };
    const original = SentenceWords.parse("They moved the cart through the gate.").?;
    const better = "They moved the caret through the gate.";
    try expect(original.supportsDisplacedEdit(better, weak, strong, 0.06));
    try expect(original.supportsDisplacedEdit("They moved the cast through the gate.", weak, strong, 0.03));
    const longer = SentenceWords.parse("They moved the caret through the gate.").?;
    try expect(longer.supportsDisplacedEdit("They moved the cart through the gate.", weak, strong, 0.06));
    const short = SentenceWords.parse("We saw the pan in the kitchen.").?;
    try expect(short.supportsDisplacedEdit("We saw the paint in the kitchen.", weak, strong, 0.04));
    for ([_][]const u8{
        "They moved the cart through the gate.",
        "They moved the carts through the gate.",
        "They moved the carding through the gate.",
        "They moved the cabin through the gate.",
        "They moved the Caret through the gate.",
        "They moved the cAret through the gate.",
        "They moved the cart's through the gate.",
        "They moved the 2nd through the gate.",
        "They moved a caret through the gate.",
        "They moved the caret through the gates.",
        "They moved the caret through the gate, gate.",
        "They moved the caret through the gate and waited.",
    }) |other| try expect(!original.supportsDisplacedEdit(other, weak, strong, 0.2));
    try expect(!original.supportsDisplacedEdit(better, weak, strong, 0.024));
    try expect(!original.supportsDisplacedEdit(better, weak, strong, std.math.nan(f32)));
    var prev = weak;
    prev.weakest = 2;
    try expect(!original.supportsDisplacedEdit(better, prev, strong, 0.2));
    prev.weakest = 4;
    try expect(!original.supportsDisplacedEdit("They moved the cart though the gate.", prev, strong, 0.2));
    prev = weak;
    prev.second = 0.38;
    try expect(!original.supportsDisplacedEdit(better, prev, strong, 0.2));
    prev = weak;
    prev.lowest = 0.5;
    try expect(!original.supportsDisplacedEdit(better, prev, strong, 0.2));
    prev = weak;
    prev.count -= 1;
    try expect(!original.supportsDisplacedEdit(better, prev, strong, 0.2));
    var next = strong;
    next.lowest = 0.37;
    try expect(!original.supportsDisplacedEdit(better, weak, next, 0.2));
    next = strong;
    next.count += 1;
    try expect(!original.supportsDisplacedEdit(better, weak, next, 0.2));
}

test "a timing vote can disagree only at one fixed interior position" {
    const expect = std.testing.expect;
    const evidence = WordEvidence{ .count = 8, .weakest = 3, .lowest = 0.32, .second = 0.55 };
    var review = InteriorReview.init(evidence, 8).?;
    const original = "They saw the bear run through the trees.";
    try expect(review.accepts(original, "They saw the bear run through the trees!"));
    try expect(!review.disputed);
    try expect(review.accepts(original, "They saw the boar run through the trees."));
    try expect(review.disputed);
    try expect(review.accepts(original, original));
    try expect(review.disputed);
    // Objections to an opening, an ending or another interior word
    // cannot be explained by uncertainty about the selected position.
    for ([_][]const u8{
        "We saw the bear run through the trees.",
        "They saw the boar run through the trees twice.",
        "They saw the boar run through the tree.",
        "They saw the beast walk through the trees.",
        "They saw the bear walk through the trees.",
        "They saw the bear bear through the trees.",
        "They saw the 2nd run through the trees.",
        "They saw the bear run through trees.",
    }) |vote| try expect(!review.accepts(original, vote));
    try expect(InteriorReview.init(null, 8) == null);
    try expect(InteriorReview.init(evidence, 7) == null);
    var invalid = evidence;
    for ([_]usize{ 0, 1, 5, 6, 7, 8 }) |index| {
        invalid.weakest = index;
        try expect(InteriorReview.init(invalid, 8) == null);
    }
}
