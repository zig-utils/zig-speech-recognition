//! Real-Time Streaming ASR Session (`StreamSession`) using the SOTA **LocalAgreement-2**
//! confirmation algorithm (longest common word prefix across consecutive overlapping hypotheses)
//! + rolling 30s PCM ring buffer + VAD silence trimming!
const transcriber = @import("Transcriber.zig");
const std = @import("std");
const builtin = @import("builtin");
const wm_mod = @import("../model/WhisperModel.zig");
const mel_mod = @import("../audio/mel.zig");
const engine = @import("../model/Engine.zig");
const kv_mod = @import("../tensor/kv_cache.zig");
const unicode = @import("../unicode.zig");
const decoder = @import("decoder.zig");
const redact_mod = @import("redact.zig");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const StreamOptions = struct {
    /// Minimum newly arrived audio before re-decoding (ms).
    step_ms: u32 = 1000,
    /// Maximum beam for automatic final corrections. One retains strict greedy search.
    recovery_beam: u8 = 1,
    /// Maximum rolling audio buffer retained before forced commit (ms).
    max_window_ms: u32 = 24_000,
    /// Number of consecutive matching hypotheses required to confirm words (default 2).
    agreement_n: usize = 2,
    /// Minimum RMS speech energy required to trigger decoding (skips pure silence chunks!).
    silence_rms_threshold: f32 = 0.0001,
    /// Raise the gate above sustained background energy, with a ceiling.
    adaptive_gate: bool = true,
    /// With this opt-in, an unchanged tentative snapshot is omitted.
    changes_only: bool = false,
    lock_language: bool = false,
    /// Trailing silence duration (ms) that automatically commits pending tentative words & resets window.
    silence_commit_ms: u32 = 1200,
    /// Adaptive mode also commits at pauses after sustained speech.
    adaptive_endpoint: bool = true,
    /// Optional real-time PII redaction categories applied to live streaming hypotheses.
    redact: []const redact_mod.RedactCategory = &.{},
    spoken_digits: bool = false,
    verification_codes: bool = false,
    partial_card: bool = false,
    partial_ssn: bool = false,
    birth_cues_only: bool = false,
    preserve_quantities: bool = false,
    internal_mailboxes: bool = false,
    decode: decoder.DecodeOptions = .{
        .without_timestamps = true,
        .temperature_fallback = false,
    },
};

pub const CommitReason = enum { agreement, adaptive_pause, silence, window, flush, buffering };
fn confirmsBoundary(reused: bool, samples: usize) bool {
    return reused and samples >= 8000;
}
test "only reuse on this half-second part confirms the boundary" {
    try std.testing.expect(!confirmsBoundary(true, 7999));
    try std.testing.expect(confirmsBoundary(true, 8000));
    try std.testing.expect(confirmsBoundary(true, 8001));
    try std.testing.expect(!confirmsBoundary(false, 8001));
}
pub const StreamWork = struct {
    decoded_samples: u64 = 0,
    encoder_frames: u64 = 0,
    cache_hits: u32 = 0,
    deferred_samples: u64 = 0,
    eligible_fragments: u32 = 0,
    verified_boundary: bool = false,
    private_context: bool = false,
};
pub const StreamUpdate = struct {
    work: StreamWork = .{},
    reason: CommitReason = .agreement,
    span_start_ms: u64 = 0,
    first_confirmation_ms: ?u64 = null,
    /// Newly confirmed (immutable) words emitted on this step.
    confirmed_text: [:0]u8,
    /// Current unconfirmed tentative hypothesis (may change on next chunk).
    tentative_text: [:0]u8,
    /// Total audio cursor processed so far (ms).
    audio_cursor_ms: u64,
    replay_from_ms: u64 = 0,
    tentative_changed: bool,

    pub fn deinit(self: *const StreamUpdate, allocator: std.mem.Allocator) void {
        if (self.confirmed_text.len != 0) allocator.free(self.confirmed_text);
        if (self.tentative_text.len != 0) allocator.free(self.tentative_text);
    }
};

pub const StreamSession = struct {
    allocator: std.mem.Allocator,
    model: *const wm_mod.WhisperModel,
    opts: StreamOptions,
    pcm_buf: std.ArrayList(f32) = .empty,
    level: @import("../audio/level.zig").QuietSpeech = .{},
    prompt_tokens: std.ArrayList(u32) = .empty,
    current_ids: std.ArrayList(u32) = .empty,
    combined: std.ArrayList(u32) = .empty,
    reason: CommitReason = .agreement,
    published_cursor: u64 = 0,
    replay_from_ms: u64 = 0,
    first_confirmation_ms: ?u64 = null,
    samples_since_decode: usize = 0,
    activity_samples: usize = 0,
    noise: f32 = 0,
    failed: bool = false,
    last_aligned: usize = 0,
    previous_scalar: ?u21 = null,
    candidate_language: ?[]const u8 = null,
    needs_final: bool = false,
    gap_scan: GapScan = .{},
    // Reuse only fully closed acoustic turns. The trailing turn stays
    // provisional. Validate every cut again as more audio arrives.

    work: StreamWork = .{},
    closed_turns: std.ArrayList(ClosedTurn) = .empty,
    closed_text: std.ArrayList(u8) = .empty,
    closed_offset: u64 = 0,
    closed_language: ?[]const u8 = null,

    visible: std.ArrayList(u8) = .empty,
    repaired: bool = false,
    voiced_since_decode: bool = false,
    trailing_silence_samples: usize = 0,
    total_samples_seen: u64 = 0,
    prev_hypothesis: []u8 = &.{},
    /// Additional hypothesis history when `opts.agreement_n > 2` (LocalAgreement-N up to N=8).
    extra_hyps: [6][]u8 = @splat(&.{}),
    extra_count: usize = 0,
    confirmed_prefix_len: usize = 0,
    context_samples: usize = 0,
    dec_scratch: decoder.Scratch = .{},
    alignment: @import("Transcriber.zig").AlignmentScratch = .{},
    private_tail: std.ArrayList(u8) = .empty,
    /// Reusable CrossKVCache, EncodeWorkspace, & lazy Redactor across streaming steps!
    cross_kv: ?kv_mod.CrossKVCache = null,
    spectra: mel_mod.FrameCache = .{ .reuse_output = true },
    enc_ws: engine.EncodeWorkspace = .{},
    redactor: ?redact_mod.Redactor = null,
    /// A candidate list such as `tl,en` is detected once, on the first window
    /// with speech, then kept. Re-detecting each step could switch the token
    /// mid-utterance in code-switched speech and revise confirmed words.
    locked_language: ?[]const u8 = null,

    const ClosedTurn = struct { end: usize, bytes: usize };
    fn clearClosed(self: *StreamSession) void {
        self.closed_turns.clearRetainingCapacity();
        self.closed_text.clearRetainingCapacity();
    }
    pub fn init(allocator: std.mem.Allocator, model: *const wm_mod.WhisperModel, opts: StreamOptions) StreamSession {
        return .{
            .allocator = allocator,
            .model = model,
            .opts = opts,
        };
    }

    pub fn deinit(self: *StreamSession) void {
        self.dec_scratch.deinit(self.allocator);
        self.alignment.deinit(self.allocator);
        self.private_tail.deinit(self.allocator);
        self.visible.deinit(self.allocator);
        self.pcm_buf.deinit(self.allocator);
        self.level.deinit(self.allocator);
        self.prompt_tokens.deinit(self.allocator);
        self.current_ids.deinit(self.allocator);
        self.combined.deinit(self.allocator);
        if (self.prev_hypothesis.len > 0) self.allocator.free(self.prev_hypothesis);
        for (self.extra_hyps[0..self.extra_count]) |eh| self.allocator.free(eh);
        if (self.cross_kv) |*ckv| ckv.deinit(self.allocator);
        self.closed_turns.deinit(self.allocator);
        self.closed_text.deinit(self.allocator);
        self.spectra.deinit(self.allocator);
        self.enc_ws.deinit(self.allocator);
        if (self.redactor) |*r| r.deinit();
    }

    pub fn reset(self: *StreamSession) void {
        self.work = .{};
        self.clearClosed();
        self.visible.clearRetainingCapacity();
        self.previous_scalar = null;
        self.locked_language = null;
        self.candidate_language = null;
        self.needs_final = false;
        self.gap_scan = .{};
        self.last_aligned = 0;
        self.repaired = false;
        self.failed = false;
        self.noise = 0;
        self.private_tail.clearRetainingCapacity();
        self.context_samples = 0;
        self.spectra.rows.clearRetainingCapacity();
        self.pcm_buf.clearRetainingCapacity();
        self.prompt_tokens.clearRetainingCapacity();
        self.current_ids.clearRetainingCapacity();
        self.reason = .agreement;
        self.published_cursor = 0;
        self.replay_from_ms = 0;
        self.first_confirmation_ms = null;
        self.samples_since_decode = 0;
        self.trailing_silence_samples = 0;
        self.total_samples_seen = 0;
        self.activity_samples = 0;
        self.voiced_since_decode = false;
        if (self.prev_hypothesis.len > 0) {
            self.allocator.free(self.prev_hypothesis);
            self.prev_hypothesis = &.{};
        }
        for (self.extra_hyps[0..self.extra_count]) |eh| self.allocator.free(eh);
        self.extra_count = 0;
        self.confirmed_prefix_len = 0;
    }

    fn bufferRms(samples: []const f32) f32 {
        if (samples.len == 0) return 0.0;
        var sq_v: Vec = @splat(0.0);
        var i: usize = 0;
        while (i + VecLen <= samples.len) : (i += VecLen) {
            const sv: Vec = samples[i..][0..VecLen].*;
            sq_v = @mulAdd(Vec, sv, sv, sq_v);
        }
        var sq: f64 = @reduce(.Add, sq_v);
        while (i < samples.len) : (i += 1) sq += @as(f64, samples[i]) * @as(f64, samples[i]);
        return @floatCast(@sqrt(sq / @as(f64, @floatFromInt(samples.len))));
    }

    /// A caller may supply an entire recording in one update. Convert in
    /// short blocks and collect only the text needed for this update.
    fn validate(self: *StreamSession) !void {
        if (self.failed) return error.StreamNeedsReset;
        const opts = self.opts;
        if (opts.recovery_beam < 1 or opts.recovery_beam > 8 or opts.agreement_n < 2 or opts.agreement_n > 8 or opts.step_ms == 0 or opts.decode.max_tokens == 0 or
            !(opts.silence_rms_threshold >= 0 and opts.silence_rms_threshold <= 1)) return error.InvalidArgument;
    }

    fn threshold(self: *const StreamSession) f32 {
        return @max(self.opts.silence_rms_threshold, if (self.opts.adaptive_gate) @min(0.004, self.noise * 2.5) else 0);
    }

    fn pendingVoice(self: *const StreamSession) bool {
        return self.voiced_since_decode or (self.activity_samples != 0 and bufferRms(self.pcm_buf.items[self.pcm_buf.items.len - self.activity_samples ..]) >= self.threshold());
    }

    pub fn pushS16(self: *StreamSession, pcm: *@import("../audio/ingest.zig").PcmStream, bytes: []const u8, rate: u32, channels: u8) !StreamUpdate {
        try self.validate();
        if (rate == 0 or channels == 0) return error.InvalidAudioFormat;
        if (pcm.rate != 0 and (pcm.rate != rate or pcm.channels != channels)) return error.StreamFormatChanged;
        errdefer self.failed = true;
        const a = self.allocator;
        var committed: std.ArrayList(u8) = .empty;
        defer committed.deinit(a);
        const frames = @max(1, @min(8192, rate / 2));
        const block_size = @as(usize, frames) * channels * 2;
        var rest = bytes;
        while (true) {
            const n = @min(rest.len, block_size);
            const block = try pcm.pushBorrowed(a, rest[0..n], rate, channels);
            try self.consume(block, &committed);
            if (n == rest.len) break;
            rest = rest[n..];
        }
        return self.update(&committed, false);
    }

    /// Borrow each step update for the duration of receiver.update.
    pub fn pushPcmEvents(self: *StreamSession, samples: []const f32, receiver: anytype) !void {
        try self.validate();
        errdefer self.failed = true;
        try @import("../audio/ingest.zig").validateSamples(samples);
        var rest = samples;
        var committed: std.ArrayList(u8) = .empty;
        defer committed.deinit(self.allocator);
        const step = @as(usize, self.opts.step_ms) * 16;
        const target = silenceSamples(self.opts.silence_commit_ms);
        while (rest.len != 0) {
            // Stop at each activity boundary. Only materialize a snapshot
            // when the decoder has stepped, rotated or reached an endpoint.
            const frame = if (target == 0) 160 else @min(160, target - self.trailing_silence_samples);
            const n = @min(rest.len, step - self.samples_since_decode, frame - self.activity_samples);
            try self.consume(rest[0..n], &committed);
            rest = rest[n..];
            if (rest.len != 0 and self.samples_since_decode != 0 and self.reason == .agreement) continue;
            const change = try self.update(&committed, false);
            defer change.deinit(self.allocator);
            committed.clearRetainingCapacity();
            try receiver.update(change);
        }
    }

    pub fn pushPcm(self: *StreamSession, samples: []const f32) !StreamUpdate {
        try self.validate();
        try @import("../audio/ingest.zig").validateSamples(samples);
        errdefer self.failed = true;
        const a = self.allocator;
        var committed: std.ArrayList(u8) = .empty;
        defer committed.deinit(a);
        try self.consume(samples, &committed);
        return self.update(&committed, false);
    }

    pub fn silenceSamples(ms: u32) usize {
        return if (ms == 0) 0 else @as(usize, @max(125, ms)) *| 16;
    }

    fn consume(self: *StreamSession, samples: []const f32, committed: *std.ArrayList(u8)) !void {
        const a = self.allocator;
        if (samples.len == 0) return;
        if (samples.len > std.math.maxInt(u64) - self.total_samples_seen) return error.StreamTooLong;
        const window = @min(@as(usize, self.model.hparams.n_audio_ctx) * 320, @max(800, @as(usize, self.opts.max_window_ms) * 16));
        const step = @as(usize, self.opts.step_ms) * 16;
        if (step > window) return error.InvalidArgument;
        const target = silenceSamples(self.opts.silence_commit_ms);
        var remaining = samples;
        while (remaining.len != 0) {
            const frame = if (target == 0) 160 else @min(160, target - self.trailing_silence_samples);
            const take = @min(remaining.len, frame - self.activity_samples, step - self.samples_since_decode, window - self.pcm_buf.items.len);
            try self.pcm_buf.appendSlice(a, remaining[0..take]);
            self.samples_since_decode += take;
            self.total_samples_seen += take;
            remaining = remaining[take..];
            self.activity_samples += take;
            if (self.activity_samples == frame) {
                const tail = self.pcm_buf.items[self.pcm_buf.items.len - frame ..];
                const rms = bufferRms(tail);
                const quiet = rms < self.threshold() or (self.opts.adaptive_gate and rms < 0.00017);
                // Follow dips quickly and rise slowly, even during long utterances.
                self.noise += (if (rms < self.noise) @as(f32, 0.3) else 0.01) * (@min(rms, self.threshold()) - self.noise);
                self.voiced_since_decode = self.voiced_since_decode or !quiet;
                self.trailing_silence_samples = if (quiet) self.trailing_silence_samples + frame else 0;
                self.activity_samples = 0;
            }
            const rotate = self.pcm_buf.items.len == window;
            const active_samples = self.pcm_buf.items.len - self.context_samples;
            const natural = target != 0 and self.opts.adaptive_endpoint and ((active_samples >= 11200 and active_samples -| self.trailing_silence_samples <= 13600 and self.trailing_silence_samples >= 9600) or (active_samples >= 44000 and self.trailing_silence_samples >= 2240) or (active_samples >= 32000 and self.trailing_silence_samples >= 5600));
            const endpoint = natural or (target != 0 and self.trailing_silence_samples >= target);
            if (self.samples_since_decode < step and !rotate and !endpoint) continue;
            const voiced = self.pendingVoice();
            self.voiced_since_decode = false;
            self.samples_since_decode = 0;
            if (!voiced and !self.needs_final and self.prev_hypothesis.len == 0) {
                if (endpoint) self.trailing_silence_samples = 0;
                if (endpoint or rotate or (self.activity_samples == 0 and self.pcm_buf.items.len >= 320)) self.keepContext(if (endpoint) 0 else @min(16000, window / 2));
                continue;
            }
            if (!endpoint or voiced or self.needs_final or self.prev_hypothesis.len == 0) {
                self.decodeCurrentBuffer(!endpoint, rotate, committed) catch |err| switch (err) {
                    error.NeedMoreAudio => continue,
                    else => return err,
                };
            }
            if (endpoint or (rotate and self.pcm_buf.items.len == window)) {
                self.reason = if (natural) .adaptive_pause else if (endpoint) .silence else .window;
                try self.commitTail(committed);
                self.keepContext(if (endpoint) 0 else @min(16000, window / 2));
                if (endpoint) {
                    self.prompt_tokens.clearRetainingCapacity();
                    self.noise = 0;
                }
            }
        }
    }

    fn keepContext(self: *StreamSession, count: usize) void {
        self.clearClosed();
        const n = @min(self.pcm_buf.items.len, count) / 320 * 320;
        self.spectra.advance(self.pcm_buf.items.len - n);
        std.mem.copyForwards(f32, self.pcm_buf.items[0..n], self.pcm_buf.items[self.pcm_buf.items.len - n ..]);
        self.pcm_buf.items.len = n;
        self.context_samples = n;
        self.activity_samples = @min(self.activity_samples, n);
    }

    fn observe(self: *StreamSession, raw: []u8, committed: *std.ArrayList(u8)) !void {
        return self.observeTurn(raw, committed, false);
    }

    // Reuse belongs to a single decode. Update counters can cover several
    // decoding steps when callers deliver a large packet.
    fn observeTurn(self: *StreamSession, raw: []u8, committed: *std.ArrayList(u8), verified_boundary: bool) !void {
        const a = self.allocator;
        var hyp = raw;
        errdefer a.free(hyp);
        const prefix = self.prev_hypothesis[0..self.confirmed_prefix_len];
        self.repaired = prefix.len != 0 and !std.mem.startsWith(u8, hyp, prefix);
        if (self.repaired) {
            // A revised prefix is immutable to the caller. Align by complete
            // words or non-space characters, never by a stale byte offset.
            const suffix = alignedSuffix(prefix, hyp);
            const separator: []const u8 = if (suffix.len > 0 and suffix[0] != ' ' and unicode.joinAfter(unicode.lastScalar(prefix), suffix)) " " else "";
            const reconciled = try std.mem.concat(a, u8, &.{ prefix, separator, suffix });
            a.free(hyp);
            hyp = reconciled;
        }
        const extra = @min(self.extra_hyps.len, self.opts.agreement_n -| 2);
        var common: usize = 0;
        if (self.prev_hypothesis.len != 0 and self.extra_count >= extra) {
            common = longestCommonWordPrefix(self.prev_hypothesis, hyp);
            for (self.extra_hyps[0..extra]) |old| common = @min(common, longestCommonWordPrefix(old, hyp));
        }
        if (self.needs_final and self.pcm_buf.items.len < 96000 and self.model.hparams.n_audio_ctx >= 1000) {
            const closed = self.closed_text.items;
            // A following distinct turn confirms the first boundary. Leave
            // repeated attacks tentative until their closing phrase arrives.
            common = if ((self.closed_turns.items.len >= 2 or (self.closed_turns.items.len == 1 and verified_boundary)) and !transcriber.repeatedOpening(closed) and !transcriber.hasPulsedOpening(self.pcm_buf.items))
                @min(common, longestCommonWordPrefix(closed[0..self.closed_turns.items[self.closed_turns.items.len -| 2].bytes], hyp))
            else
                0;
        }
        // A trailing fragment can acquire a contraction in the next update.
        if (common == hyp.len and self.pcm_buf.items.len != 0 and common != 0 and std.ascii.isAlphabetic(hyp[common - 1]) and self.trailing_silence_samples < 1600) {
            common = std.mem.lastIndexOfScalar(u8, hyp, ' ') orelse 0;
        }
        if (common > self.confirmed_prefix_len) {
            self.work.verified_boundary = verified_boundary and self.needs_final and self.pcm_buf.items.len < 96000 and self.model.hparams.n_audio_ctx >= 1000 and self.closed_turns.items.len == 1;
            try appendText(a, committed, hyp[self.confirmed_prefix_len..common]);
            self.confirmed_prefix_len = common;
        }
        if (extra != 0 and self.prev_hypothesis.len != 0) {
            if (self.extra_count == extra) {
                a.free(self.extra_hyps[0]);
                std.mem.copyForwards([]u8, self.extra_hyps[0 .. extra - 1], self.extra_hyps[1..extra]);
                self.extra_count -= 1;
            }
            self.extra_hyps[self.extra_count] = self.prev_hypothesis;
            self.extra_count += 1;
        } else a.free(self.prev_hypothesis);
        self.prev_hypothesis = hyp;
    }

    fn commitTail(self: *StreamSession, committed: *std.ArrayList(u8)) !void {
        const a = self.allocator;
        try appendText(a, committed, self.prev_hypothesis[self.confirmed_prefix_len..]);
        if (self.repaired and self.current_ids.items.len != 0) {
            const accepted = try self.model.tokenizer.encode(a, self.prev_hypothesis);
            defer a.free(accepted);
            try self.remember(accepted);
        } else try self.remember(self.current_ids.items);
        if (self.opts.lock_language and self.locked_language == null and self.prev_hypothesis.len != 0) self.locked_language = self.candidate_language;
        self.needs_final = false;
        self.gap_scan = .{};
        self.repaired = false;
        self.last_aligned = 0;
        self.current_ids.clearRetainingCapacity();
        self.clearHypotheses();
        self.trailing_silence_samples = 0;
    }

    fn capture(self: *StreamSession, ids: []const u32, rollback: bool, eot: u32) !void {
        self.current_ids.clearRetainingCapacity();
        if (rollback) {
            self.prompt_tokens.clearRetainingCapacity();
            return;
        }
        try self.current_ids.ensureTotalCapacity(self.allocator, ids.len);
        for (ids) |id| if (id < eot) {
            self.current_ids.appendAssumeCapacity(id);
        };
    }

    fn prompt(self: *StreamSession) ![]const u32 {
        self.combined.clearRetainingCapacity();
        const limit = self.model.hparams.n_text_ctx / 2;
        const initial = self.opts.decode.prompt_tokens;
        const history = self.prompt_tokens.items;
        try self.combined.appendSlice(self.allocator, initial[initial.len -| (limit -| history.len)..]);
        try self.combined.appendSlice(self.allocator, history[history.len -| limit..]);
        return self.combined.items;
    }

    fn remember(self: *StreamSession, tokens: []const u32) !void {
        try self.prompt_tokens.appendSlice(self.allocator, tokens);
        if (self.prompt_tokens.items.len > 96) {
            const items = self.prompt_tokens.items;
            std.mem.copyForwards(u32, items[0..96], items[items.len - 96 ..]);
            self.prompt_tokens.items.len = 96;
        }
    }

    fn clearHypotheses(self: *StreamSession) void {
        const a = self.allocator;
        a.free(self.prev_hypothesis);
        self.prev_hypothesis = &.{};
        for (self.extra_hyps[0..self.extra_count]) |old| a.free(old);
        self.extra_count = 0;
        self.confirmed_prefix_len = 0;
    }

    fn update(self: *StreamSession, committed: *std.ArrayList(u8), final: bool) !StreamUpdate {
        const a = self.allocator;
        const visible = if (final or self.opts.redact.len != 0) "" else std.mem.trim(u8, self.prev_hypothesis[self.confirmed_prefix_len..], " ");
        const changed = !std.mem.eql(u8, self.visible.items, visible);
        if (changed) {
            try self.visible.resize(a, visible.len);
            @memcpy(self.visible.items, visible);
        }
        const tentative = if (!changed and self.opts.changes_only) "" else visible;
        const empty: [:0]u8 = @constCast("");
        const pending = if (tentative.len == 0) empty else try a.dupeSentinel(u8, tentative, 0);
        errdefer if (pending.len != 0) a.free(pending);
        var output = if (self.opts.redact.len == 0) (if (committed.items.len == 0) empty else try committed.toOwnedSliceSentinel(a, 0)) else blk: {
            if (self.redactor == null) self.redactor = try redact_mod.Redactor.init(a, self.opts.redact);
            self.redactor.?.spoken_digits = self.opts.spoken_digits;
            self.redactor.?.verification_codes = self.opts.verification_codes;
            self.redactor.?.partial_card = self.opts.partial_card;
            self.redactor.?.partial_ssn = self.opts.partial_ssn;
            self.redactor.?.birth_cues_only = self.opts.birth_cues_only;
            self.redactor.?.preserve_quantities = self.opts.preserve_quantities;
            self.redactor.?.internal_mailboxes = self.opts.internal_mailboxes;
            try appendText(a, &self.private_tail, committed.items);
            const masked = try self.redactor.?.publish(a, &self.private_tail, final);
            defer a.free(masked);
            break :blk if (masked.len == 0) empty else try a.dupeSentinel(u8, masked, 0);
        };
        if (output.len != 0) {
            errdefer a.free(output);
            if (unicode.joinAfter(self.previous_scalar, output)) {
                const spaced = try a.allocSentinel(u8, output.len + 1, 0);
                spaced[0] = ' ';
                @memcpy(spaced[1..], output);
                a.free(output);
                output = spaced;
            }
            self.previous_scalar = unicode.lastScalar(output);
        }
        const cursor = self.total_samples_seen / 16;
        const start = self.published_cursor;
        // Never advance across retained audio or unpublished redaction context.
        if (final or self.private_tail.items.len == 0) self.replay_from_ms = if (final) cursor else (self.total_samples_seen - self.pcm_buf.items.len) / 16;
        if (output.len != 0) {
            self.published_cursor = cursor;
            if (self.first_confirmation_ms == null) self.first_confirmation_ms = cursor;
        }
        self.work.private_context = !final and self.private_tail.items.len != 0;
        const buffering = self.reason == .agreement and self.work.decoded_samples == 0 and output.len == 0 and !changed;
        defer self.reason = .agreement;
        defer self.work = .{};
        return .{ .work = self.work, .replay_from_ms = self.replay_from_ms, .span_start_ms = start, .reason = if (final) .flush else if (buffering) .buffering else self.reason, .first_confirmation_ms = self.first_confirmation_ms, .tentative_changed = changed, .confirmed_text = output, .tentative_text = pending, .audio_cursor_ms = @intCast(self.total_samples_seen / 16) };
    }

    pub fn flush(self: *StreamSession) !StreamUpdate {
        return self.flushWithPcm(&.{});
    }

    pub fn flushWithPcm(self: *StreamSession, tail: []const f32) !StreamUpdate {
        try self.validate();
        try @import("../audio/ingest.zig").validateSamples(tail);
        errdefer self.failed = true;
        var committed: std.ArrayList(u8) = .empty;
        defer committed.deinit(self.allocator);
        try self.consume(tail, &committed);
        const active = self.pcm_buf.items[self.context_samples..];
        if (active.len >= 400 and (self.pendingVoice() or self.needs_final))
            try self.decodeCurrentBuffer(false, false, &committed);
        try appendText(self.allocator, &committed, self.prev_hypothesis[self.confirmed_prefix_len..]);
        const result = try self.update(&committed, true);
        self.reset();
        return result;
    }

    fn nextPage(tokens: []const u32, probabilities: []const f32) bool {
        // A page boundary alone cannot authorize consuming any of the PCM.
        return tokens.len != 0 and probabilities.len == tokens.len;
    }

    fn decodeSpan(self: *StreamSession, pcm: []const f32, context: usize, offset: u64, cache: ?*mel_mod.FrameCache, mode: enum { usual, expanded, alternate, series, loop_retry }) !decoder.DecodedChunk {
        const expanded = mode == .expanded or mode == .loop_retry;
        const alternate = mode == .alternate or mode == .series or mode == .loop_retry;
        const h = self.model.hparams;
        // Dynamic audio_ctx: compute Mel + encode ONLY active speech length + 1.5s margin!
        const isolated = context == 0 and pcm.len <= 18400 and h.n_audio_ctx >= 1000;
        const active_enc_frames = if (expanded) @as(usize, h.n_audio_ctx) else if (isolated or mode == .series) @max(@as(usize, 150), (pcm.len / 320) + 100) else @min(@as(usize, h.n_audio_ctx), @max(@as(usize, 100), (pcm.len / 320) + 75));
        self.work.decoded_samples += pcm.len;
        const mel = if (self.model.mel_ranges.len != 0) try mel_mod.computeCached(self.allocator, pcm, self.model.mel_filters, self.model.mel_ranges, active_enc_frames * 2, self.opts.decode.n_threads, cache) else try self.model.logMel(self.allocator, pcm, active_enc_frames * 2, self.opts.decode.n_threads);
        defer mel.deinit(self.allocator);
        if (mode == .series and !transcriber.similarBeats(pcm, mel)) return error.DistinctBeats;
        self.work.encoder_frames += active_enc_frames;

        self.enc_ws.reuse_output = true;
        self.enc_ws.cancelled = self.opts.decode.cancelled;
        self.alignment.ws.cancelled = self.opts.decode.cancelled;
        const enc = try engine.encodeMelWithWorkspace(self.allocator, &self.enc_ws, self.model, mel.data, mel.n_frames, active_enc_frames, self.opts.decode.n_threads);
        defer enc.deinit(self.allocator);

        if (self.cross_kv == null or self.cross_kv.?.max_enc_len < enc.enc_len) {
            const cap = @min(h.n_audio_ctx, std.mem.alignForward(usize, enc.enc_len, 256));
            const next = try kv_mod.CrossKVCache.init(self.allocator, h.n_text_layer, cap, h.n_text_state);
            if (self.cross_kv) |*old_ckv| old_ckv.deinit(self.allocator);
            self.cross_kv = next;
        }
        const cross_kv = &self.cross_kv.?;
        // Overlap is encoder context only. Cross attention begins exactly
        // at the first uncommitted 20 ms frame.
        const skip = context / 320;
        const active = engine.EncodeResult{ .hidden = enc.hidden[skip * enc.d_model ..], .d_model = enc.d_model, .enc_len = enc.enc_len - skip };
        engine.precomputeCrossKVWithScratch(self.model, &active, cross_kv, self.enc_ws.q8_scratch, self.opts.decode.n_threads);

        var dec_opts = self.opts.decode;
        if (dec_opts.beam_size == 1 and dec_opts.temperature == 0 and dec_opts.best_of == 1 and
            (alternate or (expanded and transcriber.rhythmicPhrase(pcm[context..])))) dec_opts.beam_size = @min(self.opts.recovery_beam, 3);
        if (dec_opts.temperature == 0 and dec_opts.beam_size == 1 and dec_opts.best_of == 1 and transcriber.repeatedList(pcm[context..]) != 0) {
            dec_opts.beam_size = @min(2, self.opts.recovery_beam);
            dec_opts.temperature_fallback = false;
        }
        if (self.locked_language) |lang| dec_opts.language = lang;
        dec_opts.prompt_tokens = if (expanded) &.{} else try self.prompt();
        // Timestamped decoding provides an independent termination signal
        // for short loops during final recovery.
        if (mode == .series or (expanded or isolated) and pcm.len < 64000 and self.model.hparams.n_audio_ctx >= 1000) dec_opts.without_timestamps = false;
        dec_opts.on_page = nextPage;
        if (mode == .loop_retry) {
            dec_opts.without_timestamps = false;
            dec_opts.temperature_fallback = false;
            dec_opts.on_page = null;
            dec_opts.max_tokens = @min(dec_opts.max_tokens, 40);
        }
        if (mode == .series) {
            // One short word per beat, with room for punctuation and times.
            dec_opts.max_tokens = @min(dec_opts.max_tokens, 32);
            dec_opts.on_page = null;
            dec_opts.temperature_fallback = false;
        }
        dec_opts.window_offset = offset;

        const dur_ms: u32 = @intCast((pcm.len - context) / 16);
        var res = try decoder.decodeWithScratch(self.allocator, self.model, cross_kv, dur_ms, dec_opts, &self.dec_scratch);
        errdefer res.deinit(self.allocator);
        if ((res.incomplete() or res.text.len == 0) and self.prompt_tokens.items.len != 0) {
            self.prompt_tokens.clearRetainingCapacity();
            dec_opts.prompt_tokens = try self.prompt();
            const fresh = try decoder.decodeWithScratch(self.allocator, self.model, cross_kv, dur_ms, dec_opts, &self.dec_scratch);
            res.deinit(self.allocator);
            res = fresh;
        } else if (self.prompt_tokens.items.len != 0 and repeatedPhrase(res.text)) {
            // The confirmed text can prime the model to skip the next words
            // and write a phrase twice. Keep the unprimed reading if it differs.
            const initial = self.opts.decode.prompt_tokens;
            dec_opts.prompt_tokens = initial[initial.len -| self.model.hparams.n_text_ctx / 2 ..];
            const fresh = try decoder.decodeWithScratch(self.allocator, self.model, cross_kv, dur_ms, dec_opts, &self.dec_scratch);
            if (fresh.incomplete() or fresh.text.len == 0 or repeatedPhrase(fresh.text)) fresh.deinit(self.allocator) else {
                self.prompt_tokens.clearRetainingCapacity();
                res.deinit(self.allocator);
                res = fresh;
            }
        }
        if (mode == .expanded and dec_opts.beam_size > 1 and transcriber.rhythmMismatch(pcm[context..], res.text)) {
            // Compare alternate constraints on the same encoded speech.
            // A narrower beam can recover a pulse missing at the wider width.
            const width = dec_opts.beam_size;
            const omit = dec_opts.without_timestamps;
            for (0..3) |k| {
                dec_opts.beam_size = if (k == 1) width else width - 1;
                dec_opts.without_timestamps = if (k == 0) omit else !omit;
                const candidate = try decoder.decodeWithScratch(self.allocator, self.model, cross_kv, dur_ms, dec_opts, &self.dec_scratch);
                if (!candidate.incomplete() and transcriber.repeatedOpening(candidate.text) and !transcriber.rhythmMismatch(pcm[context..], candidate.text)) {
                    res.deinit(self.allocator);
                    res = candidate;
                    break;
                }
                candidate.deinit(self.allocator);
            }
        }
        return res;
    }

    // A strict split reports a remaining loop so that the caller can verify
    // the whole turn instead. Otherwise every span yields what it can.
    fn retrySplit(self: *StreamSession, pcm: []const f32, offset: u64, failed: *const decoder.DecodedChunk, joined: *std.ArrayList(u8), strict: bool) anyerror!void {
        if (!strict and failed.stopped_on_loop and repeatedTranscript(failed.tokens, @intCast(pcm.len / 16)) != null) return self.keepFirstCopy(failed, joined);
        if (pcm.len < 8000) return if (strict and failed.stopped_on_loop) error.RepetitionLoop else self.keepFirstCopy(failed, joined);
        // Prefer a quiet 20 ms boundary in the middle third. Both halves
        // shrink even if no pause is present.
        var cut = pcm.len / 2;
        var energy = bufferRms(pcm[cut - 160 .. cut + 160]);
        var at = pcm.len / 3;
        while (at < pcm.len * 2 / 3) : (at += 320) {
            const score = bufferRms(pcm[at - 160 .. at + 160]);
            if (score < energy) {
                energy = score;
                cut = at;
            }
        }
        for ([_]usize{ 0, cut }, [_]usize{ cut, pcm.len }) |start, end| {
            const part = pcm[start..end];
            if (std.mem.allEqual(f32, part, 0)) continue;
            const result = try self.decodeSpan(part, 0, offset + start, null, if (part.len < 32000 and self.model.hparams.n_audio_ctx >= 1000) .expanded else .usual);
            defer result.deinit(self.allocator);
            if (result.incomplete()) try self.retrySplit(part, offset + start, &result, joined, strict) else try appendText(self.allocator, joined, result.text);
        }
    }

    // Under half a second there is nothing left to split. A loop there
    // usually repeats a real word, so keep its first copy; a span that hit
    // the token budget without looping has no trustworthy text. Either way
    // the stream keeps going instead of failing on one short span.
    fn keepFirstCopy(self: *StreamSession, failed: *const decoder.DecodedChunk, joined: *std.ArrayList(u8)) !void {
        if (!failed.stopped_on_loop) return;
        const cut = decoder.loopCut(failed.tokens) orelse return;
        const text = try self.model.tokenizer.decode(self.allocator, failed.tokens[0..cut]);
        defer self.allocator.free(text);
        try appendText(self.allocator, joined, std.mem.trim(u8, text, " \t\r\n"));
    }

    const GapScan = struct {
        pos: usize = 0,
        gap: usize = 0,
        peak: f32 = 0,
        cut: ?usize = null,
        fn advance(self: *GapScan, audio: []const f32) ?usize {
            if (self.cut != null) return self.cut;
            while (self.pos + 12800 <= audio.len) : (self.pos += 160) {
                const level = bufferRms(audio[self.pos..][0..160]);
                if (level < @max(0.00017, @min(0.0018, self.peak * 0.012))) {
                    self.gap += 160;
                    continue;
                }
                self.peak = @max(self.peak, level);
                if (self.gap >= 2240 and self.pos >= 44000 and self.pos - self.gap >= 16000) {
                    self.cut = self.pos - @min(self.gap / 2, 1600);
                    return self.cut;
                }
                self.gap = 0;
            }
            return null;
        }
    };
    fn checkedSpan(self: *StreamSession, pcm: []const f32, context: usize, offset: u64, cache: ?*mel_mod.FrameCache, final: bool) !decoder.DecodedChunk {
        // At an endpoint the amount of leading quiet depends on the push
        // cadence. Anchor a short turn to its first sustained attack so
        // changes to buffering do not move the final consonant across frames.
        var scratch: [18400]f32 = undefined;
        var samples = pcm;
        var history = context;
        var spectra = cache;
        var turn = pcm[context..];
        if (final and turn.len > 16800 and turn.len <= 48000) {
            // A long pause may straddle the last adaptive endpoint. Omit
            // digital padding around a single remaining short utterance.
            var start: usize = 0;
            while (start + 160 <= turn.len and std.mem.allEqual(f32, turn[start..][0..160], 0)) start += 160;
            const end = transcriber.speechEnd(turn, false);
            if (end > start and end - start <= 16800) turn = turn[start..end];
        }
        if (final and turn.len <= 16800 and self.model.hparams.n_audio_ctx >= 1000) {
            samples = transcriber.anchorCommand(turn, &scratch);
            history = 0;
            spectra = null;
        }
        var result = try self.decodeSpan(samples, history, offset, spectra, .usual);
        errdefer result.deinit(self.allocator);
        if (final and self.opts.recovery_beam > 1 and turn.len <= 16800 and self.model.hparams.n_audio_ctx >= 1000 and transcriber.uncertainCommand(result.text)) {
            const other = try self.decodeSpan(turn, 0, offset, null, .alternate);
            if (!other.incomplete() and other.text.len > 0) {
                result.deinit(self.allocator);
                result = other;
            } else other.deinit(self.allocator);
        }
        if (final and self.model.hparams.n_audio_ctx >= 1000 and (transcriber.rhythmicPhrase(pcm[context..]) or result.incomplete() or (result.failed_quality and (pcm.len > 16800 or self.opts.decode.beam_size > 1)) or result.text.len == 0 or decoder.suspicious(result.text, @intCast((pcm.len - context) / 16)))) {
            if (!result.incomplete() and transcriber.repeatedOpening(result.text) and transcriber.rhythmicPhrase(pcm[context..]) and !transcriber.rhythmMismatch(pcm[context..], result.text)) return result;
            // Match the file decoder's DC rejection on repeated phrases.
            // Use the exact endpoint, including the available release, and
            // bypass cached frames computed from the unfiltered waveform.
            const filtered = if (history == 0 and transcriber.rhythmicPhrase(samples))
                try self.allocator.dupe(f32, samples)
            else
                null;
            defer if (filtered) |buf| self.allocator.free(buf);
            if (filtered) |buf| {
                @import("../audio/ingest.zig").applyPreprocess(buf, .{});
                // A high-pass filter leaves an exponentially decaying tail
                // in digital silence. Keep the retry at the PCM16 noise floor
                // when every input sample was representable in that format.
                for (samples) |x| {
                    if (x * 32768 != @round(x * 32768)) break;
                } else {
                    for (buf) |*x| x.* = @round(x.* * 32768) / 32768;
                }
            }
            const next = try self.decodeSpan(filtered orelse samples, history, offset, if (filtered == null) spectra else null, .expanded);
            result.deinit(self.allocator);
            result = next;
            if (!result.incomplete() and result.failed_quality and (self.opts.decode.beam_size > 1 or result.compression_ratio > self.opts.decode.compression_ratio_threshold)) return error.LowQualityTranscript;
        }
        return result;
    }

    fn automaticRecovery(self: *const StreamSession) bool {
        const options = self.opts.decode;
        return self.confirmed_prefix_len == 0 and self.opts.recovery_beam >= 2 and
            options.beam_size == 1 and options.temperature == 0 and options.best_of == 1 and
            options.prompt_tokens.len == 0 and options.hotwords == null and options.opening_tokens == null and
            options.task == .transcribe and options.draft_model == null and !self.model.tokenizer.special.is_multilingual;
    }

    fn canRecoverLoop(self: *const StreamSession, active: []const f32, loop: []const u8) bool {
        return self.automaticRecovery() and self.model.hparams.n_audio_ctx >= 1000 and
            active.len >= 16000 and active.len <= 128000 and transcriber.repeatedOpening(loop);
    }

    // `opts.lock_language` keeps the first confirmed language. A candidate
    // list settles on the first window with speech.
    fn lockLanguage(self: *StreamSession, language: []const u8, text: []const u8) void {
        if (self.locked_language != null) return;
        const confirmed = self.opts.lock_language and self.confirmed_prefix_len > 0;
        if (confirmed or (text.len != 0 and isCandidateList(self.opts.decode.language))) self.locked_language = language;
    }

    // A recursive split can end inside a repeated word. Only after it
    // fails, re-encode the whole short turn and compare two bounded
    // searches on the same features. Discard any partial split output.
    fn recoverLoop(self: *StreamSession, active: []const f32, offset: u64, loop: []const u8, joined: *std.ArrayList(u8)) !void {
        const timed = try self.decodeSpan(active, 0, offset, null, .loop_retry);
        defer timed.deinit(self.allocator);
        const ms: u32 = @intCast(active.len / 16);
        if (timed.incomplete() or timed.failed_quality or decoder.suspicious(timed.text, ms)) return error.RepetitionLoop;
        var opts = self.opts.decode;
        opts.window_offset = offset;
        opts.beam_size = @min(self.opts.recovery_beam, 3);
        opts.temperature_fallback = false;
        opts.without_timestamps = true;
        opts.on_page = null;
        opts.max_tokens = @min(opts.max_tokens, 40);
        const other = try decoder.decodeWithScratch(self.allocator, self.model, &self.cross_kv.?, ms, opts, &self.dec_scratch);
        defer other.deinit(self.allocator);
        if (other.incomplete() or other.failed_quality or decoder.suspicious(other.text, ms) or
            !transcriber.confirmsLoopRecovery(loop, timed.text, other.text)) return error.RepetitionLoop;
        joined.clearRetainingCapacity();
        try appendText(self.allocator, joined, timed.text);
    }

    // The separate readings can disagree when a small shift in the
    // onset changes a short word. Only accept a complete joint decode
    // that independently confirms both the word and the acoustic count.
    fn checkSeries(self: *StreamSession, active: []const f32, offset: u64, joined: *std.ArrayList(u8), ends: []const usize) !void {
        const parts = ends.len;
        if (parts < 4 or parts > 8 or !self.automaticRecovery()) return;
        const word = transcriber.disputedBeat(joined.items, ends) orelse return;
        if (transcriber.isolatedBeats(active) != parts) return;
        const candidate = self.decodeSpan(active, 0, offset, null, .series) catch |err| switch (err) {
            error.DistinctBeats => return,
            else => return err,
        };
        defer candidate.deinit(self.allocator);
        if (candidate.incomplete() or candidate.failed_quality or !transcriber.confirmsBeats(candidate.text, parts, word)) return;
        try self.capture(candidate.tokens, candidate.discardHistory(), self.model.tokenizer.special.eot);
        self.candidate_language = candidate.language;
        joined.clearRetainingCapacity();
        try appendText(self.allocator, joined, std.mem.trim(u8, candidate.text, " \r\n\t"));
    }

    fn decoderPcm(self: *StreamSession) ![]const f32 {
        if (self.model.hparams.n_audio_ctx < 1000 or self.model.tokenizer.special.is_multilingual)
            return self.pcm_buf.items;
        const previous = self.level.gain;
        const pcm = try self.level.prepare(self.allocator, self.pcm_buf.items);
        if (previous != self.level.gain) {
            // All three caches describe samples at the previous gain.
            self.spectra.rows.clearRetainingCapacity();
            self.gap_scan = .{};
            self.clearClosed();
        }
        return pcm;
    }

    fn decodeCurrentBuffer(self: *StreamSession, slide: bool, forced: bool, committed: *std.ArrayList(u8)) !void {
        const pcm = try self.decoderPcm();
        const active = pcm[self.context_samples..];
        const offset = self.total_samples_seen - active.len;
        if (self.model.hparams.n_audio_ctx >= 1000) {
            const vad = @import("../audio/vad.zig");
            if (vad.digitalLoop(active) or vad.singleCarrier(active)) return;
            // Fixed endpoints can contain several acoustic turns. Re-decode
            // them independently before committing even when the first
            // hypothesis terminated cleanly with a plausible short sentence.
            // Like offline regions, only English-only checkpoints split here.
            const turns = transcriber.replyTurns(true, self.model.hparams.n_audio_ctx, self.model.tokenizer.special.is_multilingual);
            const turn = if (turns) transcriber.isolatedTurn(active) else null;
            const first_cut = if (!turns or transcriber.rhythmicPhrase(active) or transcriber.repeatedList(active) != 0) null else if (!slide or forced) turn orelse self.gap_scan.advance(active) else if (turn != null and turn.? < 16000) turn else null;
            if (first_cut != null) {
                var joined: std.ArrayList(u8) = .empty;
                defer joined.deinit(self.allocator);
                if (self.closed_offset != offset or !std.mem.eql(u8, self.closed_language orelse "", self.locked_language orelse "")) self.clearClosed();
                self.closed_offset = offset;
                self.closed_language = self.locked_language;
                var pos: usize = 0;
                var index: usize = 0;
                var reused = false;
                var ends: [8]usize = undefined;
                while (pos < active.len) {
                    var scan: GapScan = .{};
                    const cut = if (pos == 0) first_cut else transcriber.isolatedTurn(active[pos..]) orelse scan.advance(active[pos..]);
                    const part = active[pos..][0 .. cut orelse active.len - pos];
                    if (pos != 0) self.prompt_tokens.clearRetainingCapacity();
                    if (index < self.closed_turns.items.len) {
                        const prev = self.closed_turns.items[index];
                        if (cut != null and prev.end == pos + part.len) {
                            try joined.appendSlice(self.allocator, self.closed_text.items[joined.items.len..prev.bytes]);
                            self.work.cache_hits +|= 1;
                            reused = true;
                            if (index < ends.len) ends[index] = joined.items.len;
                            pos = prev.end;
                            index += 1;
                            continue;
                        }
                        self.closed_turns.shrinkRetainingCapacity(index);
                        self.closed_text.shrinkRetainingCapacity(joined.items.len);
                    }
                    // A partial step can end inside the next attack. Keep the
                    // completed turns cached and defer that fragment to the
                    // next step, endpoint or flush.
                    if (slide and !forced and cut == null and pos != 0 and deferFragment(part.len, self.opts.decode.temperature)) {
                        self.work.deferred_samples += part.len;
                        self.needs_final = true;
                        try self.observeTurn(try joined.toOwnedSlice(self.allocator), committed, confirmsBoundary(reused, part.len));
                        return;
                    }
                    if (slide and !forced and cut == null and pos != 0) self.work.eligible_fragments +|= 1;
                    const result = try self.checkedSpan(part, 0, offset + pos, null, true);
                    defer result.deinit(self.allocator);
                    if (slide and !forced and cut == null and result.incomplete()) {
                        self.needs_final = true;
                        return error.NeedMoreAudio;
                    }
                    if (result.incomplete()) try self.retrySplit(part, offset + pos, &result, &joined, false) else try appendText(self.allocator, &joined, std.mem.trim(u8, result.text, " \r\n\t"));
                    if (pos + part.len == active.len) try self.capture(result.tokens, result.discardHistory() or result.incomplete(), self.model.tokenizer.special.eot);
                    self.candidate_language = result.language;
                    self.lockLanguage(result.language, std.mem.trim(u8, result.text, " \r\n\t"));
                    pos += part.len;
                    if (cut != null and slide and !forced and self.opts.decode.temperature == 0 and !result.incomplete() and index == self.closed_turns.items.len) {
                        try self.closed_text.appendSlice(self.allocator, joined.items[self.closed_text.items.len..]);
                        try self.closed_turns.append(self.allocator, .{ .end = pos, .bytes = joined.items.len });
                    }
                    if (index < ends.len) ends[index] = joined.items.len;
                    index += 1;
                }
                if (!slide and index <= ends.len) try self.checkSeries(active, offset, &joined, ends[0..index]);
                self.needs_final = slide and !forced;
                try self.observe(try joined.toOwnedSlice(self.allocator), committed);
                return;
            }
        }
        const res = try self.checkedSpan(pcm, self.context_samples, offset, &self.spectra, !slide or forced);
        defer res.deinit(self.allocator);
        const dur_ms: u32 = @intCast(active.len / 16);
        self.candidate_language = res.language;
        // A step can land inside the last quiet frame. Remember the
        // uncovered turn even when no fresh voice arrives before flush.
        self.needs_final = slide and !forced and ((self.opts.recovery_beam > 1 and transcriber.repeatedOpening(res.text)) or transcriber.rhythmicPhrase(active) or res.failed_quality or res.incomplete() or decoder.suspicious(res.text, dur_ms) or
            (self.model.hparams.n_audio_ctx >= 1000 and self.gap_scan.advance(active) != null));
        const dec_opts = self.opts.decode;
        const cross_kv = &self.cross_kv.?;
        if (res.incomplete()) {
            if (slide and !forced) {
                self.voiced_since_decode = true;
                return error.NeedMoreAudio;
            }
            // At EOF or a full window, retry shorter spans before advancing
            // the cursor. Reconcile once so already confirmed words stay put.
            var joined: std.ArrayList(u8) = .empty;
            defer joined.deinit(self.allocator);
            const strict = !slide and res.stopped_on_loop and self.canRecoverLoop(active, res.text);
            self.retrySplit(active, offset, &res, &joined, strict) catch |err| {
                if (!strict or err != error.RepetitionLoop) return err;
                self.recoverLoop(active, offset, res.text, &joined) catch |failure| {
                    if (failure != error.RepetitionLoop) return failure;
                    joined.clearRetainingCapacity();
                    try self.retrySplit(active, offset, &res, &joined, false);
                };
            };
            const recovered = try self.model.tokenizer.encode(self.allocator, joined.items);
            defer self.allocator.free(recovered);
            try self.capture(recovered, false, self.model.tokenizer.special.eot);
            try self.observe(try joined.toOwnedSlice(self.allocator), committed);
            self.lockLanguage(res.language, self.prev_hypothesis);
            return;
        }
        const bounded = if (!slide or forced) transcriber.boundedOpening(active, res.text) else res.text;
        if (bounded.len != res.text.len) {
            const corrected = try self.model.tokenizer.encode(self.allocator, bounded);
            defer self.allocator.free(corrected);
            try self.capture(corrected, false, self.model.tokenizer.special.eot);
        } else try self.capture(res.tokens, res.discardHistory(), self.model.tokenizer.special.eot);
        const trimmed = std.mem.trim(u8, bounded, " \t\r\n");
        if (slide and !forced and trimmed.len == 0 and self.prev_hypothesis.len != 0) {
            self.voiced_since_decode = true;
            return;
        }
        if (slide and !forced and decoder.suspicious(trimmed, dur_ms)) {
            self.voiced_since_decode = true;
            return error.NeedMoreAudio;
        }
        try self.observe(try self.allocator.dupe(u8, trimmed), committed);
        self.lockLanguage(res.language, self.prev_hypothesis);
        const agreed = self.prev_hypothesis[0..self.confirmed_prefix_len];
        if (slide and (forced or (dur_ms >= @max(6000, self.opts.max_window_ms / 2) and agreed.len > self.last_aligned)) and !res.discardHistory() and std.ascii.startsWithIgnoreCase(trimmed, agreed)) {
            self.last_aligned = agreed.len;
            const words = try self.alignment.compute(self.allocator, self.model, cross_kv, res.tokens, res.token_probs, &.{.{ .tok_start = 0, .tok_end = res.tokens.len, .start_ms = 0, .end_ms = dur_ms }}, 0, dur_ms, res.language, dec_opts.task, dec_opts.n_threads);
            defer {
                for (words) |w| w.deinit(self.allocator);
                self.allocator.free(words);
            }
            if (try self.slideAt(trimmed, res.text.len - std.mem.trimStart(u8, res.text, " \t\r\n").len, words, dur_ms, if (forced) committed else null)) |suffix| {
                self.allocator.free(suffix);
                self.last_aligned = 0;
            }
        }
    }

    // Slide only where the confirmed text, token boundary, and DTW word end
    // all agree. Keep one second on both sides for acoustic context.
    fn slideAt(self: *StreamSession, text: []const u8, leading: usize, words: []const @import("align.zig").WordTiming, duration: u32, forced: ?*std.ArrayList(u8)) !?[]u8 {
        var offset: usize = 0;
        var ids: usize = 0;
        var bytes: usize = 0;
        var cut: usize = 0;
        var accepted: usize = 0;
        var end: usize = 0;
        for (words) |word| {
            if (word.end_ms > duration - @min(1000, duration / 4)) break;
            if (word.approximate) break;
            while (offset < text.len and text[offset] == ' ') offset += 1;
            if (!std.mem.startsWith(u8, text[offset..], word.text)) break;
            offset += word.text.len;
            if (offset > self.confirmed_prefix_len and (forced == null or cut != 0)) break;
            while (ids < self.current_ids.items.len and bytes < offset + leading) : (ids += 1) bytes += self.model.tokenizer.tokenBytes(self.current_ids.items[ids]).len;
            if (bytes != offset + leading or word.end_ms < @min(2000, @max(20, duration / 5))) continue;
            cut = offset;
            accepted = ids;
            end = self.context_samples + @as(usize, word.end_ms / 20) * 320;
        }
        if (cut == 0) return null;
        const a = self.allocator;
        if (cut > self.confirmed_prefix_len) {
            try appendText(a, forced.?, text[self.confirmed_prefix_len..cut]);
            self.confirmed_prefix_len = cut;
        }
        const suffix = try a.dupe(u8, std.mem.trimStart(u8, text[cut..], " "));
        errdefer a.free(suffix);
        const old_tail = std.mem.trimStart(u8, self.prev_hypothesis[cut..], " ");
        const confirmed = self.confirmed_prefix_len -| (self.prev_hypothesis.len - old_tail.len);
        const old = try a.dupe(u8, old_tail);
        errdefer a.free(old);
        try self.remember(self.current_ids.items[0..accepted]);
        const rest = self.current_ids.items[accepted..];
        std.mem.copyForwards(u32, self.current_ids.items[0..rest.len], rest);
        self.current_ids.items.len = rest.len;
        // Keep the aligned suffix of every observation in the agreement ring.
        for (self.extra_hyps[0..self.extra_count]) |*item| {
            const revised = if (std.ascii.startsWithIgnoreCase(item.*, text[0..cut])) std.mem.trimStart(u8, item.*[cut..], " ") else alignedSuffix(text[0..cut], item.*);
            const next = try a.dupe(u8, revised);
            a.free(item.*);
            item.* = next;
        }
        a.free(self.prev_hypothesis);
        self.prev_hypothesis = old;
        self.confirmed_prefix_len = confirmed;
        if (duration < 6000) end -= @min(1920, end / 960 * 320);
        const history = if (duration < 6000) 0 else @min(16000, (end / 640) * 320);
        const drop = end - history;
        self.spectra.advance(drop);
        const remaining = self.pcm_buf.items[drop..];
        std.mem.copyForwards(f32, self.pcm_buf.items[0..remaining.len], remaining);
        self.pcm_buf.items.len = remaining.len;
        self.context_samples = history;
        self.gap_scan = .{};
        return suffix;
    }
};

fn nextUnit(text: []const u8) usize {
    var i: usize = 0;
    while (i < text.len and text[i] == ' ') i += 1;
    const start = i;
    while (i < text.len and text[i] != ' ') {
        const n = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        const end = @min(i + n, text.len);
        if (end - i == n and unicode.isCjkOrNonSpaced(std.unicode.utf8Decode(text[i..end]) catch 0)) return if (i == start) end else i;
        i = end;
    }
    return i;
}

fn unitCount(text: []const u8) usize {
    var rest = text;
    var n: usize = 0;
    while (rest.len != 0) : (n += 1) rest = rest[nextUnit(rest)..];
    return n;
}

fn afterUnits(text: []const u8, n: usize) []const u8 {
    var rest = text;
    for (0..n) |_| rest = rest[nextUnit(rest)..];
    return rest;
}

// Search close to the expected boundary. Prefer the longest matching
// committed suffix, breaking ties by distance to preserve repeated words.
fn alignedSuffix(prefix: []const u8, text: []const u8) []const u8 {
    const count = unitCount(prefix);
    const begin = count -| 32;
    var tail = afterUnits(prefix, begin);
    var words: [32][]const u8 = undefined;
    const n = count - begin;
    for (words[0..n]) |*w| {
        const end = nextUnit(tail);
        w.* = std.mem.trim(u8, tail[0..end], " .,!?");
        tail = tail[end..];
    }
    var scores: [33]usize = @splat(0);
    var rest = afterUnits(text, begin -| 32);
    var best = text;
    var length: usize = 0;
    var distance: usize = std.math.maxInt(usize);
    for (begin -| 32..count + 32) |i| {
        if (rest.len == 0) break;
        const end = nextUnit(rest);
        const word = std.mem.trim(u8, rest[0..end], " .,!?");
        rest = rest[end..];
        var k = n;
        while (k > 0) : (k -= 1) scores[k] = if (std.ascii.eqlIgnoreCase(words[k - 1], word)) scores[k - 1] + 1 else 0;
        const d = @max(i + 1, count) - @min(i + 1, count);
        if (i + 1 > count + @max(2, count / 3) and length >= 2) break;
        if (scores[n] > length or (length != 0 and scores[n] == length and d < distance)) {
            length = scores[n];
            distance = d;
            best = rest;
        }
    }
    if (length == 0 and count >= 2 and unitCount(text) > count and n >= 2 and std.ascii.eqlIgnoreCase(words[n - 1], words[n - 2])) {
        const first = nextUnit(text);
        const second = nextUnit(text[first..]);
        if (second > 0 and std.ascii.eqlIgnoreCase(std.mem.trim(u8, text[0..first], " .,!?"), std.mem.trim(u8, text[first .. first + second], " .,!?"))) return afterUnits(text, count);
    }
    if (length == 0) return fuzzySuffix(words[0..n], text, begin -| 32, count) orelse text;
    // One shared word far from the boundary is usually a coincidence, as
    // when "na ang" is rewritten "naang" and an earlier "ang" matches.
    if (length == 1 and distance > 2) return fuzzySuffix(words[0..n], text, begin -| 32, count) orelse best;
    return best;
}

// A revision can respell the last confirmed word ("matas" to "matakas") or
// split it ("nangahimbawa" to "nangang himbawa"), so no exact anchor exists
// even though the new text still transcribes the confirmed audio. Align the
// confirmed words to it, scoring near spellings and one word against two.
// After a slide the new text may begin past the confirmed words instead, so
// trust the alignment only when half of the confirmed words match exactly
// and, when all of them are in view, it starts at the first new word.
fn fuzzySuffix(words: []const []const u8, text: []const u8, first: usize, expected: usize) ?[]const u8 {
    if (words.len == 0) return null;
    var hyp: [96][]const u8 = undefined;
    var ends: [96]usize = undefined;
    var m: usize = 0;
    var rest = afterUnits(text, first);
    var pos = text.len - rest.len;
    while (m < hyp.len and rest.len != 0) : (m += 1) {
        const end = nextUnit(rest);
        hyp[m] = std.mem.trim(u8, rest[0..end], " .,!?");
        pos += end;
        ends[m] = pos;
        rest = rest[end..];
    }
    const Cell = struct {
        cost: u32,
        hits: u32,
        fn better(x: @This(), y: @This()) @This() {
            return if (y.cost < x.cost or (y.cost == x.cost and y.hits > x.hits)) y else x;
        }
        fn step(from: @This(), cost: u32, hits: u32) @This() {
            return .{ .cost = from.cost + cost, .hits = from.hits + if (cost == 0) hits else 0 };
        }
    };
    var before: [97]Cell = undefined;
    var prev: [97]Cell = undefined;
    for (&prev, 0..) |*cell, j| cell.* = .{ .cost = if (first == 0) @intCast(2 * j) else 0, .hits = 0 };
    var cur: [97]Cell = undefined;
    var joined: [96]u8 = undefined;
    for (words, 1..) |word, i| {
        cur[0] = .{ .cost = @intCast(2 * i), .hits = 0 };
        for (hyp[0..m], 0..) |other, j| {
            var cell = prev[j].step(closeness(word, other), 1);
            cell = cell.better(prev[j + 1].step(2, 0));
            cell = cell.better(cur[j].step(2, 0));
            if (j > 0) if (join(&joined, hyp[j - 1], other)) |both| {
                cell = cell.better(prev[j - 1].step(closeness(word, both), 1));
            };
            if (i > 1) if (join(&joined, words[i - 2], word)) |both| {
                cell = cell.better(before[j].step(closeness(both, other), 2));
            };
            cur[j + 1] = cell;
        }
        before = prev;
        prev = cur;
    }
    var best: ?usize = null;
    for (1..m + 1) |j| {
        if (prev[j].hits * 2 < words.len) continue;
        if (best) |b| {
            const d = @max(first + j, expected) - @min(first + j, expected);
            const bd = @max(first + b, expected) - @min(first + b, expected);
            if (prev[j].cost > prev[b].cost or (prev[j].cost == prev[b].cost and d >= bd)) continue;
        }
        best = j;
    }
    return if (best) |j| text[ends[j - 1]..] else null;
}

fn join(buf: []u8, a: []const u8, b: []const u8) ?[]const u8 {
    if (a.len + b.len > buf.len) return null;
    @memcpy(buf[0..a.len], a);
    @memcpy(buf[a.len..][0..b.len], b);
    return buf[0 .. a.len + b.len];
}

const mismatch: u32 = 4;

// 0 for the same word ignoring case, 1 when at most a quarter of the longer
// word's bytes differ, 2 for up to half, otherwise `mismatch`.
fn closeness(a: []const u8, b: []const u8) u32 {
    if (std.ascii.eqlIgnoreCase(a, b)) return 0;
    if (a.len == 0 or b.len == 0 or a.len > 64 or b.len > 64) return mismatch;
    var row: [65]usize = undefined;
    for (row[0 .. b.len + 1], 0..) |*cell, j| cell.* = j;
    for (a, 1..) |ca, i| {
        var diag = row[0];
        row[0] = i;
        for (b, 0..) |cb, j| {
            const up = row[j + 1];
            row[j + 1] = @min(@min(up, row[j]) + 1, diag + @intFromBool(std.ascii.toLower(ca) != std.ascii.toLower(cb)));
            diag = up;
        }
    }
    const longest = @max(a.len, b.len);
    return if (row[b.len] * 4 <= longest) 1 else if (row[b.len] * 2 <= longest) 2 else mismatch;
}

/// Tokens in one copy when a looping decode is nothing but the same
/// transcript over and over, dense enough (3 tokens and 1.5 per second) to
/// cover the span. Whisper does this after reading a short clip to the end;
/// splitting would only cut words in half. A stutter, or a loop after other
/// text, returns null so the span is split and decoded again.
fn repeatedTranscript(tokens: []const u32, dur_ms: u32) ?usize {
    const n = decoder.loopCut(tokens) orelse return null;
    if (n < 3 or @as(u64, n) * 2000 < @as(u64, dur_ms) * 3 or tokens.len % n != 0) return null;
    var at: usize = n;
    while (at < tokens.len) : (at += n) {
        if (!std.mem.eql(u32, tokens[at .. at + n], tokens[0..n])) return null;
    }
    return n;
}

/// True when the text ends with a phrase of three or more words written
/// twice in a row ("ang 1967 mid-Swar ang 1967 mid-Swar"), ignoring case and
/// punctuation. Shorter repeats are often real speech ("sige sige").
fn repeatedPhrase(text: []const u8) bool {
    var words: [96][]const u8 = undefined;
    var n: usize = 0;
    var rest = text;
    while (rest.len != 0) {
        const end = nextUnit(rest);
        const word = std.mem.trim(u8, rest[0..end], " .,!?");
        rest = rest[end..];
        if (word.len == 0) continue;
        if (n == words.len) {
            std.mem.copyForwards([]const u8, words[0 .. n - 1], words[1..n]);
            n -= 1;
        }
        words[n] = word;
        n += 1;
    }
    var k: usize = 3;
    outer: while (k * 2 <= n) : (k += 1) {
        for (words[n - k .. n], words[n - 2 * k .. n - k]) |x, y| {
            if (!std.ascii.eqlIgnoreCase(x, y)) continue :outer;
        }
        return true;
    }
    return false;
}

fn isCandidateList(language: ?[]const u8) bool {
    return std.mem.indexOfScalar(u8, language orelse return false, ',') != null;
}

fn appendText(a: std.mem.Allocator, out: *std.ArrayList(u8), raw: []const u8) !void {
    const text = std.mem.trim(u8, raw, " ");
    if (text.len == 0) return;
    if (unicode.joinAfter(unicode.lastScalar(out.items), text)) try out.append(a, ' ');
    try out.appendSlice(a, text);
}

inline fn isTrailingPunct(c: u8) bool {
    return c == ',' or c == '.' or c == ';' or c == ':' or c == '!' or c == '?';
}

/// Return the byte length in `b` of the longest common word-aligned prefix between `a` and `b`.
/// Tolerates trailing punctuation instability on the last tentative word for lower streaming latency!
pub fn longestCommonWordPrefix(a: []const u8, b: []const u8) usize {
    const limit = @min(a.len, b.len);
    var last_boundary: usize = 0;
    var i: usize = 0;
    while (i < limit and std.ascii.toLower(a[i]) == std.ascii.toLower(b[i])) : (i += 1) {
        if (a[i] == ' ') last_boundary = i;
        if (a[i] >= 0xc0) {
            const n = std.unicode.utf8ByteSequenceLength(a[i]) catch continue;
            if (i + n <= limit and std.mem.eql(u8, a[i .. i + n], b[i .. i + n]) and unicode.isCjkOrNonSpaced(std.unicode.utf8Decode(a[i .. i + n]) catch 0)) last_boundary = i + n;
        }
    }
    if (i == limit) {
        const a_at_end = (i == a.len) or (a[i] == ' ');
        const b_at_end = (i == b.len) or (b[i] == ' ');
        if (a_at_end and b_at_end) return i;
    }
    // Check if the mismatch is purely trailing punctuation on an otherwise matched word
    if (i > last_boundary) {
        const a_end = (i == a.len) or (a[i] == ' ') or (isTrailingPunct(a[i]) and (i + 1 == a.len or a[i + 1] == ' '));
        const b_end = (i == b.len) or (b[i] == ' ') or (isTrailingPunct(b[i]) and (i + 1 == b.len or b[i + 1] == ' '));
        if (a_end and b_end) {
            if (i < b.len and isTrailingPunct(b[i])) return i + 1;
            return i;
        }
    }
    return last_boundary;
}

test "longestCommonWordPrefix confirms only whole agreed words (punctuation tolerant)" {
    try std.testing.expectEqual(@as(usize, 11), longestCommonWordPrefix("hello world foo", "hello world bar"));
    try std.testing.expectEqual(@as(usize, 5), longestCommonWordPrefix("hello world", "hello wor"));
    try std.testing.expectEqual(@as(usize, 0), longestCommonWordPrefix("alpha", "beta"));
    try std.testing.expectEqual(@as(usize, 12), longestCommonWordPrefix("hello world", "hello world, next"));
}

test "stream reconciles shorter and multilingual revisions without re-emitting" {
    const a = std.testing.allocator;
    const model: wm_mod.WhisperModel = undefined;
    var session = StreamSession.init(a, &model, .{});
    defer session.deinit();
    var confirmed: std.ArrayList(u8) = .empty;
    defer confirmed.deinit(a);
    for ([_][]const u8{ "hello", "hello", "hi", "hi again", "hi again" }) |hyp| try session.observe(try a.dupe(u8, hyp), &confirmed);
    try std.testing.expectEqualStrings("hello hi again", confirmed.items);
    try std.testing.expectEqual(@as(usize, 6), longestCommonWordPrefix("你好", "你好世界"));
}

test "multi-step push decodes the active first second and keeps remainder" {
    const a = std.testing.allocator;
    var m = try wm_mod.initSyntheticTerminating(a, .{ .n_vocab = 64, .n_audio_ctx = 128, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    var session = StreamSession.init(a, &m, .{ .decode = .{ .without_timestamps = true, .temperature_fallback = false, .n_threads = 1 } });
    defer session.deinit();
    var pcm: [32017]f32 = @splat(0);
    @memset(pcm[0..16000], 0.2);
    const result = try session.pushPcm(&pcm);
    defer result.deinit(a);
    try std.testing.expect(session.cross_kv != null);
    try std.testing.expectEqual(@as(usize, 17), session.samples_since_decode);
    const last = try session.flush();
    defer last.deinit(a);
}

test "redacted stream holds fragments across updates" {
    const a = std.testing.allocator;
    const model: wm_mod.WhisperModel = undefined;
    var session = StreamSession.init(a, &model, .{ .redact = &.{.phone} });
    defer session.deinit();
    var confirmed: std.ArrayList(u8) = .empty;
    defer confirmed.deinit(a);
    for ([_][]const u8{ "555", "867", "5309" }) |part| {
        confirmed.clearRetainingCapacity();
        try confirmed.appendSlice(a, part);
        const u = try session.update(&confirmed, false);
        defer u.deinit(a);
        try std.testing.expectEqualStrings("", u.confirmed_text);
    }
    const u = try session.flush();
    defer u.deinit(a);
    try std.testing.expectEqualStrings("[REDACTED:PHONE]", u.confirmed_text);
}

test "redacted stream retains raw partial cards and publishes continuous CJK" {
    const a = std.testing.allocator;
    const model: wm_mod.WhisperModel = undefined;
    var session = StreamSession.init(a, &model, .{ .redact = &.{ .phone, .card, .url } });
    defer session.deinit();
    var confirmed: std.ArrayList(u8) = .empty;
    defer confirmed.deinit(a);
    for ([_][]const u8{ "411111111111", "1111", "one two three" }) |part| {
        confirmed.clearRetainingCapacity();
        try confirmed.appendSlice(a, part);
        const u = try session.update(&confirmed, false);
        defer u.deinit(a);
        try std.testing.expectEqualStrings("", u.confirmed_text);
    }
    const u = try session.flush();
    defer u.deinit(a);
    try std.testing.expectEqualStrings("[REDACTED:CARD] one two three", u.confirmed_text);
    confirmed.clearRetainingCapacity();
    try confirmed.appendSlice(a, "一二三四五六七八");
    const cjk = try session.update(&confirmed, false);
    defer cjk.deinit(a);
    try std.testing.expectEqualStrings("一二三四", cjk.confirmed_text);
}

test "stream aligns insertions, deletions, and repeated words" {
    try std.testing.expectEqualStrings("new words", alignedSuffix("we agree", "new words"));
    try std.testing.expectEqualStrings(" today", alignedSuffix("we agree", "agree today"));
    try std.testing.expectEqualStrings(" today", alignedSuffix("we agree", "we all agree today"));
    try std.testing.expectEqualStrings(" again", alignedSuffix("yes yes", "oh yes yes again"));
    // A revision that respells confirmed words still lines up with them.
    try std.testing.expectEqualStrings(" na bahagin", alignedSuffix("naganap ang pagbagbag sak sa matas", "Naganap ang pagbag sak, sa matakas na bahagin"));
    // Text that starts past the confirmed words after a slide stays new,
    // even when one short word or a loose spelling matches.
    try std.testing.expectEqualStrings("bago ang digmaan sa gip ng silangan", alignedSuffix("ang mga hangganan", "bago ang digmaan sa gip ng silangan"));
    try std.testing.expectEqualStrings("ang digmaan sa gip ng silangan.", alignedSuffix("ang mga hangganan", "ang digmaan sa gip ng silangan."));
    try std.testing.expectEqualStrings("ng haayop na nakapagtatakan", alignedSuffix("pangkat ng lobo", "ng haayop na nakapagtatakan"));
    try std.testing.expectEqualStrings(" ng liyon ay", alignedSuffix("I'm Ang mga pride", "Ang mga ride ng liyon ay"));
    try std.testing.expectEqualStrings(" na", alignedSuffix("ting nangahimbawa", "ting nangang himbawa na"));
    try std.testing.expectEqualStrings(" na", alignedSuffix("lupa in at", "lupain at na"));
    // A merged final pair does not anchor on an earlier copy of its word.
    try std.testing.expectEqualStrings(" yota, tobihangin ugalayong.", alignedSuffix(
        "Si Aris Total sa kapilosopo adunay tiyo rang teoria nga ang tanan kay binuhat sa usa ka kombin na siya sa usa daghahan pa sa upat ka elemento, pao ka na ang",
        "Si Aris Total sa Kapilosopo adon nai teorang teoria nga ang tanan kay binuhat sa usa ka kombinasyong sa usa, daghahan pa sa upat ka elemento, pao ka naang yota, tobihangin ugalayong.",
    ));
    try std.testing.expectEqual(@as(u32, 2), closeness("matas", "matakas"));
    try std.testing.expect(repeatedPhrase("Ang 1967 mid-Swar ang 1967 mid-Swar"));
    try std.testing.expect(repeatedPhrase("sa mga utlanan. Ang 1967 mid-Swar, ang 1967 mid-Swar."));
    try std.testing.expect(!repeatedPhrase("sa wala pa ang 1967 mid-Swar."));
    try std.testing.expect(!repeatedPhrase("sige sige nga nga"));
    try std.testing.expect(!repeatedPhrase(""));
    try std.testing.expectEqual(@as(u32, 2), closeness("Niño", "nino"));
    try std.testing.expectEqual(@as(u32, 1), closeness("nangahimbawa", "nanganghimbawa"));
    try std.testing.expectEqual(mismatch, closeness("we", "new"));
    try std.testing.expectEqual(mismatch, closeness("agree", "words"));
}

test "respelled confirmed words are not confirmed twice" {
    // Hypotheses tiny produced for one FLEURS Tagalog clip, one per step.
    const a = std.testing.allocator;
    const model: wm_mod.WhisperModel = undefined;
    var session = StreamSession.init(a, &model, .{});
    defer session.deinit();
    var confirmed: std.ArrayList(u8) = .empty;
    defer confirmed.deinit(a);
    const hyps = [_][]const u8{
        "nagan",
        "naganap ang pagbugs",
        "naganap ang pagbagbag sak sama taal",
        "Naganap ang pagbagbag sak sa matas nabahagin",
        "naganap ang pagbag sak sa matas na bahagin ng babundok na lupa in atinanin",
        "Naganap ang pagbag sak, sa matakas na bahagin ng babundok na lupa in, at tinanin niwala ang...",
        "Naganap ang pagbagbag sak sa matakas na bahagin ng babundok na lupa in atinanin niwala ang resulta ng masamang.",
        "Naganap ang pagbagbag sak sa matakas na bahagin ng babundok na lupa in atinanin niwala ang resulta ng masamang sulog.",
        "Naganap ang pagbagbag sak sa matakas na bahagin ng babundok na lupa in atinanin niwala ang resulta ng masamang sulog.",
    };
    for (hyps) |hyp| try session.observe(try a.dupe(u8, hyp), &confirmed);
    try appendText(a, &confirmed, session.prev_hypothesis[session.confirmed_prefix_len..]);
    try std.testing.expectEqualStrings("naganap ang pagbagbag sak sa matas na bahagin ng babundok na lupa in, atinanin niwala ang resulta ng masamang sulog.", confirmed.items);
}
test "stream combines original token IDs with the initial prompt and clears loops" {
    const a = std.testing.allocator;
    var m: wm_mod.WhisperModel = undefined;
    m.hparams.n_text_ctx = 448;
    var session = StreamSession.init(a, &m, .{ .decode = .{ .prompt_tokens = &.{7} } });
    defer session.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try session.capture(&.{ 2, 3, 99 }, false, 99);
    try session.commitTail(&out);
    try std.testing.expectEqualSlices(u32, &.{ 7, 2, 3 }, try session.prompt());
    try session.capture(&.{ 4, 4, 4 }, true, 99);
    try session.commitTail(&out);
    try std.testing.expectEqualSlices(u32, &.{7}, try session.prompt());
}

test "stream checks agreement and honors 75 ms cadence and sub-step endpoints" {
    const a = std.testing.allocator;
    var m: wm_mod.WhisperModel = undefined;
    m.hparams.n_audio_ctx = 1500;
    var session = StreamSession.init(a, &m, .{ .step_ms = 75, .agreement_n = 1, .silence_commit_ms = 125 });
    defer session.deinit();
    const pcm: [2000]f32 = @splat(0);
    try std.testing.expectError(error.InvalidArgument, session.pushPcm(&pcm));
    session.opts.agreement_n = 9;
    try std.testing.expectError(error.InvalidArgument, session.pushPcm(&pcm));
    session.opts.agreement_n = 8;
    const first = try session.pushPcm(pcm[0..1201]);
    defer first.deinit(a);
    try std.testing.expectEqual(1, session.samples_since_decode);
    const last = try session.pushPcm(pcm[1201..]);
    defer last.deinit(a);
    try std.testing.expectEqual(0, session.pcm_buf.items.len);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    for (0..8) |i| {
        try session.observe(try a.dupe(u8, "hello"), &out);
        try std.testing.expectEqual(if (i == 7) @as(usize, 5) else 0, out.items.len);
    }
}

test "stream advances aligned committed audio and retains encoder-only context" {
    const a = std.testing.allocator;
    var m: wm_mod.WhisperModel = undefined;
    var tokens = [_][]u8{ @constCast(" hello"), @constCast(" again") };
    m.tokenizer.tokens = &tokens;
    var session = StreamSession.init(a, &m, .{});
    defer session.deinit();
    try session.pcm_buf.resize(a, 96000);
    @memset(session.pcm_buf.items, 0);
    session.prev_hypothesis = try a.dupe(u8, "hello again");
    session.confirmed_prefix_len = 5;
    try session.capture(&.{ 0, 1 }, false, 2);
    // Even at a hard cut a later alignment cannot supersede a confirmed
    // boundary. The undecided word must still be visible on the next pass.
    var forced: std.ArrayList(u8) = .empty;
    defer forced.deinit(a);
    const tail = (try session.slideAt("hello again", 1, &.{
        .{ .text = tokens[0][1..], .start_ms = 0, .end_ms = 4000, .probability = 1 },
        .{ .text = tokens[1][1..], .start_ms = 4000, .end_ms = 4800, .probability = 1 },
    }, 6000, &forced)).?;
    try std.testing.expectEqual(0, forced.items.len);
    defer a.free(tail);
    try std.testing.expectEqualStrings("again", tail);
    try std.testing.expectEqualSlices(u32, &.{0}, try session.prompt());
    try std.testing.expectEqualSlices(u32, &.{1}, session.current_ids.items);
    try std.testing.expectEqual(16000, session.context_samples);
    try std.testing.expectEqual(48000, session.pcm_buf.items.len);
}

test "live gain invalidates cached audio only on a level change" {
    const a = std.testing.allocator;
    var model: wm_mod.WhisperModel = undefined;
    model.hparams.n_audio_ctx = 1500;
    model.tokenizer.special.is_multilingual = false;
    var s = StreamSession.init(a, &model, .{});
    defer s.deinit();
    const samples = try s.pcm_buf.addManyAsSlice(a, 16000);
    for (samples, 0..) |*x, i| {
        const level: f32 = if (i < 8000) 0.002 else 0.00015;
        x.* = if (i % 64 < 32) level else -level;
    }
    const first = try s.decoderPcm();
    try std.testing.expectEqual(@as(f32, 0.002) * 128, first[0]);
    try std.testing.expectEqual(@as(f32, 0.002), samples[0]);
    try s.spectra.rows.append(a, 1);
    try s.closed_turns.append(a, .{ .end = 1600, .bytes = 1 });
    try s.closed_text.append(a, 'A');
    s.gap_scan.cut = 1600;
    _ = try s.decoderPcm();
    try std.testing.expectEqual(1, s.spectra.rows.items.len);
    try std.testing.expectEqual(1, s.closed_turns.items.len);
    try std.testing.expectEqual(@as(?usize, 1600), s.gap_scan.cut);
    try s.pcm_buf.append(a, 0.2);
    const louder = try s.decoderPcm();
    try std.testing.expectEqual(@as(f32, 0.002), louder[0]);
    try std.testing.expectEqual(0, s.spectra.rows.items.len);
    try std.testing.expectEqual(0, s.closed_turns.items.len);
    try std.testing.expectEqual(0, s.closed_text.items.len);
    try std.testing.expect(s.gap_scan.cut == null);
}

test "quiet bursts survive flush gating and the live clock crosses 32-bit milliseconds" {
    const a = std.testing.allocator;
    var m: wm_mod.WhisperModel = undefined;
    m.hparams.n_audio_ctx = 1500;
    var session = StreamSession.init(a, &m, .{});
    defer session.deinit();
    session.total_samples_seen = 16 * @as(u64, std.math.maxInt(u32));
    var block: [8000]f32 = @splat(0);
    @memset(block[800..960], 0.0004);
    const u = try session.pushPcm(&block);
    defer u.deinit(a);
    try std.testing.expect(session.pendingVoice());
    try std.testing.expectEqual(@as(u64, std.math.maxInt(u32)) + 500, u.audio_cursor_ms);
    session.reset();
    session.opts.step_ms = 30001;
    try std.testing.expectError(error.InvalidArgument, session.pushPcm(&block));
    try std.testing.expectError(error.StreamNeedsReset, session.flush());
    session.reset();
    try std.testing.expect(!session.failed);
}

test "forced retry decodes both sides of a quiet cut and bounds recursive failure" {
    const a = std.testing.allocator;
    var model = try wm_mod.initSyntheticTerminating(a, .{ .n_vocab = 64, .n_audio_ctx = 64, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 32, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer model.deinit(a);
    var session = StreamSession.init(a, &model, .{ .decode = .{ .n_threads = 1, .without_timestamps = true, .temperature_fallback = false } });
    defer session.deinit();
    var joined: std.ArrayList(u8) = .empty;
    defer joined.deinit(a);
    var pcm: [16000]f32 = undefined;
    for (&pcm, 0..) |*v, i| v.* = 0.2 * @sin(@as(f32, @floatFromInt(i)) * 0.12);
    const empty: decoder.DecodedChunk = .{ .tokens = &.{}, .token_probs = &.{}, .text = &.{}, .language = "en", .language_prob = 1, .avg_logprob = 0, .no_speech_prob = 0, .compression_ratio = 1, .temperature_used = 0, .fallback_triggered = false, .reached_limit = true };
    try session.retrySplit(&pcm, 0, &empty, &joined, false);
    try std.testing.expect(joined.items.len >= 2);

    // Under half a second a loop keeps its first copy and a capped span
    // adds nothing. Neither fails the stream.
    joined.clearRetainingCapacity();
    try session.retrySplit(pcm[0..4000], 0, &empty, &joined, false);
    try std.testing.expectEqual(@as(usize, 0), joined.items.len);
    var looping_ids = [_]u32{ 33, 34, 35, 33, 34, 35, 33, 34, 35 };
    var looping = empty;
    looping.tokens = &looping_ids;
    looping.reached_limit = false;
    looping.stopped_on_loop = true;
    try std.testing.expectError(error.RepetitionLoop, session.retrySplit(pcm[0..4000], 0, &looping, &joined, true));
    try std.testing.expectEqual(@as(usize, 0), joined.items.len);
    try session.retrySplit(pcm[0..4000], 0, &looping, &joined, false);
    const first = try model.tokenizer.decode(a, looping_ids[0..3]);
    defer a.free(first);
    try std.testing.expectEqualStrings(std.mem.trim(u8, first, " "), joined.items);
    try std.testing.expect(joined.items.len != 0);
}

test "a short clip read back in a loop keeps one copy and other loops are split" {
    // "Hello world, this is a test." three times, as tiny emits it at EOF.
    const hello = [_]u32{ 2425, 1002, 11, 341, 307, 257, 1500, 13, 2425, 1002, 11, 341, 307, 257, 1500, 13, 2425, 1002, 11, 341, 307, 257, 1500, 13 };
    try std.testing.expectEqual(@as(?usize, 8), repeatedTranscript(&hello, 1968));
    // The same eight tokens cannot cover ten seconds of speech.
    try std.testing.expectEqual(@as(?usize, null), repeatedTranscript(&hello, 10_000));
    // A one-word stutter, or a loop after other text, is split instead.
    const stutter = [_]u32{ 364, 364, 364, 364, 364, 364 };
    try std.testing.expectEqual(@as(?usize, null), repeatedTranscript(&stutter, 500));
    const tail = [_]u32{ 7, 8, 9, 2425, 1002, 13, 2425, 1002, 13, 2425, 1002, 13 };
    try std.testing.expectEqual(@as(?usize, null), repeatedTranscript(&tail, 1000));
    const clean = [_]u32{ 2425, 1002, 11, 341, 307, 257, 1500, 13 };
    try std.testing.expectEqual(@as(?usize, null), repeatedTranscript(&clean, 1968));
}

test "code-switched Taglish and Bislish hypotheses confirm only agreed whole words" {
    const a = std.testing.allocator;
    const model: wm_mod.WhisperModel = undefined;
    const Case = struct { hyps: []const []const u8, confirmed: []const []const u8 };
    const cases = [_]Case{
        // Tagalog to English to Tagalog with unstable punctuation and case.
        .{ .hyps = &.{ "Kumain na ako", "Kumain na ako then I", "Kumain na ako, then I went", "Kumain na ako, then I went sa mall", "kumain na ako, then I went sa mall kanina." }, .confirmed = &.{ "", "Kumain na ako", "Kumain na ako,", "Kumain na ako, then I went", "Kumain na ako, then I went sa mall" } },
        // A hyphenated affix that flips spelling is held back until it settles.
        .{ .hyps = &.{ "Nag-meeting kami", "Nagmeeting kami kanina", "Nag-meeting kami kanina about", "Nag-meeting kami kanina about the budget" }, .confirmed = &.{ "", "", "", "Nag-meeting kami kanina about" } },
        // An enye revision never confirms part of a multibyte word.
        .{ .hyps = &.{ "Taga Parañaque", "Taga Paranaque ako", "Taga Parañaque ako, pero", "Taga Parañaque ako, pero I work in Makati" }, .confirmed = &.{ "", "Taga", "Taga", "Taga Parañaque ako, pero" } },
        // Cebuano into English.
        .{ .hyps = &.{ "Maayong buntag", "Maayong buntag sa", "Maayong buntag sa tanan, let's start", "Maayong buntag sa tanan, let's start na ta" }, .confirmed = &.{ "", "Maayong buntag", "Maayong buntag sa", "Maayong buntag sa tanan, let's start" } },
    };
    for (cases) |case| {
        var session = StreamSession.init(a, &model, .{});
        defer session.deinit();
        var confirmed: std.ArrayList(u8) = .empty;
        defer confirmed.deinit(a);
        for (case.hyps, case.confirmed) |hyp, want| {
            try session.observe(try a.dupe(u8, hyp), &confirmed);
            try std.testing.expectEqualStrings(want, confirmed.items);
            try std.testing.expect(std.unicode.utf8ValidateSlice(confirmed.items));
        }
    }
    try std.testing.expectEqual(@as(usize, 2), longestCommonWordPrefix("sa Parañaque na", "sa Paranaque na"));
    try std.testing.expectEqual(@as(usize, 4), longestCommonWordPrefix("kami nag-meeting kanina", "kami nagmeeting kanina"));
    try std.testing.expectEqual(@as(usize, 0), longestCommonWordPrefix("Ñino at", "ñino at"));
    try std.testing.expectEqual(@as(usize, 6), longestCommonWordPrefix("ako si Niño", "ako si Niñ"));
    try std.testing.expectEqual(@as(usize, "ako si Niño".len), longestCommonWordPrefix("ako si Niño", "ako si Niño pa"));
}

test "a candidate language list is detected once and kept for the stream" {
    const a = std.testing.allocator;
    var m = try wm_mod.initSyntheticTerminating(a, .{ .n_vocab = 51_866, .n_audio_ctx = 128, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 64, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    var pcm: [16000]f32 = undefined;
    for (&pcm, 0..) |*v, i| v.* = 0.2 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    for ([_]struct { spec: []const u8, locks: bool }{ .{ .spec = "tl,en", .locks = true }, .{ .spec = "ceb,en", .locks = true }, .{ .spec = "ceb", .locks = false }, .{ .spec = "fil-PH", .locks = false } }) |case| {
        var session = StreamSession.init(a, &m, .{ .decode = .{ .language = case.spec, .without_timestamps = true, .temperature_fallback = false, .n_threads = 1 } });
        defer session.deinit();
        const first = try session.pushPcm(&pcm);
        defer first.deinit(a);
        if (!case.locks) {
            try std.testing.expect(session.locked_language == null);
            continue;
        }
        const locked = session.locked_language orelse return error.TestExpectedLock;
        // The lock is one of the candidates, reported by its tag.
        const allowed: []const []const u8 = if (std.mem.startsWith(u8, case.spec, "ceb")) &.{ "ceb", "en" } else &.{ "tl", "en" };
        var found = false;
        for (allowed) |tag| found = found or std.mem.eql(u8, tag, locked);
        try std.testing.expect(found);
        const second = try session.pushPcm(&pcm);
        defer second.deinit(a);
        try std.testing.expectEqualStrings(locked, session.locked_language.?);
        session.reset();
        try std.testing.expect(session.locked_language == null);
    }
}

test "visible changes and separators follow delivered text" {
    const a = std.testing.allocator;
    const model: wm_mod.WhisperModel = undefined;
    var stream = StreamSession.init(a, &model, .{ .changes_only = true });
    defer stream.deinit();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    try text.appendSlice(a, "Hello");
    const first = try stream.update(&text, false);
    defer first.deinit(a);
    try std.testing.expect(!first.tentative_changed);
    try text.appendSlice(a, "world");
    const second = try stream.update(&text, false);
    defer second.deinit(a);
    try std.testing.expectEqualStrings(" world", second.confirmed_text);
    stream.prev_hypothesis = try a.dupe(u8, "again");
    const changed = try stream.update(&text, false);
    defer changed.deinit(a);
    const same = try stream.update(&text, false);
    defer same.deinit(a);
    try std.testing.expect(changed.tentative_changed and !same.tentative_changed and same.tentative_text.len == 0);
}

test "a failed event receiver cannot replay an already delivered step" {
    var m: wm_mod.WhisperModel = undefined;
    m.hparams.n_audio_ctx = 1500;
    var session = StreamSession.init(std.testing.allocator, &m, .{ .step_ms = 200 });
    defer session.deinit();
    const Receiver = struct {
        count: usize = 0,
        fn update(self: *@This(), event: StreamUpdate) !void {
            self.count += 1;
            try std.testing.expectEqual(200 * self.count, event.audio_cursor_ms);
            if (self.count == 2) return error.Stopped;
        }
    };
    var receiver = Receiver{};
    const silence: [3 * 3200]f32 = @splat(0);
    try std.testing.expectError(error.Stopped, session.pushPcmEvents(&silence, &receiver));
    try std.testing.expectError(error.StreamNeedsReset, session.pushPcmEvents(&silence, &receiver));
    try std.testing.expectEqual(2, receiver.count);
}

test "one push delivers each silence endpoint and a conservative replay cursor" {
    var m: wm_mod.WhisperModel = undefined;
    m.hparams.n_audio_ctx = 1500;
    const a = std.testing.allocator;
    var session = StreamSession.init(a, &m, .{ .step_ms = 500, .silence_commit_ms = 125, .adaptive_endpoint = false });
    defer session.deinit();
    session.prev_hypothesis = try a.dupe(u8, "one");
    const Receiver = struct {
        session: *StreamSession,
        count: usize = 0,
        fn update(self: *@This(), event: StreamUpdate) !void {
            self.count += 1;
            try std.testing.expectEqual(125 * self.count, event.audio_cursor_ms);
            try std.testing.expectEqual(event.audio_cursor_ms, event.replay_from_ms);
            try std.testing.expect(event.reason == .silence);
            try std.testing.expectEqualStrings(if (self.count == 1) "one" else " two", event.confirmed_text);
            // Supply the second hypothesis without a model forward pass.
            if (self.count == 1) self.session.prev_hypothesis = try self.session.allocator.dupe(u8, "two");
        }
    };
    var receiver = Receiver{ .session = &session };
    const silence: [4000]f32 = @splat(0);
    try session.pushPcmEvents(&silence, &receiver);
    try std.testing.expectEqual(2, receiver.count);
}

test "fixed endpoints have a 125 ms floor unless disabled" {
    for ([_]u32{ 0, 1, 124, 125, 126 }, [_]usize{ 0, 2000, 2000, 2000, 2016 }) |ms, n| try std.testing.expectEqual(n, StreamSession.silenceSamples(ms));
}

test "continuous speech gap scan advances once per frame at 200 ms steps" {
    const a = std.testing.allocator;
    const audio = try a.alloc(f32, 24 * 16000);
    defer a.free(audio);
    for (audio, 0..) |*v, i| v.* = if (i % 32 < 16) 0.2 else -0.2;
    var scan: StreamSession.GapScan = .{};
    for (1..121) |step| {
        const before = scan.pos;
        try std.testing.expectEqual(null, scan.advance(audio[0 .. step * 3200]));
        try std.testing.expect(scan.pos - before <= 3200);
    }
    try std.testing.expectEqual(audio.len - 12800 + 160, scan.pos);
    @memset(audio[64000..68800], 0);
    scan = .{};
    try std.testing.expectEqual(@as(?usize, 67200), scan.advance(audio));
    try std.testing.expectEqual(@as(?usize, 67200), scan.advance(audio));
}

test "sub-frame stream cadence preserves unfinished activity frames" {
    const a = std.testing.allocator;
    var m: wm_mod.WhisperModel = undefined;
    m.hparams.n_audio_ctx = 1500;
    const samples: [1601]f32 = @splat(0);
    for ([_]u32{ 1, 9, 10, 199 }) |ms| {
        var session = StreamSession.init(a, &m, .{ .step_ms = ms, .silence_commit_ms = 0 });
        defer session.deinit();
        for (0..samples.len) |i| {
            const update = try session.pushPcm(samples[i..][0..1]);
            defer update.deinit(a);
            try std.testing.expectEqual((i + 1) % (ms * 16), session.samples_since_decode);
            try std.testing.expectEqual((i + 1) % 160, session.activity_samples);
        }
    }
}

fn deferFragment(len: usize, temperature: f32) bool {
    return len < 14400 and temperature == 0;
}
test "partial turn boundary is sample exact" {
    for ([_]usize{ 14399, 14400, 14401 }) |n| {
        try std.testing.expectEqual(n == 14399, deferFragment(n, 0));
        try std.testing.expect(!deferFragment(n, 0.1));
    }
}
