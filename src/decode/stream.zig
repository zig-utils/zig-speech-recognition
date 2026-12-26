//! Real-Time Streaming ASR Session (`StreamSession`) using the SOTA **LocalAgreement-2**
//! confirmation algorithm (longest common word prefix across consecutive overlapping hypotheses)
//! + rolling 30s PCM ring buffer + VAD silence trimming!
const std = @import("std");
const builtin = @import("builtin");
const wm_mod = @import("../model/WhisperModel.zig");
const mel_mod = @import("../audio/mel.zig");
const engine = @import("../model/Engine.zig");
const kv_mod = @import("../tensor/kv_cache.zig");
const decoder = @import("decoder.zig");
const redact_mod = @import("redact.zig");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const StreamOptions = struct {
    /// Minimum newly arrived audio before re-decoding (ms).
    step_ms: u32 = 1000,
    /// Maximum rolling audio buffer retained before forced commit (ms).
    max_window_ms: u32 = 24_000,
    /// Number of consecutive matching hypotheses required to confirm words (default 2).
    agreement_n: usize = 2,
    /// Minimum RMS speech energy required to trigger decoding (skips pure silence chunks!).
    silence_rms_threshold: f32 = 0.004,
    /// Trailing silence duration (ms) that automatically commits pending tentative words & resets window.
    silence_commit_ms: u32 = 1200,
    /// Optional real-time PII redaction categories applied to live streaming hypotheses.
    redact: []const redact_mod.RedactCategory = &.{},
    decode: decoder.DecodeOptions = .{
        .without_timestamps = true,
        .temperature_fallback = false,
    },
};

pub const StreamUpdate = struct {
    /// Newly confirmed (immutable) words emitted on this step.
    confirmed_text: []u8,
    /// Current unconfirmed tentative hypothesis (may change on next chunk).
    tentative_text: []u8,
    /// Total audio cursor processed so far (ms).
    audio_cursor_ms: u32,

    pub fn deinit(self: *const StreamUpdate, allocator: std.mem.Allocator) void {
        allocator.free(self.confirmed_text);
        allocator.free(self.tentative_text);
    }
};

pub const StreamSession = struct {
    allocator: std.mem.Allocator,
    model: *const wm_mod.WhisperModel,
    opts: StreamOptions,
    pcm_buf: std.ArrayList(f32) = .empty,
    prompt_tokens: std.ArrayList(u32) = .empty,
    samples_since_decode: usize = 0,
    trailing_silence_samples: usize = 0,
    total_samples_seen: u64 = 0,
    prev_hypothesis: []u8 = &.{},
    /// Additional hypothesis history when `opts.agreement_n > 2` (LocalAgreement-N up to N=8).
    extra_hyps: [6][]u8 = @splat(&.{}),
    extra_count: usize = 0,
    confirmed_prefix_len: usize = 0,
    /// Reusable CrossKVCache, EncodeWorkspace, & lazy Redactor across streaming steps!
    cross_kv: ?kv_mod.CrossKVCache = null,
    enc_ws: engine.EncodeWorkspace = .{},
    redactor: ?redact_mod.Redactor = null,

    pub fn init(allocator: std.mem.Allocator, model: *const wm_mod.WhisperModel, opts: StreamOptions) StreamSession {
        return .{
            .allocator = allocator,
            .model = model,
            .opts = opts,
        };
    }

    pub fn deinit(self: *StreamSession) void {
        self.pcm_buf.deinit(self.allocator);
        self.prompt_tokens.deinit(self.allocator);
        if (self.prev_hypothesis.len > 0) self.allocator.free(self.prev_hypothesis);
        for (self.extra_hyps[0..self.extra_count]) |eh| self.allocator.free(eh);
        if (self.cross_kv) |*ckv| ckv.deinit(self.allocator);
        self.enc_ws.deinit(self.allocator);
        if (self.redactor) |*r| r.deinit();
    }

    pub fn reset(self: *StreamSession) void {
        self.pcm_buf.clearRetainingCapacity();
        self.prompt_tokens.clearRetainingCapacity();
        self.samples_since_decode = 0;
        self.trailing_silence_samples = 0;
        self.total_samples_seen = 0;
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

    /// Feed arbitrary 16 kHz mono float32 PCM samples and receive any newly confirmed
    /// + tentative streaming text!
    pub fn pushPcm(self: *StreamSession, samples_16k: []const f32) !StreamUpdate {
        try self.pcm_buf.appendSlice(self.allocator, samples_16k);
        self.samples_since_decode += samples_16k.len;
        self.total_samples_seen += samples_16k.len;

        const cursor_ms: u32 = @intCast((self.total_samples_seen * 1000) / 16_000);
        const step_samples: usize = (@as(usize, self.opts.step_ms) * 16_000) / 1000;
        if (self.samples_since_decode < step_samples or self.pcm_buf.items.len < 3200) {
            return .{
                .confirmed_text = try self.allocator.dupe(u8, ""),
                .tentative_text = try self.allocator.dupe(u8, self.prev_hypothesis[self.confirmed_prefix_len..]),
                .audio_cursor_ms = cursor_ms,
            };
        }
        self.samples_since_decode = 0;

        // Fast energy VAD gate + endpoint silence auto-commit!
        const check_len = @min(self.pcm_buf.items.len, step_samples);
        const tail_rms = bufferRms(self.pcm_buf.items[self.pcm_buf.items.len - check_len ..]);
        if (tail_rms < self.opts.silence_rms_threshold) {
            self.trailing_silence_samples += step_samples;
            const commit_samples: usize = (@as(usize, self.opts.silence_commit_ms) * 16_000) / 1000;
            if (self.prev_hypothesis.len == 0) {
                // Keep at most 1s of silence lead-in
                if (self.pcm_buf.items.len > 16_000) {
                    const drop = self.pcm_buf.items.len - 16_000;
                    std.mem.copyForwards(f32, self.pcm_buf.items[0..16_000], self.pcm_buf.items[drop..]);
                    self.pcm_buf.items.len = 16_000;
                }
                return .{
                    .confirmed_text = try self.allocator.dupe(u8, ""),
                    .tentative_text = try self.allocator.dupe(u8, ""),
                    .audio_cursor_ms = cursor_ms,
                };
            } else if (self.opts.silence_commit_ms > 0 and self.trailing_silence_samples >= commit_samples) {
                // Clean utterance pause detected: finalize remaining tentative words and reset window!
                const rem = std.mem.trim(u8, self.prev_hypothesis[self.confirmed_prefix_len..], " ");
                const committed = try self.allocator.dupe(u8, rem);
                if (self.model.tokenizer.encode(self.allocator, self.prev_hypothesis)) |toks| {
                    defer self.allocator.free(toks);
                    try self.prompt_tokens.appendSlice(self.allocator, toks);
                    if (self.prompt_tokens.items.len > 96) {
                        const drop_t = self.prompt_tokens.items.len - 96;
                        std.mem.copyForwards(u32, self.prompt_tokens.items[0..96], self.prompt_tokens.items[drop_t..]);
                        self.prompt_tokens.items.len = 96;
                    }
                } else |_| {}
                self.pcm_buf.clearRetainingCapacity();
                self.allocator.free(self.prev_hypothesis);
                self.prev_hypothesis = &.{};
                for (self.extra_hyps[0..self.extra_count]) |eh| self.allocator.free(eh);
                self.extra_count = 0;
                self.confirmed_prefix_len = 0;
                self.trailing_silence_samples = 0;
                return .{
                    .confirmed_text = committed,
                    .tentative_text = try self.allocator.dupe(u8, ""),
                    .audio_cursor_ms = cursor_ms,
                };
            }
        } else {
            self.trailing_silence_samples = 0;
        }

        // Decode active rolling window with dynamic audio_ctx for low latency!
        const hyp = try self.decodeCurrentBuffer();
        defer self.allocator.free(hyp);

        // LocalAgreement-N (`opts.agreement_n`, default 2, up to 8 consecutive agreeing passes)
        const req_extra: usize = @min(self.extra_hyps.len, @max(self.opts.agreement_n, 2) - 2);
        var common_len: usize = 0;
        if (self.prev_hypothesis.len > 0 and self.extra_count >= req_extra) {
            common_len = longestCommonWordPrefix(self.prev_hypothesis, hyp);
            for (self.extra_hyps[0..req_extra]) |eh| {
                common_len = @min(common_len, longestCommonWordPrefix(eh, hyp));
            }
        }
        var newly_confirmed: []u8 = undefined;
        if (common_len > self.confirmed_prefix_len) {
            newly_confirmed = try self.allocator.dupe(u8, std.mem.trim(u8, hyp[self.confirmed_prefix_len..common_len], " "));
            self.confirmed_prefix_len = common_len;
        } else {
            newly_confirmed = try self.allocator.dupe(u8, "");
        }
        errdefer self.allocator.free(newly_confirmed);

        var tentative = try self.allocator.dupe(u8, std.mem.trim(u8, hyp[self.confirmed_prefix_len..], " "));
        errdefer self.allocator.free(tentative);

        if (req_extra > 0 and self.prev_hypothesis.len > 0) {
            if (self.extra_count == req_extra) {
                self.allocator.free(self.extra_hyps[0]);
                for (0..req_extra - 1) |k| self.extra_hyps[k] = self.extra_hyps[k + 1];
                self.extra_hyps[req_extra - 1] = self.prev_hypothesis;
            } else {
                self.extra_hyps[self.extra_count] = self.prev_hypothesis;
                self.extra_count += 1;
            }
            self.prev_hypothesis = try self.allocator.dupe(u8, hyp);
        } else {
            if (self.prev_hypothesis.len > 0) self.allocator.free(self.prev_hypothesis);
            self.prev_hypothesis = try self.allocator.dupe(u8, hyp);
        }

        // Trim rolling window if it exceeds `max_window_ms`, committing any unconfirmed words
        // so continuous >24s speech never silently drops tentative words on window rotation!
        const max_samples: usize = (@as(usize, self.opts.max_window_ms) * 16_000) / 1000;
        if (self.pcm_buf.items.len > max_samples) {
            if (tentative.len > 0) {
                const merged = if (newly_confirmed.len > 0)
                    try std.mem.concat(self.allocator, u8, &.{ newly_confirmed, " ", tentative })
                else
                    try self.allocator.dupe(u8, tentative);
                self.allocator.free(newly_confirmed);
                newly_confirmed = merged;
                self.allocator.free(tentative);
                tentative = try self.allocator.dupe(u8, "");
            }
            if (self.prev_hypothesis.len > 0) {
                if (self.model.tokenizer.encode(self.allocator, self.prev_hypothesis)) |toks| {
                    defer self.allocator.free(toks);
                    try self.prompt_tokens.appendSlice(self.allocator, toks);
                    if (self.prompt_tokens.items.len > 96) {
                        const drop_t = self.prompt_tokens.items.len - 96;
                        std.mem.copyForwards(u32, self.prompt_tokens.items[0..96], self.prompt_tokens.items[drop_t..]);
                        self.prompt_tokens.items.len = 96;
                    }
                } else |_| {}
            }
            const drop = self.pcm_buf.items.len - (max_samples / 2);
            std.mem.copyForwards(f32, self.pcm_buf.items[0 .. self.pcm_buf.items.len - drop], self.pcm_buf.items[drop..]);
            self.pcm_buf.items.len -= drop;
            self.confirmed_prefix_len = 0;
            if (self.prev_hypothesis.len > 0) {
                self.allocator.free(self.prev_hypothesis);
                self.prev_hypothesis = &.{};
            }
            for (self.extra_hyps[0..self.extra_count]) |eh| self.allocator.free(eh);
            self.extra_count = 0;
        }

        return .{
            .confirmed_text = newly_confirmed,
            .tentative_text = tentative,
            .audio_cursor_ms = cursor_ms,
        };
    }

    /// Flush end-of-stream: confirms all remaining tentative words.
    pub fn flush(self: *StreamSession) !StreamUpdate {
        const cursor_ms: u32 = @intCast((self.total_samples_seen * 1000) / 16_000);
        if (self.pcm_buf.items.len < 800 or (bufferRms(self.pcm_buf.items) < self.opts.silence_rms_threshold and self.prev_hypothesis.len == 0)) {
            const rem = if (self.prev_hypothesis.len > self.confirmed_prefix_len)
                std.mem.trim(u8, self.prev_hypothesis[self.confirmed_prefix_len..], " ")
            else
                "";
            const out = try self.allocator.dupe(u8, rem);
            self.reset();
            return .{
                .confirmed_text = out,
                .tentative_text = try self.allocator.dupe(u8, ""),
                .audio_cursor_ms = cursor_ms,
            };
        }

        const hyp = try self.decodeCurrentBuffer();
        defer self.allocator.free(hyp);
        const start = @min(self.confirmed_prefix_len, hyp.len);
        const out = try self.allocator.dupe(u8, std.mem.trim(u8, hyp[start..], " "));
        self.reset();
        return .{
            .confirmed_text = out,
            .tentative_text = try self.allocator.dupe(u8, ""),
            .audio_cursor_ms = cursor_ms,
        };
    }

    fn decodeCurrentBuffer(self: *StreamSession) ![]u8 {
        const h = self.model.hparams;
        // Dynamic audio_ctx: compute Mel + encode ONLY active speech length + 1.5s margin!
        const active_enc_frames = @min(@as(usize, h.n_audio_ctx), @max(@as(usize, 100), (self.pcm_buf.items.len / 320) + 75));
        const mel = try mel_mod.computeLogMelEx(self.allocator, self.pcm_buf.items, h.n_mels, self.model.mel_filters, active_enc_frames * 2, self.opts.decode.n_threads);
        defer mel.deinit(self.allocator);

        const enc = try engine.encodeMelWithWorkspace(self.allocator, &self.enc_ws, self.model, mel.data, mel.n_frames, active_enc_frames, self.opts.decode.n_threads);
        defer enc.deinit(self.allocator);

        if (self.cross_kv == null or self.cross_kv.?.max_enc_len < enc.enc_len) {
            if (self.cross_kv) |*old_ckv| old_ckv.deinit(self.allocator);
            self.cross_kv = try kv_mod.CrossKVCache.init(self.allocator, h.n_text_layer, @max(enc.enc_len, @min(@as(usize, h.n_audio_ctx), 512)), h.n_text_state);
        }
        const cross_kv = &self.cross_kv.?;
        engine.precomputeCrossKVWithScratch(self.model, &enc, cross_kv, self.enc_ws.q8_scratch, self.opts.decode.n_threads);

        var dec_opts = self.opts.decode;
        if (dec_opts.prompt_tokens.len == 0 and self.prompt_tokens.items.len > 0) {
            dec_opts.prompt_tokens = self.prompt_tokens.items;
        }

        const dur_ms: u32 = @intCast((self.pcm_buf.items.len * 1000) / 16_000);
        const res = try decoder.decodeChunk(self.allocator, self.model, cross_kv, dur_ms, dec_opts);
        defer res.deinit(self.allocator);
        const trimmed = std.mem.trim(u8, res.text, " \t\r\n");
        if (self.opts.redact.len > 0) {
            if (self.redactor == null) {
                self.redactor = try redact_mod.Redactor.init(self.allocator, self.opts.redact);
            }
            return self.redactor.?.redact(self.allocator, trimmed);
        }
        return self.allocator.dupe(u8, trimmed);
    }
};

inline fn isTrailingPunct(c: u8) bool {
    return c == ',' or c == '.' or c == ';' or c == ':' or c == '!' or c == '?';
}

/// Return the byte length in `b` of the longest common word-aligned prefix between `a` and `b`.
/// Tolerates trailing punctuation instability on the last tentative word for lower streaming latency!
pub fn longestCommonWordPrefix(a: []const u8, b: []const u8) usize {
    const limit = @min(a.len, b.len);
    var last_boundary: usize = 0;
    var i: usize = 0;
    while (i < limit and a[i] == b[i]) : (i += 1) {
        if (a[i] == ' ') last_boundary = i;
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
