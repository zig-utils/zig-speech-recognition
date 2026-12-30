from pathlib import Path

p=Path('src/decode/stream.zig')
s=p.read_text().replace('silence_rms_threshold: f32 = 0.004,','''silence_rms_threshold: f32 = 0.0001,
    /// Raise the gate above sustained background energy, with a ceiling.
    adaptive_gate: bool = true,
    /// With this opt-in, an unchanged tentative snapshot is omitted.
    changes_only: bool = false,''').replace('audio_cursor_ms: u32,','audio_cursor_ms: u64,\n    tentative_changed: bool,')
s=s.replace('    activity_samples: usize = 0,','''    activity_samples: usize = 0,
    noise: f32 = 0,
    failed: bool = false,
    revised: bool = false,''')
s=s.replace('        self.private_tail.clearRetainingCapacity();','''        self.failed = false;
        self.revised = false;
        self.noise = 0;
        self.private_tail.clearRetainingCapacity();''')
i=s.index('    pub fn pushS16')
s=s[:i]+'''    fn validate(self: *StreamSession) !void {
        if (self.failed) return error.StreamNeedsReset;
        const opts = self.opts;
        if (opts.agreement_n < 2 or opts.agreement_n > 8 or opts.step_ms == 0 or opts.decode.max_tokens == 0 or
            !(opts.silence_rms_threshold >= 0 and opts.silence_rms_threshold <= 1)) return error.InvalidArgument;
    }

    fn threshold(self: *const StreamSession) f32 {
        return @max(self.opts.silence_rms_threshold, if (self.opts.adaptive_gate) @min(0.004, self.noise * 2.5) else 0);
    }

    fn pendingVoice(self: *const StreamSession) bool {
        return self.voiced_since_decode or (self.activity_samples != 0 and bufferRms(self.pcm_buf.items[self.pcm_buf.items.len - self.activity_samples ..]) >= self.threshold());
    }

'''+s[i:]
s=s.replace('        if (rate == 0 or channels == 0) return error.InvalidAudioFormat;', '''        try self.validate();
        if (rate == 0 or channels == 0) return error.InvalidAudioFormat;
        if (pcm.rate != 0 and (pcm.rate != rate or pcm.channels != channels)) return error.StreamFormatChanged;
        errdefer self.failed = true;''')
for method,arg in [('pushPcm','samples'),('flushWithPcm','tail')]:
 i=s.index('\n',s.index('    pub fn '+method))
 s=s[:i]+'''
        try self.validate();
        try @import("../audio/ingest.zig").validateSamples('''+arg+''');
        errdefer self.failed = true;'''+s[i:]
s=s.replace('        if (self.opts.agreement_n < 2 or self.opts.agreement_n > 8 or self.opts.step_ms == 0) return error.InvalidArgument;\n','').replace('std.math.maxInt(u32) * @as(u64, 16) - self.total_samples_seen','std.math.maxInt(u64) - self.total_samples_seen').replace('        try @import("../audio/ingest.zig").validateSamples(samples);\n        var remaining', '        var remaining')
s=s.replace('const quiet = bufferRms(tail) < self.opts.silence_rms_threshold;', '''const rms = bufferRms(tail);
                const quiet = rms < self.threshold();
                // Follow dips quickly and rise slowly, even during long utterances.
                self.noise += (if (rms < self.noise) @as(f32, 0.3) else 0.01) * (@min(rms, self.threshold()) - self.noise);''')
i=s.index('            const voiced = ');j=s.index('\n',i)
s=s[:i]+'            const voiced = self.pendingVoice();'+s[j:]
s=s.replace(' and bufferRms(self.pcm_buf.items[self.context_samples..]) < self.opts.silence_rms_threshold','').replace('active.len >= 800 and bufferRms(active) >= self.opts.silence_rms_threshold','active.len >= 400 and self.pendingVoice()')
s=s.replace('        self.prev_hypothesis = hyp;', '        self.prev_hypothesis = hyp;\n        self.revised = true;').replace('        self.clearHypotheses();\n        self.trailing','        self.clearHypotheses();\n        self.revised = true;\n        self.trailing')
s=s.replace('const tentative = if (final or','const changed = self.revised or final;\n        const tentative = if ((!changed and self.opts.changes_only) or final or').replace('        return .{ .confirmed_text = output,','        self.revised = false;\n        return .{ .tentative_changed = changed, .confirmed_text = output,')
s=s.replace('        try self.combined.appendSlice(self.allocator, self.opts.decode.prompt_tokens);\n        try self.combined.appendSlice(self.allocator, self.prompt_tokens.items);','''        const limit = self.model.hparams.n_text_ctx / 2;
        const initial = self.opts.decode.prompt_tokens;
        const history = self.prompt_tokens.items;
        try self.combined.appendSlice(self.allocator, initial[initial.len -| (limit -| history.len)..]);
        try self.combined.appendSlice(self.allocator, history[history.len -| limit..]);''')
s=s.replace('    const m: wm_mod.WhisperModel = undefined;\n    var session = StreamSession.init(a, &m, .{ .decode = .{ .prompt_tokens', '    var m: wm_mod.WhisperModel = undefined;\n    m.hparams.n_text_ctx = 448;\n    var session = StreamSession.init(a, &m, .{ .decode = .{ .prompt_tokens')
s+='''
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
    try std.testing.expectError(error.InvalidArgument,session.pushPcm(&block));
    try std.testing.expectError(error.StreamNeedsReset,session.flush());
    session.reset();
    try std.testing.expect(!session.failed);
}
'''
p.write_text(s)
p=Path('src/capi.zig')
s=p.read_text().replace('.audio_cursor_ms = upd.audio_cursor_ms,','.audio_cursor_ms = @intCast(@min(upd.audio_cursor_ms,std.math.maxInt(u32))),')
p.write_text(s)

