p='src/decode/decoder.zig';s=open(p).read()
i=s.index('/// Decode one encoded')
s=s[:i]+'''/// Owned by one transcription or stream. Only the prompt prefix is restored
/// between attempts. No cached rows survive a change of audio or prompt.
pub const Scratch = struct {
    kv: ?SelfKVCache = null,
    ws: engine.DecodeWorkspace = .{},
    scores: []f32 = &.{},
    silence: f32 = 0,

    pub fn deinit(self: *Scratch, a: std.mem.Allocator) void {
        if (self.kv) |*kv| kv.deinit(a);
        self.ws.deinit(a);
        a.free(self.scores);
        self.* = .{};
    }

    fn project(self: *Scratch, m: *const WhisperModel, row: usize, threads: usize) void {
        const d = m.hparams.n_text_state;
        const norm = self.ws.norm[0..d];
        ops.layerNorm(self.ws.x[row*d..][0..d],m.d_ln_w,m.d_ln_b,norm,1,d,1e-5);
        @import("../tensor/gemm.zig").linearForwardEx(1,&m.d_te,norm,null,self.scores[0..m.hparams.n_vocab],0,m.hparams.n_vocab,self.ws.q8_scratch,threads);
    }

    fn prefill(self: *Scratch,a:std.mem.Allocator,m:*const WhisperModel,cross:*const CrossKVCache,prompt:[]const u32, threads:usize) !void {
        const h = m.hparams;
        if (self.kv) |kv| {
            if (kv.n_layers != h.n_text_layer or kv.max_ctx != h.n_text_ctx or kv.d_model != h.n_text_state or self.scores.len != 2*@as(usize,h.n_vocab)) self.deinit(a);
        }
        if (self.kv == null) {
            var kv = try SelfKVCache.init(a,h.n_text_layer,h.n_text_ctx,h.n_text_state);
            errdefer kv.deinit(a);
            self.scores = try a.alloc(f32,2*@as(usize,h.n_vocab));
            self.kv = kv;
        }
        self.kv.?.len = 0;
        try engine.decodeTokensWithWorkspace(a,&self.ws,m,prompt,cross,&self.kv.?,&.{},false,null,threads);
        const sot = std.mem.lastIndexOfScalar(u32,prompt,m.tokenizer.special.sot) orelse return error.InvalidPrompt;
        self.project(m,sot,threads);
        self.silence = computeNoSpeechProb(self.scores[0..h.n_vocab],m.tokenizer.special.no_speech);
        if (sot+1 != prompt.len) self.project(m,prompt.len-1,threads);
    }
};

'''+s[i:]
s=s.replace('    const sp = model.tokenizer.special;\n\n    // 1. Resolve','''    var scratch: Scratch = .{};
    defer scratch.deinit(allocator);
    return decodeWithScratch(allocator,model,cross_kv,audio_duration_ms,opts,&scratch);
}

pub fn decodeWithScratch(allocator:std.mem.Allocator,model:*const WhisperModel,cross_kv:*const CrossKVCache,audio_duration_ms:u32,opts:DecodeOptions,scratch:*Scratch) !DecodedChunk {
    const sp = model.tokenizer.special;

    // 1. Resolve''')
s=s.replace('    const temps_fallback', '    try scratch.prefill(allocator,model,cross_kv,prompt,opts.n_threads);\n    const temps_fallback')
for name in ['decodeOnce','decodeBeamSearch','decodeSpeculative']:
 s=s.replace('fn '+name+'(\n','fn '+name+'(\n    scratch: *Scratch,\n').replace(name+'(allocator,',name+'(scratch,allocator,')
s=s.replace('const is_silent = (cur.no_speech_prob > opts.no_speech_threshold and low_lp) or\n            (cur.no_speech_prob > 0.45 and isKnownSilenceHallucination(cur.text));','const is_silent = cur.no_speech_prob > opts.no_speech_threshold and low_lp;')
i=s.index('fn isKnownSilence');j=s.index('pub fn canSpeculate',i);s=s[:i]+s[j:]
i=s.index('    var self_kv =',s.index('fn decodeOnce'));j=s.index('    var tokens:',i)
s=s[:i]+'''    const self_kv = &scratch.kv.?;
    self_kv.truncate(prompt.len);
    const logits = scratch.scores[h.n_vocab..];
    @memcpy(logits,scratch.scores[0..h.n_vocab]);
    const no_speech_prob = scratch.silence;

'''+s[j:]
s=s.replace('if (self_kv.len + 1 >= h.n_text_ctx)', 'if (tokens.items.len == max_steps or self_kv.len + 1 >= h.n_text_ctx)').replace('allocator, &ws, model, &.{picked.id}, cross_kv, &self_kv','allocator, &scratch.ws, model, &.{picked.id}, cross_kv, self_kv')
i=s.index('    var t_kv =');j=s.index('    var d_kv',i);s=s[:i]+'''    const t_kv = &scratch.kv.?;
    t_kv.truncate(prompt.len);
'''+s[j:]
s=s.replace('    var t_ws: engine.DecodeWorkspace = .{};\n    defer t_ws.deinit(allocator);','')
i=s.index('    // Prefill both');j=s.index('    var tokens:',i)
s=s[:i]+'''    @memcpy(t_logits[0..th.n_vocab], scratch.scores[0..th.n_vocab]);
    const no_speech_prob = scratch.silence;
'''+s[j:]
s=s.replace('    var verify_buf:', '''    try engine.decodeTokensWithWorkspace(allocator, &d_ws, draft, prompt, draft_cross, &d_kv, &.{}, false, null, opts.n_threads);
    var verify_buf:''').replace('allocator, &t_ws, target, verify_buf[0..batch_len], target_cross, &t_kv','allocator, &scratch.ws, target, verify_buf[0..batch_len], target_cross, t_kv')
i=s.index('    // Prefill beam 0');j=s.index('    applyLogitRules',i)
s=s[:i]+'''    beams[0].kv.copyPrefixFrom(&scratch.kv.?);
    @memcpy(logits,scratch.scores[0..h.n_vocab]);
    const no_speech_prob = scratch.silence;
'''+s[j:]
open(p,'w').write(s)
p='src/decode/stream.zig';s=open(p).read().replace('    private_tail:', '    dec_scratch: decoder.Scratch = .{},\n    private_tail:').replace('        self.private_tail.deinit','        self.dec_scratch.deinit(self.allocator);\n        self.private_tail.deinit').replace('decoder.decodeChunk(self.allocator, self.model, cross_kv, dur_ms, dec_opts)','decoder.decodeWithScratch(self.allocator, self.model, cross_kv, dur_ms, dec_opts,&self.dec_scratch)');open(p,'w').write(s)
p='src/decode/Transcriber.zig';s=open(p).read().replace('    const draft = if','    var dec_scratch: decoder.Scratch = .{};\n    defer dec_scratch.deinit(allocator);\n    const draft = if').replace('decoder.decodeChunk(allocator, model, cross_kv, chunk_dur_ms, dec_opts)','decoder.decodeWithScratch(allocator, model, cross_kv, chunk_dur_ms, dec_opts,&dec_scratch)');open(p,'w').write(s)
