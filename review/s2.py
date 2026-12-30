p='src/decode/stream.zig'
s=open(p).read().replace('    trailing_silence_samples:', '''    activity_samples:usize=0,
    voiced_since_decode:bool=false,
    trailing_silence_samples:''').replace('self.total_samples_seen = 0;', '''self.total_samples_seen = 0;
        self.activity_samples=0;
        self.voiced_since_decode=false;''')
s=s.replace('const window = @min','''if(self.opts.agreement_n<2 or self.opts.agreement_n>8 or self.opts.step_ms==0) return error.InvalidArgument;
        const window = @min''').replace('const step = @min(window, @max(3200, @as(usize, self.opts.step_ms) * 16));','''const step = @as(usize, self.opts.step_ms) * 16;
        if(step>window)return error.InvalidArgument;
        const target=@as(usize,self.opts.silence_commit_ms)*16;''')
s=s.replace('const take = @min(remaining.len, step','''const frame=if(target==0)160 else @min(160,target-self.trailing_silence_samples);
            const take = @min(remaining.len, frame-self.activity_samples, step''')
i=s.index('            const rotate =')
j=s.index('            if (endpoint or rotate)',i)
s=s[:i]+'''            self.activity_samples+=take;
            if(self.activity_samples==frame){
                const tail=self.pcm_buf.items[self.pcm_buf.items.len-frame..];
                const quiet=bufferRms(tail)<self.opts.silence_rms_threshold;
                self.voiced_since_decode=self.voiced_since_decode or !quiet;
                self.trailing_silence_samples=if(quiet)self.trailing_silence_samples+frame else 0;
                self.activity_samples=0;
            }
            const rotate = self.pcm_buf.items.len == window;
            const endpoint=target!=0 and self.trailing_silence_samples>=target;
            if (self.samples_since_decode < step and !rotate and !endpoint) continue;
            const voiced=self.voiced_since_decode or (self.activity_samples>0 and bufferRms(self.pcm_buf.items[self.pcm_buf.items.len-self.activity_samples..])>=self.opts.silence_rms_threshold);
            self.voiced_since_decode=false;
            self.samples_since_decode=0;
            if (!voiced and self.prev_hypothesis.len == 0 and bufferRms(self.pcm_buf.items[self.context_samples..]) < self.opts.silence_rms_threshold) {
                if(endpoint)self.trailing_silence_samples=0;
                self.keepContext(if(endpoint)0 else @min(16000, window / 2));
                continue;
            }
            if (!endpoint or voiced or self.prev_hypothesis.len == 0) try self.observe(try self.decodeCurrentBuffer(), committed);
'''+s[j:]
s=s.replace('        self.context_samples = n;', '''        self.context_samples = n;
        self.activity_samples=@min(self.activity_samples,n);''')
s+='''
test "stream checks agreement and honors 75 ms cadence and sub-step endpoints" {
    const a=std.testing.allocator;
    var m:wm_mod.WhisperModel=undefined;
    m.hparams.n_audio_ctx=1500;
    var session=StreamSession.init(a,&m,.{.step_ms=75,.agreement_n=1,.silence_commit_ms=125});
    defer session.deinit();
    const pcm:[2000]f32=@splat(0);
    try std.testing.expectError(error.InvalidArgument,session.pushPcm(&pcm));
    session.opts.agreement_n=9;
    try std.testing.expectError(error.InvalidArgument,session.pushPcm(&pcm));
    session.opts.agreement_n=8;
    const first=try session.pushPcm(pcm[0..1201]);
    defer first.deinit(a);
    try std.testing.expectEqual(1,session.samples_since_decode);
    const last=try session.pushPcm(pcm[1201..]);
    defer last.deinit(a);
    try std.testing.expectEqual(0,session.pcm_buf.items.len);
    var out:std.ArrayList(u8)=.empty;
    defer out.deinit(a);
    for(0..8)|i|{
        try session.observe(try a.dupe(u8,"hello"),&out);
        try std.testing.expectEqual(if(i==7)@as(usize,5) else 0,out.items.len);
    }
}
'''
open(p,'w').write(s)
p='src/main.zig'
s=open(p).read().replace('std.fmt.parseInt(u32, ss, 10) catch 1000','try std.fmt.parseInt(u32, ss, 10)').replace('std.fmt.parseInt(usize, an, 10) catch 2','try std.fmt.parseInt(usize, an, 10)').replace('    const silence_commit_ms: u32 = if','''    if(step_ms==0 or step_ms>24000 or agreement_n<2 or agreement_n>8){
        ctx.setDiagnostic("expected --step-ms 1..24000 and --agreement-n 2..8");
        return error.InvalidArgument;
    }
    const silence_commit_ms: u32 = if''').replace('std.fmt.parseInt(u32, sc, 10) catch 1200','try std.fmt.parseInt(u32, sc, 10)')
open(p,'w').write(s)
p='src/capi.zig'
s=open(p).read().replace('    const sh = a.create(StreamHandle)', '''    if (agreement_n==1 or agreement_n>8 or step_ms>@min(@as(u32,h.model.hparams.n_audio_ctx)*20,24000)) return mapError(error.InvalidArgument);
    const sh = a.create(StreamHandle)''').replace('if (agreement_n < 2) 2 else @min(@as(usize, agreement_n), 8)','if (agreement_n == 0) 2 else agreement_n')
open(p,'w').write(s)
p='include/zig_speech_recognition.h'
s=open(p).read().replace(' * Each successful stream creation',' * step_ms is 1..24000 (0 selects 1000), agreement_n is 2..8 (0 selects 2).\n * Each successful stream creation')
open(p,'w').write(s)
