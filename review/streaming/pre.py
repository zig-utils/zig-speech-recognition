from pathlib import Path
p=Path('src/audio/ingest.zig')
s=p.read_text().replace('    /// Language detection only consumes','''    /// Conditioning is independent of transport packet sizes. A window is at
    /// most one Whisper context and only the last window can be short.
    pub fn conditioned(self: Source, a:std.mem.Allocator, opts:PreprocessOptions, target:MonoSink) !void {
        if (!opts.remove_dc and !opts.normalize_peak and !opts.normalize_rms and !opts.highpass_80hz) return self.stream(a,target);
        var pre = Conditioner{ .a=a, .opts=opts, .target=target };
        defer pre.samples.deinit(a);
        try self.stream(a,.{.ctx=&pre,.write=Conditioner.push});
        try pre.flush();
    }

    /// Language detection only consumes''')
i=s.index('pub fn applyPreprocess(')
s=s[:i]+'''const Conditioner = struct {
    a: std.mem.Allocator,
    opts: PreprocessOptions,
    samples: std.ArrayList(f32) = .empty,
    filter: Highpass = .{},
    target: MonoSink,

    fn push(ctx:*anyopaque, block:[]const f32) !void {
        const self:*Conditioner=@ptrCast(@alignCast(ctx));
        var rest=block;
        const window=30*TARGET_SAMPLE_RATE;
        while(rest.len>0) {
            const n=@min(window-self.samples.items.len,rest.len);
            try self.samples.appendSlice(self.a,rest[0..n]);
            rest=rest[n..];
            if(self.samples.items.len==window) try self.flush();
        }
    }

    fn flush(self:*Conditioner) !void {
        preprocess(self.samples.items,self.opts,&self.filter);
        try validateSamples(self.samples.items);
        try self.target.send(self.samples.items);
        self.samples.clearRetainingCapacity();
    }
};

const Highpass = struct { x:?f32=null, y:f32=0 };

'''+s[i:]
s=s.replace('pub fn applyPreprocess(samples: []f32, opts: PreprocessOptions) void {','''pub fn applyPreprocess(samples: []f32, opts: PreprocessOptions) void {
    var filter=Highpass{};
    preprocess(samples,opts,&filter);
}

fn preprocess(samples: []f32,opts:PreprocessOptions,filter:*Highpass) void {''').replace('var prev_x: f32 = samples[0];','var prev_x: f32 = filter.x orelse samples[0];').replace('var prev_y: f32 = 0.0;', 'var prev_y: f32 = filter.y;').replace('            s.* = y;\n        }','            s.* = y;\n        }\n        filter.*=.{.x=prev_x,.y=prev_y};',1)
p.write_text(s)
p=Path('src/audio/silero_vad.zig')
s=p.read_text()
i=s.index('        var raw_spans:',s.index('    pub fn detectSpeechSpans'))
j=s.index('        for (0..n_chunks)',i)
k=s.index('            if (prob >= threshold)',j)
s=s[:i]+'''        score(self,pcm_16k,probs,&state,&fft256);
        return spansFromScores(allocator,probs,pcm_16k.len,threshold,opts);
    }

    pub fn score(self:*const SileroVad, pcm_16k:[]const f32, probs:[]f32, state:*State, fft256:*audio.FFT) void {
'''+s[j:k].replace('0..n_chunks','0..probs.len').replace('&state, &fft256','state, fft256')+'''        }
    }

    pub fn spansFromScores(allocator:std.mem.Allocator,probs:[]const f32,length:usize,threshold:f32,opts:vad.VadOptions) ![]vad.SpeechSpan {
        const n_chunks=probs.len;
'''+s[i:j]+'''        for(probs,0..) |prob,ci| {
            const frame_len=@min(512,length-ci*512);
'''+s[k:].replace('samples.len >= min_silence_samples','frame_len >= min_silence_samples',1)
i=s.index('    pub fn spansFromScores')
j=s.index('test "',i)
s=s[:i]+s[i:j].replace('pcm_16k.len','length')+s[j:]
p.write_text(s)
