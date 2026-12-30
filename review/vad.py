p='src/audio/vad.zig';s=open(p).read().replace('min_rms: f32 = 0.008','min_rms: f32 = 0.0001')
s=s.replace('    if (pcm_16k.len == 0)', '    try validate(pcm_16k,opts);\n    if (pcm_16k.len == 0)',1)
s=s.replace('speech_flags[fi] = (rms >= opts.min_rms) and (zcr <= 0.55);','speech_flags[fi] = rms > 0 and rms >= opts.min_rms and zcr <= 0.55;').replace('const dynamic_thresh_db = @min(p15_db + opts.snr_threshold_db, p95_db - 12.0);','''// Low-gain stationary backgrounds lack speech dynamics. Do not lower
    // the noise threshold below their measured floor.
    const dynamic_thresh_db = if (p95_db-p15_db < 4 and p95_db < -42)
        p15_db + opts.snr_threshold_db
    else @min(p15_db + opts.snr_threshold_db, p95_db - 12.0);''')
s=s.replace('opts.min_speech_ms / 10','std.math.divCeil(u32,opts.min_speech_ms,10) catch unreachable').replace('opts.min_silence_ms / 10','std.math.divCeil(u32,opts.min_silence_ms,10) catch unreachable')
s=s.replace('    const max_chunk_samples: usize = (@as(usize, opts.max_chunk_ms) * 16_000) / 1000;\n','')
i=s.index('    // 4. Merge');j=s.index('    var final_spans',i);s=s[:i]+'''    return mergeAndSplit(allocator,raw_spans.items,frame_rms,hop,opts);
}

pub fn validate(pcm:[]const f32,opts:VadOptions) !void {
    if (opts.max_chunk_ms<32 or !math.isFinite(opts.min_rms) or opts.min_rms<0 or !math.isFinite(opts.snr_threshold_db)) return error.InvalidVadOptions;
    for(pcm) |sample| if(!math.isFinite(sample)) return error.InvalidAudio;
}

/// Both VAD engines use the same non-overlapping, capacity-bounded partitions.
pub fn mergeAndSplit(allocator:std.mem.Allocator,raw:[]const SpeechSpan,frame_rms:[]const f32,hop:usize,opts:VadOptions) ![]SpeechSpan {
    const max_chunk_samples=@as(usize,opts.max_chunk_ms)*16;
    const n_frames=frame_rms.len;
'''+s[j:]
s=s.replace('    for (raw_spans.items) |span| {','    for (raw) |span| {\n        var cur_start=span.start_sample;').replace('        }\n        // Split oversized','''            if(cur_start<prev.end_sample) {
                const mid=cur_start+(prev.end_sample-cur_start)/2;
                prev.end_sample=@max(prev.start_sample,mid);
                cur_start=prev.end_sample;
            }
        }
        // Split oversized''').replace('        var cur_start = span.start_sample;\n','')
s=s.replace('            const split_at = @min(span.end_sample, best_f * hop);\n            if (split_at <= cur_start) break;', '            const split_at = std.math.clamp(best_f * hop,search_lo,cur_start+max_chunk_samples);')
s+='''
test "adaptive VAD tracks gain, rejects stationary low noise and bounds padded spans" {
    const a=std.testing.allocator;
    var pcm:[48000]f32=undefined;
    for([_]f32{1,0.125,0.03125}) |gain| {
        for(&pcm,0..) |*v,i| v.*=if(i<8000 or i>40000) 0 else gain*0.12*@sin(@as(f32,@floatFromInt(i))*0.12);
        const spans=try detectSpeechSpans(a,&pcm,.{.max_chunk_ms=500});
        defer a.free(spans);
        try std.testing.expect(spans.len>=4);
        var end:usize=0;
        for(spans) |sp| {
            try std.testing.expect(sp.start_sample>=end and sp.end_sample-sp.start_sample<=8000);
            end=sp.end_sample;
        }
        try std.testing.expect(end>=40000);
    }
    var rand=std.Random.DefaultPrng.init(42);
    for(&pcm) |*v| v.*=(rand.random().float(f32)-0.5)*0.002;
    const quiet=try detectSpeechSpans(a,&pcm,.{});
    defer a.free(quiet);
    try std.testing.expectEqual(0,quiet.len);
    try std.testing.expectError(error.InvalidVadOptions,detectSpeechSpans(a,&pcm,.{.max_chunk_ms=0}));
}
'''
open(p,'w').write(s)
p='src/audio/silero_vad.zig';s=open(p).read().replace('        const n_chunks = pcm_16k.len / 512;', '        try vad.validate(pcm_16k,opts);\n        const n_chunks = (pcm_16k.len + 511) / 512;')
i=s.index('        const min_silence_chunks');j=s.index('        var in_speech',i)
s=s[:i]+'''        const min_silence_samples=@as(usize,opts.min_silence_ms)*16;
        const min_speech_samples=@as(usize,opts.min_speech_ms)*16;
'''+s[j:]
s=s.replace('            const prob = self.step512WithFft(pcm_16k[ci * 512 ..][0..512], &state, &fft256);','''            const samples=pcm_16k[ci*512..@min(pcm_16k.len,(ci+1)*512)];
            var tail:[512]f32=undefined;
            if(samples.len<512){
                @memcpy(tail[0..samples.len],samples);
                @memset(tail[samples.len..],0);
            }
            const prob=self.step512WithFft(if(samples.len==512) samples[0..512] else &tail,&state,&fft256);''').replace('silence_c >= min_silence_chunks','(silence_c-1)*512+samples.len >= min_silence_samples').replace('end_c - start_c >= min_speech_chunks','@min(end_c*512,pcm_16k.len)-start_c*512>=min_speech_samples')
i=s.index('        // Merge nearby');j=s.index('\n    }',i);s=s[:i]+'''        return vad.mergeAndSplit(allocator,raw_spans.items,probs,512,opts);'''+s[j:];open(p,'w').write(s)
p='src/decode/Transcriber.zig';s=open(p).read().replace('    var vad_opts = opts.vad;', '''    var vad_opts = opts.vad;
    const context_ms = @min(@as(u32,30000),@as(u32,model.hparams.n_audio_ctx)*20);
    if(context_ms<25) return error.InvalidModel;
    vad_opts.max_chunk_ms=@min(vad_opts.max_chunk_ms,context_ms);''').replace('pcm_16k.len, 30 * 16_000','pcm_16k.len, @as(usize,context_ms)*16')
s=s.replace('    for (0..n) |i| {\n        out[i] = .{\n            .start_sample = i * window_samples,\n            .end_sample = @min(total_samples, (i + 1) * window_samples),','''    for (0..n) |i| {
        // Balance the last pair if a hard cut would strand a sub-frame tail.
        const tail = total_samples%window_samples;
        const shift = if(n>1 and tail>0 and tail<400) (window_samples-tail)/2 else 0;
        out[i] = .{
            .start_sample = i * window_samples - (if(i+1==n) shift else 0),
            .end_sample = @min(total_samples, (i + 1) * window_samples - (if(i+2==n) shift else 0)),''')
open(p,'w').write(s)
