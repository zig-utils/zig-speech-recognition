from pathlib import Path

p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('    detected_lang_prob: f32 = 1,','    detected_lang_prob: f32 = 0,').replace('.detected_lang = opts.language orelse "en",','.detected_lang = "und",')
s=s.replace('                .language = opts.language,','''                // Auto detection belongs to the recording. Lock it only
                // after the first nonempty accepted result.
                .language = if (std.mem.eql(u8,self.detected_lang,"und")) opts.language else self.detected_lang,''')
s=s.replace('            const chunk_pcm = pcm_16k[span.start_sample - base .. span.end_sample - base];','''            const raw = pcm_16k[span.start_sample - base .. span.end_sample - base];
            const chunk_pcm = raw[0..speechEnd(raw, span.start_sample>base and segments.items.len!=0)];
            span.end_sample=span.start_sample+chunk_pcm.len;''')
s=s.replace('            if (self.segment_count == 0 and segments.items.len == 0) {','''            if (self.segment_count == 0 and segments.items.len == 0 and std.mem.trim(u8,decoded.text," \\t\\r\\n").len!=0) {''')
s=s.replace('@max(enc.enc_len, @min(@as(usize, h.n_audio_ctx), 512))','@min(h.n_audio_ctx, std.mem.alignForward(usize, enc.enc_len, 256))').replace('@max(d_enc.enc_len, @min(@as(usize, dh.n_audio_ctx), 512))','@min(dh.n_audio_ctx, std.mem.alignForward(usize, d_enc.enc_len, 256))')
s+='''
// Look for AC energy to avoid conditioning the decoder on room tone,
// residual DC, or the decaying end of an already timestamped syllable.
fn speechEnd(pcm:[]const f32,after_boundary:bool) usize {
    var end=pcm.len;
    var last:usize=0;
    var previous:f32=0;
    var onset=false;
    var pos:usize=0;
    while(pos<pcm.len):(pos+=160){
        const block=pcm[pos..@min(pos+160,pcm.len)];
        var lo=block[0];
        var hi=lo;
        for(block[1..]) |v| {lo=@min(lo,v);hi=@max(hi,v);}
        const swing=hi-lo;
        if(swing>=0.0006) {
            last=pos+block.len;
            if(pos!=0 and swing>previous*1.5) onset=true;
        }
        previous=swing;
    }
    if(after_boundary and last<=1600 and !onset) return 0;
    if (last!=0) end=@min(end,last+3840);
    return end;
}

test "timestamp tail gate keeps renewed quiet speech and rejects decay" {
    var pcm:[16000]f32=@splat(0);
    pcm[10]=0.08;
    pcm[200]=0.03;
    try std.testing.expectEqual(0,speechEnd(&pcm,true));
    pcm[3000]=0.001;
    try std.testing.expect(speechEnd(&pcm,true)>3000);
}
'''
p.write_text(s)

