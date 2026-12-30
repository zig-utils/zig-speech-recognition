from pathlib import Path

p=Path('src/audio/vad.zig')
s=p.read_text().replace('    snr_threshold_db: f32 = 8.0,','    snr_threshold_db: f32 = 8.0,\n    silero_threshold: f32 = 0.5,')
s=s.replace('    if (pcm_16k.len < frame_len) {','    if (pcm_16k.len < @as(usize,opts.min_speech_ms)*16) return allocator.alloc(SpeechSpan,0);\n    if (pcm_16k.len < frame_len) {')
i=s.index('    const frame_db =');j=s.index('    const speech_flags',i)
s=s[:i]+s[j:]
i=s.index('    // 1. Sliding')
s=s[:i]+'''    var state=Noise{};
    score(&state,pcm_16k,frame_rms,speech_flags,opts);
    return regions(allocator,pcm_16k.len,frame_rms,speech_flags,opts);
}

// A causal rolling histogram gives each frame a single, packet-independent
// decision. A later loud speaker cannot change a previous onset.
pub const Noise=struct{
    bins:[121]u16=@splat(0),
    history:[300]u8=undefined,
    cursor:usize=0,
    count:usize=0,

    fn threshold(self:*Noise,db:f32,margin:f32) f32 {
        const bin:u8=@intFromFloat(std.math.clamp(db+120,0,120));
        if(self.count==self.history.len) self.bins[self.history[self.cursor]]-=1 else self.count+=1;
        self.history[self.cursor]=bin;
        self.cursor=(self.cursor+1)%self.history.len;
        self.bins[bin]+=1;
        var low:f32=-120;
        var high:f32=-120;
        var total:usize=0;
        for(self.bins,0..) |n,i| {
            const level=@as(f32,@floatFromInt(i))-120;
            if(total<=self.count*15/100) low=level;
            total+=n;
            if(total>self.count*95/100) { high=level;break; }
        }
        return if(high-low<4 and high < -42) low+margin else @min(low+margin,high-12);
    }
};

pub fn score(noise:*Noise,pcm_16k:[]const f32,frame_rms:[]f32,speech_flags:[]bool,opts:VadOptions) void {
    const frame_len:usize=480;
    const hop:usize=160;
    const n_frames=frame_rms.len;
    if(n_frames==0) return;
'''+s[i:]
s=s.replace('        frame_db[fi] = 20.0 * @log10(@max(rms, 1e-6));','        const db = 20.0 * @log10(@max(rms, 1e-6));\n        const threshold=noise.threshold(db,opts.snr_threshold_db);').replace('and zcr <= 0.55;','and zcr <= 0.55 and db>=threshold;')
i=s.index('    // 2. Estimate');j=s.index('    const min_silence_frames',i)
s=s[:i]+'''}

pub fn regions(allocator:std.mem.Allocator, length:usize,frame_rms:[]const f32,speech_flags:[]const bool,opts:VadOptions) ![]SpeechSpan {
    const hop:usize=160;
    const frame_len:usize=480;
    const n_frames=frame_rms.len;
    const minimum=@as(usize,opts.min_speech_ms)*16;
'''+s[j:]
s=s.replace('end_f - start_f >= min_speech_frames','(end_f-start_f-1)*hop+frame_len>=minimum').replace('@min(pcm_16k.len, end_f * hop + frame_len + pad_samples)','@min(length, (end_f-1) * hop + frame_len + pad_samples)').replace('if (opts.max_chunk_ms < 32 or','if (!(opts.silero_threshold>0 and opts.silero_threshold<=1) or opts.max_chunk_ms < 32 or').replace('if (frame_rms[fi] < best_e)','if (frame_rms[fi] <= best_e)')
s+='''
test "minimum speech is measured across the full support of each frame" {
    const a=std.testing.allocator;
    const pcm:[4320]f32=@splat(0.1);
    for([_]usize{479,480,3999,4000,4320}) |len| {
        const spans=try detectSpeechSpans(a,pcm[0..len],.{});
        defer a.free(spans);
        try std.testing.expectEqual(@as(usize,@intFromBool(len>=4000)),spans.len);
    }
}
'''
p.write_text(s)
p=Path('src/audio/windows.zig')
s=p.read_text().replace('    scores: std.ArrayList(f32) = .empty,','''    scores: std.ArrayList(f32) = .empty,
    flags: std.ArrayList(bool) = .empty,
    noise: vad.Noise = .{},''').replace('        self.scores.deinit(self.a);','        self.scores.deinit(self.a);\n        self.flags.deinit(self.a);')
s=s.replace('self.context - self.added','@min(self.context,8000) - self.added').replace('else if (pcm.len > self.context) pcm.len / 2 else', 'else if (pcm.len > self.context) pcm.len - 400 else')
s=s.replace('fn drop(list: *std.ArrayList(f32), n: usize)', 'fn drop(list: anytype, n: usize)').replace('std.mem.copyForwards(f32, list.items', 'std.mem.copyForwards(@TypeOf(tail[0]), list.items')
s=s.replace('len, 0.5, opts);','len, opts.silero_threshold, opts);').replace('        } else try vad.detectSpeechSpans(self.a, pcm[0..len], opts);','''        } else if (len<480) try vad.detectSpeechSpans(self.a,pcm[0..len],opts) else blk: {
            const start=self.scores.items.len;
            const count=(len-480)/hop+1;
            try self.scores.resize(self.a,count);
            try self.flags.resize(self.a,count);
            vad.score(&self.noise,pcm[start*hop..len],self.scores.items[start..],self.flags.items[start..],opts);
            break :blk try vad.regions(self.a,len,self.scores.items,self.flags.items,opts);
        };''')
s=s.replace('        if (self.neural != null) drop(&self.scores, if (final) self.scores.items.len else used / 512);','''        const frames=if(final) self.scores.items.len else @min(self.scores.items.len,used/hop);
        drop(&self.scores,frames);
        if(self.neural==null) drop(&self.flags,frames);''')
p.write_text(s)
p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('        if (opts.use_vad) try vad_mod.validate(&.{}, vad_opts);','''        if (opts.use_vad) {
            try vad_mod.validate(&.{},vad_opts);
            if (@max(vad_opts.min_speech_ms,vad_opts.min_silence_ms,vad_opts.speech_pad_ms,vad_opts.merge_gap_ms)>context_ms) return error.InvalidVadOptions;
        }''')
p.write_text(s)

