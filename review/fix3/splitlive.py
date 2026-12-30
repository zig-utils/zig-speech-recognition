from pathlib import Path
p=Path('src/decode/stream.zig')
s=p.read_text()
i=s.index('        const h = self.model.hparams;',s.index('    fn decodeCurrentBuffer('));j=s.index('        if (res.incomplete())',i)
body=s[i:j].replace('self.pcm_buf.items','pcm').replace('self.context_samples','context').replace('&self.spectra','cache').replace('        defer res.deinit(self.allocator);','        errdefer res.deinit(self.allocator);').replace('        dec_opts.on_page = nextPage;','        dec_opts.on_page = nextPage;\n        dec_opts.window_offset=offset;')
s=s[:i]+'''        const pcm=self.pcm_buf.items;
        const active=pcm[self.context_samples..];
        const offset=self.total_samples_seen-active.len;
        const res=try self.decodeSpan(pcm,self.context_samples,offset,&self.spectra);
        defer res.deinit(self.allocator);
        const dur_ms:u32=@intCast(active.len/16);
        const dec_opts=self.opts.decode;
        const cross_kv=&self.cross_kv.?;
'''+s[j:]
s=s.replace('            return if (res.stopped_on_loop) error.RepetitionLoop else error.TokenBudgetExceeded;','''            // At EOF or a full window, retry shorter spans before advancing
            // the cursor. Reconcile once so already confirmed words stay put.
            var joined:std.ArrayList(u8)=.empty;
            defer joined.deinit(self.allocator);
            try self.retrySplit(active,offset,res.stopped_on_loop,&joined);
            self.current_ids.clearRetainingCapacity();
            self.prompt_tokens.clearRetainingCapacity();
            try self.observe(try joined.toOwnedSlice(self.allocator),committed);
            return;''')
i=s.index('    fn decodeCurrentBuffer(')
s=s[:i]+'''    fn decodeSpan(self:*StreamSession,pcm:[]const f32,context:usize,offset:u64,cache:?*mel_mod.FrameCache) !decoder.DecodedChunk {
'''+body+'''        return res;
    }

    fn retrySplit(self:*StreamSession,pcm:[]const f32,offset:u64,loop:bool,joined:*std.ArrayList(u8)) anyerror!void {
        if(pcm.len<8000)return if(loop)error.RepetitionLoop else error.TokenBudgetExceeded;
        // Prefer a quiet 20 ms boundary in the middle third. Both halves
        // shrink even if no pause is present.
        var cut=pcm.len/2;
        var energy=bufferRms(pcm[cut-160..cut+160]);
        var at=pcm.len/3;
        while(at<pcm.len*2/3):(at+=320){
            const score=bufferRms(pcm[at-160..at+160]);
            if(score<energy){energy=score;cut=at;}
        }
        for([_]usize{0,cut},[_]usize{cut,pcm.len})|start,end|{
            const part=pcm[start..end];
            if(std.mem.allEqual(f32,part,0))continue;
            const result=try self.decodeSpan(part,0,offset+start,null);
            defer result.deinit(self.allocator);
            if(result.incomplete())try self.retrySplit(part,offset+start,result.stopped_on_loop,joined)
            else try appendText(self.allocator,joined,result.text);
        }
    }

'''+s[i:]
s=s.replace('if (word.end_ms > duration - @min(1000, duration / 4)) break;','if (word.end_ms > duration - @min(1000, duration / 4)) break;\n            if(word.approximate)break;')
s=s.replace('if (try self.slideStable(trimmed, res.text.len - std.mem.trimStart(u8, res.text, " \\t\\r\\n").len, words, dur_ms))','if (try self.slideAt(trimmed, res.text.len - std.mem.trimStart(u8, res.text, " \\t\\r\\n").len, words, dur_ms,if(forced)committed else null))')
i=s.index('    fn slideStable(');j=s.index('        var offset:',i)
s=s[:i]+s[i:j].replace('slideStable','slideAt').replace('duration: u32)','duration: u32,forced:?*std.ArrayList(u8))')+s[j:]
s=s.replace('if (offset > self.confirmed_prefix_len) break;','if (offset > self.confirmed_prefix_len and forced==null) break;')
s=s.replace('        const a = self.allocator;\n        const suffix = try a.dupe','''        const a = self.allocator;
        if(cut>self.confirmed_prefix_len){
            try appendText(a,forced.?,text[self.confirmed_prefix_len..cut]);
            self.confirmed_prefix_len=cut;
        }
        const suffix = try a.dupe''')
s=s.replace('session.slideStable("hello again"','session.slideAt("hello again"').replace('}}, 6000)).?;', '}}, 6000,null)).?;')
s+='''
test "forced rotation settles only the aligned prefix and retains undecided audio" {
    const a=std.testing.allocator;
    var model=try wm_mod.initSyntheticTerminating(a,.{.n_vocab=64,.n_audio_ctx=64,.n_audio_state=16,.n_audio_head=2,.n_audio_layer=1,.n_text_ctx=32,.n_text_state=16,.n_text_head=2,.n_text_layer=1,.n_mels=80});
    defer model.deinit(a);
    var session=StreamSession.init(a,&model,.{.decode=.{.n_threads=1,.without_timestamps=true,.temperature_fallback=false}});
    defer session.deinit();
    var joined:std.ArrayList(u8)=.empty;
    defer joined.deinit(a);
    var pcm:[16000]f32=undefined;
    for(&pcm,0..)|*v,i|v.*=0.2*@sin(@as(f32,@floatFromInt(i))*0.12);
    try session.retrySplit(&pcm,0,false,&joined);
    try std.testing.expect(joined.items.len>=2);
    try std.testing.expectError(error.RepetitionLoop,session.retrySplit(pcm[0..4000],0,true,&joined));
}
'''
s=s.replace('test "forced rotation settles only the aligned prefix and retains undecided audio"', 'test "forced retry decodes both sides of a quiet cut and bounds recursive failure"')
p.write_text(s)
