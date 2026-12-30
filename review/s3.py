p='src/decode/Transcriber.zig'
s=open(p).read().replace('fn computeChunkWordTimings(', 'pub fn computeChunkWordTimings(')
open(p,'w').write(s)
p='src/decode/stream.zig'
s=open(p).read().replace('try self.decodeCurrentBuffer(), committed','try self.decodeCurrentBuffer(!endpoint and !rotate), committed').replace('try self.decodeCurrentBuffer(), &committed','try self.decodeCurrentBuffer(false), &committed').replace('fn decodeCurrentBuffer(self: *StreamSession)', 'fn decodeCurrentBuffer(self: *StreamSession, slide:bool)')
s=s.replace('        return self.allocator.dupe(u8, trimmed);','''        const prefix=self.prev_hypothesis[0..self.confirmed_prefix_len];
        if(slide and dur_ms>=6000 and prefix.len!=0 and !res.fallback_triggered and std.mem.startsWith(u8,trimmed,prefix)){
            const words=try @import("Transcriber.zig").computeChunkWordTimings(self.allocator,self.model,cross_kv,res.tokens,res.token_probs,&.{.{.tok_start=0,.tok_end=res.tokens.len,.start_ms=0,.end_ms=dur_ms}},0,dur_ms,res.language,dec_opts.task,dec_opts.n_threads);
            defer {
                for(words)|w|w.deinit(self.allocator);
                self.allocator.free(words);
            }
            if(try self.slideStable(trimmed,res.text.len-std.mem.trimStart(u8,res.text," \\t\\r\\n").len,words,dur_ms))|suffix|return suffix;
        }
        return self.allocator.dupe(u8, trimmed);
    }

    // Slide only where the confirmed text, token boundary, and DTW word end
    // all agree. Keep one second on both sides for acoustic context.
    fn slideStable(self:*StreamSession,text:[]const u8,leading:usize,words:[]const @import("align.zig").WordTiming,duration:u32) !?[]u8{
        var offset:usize=0;
        var ids:usize=0;
        var bytes:usize=0;
        var cut:usize=0;
        var accepted:usize=0;
        var end:usize=0;
        for(words)|word|{
            if(word.end_ms>duration-1000)break;
            while(offset<text.len and text[offset]==' ')offset+=1;
            if(!std.mem.startsWith(u8,text[offset..],word.text))break;
            offset+=word.text.len;
            if(offset>self.confirmed_prefix_len)break;
            while(ids<self.current_ids.items.len and bytes<offset+leading):(ids+=1) bytes+=self.model.tokenizer.tokenBytes(self.current_ids.items[ids]).len;
            if(bytes!=offset+leading or word.end_ms<2000)continue;
            cut=offset;
            accepted=ids;
            end=self.context_samples+@as(usize,word.end_ms/20)*320;
        }
        if(cut==0)return null;
        const a=self.allocator;
        const suffix=try a.dupe(u8,std.mem.trimStart(u8,text[cut..]," "));
        errdefer a.free(suffix);
        const old_tail=std.mem.trimStart(u8,self.prev_hypothesis[cut..]," ");
        const confirmed=self.confirmed_prefix_len -| (self.prev_hypothesis.len-old_tail.len);
        const old=try a.dupe(u8,old_tail);
        errdefer a.free(old);
        try self.remember(self.current_ids.items[0..accepted]);
        const rest=self.current_ids.items[accepted..];
        std.mem.copyForwards(u32,self.current_ids.items[0..rest.len],rest);
        self.current_ids.items.len=rest.len;
        self.clearHypotheses();
        self.prev_hypothesis=old;
        self.confirmed_prefix_len=confirmed;
        const drop=end-16000;
        self.spectra.advance(drop);
        const remaining=self.pcm_buf.items[drop..];
        std.mem.copyForwards(f32,self.pcm_buf.items[0..remaining.len],remaining);
        self.pcm_buf.items.len=remaining.len;
        self.context_samples=16000;
        return suffix;''')
open(p,'w').write(s)
