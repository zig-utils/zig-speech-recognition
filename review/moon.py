p='src/model/MoonshineModel.zig'
s=open(p).read()
i=s.index('    /// End-to-end greedy')
j=s.index('        var enc_ws',i)
header=s[i:j]
s=s[:i]+'''    const Segment=@import("../decode/Transcriber.zig").Segment;
    pub const Window=struct{
        text:[]u8,
        stop:enum{eos,limit,repetition},
    };
    const max_samples=160000;
    const min_samples=895;

    // Prefer a quiet 40 ms interval in the last quarter of the window,
    // leaving enough samples for the convolutional stem on the next pass.
    fn boundary(samples:[]const f32,limit:usize) usize{
        if(samples.len<=limit)return samples.len;
        const last=@min(limit,samples.len-min_samples);
        var best=last;
        var energy=std.math.inf(f64);
        var i=last;
        while(i>=@max(min_samples,last*3/4)):(i-=160){
            var e:f64=0;
            for(samples[i-320..i+320])|x| e+=@as(f64,x)*x;
            if(e<energy){best=i;energy=e;}
        }
        return best;
    }

    pub fn transcribeSegments(self:*const MoonshineModel,a:std.mem.Allocator,samples:[]const f32,bos:u32,eos:u32,budget:usize,threads:usize) ![]Segment {
        var list:std.ArrayList(Segment)=.empty;
        errdefer {for(list.items)|seg|seg.deinit(a); list.deinit(a);}
        var cursor:usize=0;
        var limit:usize=max_samples;
        while(cursor<samples.len){
            const size=boundary(samples[cursor..],limit);
            const end=cursor+size;
            const result=try self.decodeWindow(a,samples[cursor..end],bos,eos,budget,threads);
            if(result.stop!=.eos){
                a.free(result.text);
                if(size<2*min_samples)return if(result.stop==.limit)error.TokenLimitReached else error.RepetitionLoop;
                limit=size/2;
                continue;
            }
            if(result.text.len>0){
                errdefer a.free(result.text);
                try list.append(a,.{.id=@intCast(list.items.len),.start_ms=@intCast(cursor/16),.end_ms=@intCast(end/16),.text=result.text});
            }else a.free(result.text);
            cursor=end;
            limit=max_samples;
        }
        return list.toOwnedSlice(a);
    }

    pub fn joinSegments(a:std.mem.Allocator,segments:[]const Segment) ![]u8 {
        const unicode=@import("../unicode.zig");
        var out:std.ArrayList(u8)=.empty;
        errdefer out.deinit(a);
        for(segments)|seg|{
            const text=std.mem.trim(u8,seg.text," ");
            if(unicode.joinAfter(unicode.lastScalar(out.items),text))try out.append(a,' ');
            try out.appendSlice(a,text);
        }
        return out.toOwnedSlice(a);
    }

'''+header+'''        const segments=try self.transcribeSegments(allocator,pcm_16k,bos_token,eos_token,max_tokens,n_threads);
        defer { for(segments)|seg|seg.deinit(allocator);allocator.free(segments); }
        return joinSegments(allocator,segments);
    }

'''+header[header.index('    pub fn'):].replace('transcribeGreedy','decodeWindow').replace('![]u8','!Window')+'''        if(pcm_16k.len>max_samples or max_tokens==0 or bos_token>=self.cfg.vocab_size or eos_token>=self.cfg.vocab_size)return error.InvalidArgument;
        const budget=@min(self.cfg.max_positions,max_tokens);
        var stop:@FieldType(Window,"stop")=.limit;
'''+s[j:]
s=s.replace('8), max_tokens + 2','8), budget + 2').replace('for (0..max_tokens)','for (0..budget)').replace('if (best_id == eos_token) break;', 'if (best_id == eos_token){stop=.eos;break;}').replace('if (decoder_mod.hasRepetitionLoop(generated.items)) break;', 'if (decoder_mod.hasRepetitionLoop(generated.items)){stop=.repetition;break;}').replace('return self.tokenizer.decode(allocator, generated.items);','return .{.text=try self.tokenizer.decode(allocator, generated.items),.stop=stop};')
s=s.replace('const txt = try m.transcribeGreedy(a, &pcm, 1, 2, 4, 1);\n    defer a.free(txt);','''const result=try m.decodeWindow(a,&pcm,1,2,1,1);
    defer a.free(result.text);
    try std.testing.expectEqual(.limit,result.stop);
    const txt=try m.transcribeGreedy(a,&pcm,1,0,4,1);
    defer a.free(txt);''')
open(p,'w').write(s)
p='src/main.zig'
s=open(p).read()
i=s.index('        const raw = try ms.transcribeGreedy')
j=s.index('        const proc_ms',i)
s=s[:i]+'''        const segments=try ms.transcribeSegments(a,mono.samples,ms.cfg.bos,ms.cfg.eos,ms.cfg.max_positions,threads);
        defer { for(segments)|seg|seg.deinit(a); a.free(segments); }
        try redactor.redactSegments(a,segments);
        const text=try @TypeOf(ms).joinSegments(a,segments);
        defer a.free(text);
'''+s[j:]
i=s.index('        var seg_arr =',i)
j=s.index('        const transcript =',i)
s=s[:i]+s[j:]
s=s.replace('.segments = if (text.len > 0) seg_arr[0..1] else seg_arr[0..0],','.segments = segments,')
open(p,'w').write(s)
