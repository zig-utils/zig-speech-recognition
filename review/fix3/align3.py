from pathlib import Path
p=Path("src/decode/align.zig")
s=p.read_text().replace('    probability: f32,','    probability: f32,\n    approximate: bool = false,',1)
s+='''
/// Reserve a millisecond for every remaining word when the interval permits.
/// If the clock is too coarse, expose the estimate instead of inventing time.
pub fn fitInterval(words:[]WordTiming,start:u32,end:u32,estimated:bool) void {
    const dense=words.len>end-|start;
    var cursor=start;
    for(words,0..) |*word,i|{
        const last=end-if(dense) @as(u32,0) else @as(u32,@intCast(words.len-i-1));
        const width:u32=if(dense)0 else 1;
        const lo=std.math.clamp(word.start_ms,cursor,last-width);
        const hi=std.math.clamp(word.end_ms,lo+width,last);
        word.approximate=estimated or dense or word.end_ms<=lo or word.start_ms>=hi;
        word.start_ms=lo;
        word.end_ms=hi;
        cursor=hi;
    }
}

test "timestamp cuts preserve ordered durations, flag infeasible intervals" {
    var words=[_]WordTiming{.{.text=&.{},.start_ms=0,.end_ms=2,.probability=1},.{.text=&.{},.start_ms=88,.end_ms=99,.probability=1}};
    fitInterval(&words,30,32,false);
    try std.testing.expectEqual(31,words[0].end_ms);
    try std.testing.expectEqual(31,words[1].start_ms);
    try std.testing.expectEqual(32,words[1].end_ms);
    fitInterval(&words,0,1,false);
    for(words)|word|try std.testing.expect(word.approximate);
}
'''
p.write_text(s)
p=Path('src/decode/Transcriber.zig')
s=p.read_text()
i=s.index('        if (n_align_heads > 0 and');j=s.index('            try align_mod.dtwAlignStrided',i)
body=s[s.index('            if (self.kv)',i):s.index('            const rows =',i)]
s=s[:i]+'''        const capacity=h.n_text_ctx-| (prefix.len+1);
        const approximate=n_align_heads==0 or capacity==0 or enc_frames==0;
        if (!approximate) {
            // Replay left context without duplicating its rows. Stitch the
            // head matrices before DTW so all windows share one audio clock.
            const rows=n_toks+1;
            const stride=cross_kv.enc_len;
            const cells=n_align_heads*rows*stride;
            const page=@min(n_toks,capacity);
            const extra=if(n_toks>page)n_align_heads*(page+1)*stride else 0;
            try self.scores.resize(allocator,cells+extra);
            const probs_buf=self.scores.items[0..cells];
            const storage=try allocator.alloc(u32,prefix.len+page+1);
            defer allocator.free(storage);
            @memcpy(storage[0..prefix.len],prefix);
            var start:usize=0;
            while(start<n_toks){
                const overlap=@min(start,@min(32,page/4));
                const base=start-overlap;
                const end=@min(n_toks,base+page);
                const seq=storage[0..prefix.len+end-base+1];
                @memcpy(seq[prefix.len..seq.len-1],text_toks.items[base..end]);
                seq[seq.len-1]=sp.eot;
'''+body+'''                const kept=end-start+@as(usize,@intFromBool(end==n_toks));
                const captured=if(extra==0)probs_buf else self.scores.items[cells..][0..n_align_heads*kept*stride];
                var align_out=engine.MultiLayerAlignmentOut{.probs=captured,.enc_len=stride,.n_tokens=kept,.first_row=prefix.len-1+overlap};
                try engine.decodeTokensWithWorkspace(allocator,&self.ws,model,seq,cross_kv,&self.kv.?,&.{},false,&align_out,n_threads);
                if(extra!=0)for(0..n_align_heads)|head|{
                    @memcpy(probs_buf[(head*rows+start)*stride..][0..kept*stride],captured[head*kept*stride..][0..kept*stride]);
                };
                start=end;
            }
'''+s[j:]
i=s.index('            for (words) |*w| {',s.index('pub const AlignmentScratch'));j=s.index('            try result.appendSlice',i)
s=s[:i]+'''            for(words)|*w|w.segment_index=ri;
            align_mod.fitInterval(words,sr.start_ms,sr.end_ms,approximate);
'''+s[j:]
p.write_text(s)
p=Path("src/export/formats.zig")
s=p.read_text().replace(r'\"probability\":{d:.4}}}',r'\"probability\":{d:.4},\"approximate\":{}}}').replace('                    w.probability,\n','                    w.probability,w.approximate,\n')
i=s.index('        var first_w = true;',s.index('pub fn renderVerboseJson'))
j=s.index('                });',i)
s=s[:i]+s[i:j].replace(r'\"end\":{d:.3}}}',r'\"end\":{d:.3},\"probability\":{d:.4},\"approximate\":{}}}')+'w.probability,w.approximate,\n'+s[j:]
p.write_text(s)
p=Path('ts/index.ts')
p.write_text(p.read_text().replace('  probability: number\n','  probability: number\n  approximate: boolean\n',1))
p=Path("src/capi.zig")
s=p.read_text().replace('    compression: []f32,','    compression: []f32,\n    approximate: []bool,').replace('    const word_strs = try a.alloc','    const approximate=try a.alloc(bool,total_words);\n    errdefer a.free(approximate);\n    const word_strs = try a.alloc').replace('                word_strs[wi_global] =','                approximate[wi_global]=w.approximate;\n                word_strs[wi_global] =').replace('        .compression = compression,','        .compression = compression,\n        .approximate=approximate,').replace('                .probability = cw.probability,','                .probability = cw.probability,\n                .approximate=owned.approximate[w_off+wi],').replace('    a.free(owned.compression);','    a.free(owned.compression);\n    a.free(owned.approximate);')
s=s.replace('export fn zsr_result_free_v1(','''export fn zsr_word_approximate_v1(result:?*const ResultC,index:usize) bool {
    const owned:*const OwnedResult=@fieldParentPtr("c_res",result orelse return true);
    return index>=owned.approximate.len or owned.approximate[index];
}

export fn zsr_result_free_v1(''')
p.write_text(s)
p=Path('include/zig_speech_recognition.h')
s=p.read_text().replace('void zsr_result_free_v1(','''/* Zero-based index across segments. Missing words also return true. */
bool zsr_word_approximate_v1(const zsr_result_v1 *result, size_t index);
void zsr_result_free_v1(''')
p.write_text(s)
