p='src/decode/align.zig';s=open(p).read().replace("each alignment head's cross-attention row across time frames","each head at each frame across all token queries").replace('    probability: f32,','    probability: f32,\n    segment_index: usize = 0,',1)
i=s.index('    // 1. SIMD');j=s.index('    const avg_mat',i);s=s[:i]+'''    // Crop and renormalize each probability row before computing per-frame
    // statistics. Include control queries in the statistics, then select only
    // the prediction rows that participate in the DTW path.
    if(tok_offset+n_tokens>head_stride_toks or n_frames>row_stride) return error.InvalidAlignment;
'''+s[j:]
i=s.index('    const inv_f:');j=s.index('            // Branchless',i)
s=s[:i]+'''    const stats=try allocator.alloc(f64,2*n_frames+head_stride_toks);
    defer allocator.free(stats);
    const means=stats[0..n_frames];
    const inv_std=stats[n_frames..2*n_frames];
    const scale=stats[2*n_frames..];
    const count:f64=@floatFromInt(head_stride_toks);
    for(0..n_heads) |h| {
        const base=h*head_stride_toks*row_stride;
        @memset(means,0);
        @memset(inv_std,0);
        for(0..head_stride_toks) |t| {
            const src=weights[base+t*row_stride..][0..n_frames];
            var mass:f64=0;
            for(src) |v| mass+=v;
            scale[t]=if(mass>0) 1/mass else 0;
            for(src,means,inv_std) |v,*sum,*sq| {
                const p=v*scale[t];
                sum.*+=p;
                sq.*+=p*p;
            }
        }
        for(means,inv_std) |*mean,*inv| {
            mean.*/=count;
            const variance=inv.*/count-mean.**mean.*;
            inv.*=if(variance>1e-20) 1/@sqrt(variance) else 0;
        }
        for(0..n_tokens) |t| {
            const index=tok_offset+t;
            const src=weights[base+index*row_stride..][0..n_frames];
            for(tmp_row,src,means,inv_std) |*out,v,mean,inv| out.*=@floatCast((v*scale[index]-mean)*inv);
'''.replace('mean.**mean.*','mean.* * mean.*')+s[j:]
s=s.replace('            f = 0;','            var f:usize = 0;')
i=s.index('    // Guarantee monotonic');j=s.index('\n}',i);s=s[:i]+'''    // Consecutive jump times define half-open intervals. Vertical steps
    // produce a zero-duration token instead of claiming a frame twice.
    for(0..n_tokens) |i| tok_end_frame[i]=if(i+1<n_tokens) tok_start_frame[i+1] else n_frames;'''+s[j:]
i=s.index('    if (n < 7)');j=s.index('    // Left boundary',i);s=s[:i]+'''    if(n<=3){@memcpy(dst,src);return;}
    if(n<7){
        for(0..n) |i|{
            var win:[7]f32=undefined;
            for(0..7) |k| {
                const idx=@abs(@as(isize,@intCast(i+k))-3);
                win[k]=src[if(idx<n) idx else 2*(n-1)-idx];
            }
            dst[i]=medianOf7(win);
        }
        return;
    }
'''+s[j:]
s=s.replace('src[@intCast(@max(idx_i, 0))]','src[@abs(idx_i)]').replace('const idx = @min(bi + k - 3, n - 1);\n            win[k] = src[idx];','const idx = bi + k - 3;\n            win[k] = src[if(idx<n) idx else 2*(n-1)-idx];')
s=s.replace('        const median_dur = @max(@as(u32, 160), durs[durs.len / 2]);\n        const max_dur = @max(@as(u32, 700), median_dur * 3);\n        for (words.items) |*w| {\n            if (w.end_ms -| w.start_ms > max_dur) {\n                w.start_ms = w.end_ms -| max_dur;\n            }\n        }','''        const median_dur = @min(@as(u32,700),durs[durs.len/2]);
        const max_dur = 2*median_dur;
        if(max_dur>0) for (words.items,0..) |*w,i| {
            if(w.end_ms-|w.start_ms<=max_dur) continue;
            if(std.mem.indexOfScalar(u8,".!?。！？",w.text[w.text.len-1])!=null) {
                w.end_ms=w.start_ms+max_dur;
            } else if(i==0 or w.end_ms-|words.items[i-1].end_ms>max_dur*2 or std.mem.indexOfScalar(u8,".!?",words.items[i-1].text[words.items[i-1].text.len-1])!=null){
                w.start_ms=w.end_ms-|max_dur;
            }
        };''')
s+='''
test "DTW jump intervals and cropped probabilities are independent of padding mass" {
    const a=std.testing.allocator;
    var starts:[3]usize=undefined;
    var ends:[3]usize=undefined;
    try dtwAlign(a,&.{1,1,1},1,3,1,&starts,&ends);
    try std.testing.expectEqualSlices(usize,&.{0,0,1},&ends);
    var x:[3*9]f32=undefined;
    for(0..3) |i| for(0..9) |j| {x[i*9+j]=if(j/3==i) 0.25 else 0.03125;};
    try dtwAlignStrided(a,&x,1,3,8,3,0,9,&starts,&ends);
    const expected=starts;
    for(x[0..8]) |*v| v.* *= 0.125;
    x[8]=0.9;
    try dtwAlignStrided(a,&x,1,3,8,3,0,9,&starts,&ends);
    try std.testing.expectEqualSlices(usize,&expected,&starts);
    var filtered:[7]f32=undefined;
    medianFilter7(&.{1,2,3,4,5,6,7},&filtered);
    try std.testing.expectEqual(3,filtered[0]);
    try std.testing.expectEqual(5,filtered[6]);
}
'''
s=s.replace('std.mem.indexOfScalar(u8,".!?。！？",w.text[w.text.len-1])!=null','sentenceEnd(w.text)').replace('std.mem.indexOfScalar(u8,".!?",words.items[i-1].text[words.items[i-1].text.len-1])!=null','sentenceEnd(words.items[i-1].text)')
s+='''fn sentenceEnd(text:[]const u8) bool {
    for([_][]const u8{".","!","?","。","！","？"}) |mark| if(std.mem.endsWith(u8,text,mark)) return true;
    return false;
}
'''
open(p,'w').write(s)
p='src/decode/Transcriber.zig';s=open(p).read()
i=s.index('        // Split Whisper');j=s.index('        // Partition DTW',i);ranges=s[i:j];s=s[:i]+s[j:];i=s.index('        // Optional exact');s=s[:i]+ranges+s[i:]
s=s.replace('                decoded.token_probs,\n','                decoded.token_probs,\n                sub_ranges,\n')
i=s.index('                const is_last =');j=s.index('                const count =',i);s=s[:i]+'''                const w_start=word_cursor;
                while(word_cursor<chunk_words.len and chunk_words[word_cursor].segment_index==sr_idx) word_cursor+=1;
'''+s[j:]
s=s.replace('    token_probs: []const f32,\n','    token_probs: []const f32,\n    ranges:[]const SubSegmentRange,\n')
s=s.replace('allocator.alloc(usize, n_toks);','allocator.alloc(usize, n_toks+1);')
s=s.replace('n_toks + prefix.len <= h.n_text_ctx','n_toks + prefix.len + 1 <= h.n_text_ctx').replace('allocator.alloc(u32, n_toks + prefix.len);','allocator.alloc(u32, n_toks + prefix.len+1);').replace('@memcpy(seq[prefix.len..], text_toks.items);','@memcpy(seq[prefix.len..][0..n_toks], text_toks.items);\n        seq[seq.len-1]=sp.eot;')
s=s.replace('skipping the full prompt.', 'starting at the no-timestamp query.').replace('n_align_heads, n_toks, enc_frames, seq.len, prefix.len,','n_align_heads, n_toks+1, enc_frames, seq.len, prefix.len-1,')
i=s.index('    return align_mod.groupTokensIntoWords');j=s.index('\n}',i)
s=s[:i]+'''    var result:std.ArrayList(align_mod.WordTiming)=.empty;
    errdefer {
        for(result.items) |w| w.deinit(allocator);
        result.deinit(allocator);
    }
    var index:usize=0;
    for(ranges,0..) |sr,ri| {
        const start=index;
        for(tokens[sr.tok_start..sr.tok_end]) |tid| {if(tid<sp.eot) index+=1; }
        if(index==start) continue;
        const words=try align_mod.groupTokensIntoWords(allocator,&model.tokenizer,text_toks.items[start..index],text_probs.items[start..index],tok_starts[start..index],tok_ends[start..index],start_ms,end_ms,if(task==.translate) "en" else language);
        defer allocator.free(words);
        errdefer for(words) |w| w.deinit(allocator);
        for(words) |*w| {
            w.segment_index=ri;
            w.start_ms=std.math.clamp(w.start_ms,sr.start_ms,sr.end_ms);
            w.end_ms=std.math.clamp(w.end_ms,w.start_ms,sr.end_ms);
        }
        try result.appendSlice(allocator,words);
    }
    return result.toOwnedSlice(allocator);'''+s[j:]
s=s.replace('                .avg_logprob = decoded.avg_logprob,','                .avg_logprob = segmentScore(decoded.token_probs[sr.tok_start..sr.tok_end]),').replace('                .compression_ratio = decoded.compression_ratio,','                .compression_ratio = decoder.compressionRatio(allocator,sub_trim),')
s+='''
fn segmentScore(probs:[]const f32) f32 {
    var total:f64=0;
    for(probs) |v| total+=@log(@max(v,std.math.floatMin(f32)));
    return @floatCast(total/@as(f64,@floatFromInt(@max(1,probs.len))));
}
'''
open(p,'w').write(s)
