p='src/decode/diarize.zig'
s=open(p).read().replace('/// Assign speaker cluster IDs','''pub const unknown_speaker=std.math.maxInt(u32);

/// Unvoiced spans receive unknown_speaker. Only evidence can claim a cluster.
/// Assign speaker cluster IDs''').replace('''    if (n == 1) {
        labels[0] = 0;
        return labels;
    }
''','')
s=s.replace('    try cluster(allocator, embeds, labels, opts);','''    const positions=try allocator.alloc(usize,n);
    defer allocator.free(positions);
    var count:usize=0;
    for(embeds,0..)|*embedding,i|{
        if(!(cosineSim(embedding,embedding)>0))continue;
        positions[count]=i;
        embeds[count]=embedding.*;
        count+=1;
    }
    @memset(labels,unknown_speaker);
    if(count==0)return labels;
    const valid=try allocator.alloc(u32,count);
    defer allocator.free(valid);
    try cluster(allocator,embeds[0..count],valid,opts);
    for(positions[0..count],valid)|i,id|labels[i]=id;''')
s+='''
test "diarization reserves no speaker for silence or short fillers" {
    const a=std.testing.allocator;
    const pcm:[16000]f32=@splat(0);
    const ids=try diarizeSegments(a,&pcm,&.{.{.start_ms=0,.end_ms=10},.{.start_ms=10,.end_ms=1000}},.{.num_speakers=2});
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32,&.{unknown_speaker,unknown_speaker},ids);
}
'''
open(p,'w').write(s)
p='src/decode/Transcriber.zig'
s=open(p).read().replace('if (opts.word_timestamps and decoded.tokens.len > 0)', 'if ((opts.word_timestamps or opts.diarize) and decoded.tokens.len > 0)')
i=s.index('    // Do not publish a sensitive')
j=s.index('    if (redactor != null or opts.diarize)',i)
s=s[:i]+'''    if (opts.diarize and segments.items.len > 0) {
        const tdia0 = monotonicNs();
        var diarize_opts = opts.diarize_opts;
        diarize_opts.n_threads = opts.n_threads;
        try splitTurns(allocator,pcm_16k,&segments,diarize_opts,opts.word_timestamps);
        t_diar_ns += monotonicNs() -| tdia0;
    }
    // Redaction must see adjacent speaker turns before any callback.
    if(redactor)|*r|try r.redactSegments(allocator,segments.items);

'''+s[j:]
i=s.index('pub fn computeChunkWordTimings')
s=s[:i]+'''fn speakerAt(labels:[]const u32,start:u32,end:u32) ?u32 {
    const mid=start+(end-|start)/2;
    const id=labels[@min(mid/500,labels.len-1)];
    return if(id==diarize_mod.unknown_speaker)null else id;
}

// Use 750 ms of acoustic evidence every 500 ms. Preserve the exact
// original text between turns, including punctuation and BPE separators.
fn splitTurns(a:std.mem.Allocator,pcm:[]const f32,segments:*std.ArrayList(Segment),opts:diarize_mod.DiarizeOptions,keep_words:bool) !void{
    const count=@max(1,(pcm.len+7999)/8000);
    const spans=try a.alloc(diarize_mod.SegmentSpan,count);
    defer a.free(spans);
    for(spans,0..)|*span,i|{
        span.*=.{.start_ms=@intCast(i*500-|125),.end_ms=@intCast(@min(pcm.len/16,i*500+625))};
    }
    const labels=try diarize_mod.diarizeSegments(a,pcm,spans,opts);
    defer a.free(labels);
    var output:std.ArrayList(Segment)=.empty;
    errdefer{
        for(output.items)|seg|seg.deinit(a);
        output.deinit(a);
    }
    for(segments.items)|seg|{
        const words=seg.words;
        const offsets=try a.alloc(usize,words.len+1);
        defer a.free(offsets);
        var pos:usize=0;
        for(words,0..)|w,i|{
            while(pos<seg.text.len and std.ascii.isWhitespace(seg.text[pos]))pos+=1;
            offsets[i]=pos;
            if(!std.mem.startsWith(u8,seg.text[pos..],w.text))return error.WordAlignmentMismatch;
            pos+=w.text.len;
        }
        offsets[words.len]=seg.text.len;
        var first:usize=0;
        var start=seg.start_ms;
        while(true){
            var next=first;
            var speaker=speakerAt(labels,seg.start_ms,seg.end_ms);
            if(words.len!=0){
                speaker=speakerAt(labels,words[first].start_ms,words[first].end_ms);
                next+=1;
                while(next<words.len and speakerAt(labels,words[next].start_ms,words[next].end_ms)==speaker)next+=1;
            }
            var part=seg;
            part.id=@intCast(output.items.len);
            part.speaker=speaker;
            part.start_ms=start;
            part.end_ms=if(next==words.len)seg.end_ms else std.math.clamp(words[next].start_ms,start,seg.end_ms);
            part.text=try a.dupe(u8,std.mem.trim(u8,seg.text[if(first==0)0 else offsets[first]..offsets[next]]," "));
            errdefer a.free(part.text);
            part.words=&.{};
            if(keep_words and words.len!=0){
                part.words=try a.dupe(align_mod.WordTiming,words[first..next]);
                for(part.words,words[first..next])|*w,*old|{
                    w.segment_index=part.id;
                    old.text=&.{};
                }
            }
            errdefer {
                for(part.words)|w|w.deinit(a);
                a.free(part.words);
            }
            try output.append(a,part);
            if(next==words.len)break;
            first=next;
            start=part.end_ms;
        }
    }
    for(segments.items)|seg|seg.deinit(a);
    segments.deinit(a);
    segments.*=output;
}

'''+s[i:]
s+='''
test "one untimestamped segment can contain three acoustic turns A B A" {
    const a=std.testing.allocator;
    const pcm=try a.alloc(f32,48000);
    defer a.free(pcm);
    for(pcm,0..)|*x,i|{
        const t=@as(f32,@floatFromInt(i))/16000;
        x.*=if(i/16000==1)0.4*@sin(2*std.math.pi*650*t)+0.25*@sin(2*std.math.pi*1950*t) else 0.4*@sin(2*std.math.pi*130*t)+0.2*@sin(2*std.math.pi*260*t);
    }
    var list:std.ArrayList(Segment)=.empty;
    defer { for(list.items)|seg|seg.deinit(a); list.deinit(a); }
    const words=try a.alloc(align_mod.WordTiming,3);
    for(words,[_][]const u8{"hi","there","again"},0..)|*w,text,i|w.*=.{.text=try a.dupe(u8,text),.start_ms=@intCast(i*1000+100),.end_ms=@intCast(i*1000+500),.probability=1};
    try list.append(a,.{.id=0,.start_ms=0,.end_ms=3000,.text=try a.dupe(u8,"hi there again"),.words=words});
    try splitTurns(a,pcm,&list,.{.num_speakers=2},false);
    try std.testing.expectEqual(3,list.items.len);
    try std.testing.expectEqual(list.items[0].speaker,list.items[2].speaker);
    try std.testing.expect(list.items[0].speaker!=list.items[1].speaker);
    try std.testing.expectEqualStrings("there",list.items[1].text);
    try std.testing.expectEqual(0,list.items[1].words.len);
}
'''
open(p,'w').write(s)
