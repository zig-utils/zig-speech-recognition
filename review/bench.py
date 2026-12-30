p='bench/main.zig'
s=open(p).read()
i=s.index('fn benchVocab()')
j=s.index('fn benchMatvecQ4_0',i)
s=s[:i]+'''fn projectVocab(threads:usize,start:usize,end:usize)void{
    const matrix = speech.tensor.Tensor.WeightMatrix{ .rows = vocab, .cols = 384, .qtype = .q8_0, .bytes = std.mem.sliceAsBytes(q8), .owned = false };
    speech.tensor.gemm.linearForwardEx(1,&matrix,&inputs[0],null,&vocab_logits,start,end,null,threads);
    g_sink+=vocab_logits[end-1];
}
fn benchVocab() void {
    projectVocab(4,0,vocab);
}

// Compare all scheduled rows to a single-thread projection. Sentinel
// rows detect writes beyond a pruned interval. Exclude setup from timing.
fn profileVocab(io:std.Io)!void{
    const reference=try g_alloc.alloc(f32,vocab);
    defer g_alloc.free(reference);
    for([_][2]usize{.{0,vocab},.{0,50257},.{50364,vocab}})|range|{
        const start=range[0];
        const end=range[1];
        @memset(&vocab_logits,-123456);
        projectVocab(1,start,end);
        @memcpy(reference,&vocab_logits);
        var checksum:f64=0;
        for(reference[start..end])|v|{
            if(!std.math.isFinite(v) or v==-123456)return error.IncompleteProjection;
            checksum+=v;
        }
        for(1..9)|threads|{
            @memset(&vocab_logits,-123456);
            projectVocab(threads,start,end);
            if(!std.mem.eql(f32,reference,&vocab_logits))return error.ProjectionMismatch;
            if(!std.mem.allEqual(f32,vocab_logits[0..start],-123456) or !std.mem.allEqual(f32,vocab_logits[end..],-123456))return error.PruningMismatch;
            var samples:[21]u64=undefined;
            for(&samples)|*elapsed|{
                const t=std.Io.Clock.awake.now(io).nanoseconds;
                projectVocab(threads,start,end);
                elapsed.*=@intCast(std.Io.Clock.awake.now(io).nanoseconds-t);
            }
            std.mem.sort(u64,&samples,{},std.sort.asc(u64));
            std.debug.print("vocab rows={d}..{d} threads={d} checksum={d:.6} p50_ns={d} p95_ns={d}\\n",.{start,end,threads,checksum,samples[10],samples[19]});
        }
    }
}
'''+s[j:]
s=s.replace('workers=4 (GELU, attention, Mel) or 1 (dot kernels)','workers=1..8 (vocabulary), 4 (GELU, attention, Mel), 1 (dot kernels)').replace('    var suite =','    try profileVocab(init.io);\n    var suite =')
open(p,'w').write(s)
