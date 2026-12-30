p='src/train/Trainer.zig'
s=open(p).read()
i=s.index('const AdamState =')
s=s[:i]+'''const Partition=struct{
    peak:f64=-math.inf(f64),
    sum:f64=0,
    target:f64=0,
};

// Accumulate both the partition function and its derivative with the
// same running maximum. Each vocabulary row is unpacked only once.
fn tiledLoss(head:*const tensor_mod.WeightMatrix,x:[]const f32,targets:[]const u32,gradient:[]f32,weights:[]f32,scores:[]f32,stats:[]Partition) f32 {
    const quant=@import("../tensor/quant.zig");
    const d=head.cols;
    const tile=weights.len/d;
    const n=targets.len;
    @memset(stats[0..n],.{});
    @memset(gradient,0);
    var start:usize=0;
    while(start<head.rows):(start+=tile){
        const rows=@min(tile,head.rows-start);
        for(0..rows)|r|quant.dequantizeRow(head.qtype,head.rowSlice(start+r),weights[r*d..][0..d]);
        gemm.sgemm(false,true,n,rows,d,1,x,d,weights,d,0,scores,rows);
        for(targets,stats[0..n],0..) |id,*stat,t|{
            const row=scores[t*rows..][0..rows];
            const peak=@max(stat.peak,std.mem.max(f32,row));
            const scale=@exp(stat.peak-peak);
            stat.sum*=scale;
            for(gradient[t*d..][0..d])|*g|g.**=@floatCast(scale);
            stat.peak=peak;
            if(id>=start and id<start+rows)stat.target=row[id-start];
            for(row)|*v|{
                const e=@exp(@as(f64,v.*)-peak);
                stat.sum+=e;
                v.*=@floatCast(e);
            }
        }
        gemm.sgemm(false,false,n,d,rows,1,scores,rows,weights,d,1,gradient,d);
    }
    var loss:f64=0;
    const count:f64=@floatFromInt(n);
    for(targets,stats[0..n],0..)|id,stat,t|{
        loss+=@log(stat.sum)+(stat.peak-stat.target);
        quant.dequantizeRow(head.qtype,head.rowSlice(id),weights[0..d]);
        for(gradient[t*d..][0..d],weights[0..d])|*g,target|g.*=@floatCast((@as(f64,g.*)/stat.sum-target)/count);
    }
    return @floatCast(loss/count);
}

'''+s[i:]
i=s.index('    // Dequantize tied')
j=s.index('    var prng',i)
s=s[:i]+s[j:]
i=s.index('    const logits_buf =')
j=s.index('    const d_hidden_buf',i)
s=s[:i]+'''    const tile=@min(n_vocab,512);
    const weights=try allocator.alloc(f32,tile*d_model);
    defer allocator.free(weights);
    const scores=try allocator.alloc(f32,tile*max_seq_len);
    defer allocator.free(scores);
    const partitions=try allocator.alloc(Partition,max_seq_len);
    defer allocator.free(partitions);
'''+s[j:]
i=s.index('            const logits = logits_buf')
j=s.index('            backwardTail',i)
s=s[:i]+'''            try engine.decodeTokensWithWorkspace(allocator,&dec_ws,model,in_toks,&cross_kv,&self_kv,&.{},false,null,opts.n_threads);
            const d_hidden=d_hidden_buf[0..seq_len*d_model];
            const off=samp.loss_start_idx*d_model;
            @memset(d_hidden[0..off],0);
            const norm=dec_ws.norm[0..d_hidden.len-off];
            ops.layerNorm(dec_ws.x[off..d_hidden.len],model.d_ln_w,model.d_ln_b,norm,seq_len-samp.loss_start_idx,d_model,1e-5);
            const loss=tiledLoss(&model.d_te,norm,tgt_toks[samp.loss_start_idx..],d_hidden[off..],weights,scores,partitions);
            epoch_loss += loss;
            weighted += @as(f64, loss) * @as(f64, @floatFromInt(seq_len - samp.loss_start_idx));

'''+s[j:]
s+='''
test "tiled vocabulary with changing peak matches dense loss and hidden gradient" {
    const a=std.testing.allocator;
    var w:[37*8]f32=undefined;
    for(&w,0..)|*v,i|v.*=@as(f32,@floatFromInt(i))/64;
    var head=try tensor_mod.WeightMatrix.fromF32(a,37,8,&w);
    defer head.deinit(a);
    var scores:[2*37]f32=undefined;
    var grads:[2*37]f32=undefined;
    var ref:[16]f32=undefined;
    const x=[_]f32{1}**8 ++ [_]f32{-1}**8;
    const ids=[_]u32{3,36};
    gemm.sgemm(false,true,2,37,8,1,&x,8,&w,8,0,&scores,37);
    const loss=crossEntropyLossAndGrad(&scores,&ids,0,37,&grads);
    gemm.sgemm(false,false,2,8,37,1,&grads,37,&w,8,0,&ref,8);
    var scratch:[5*8]f32=undefined;
    var stats:[2]Partition=undefined;
    var grad:[16]f32=undefined;
    const actual=tiledLoss(&head,&x,&ids,&grad,&scratch,&scores,&stats);
    try std.testing.expectApproxEqAbs(loss,actual,1e-5);
    for(grad,ref)|g,v|try std.testing.expectApproxEqAbs(v,g,1e-5);
}
'''
open(p,'w').write(s)
