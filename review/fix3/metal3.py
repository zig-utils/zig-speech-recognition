from pathlib import Path
p=Path('src/tensor/metal.zig')
s=p.read_text()
s=s.replace('const Impl = if (enabled) struct {','''pub const Projection=struct{
    storage:?*Storage=null,
    qtype:quant.QuantType,
    n:usize,
    weights:[]const u8,
    bias:?[]const f32=null,
    y:[]f32,
};
const batch_size=8;

const Impl = if (enabled) struct {''')
s=s.replace('        y: Buffer = .{},\n        weights: Buffer = .{},\n        bias: Buffer = .{},','''        outputs:[batch_size]Output=@splat(.{}),
    };
    const Output=struct{
        y:Buffer=.{},
        weights:Buffer=.{},
        bias:Buffer=.{},''')
i=s.index('    fn dispatchMatmul(');j=s.index('        const use_gemv',i)
s=s[:i]+'''    extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
    extern "c" fn objc_autoreleasePoolPop(token:?*anyopaque) void;

    fn encode(enc:id,out:*Output,x_buf:id,m:usize,k:usize,p:Projection) bool {
        const n=p.n;
        const qtype=p.qtype;
        const bias=p.bias;
'''+s[j:]
i=s.index('        const lane =',i);j=s.index('        sendSetPso(',i)
s=s[:i]+'''        const y_buf=ensureScratchLocked(&out.y.buf,&out.y.cap,p.y.len*4) orelse return false;
        const w_buf=(if(p.storage)|st|frozenBuffer(st,p.weights) else out.weights.upload(p.weights)) orelse return false;
        const b_buf=if(bias)|b|out.bias.upload(std.mem.sliceAsBytes(b)) orelse return false else dummy_bias_buf;
'''+s[j:]
i=s.index('        send1Void(enc, sel_registerName("endEncoding"));',i)
s=s[:i]+'''        return true;
    }

    fn dispatch(m:usize,k:usize,x:[]const f32,targets:[]const Projection) bool {
        const pool=objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        if(!ensureInit())return false;
        const lane=&lanes[next_lane.fetchAdd(1,.monotonic)%lanes.len];
        const io=std.Io.Threaded.global_single_threaded.io();
        lane.lock.lockUncancelable(io);
        defer lane.lock.unlock(io);
        const x_buf=lane.x.upload(std.mem.sliceAsBytes(x)) orelse return false;
        const cmd=send0(queue,sel_registerName("commandBuffer")) orelse return false;
        const enc=send0(cmd,sel_registerName("computeCommandEncoder")) orelse return false;
        for(targets,0..) |p,index|{
            if(!encode(enc,&lane.outputs[index],x_buf,m,k,p)){
                send1Void(enc,sel_registerName("endEncoding"));
                return false;
            }
        }
'''+s[i:]
i=s.index('        const contents = send0(y_buf',i);j=s.index('};\n\npub fn hasDevice',i)
s=s[:i]+'''        for(targets,0..)|p,index|{
            const contents=send0(lane.outputs[index].y.buf,sel_registerName("contents")) orelse return false;
            const src:[*]const f32=@ptrCast(@alignCast(contents));
            @memcpy(p.y,src[0..p.y.len]);
        }
        return true;
    }
} else struct {
    fn ensureInit() bool {return false;}
'''+s[j:]
s=s.replace('    return Impl.dispatchMatmul(storage, qtype, m, n, k, x, w_bytes, bias, y);','''    return Impl.dispatch(m,k,x,&.{.{.storage=storage,.qtype=qtype,.n=n,.weights=w_bytes,.bias=bias,.y=y}});
}

/// Projections sharing activations have independent weight, bias and output
/// bindings. A bounded group uploads X once and waits on one command buffer.
pub fn project(m:usize,k:usize,x:[]const f32,targets:[]const Projection) bool {
    if(comptime !enabled)return false;
    if(x.len<m*k or targets.len==0)return false;
    for(targets) |p|{
        if(!eligible(p.qtype,m,p.n,k) or p.y.len!=m*p.n)return false;
        if(p.bias)|bias|if(bias.len<p.n)return false;
    }
    var rest=targets;
    while(rest.len!=0){
        const len=@min(rest.len,batch_size);
        if(!Impl.dispatch(m,k,x[0..m*k],rest[0..len]))return false;
        rest=rest[len..];
    }
    return true;''')
p.write_text(s)
p=Path('src/tensor/gemm.zig')
s=p.read_text().replace('    var all_quant_same = true;','''    if(comptime metal.enabled){
        var group:[64]metal.Projection=undefined;
        if(targets.len<=group.len){
            for(targets,0..)|t,i|{
                if(t.w.cols!=k)break;
                group[i]=.{.storage=t.w.gpu,.n=t.w.rows,.qtype=t.w.qtype,.weights=t.w.bytes,.bias=t.bias,.y=t.y};
            }else if(metal.project(m,k,x,group[0..targets.len]))return;
        }
    }
    var all_quant_same = true;''',1)
i=s.index('        std.debug.print("Metal F32 parity')
s=s[:i]+'''        var second:[m*n]f32=undefined;
        const bias:[n]f32=@splat(0.25);
        const projections=[_]metal.Projection{
            .{.qtype=.f32,.n=n,.weights=std.mem.sliceAsBytes(&b),.y=&out},
            .{.qtype=.f32,.n=n,.weights=std.mem.sliceAsBytes(&b),.bias=&bias,.y=&second},
        };
        @memset(&out,0);
        try std.testing.expect(metal.project(m,k,&a,&projections));
        for(out,second,ref)|first,biased,want|{
            try std.testing.expectApproxEqAbs(want,first,1e-5);
            try std.testing.expectApproxEqAbs(want+0.25,biased,1e-5);
        }
'''+s[i:]
p.write_text(s)
