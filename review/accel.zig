const std=@import("std");
const s=@import("speech");
const T=s.tensor.Tensor;
pub fn main(init:std.process.Init)!void{
    const a=std.heap.page_allocator;
    const m=64;
    const n=1024;
    const k=1024;
    var w=try T.WeightMatrix.initEmpty(a,n,k,.f16);
    defer w.deinit(a);
    const weights=w.mutableBytes();
    for(0..n*k)|i|std.mem.writeInt(u16,weights[i*2..][0..2],0x3c00,.little);
    const x=try a.alloc(f32,m*k);
    defer a.free(x);
    @memset(x,0.125);
    const y=try a.alloc(f32,m*n);
    defer a.free(y);
    const times=30;
    for([_]bool{false,true})|cache|{
        if(cache) w.pack=try T.Packed.create(a,w.qtype,n,k);
        s.tensor.gemm.linearForwardEx(m,&w,x,null,y,0,n,null,4);
        const t=std.Io.Clock.awake.now(init.io).nanoseconds;
        for(0..times)|_|s.tensor.gemm.linearForwardEx(m,&w,x,null,y,0,n,null,4);
        const elapsed=std.Io.Clock.awake.now(init.io).nanoseconds-t;
        for(y)|v|if(v!=128)return error.Incorrect;
        std.debug.print("pack={} us per pass={}\n",.{cache,@divTrunc(elapsed,1000*times)});
    }
}
