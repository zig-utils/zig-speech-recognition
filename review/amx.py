p='src/tensor/Tensor.zig'
s=open(p).read()
i=s.index('/// Resident linear')
s=s[:i]+'''/// Only immutable checkpoint weights may retain a converted copy. Limit
/// total resident expansion and exclude outsized heads from the cache.
pub const Packed=struct {
    const budget=128*1024*1024;
    var reserved:std.atomic.Value(usize)=.init(0);
    lock:std.Io.Mutex=.init,
    data:[]f32=&.{},

    pub fn create(a:std.mem.Allocator,q:QuantType,rows:usize,cols:usize) !?*Packed {
        if(!@import("build_options").use_accelerate or @import("builtin").os.tag!=.macos or q==.f32 or rows*cols>budget/32)return null;
        const p=try a.create(Packed);
        p.*=.{};
        return p;
    }

    pub fn get(self:*Packed,w:*const WeightMatrix) ?[]const f32{
        const io=std.Io.Threaded.global_single_threaded.io();
        self.lock.lockUncancelable(io);
        defer self.lock.unlock(io);
        if(self.data.len!=0)return self.data;
        const size=w.rows*w.cols*@sizeOf(f32);
        if(reserved.fetchAdd(size,.monotonic)>budget-size){
            _=reserved.fetchSub(size,.monotonic);
            return null;
        }
        self.data=w.toF32Alloc(std.heap.smp_allocator) catch {
            _=reserved.fetchSub(size,.monotonic);
            return null;
        };
        return self.data;
    }

    fn clear(self:*Packed)void{
        if(self.data.len!=0){
            std.heap.smp_allocator.free(self.data);
            _=reserved.fetchSub(self.data.len*@sizeOf(f32),.monotonic);
            self.data=&.{};
        }
    }

    pub fn destroy(self:*Packed,a:std.mem.Allocator)void{
        self.clear();
        a.destroy(self);
    }
};

'''+s[i:]
s=s.replace('    gpu: ?*','    pack:?*Packed=null,\n    gpu: ?*').replace('        if (self.gpu)','        if(self.pack)|p|p.destroy(allocator);\n        if (self.gpu)').replace('        std.debug.assert(self.owned);','        std.debug.assert(self.owned);\n        if(self.pack)|p|p.clear();')
open(p,'w').write(s)
p='src/model/ggml.zig'
s=open(p).read().replace('    const gpu = try', '''    const pack=try @import("../tensor/Tensor.zig").Packed.create(allocator,qtype,rows,cols);
    errdefer if(pack)|p|p.destroy(allocator);
    const gpu = try''').replace('.gpu = gpu,','.gpu = gpu,.pack=pack,')
open(p,'w').write(s)
p='src/tensor/gemm.zig'
s=open(p).read()
i=s.index('const WeightMatrix =')
s=s[:i]+'''// Bounded conversion lanes for transient weights and cache misses. Scratch
// never aliases another request and is released before adapter application.
const ConversionLane=struct{
    var pool:[4]ConversionLane=@splat(.{});
    var next:std.atomic.Value(usize)=.init(0);
    lock:std.Io.Mutex=.init,
    data:[256*1024]f32=undefined,
};

'''+s[i:]
s=s.replace('''            const tile_n: usize = @min(n, 256);
            if (std.heap.smp_allocator.alloc(f32, tile_n * k)) |w_tile| {
                defer std.heap.smp_allocator.free(w_tile);''','''            if(w.pack)|p|if(p.get(w))|wf|{
                sgemm(false,true,m,n,k,1,x,k,wf,k,0,y,n);
                addBiasSimd(m,n,bias,y);
                applyLoraResidual(m,w,x,y);
                return;
            };
            const lane=&ConversionLane.pool[ConversionLane.next.fetchAdd(1,.monotonic)%ConversionLane.pool.len];
            const tile_n=@min(n,256,lane.data.len/k);
            if(tile_n>0){
                {
                const io=std.Io.Threaded.global_single_threaded.io();
                lane.lock.lockUncancelable(io);
                defer lane.lock.unlock(io);
                const w_tile=lane.data[0..tile_n*k];''')
i=s.index('                addBiasSimd(m, n, bias, y);',s.index('const w_tile=lane'))
s=s[:i]+'                }\n'+s[i:].replace('            } else |_| {}','            }',1)
s+='''
test "Accelerate packing reuses an immutable matrix and invalidates on edit" {
    if(!build_options.use_accelerate or builtin.os.tag!=.macos)return error.SkipZigTest;
    const a=std.testing.allocator;
    var w=try WeightMatrix.initEmpty(a,128,64,.f16);
    defer w.deinit(a);
    w.pack=try tensor_mod.Packed.create(a,.f16,w.rows,w.cols);
    const first=w.pack.?.get(&w).?;
    try std.testing.expect(first.ptr==w.pack.?.get(&w).?.ptr);
    std.mem.writeInt(u16,w.mutableBytes()[0..2],0x3c00,.little);
    try std.testing.expectEqual(@as(f32,1),w.pack.?.get(&w).?[0]);
}
'''
open(p,'w').write(s)
