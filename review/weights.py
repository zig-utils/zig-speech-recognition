p='src/model/WhisperModel.zig';s=open(p).read().replace('if (w.rows != rows or','if (cols%w.qtype.blockElements()!=0 or w.rows != rows or').replace('ah.head < 64','ah.head < 64 and ah.head < self.hparams.n_text_head')
i=s.index('    pub fn weightBytes(');j=s.index('\n};',i)
s=s[:i]+'''    pub const WeightStats = struct {
        base_params:u64=0,
        base_bytes:usize=0,
        adapter_params:u64=0,
        adapter_bytes:usize=0,

        fn add(self:*WeightStats,block:anytype) void {
            inline for(@typeInfo(@TypeOf(block.*)).@"struct".field_names) |name| {
                const value=@field(block,name);
                if(@TypeOf(value)==WeightMatrix) {
                    self.base_params+=@as(u64,value.rows)*value.cols;
                    self.base_bytes+=value.bytes.len;
                    if(value.lora) |adapter| {
                        const n=adapter.a.len+adapter.b.len;
                        self.adapter_params+=n;
                        self.adapter_bytes+=n*@sizeOf(f32);
                    }
                } else if(@TypeOf(value)==[]f32 and comptime !std.mem.eql(u8,name,"mel_filters")) {
                    self.base_params+=value.len;
                    self.base_bytes+=value.len*@sizeOf(f32);
                }
            }
        }
    };

    pub fn weightStats(self:*const WhisperModel) WeightStats {
        var stats:WeightStats=.{};
        stats.add(self);
        for(self.e_layers) |*l| stats.add(l);
        for(self.d_layers) |*l| stats.add(l);
        return stats;
    }

    pub fn weightBytes(self: *const WhisperModel) usize {
        const stats=self.weightStats();
        return stats.base_bytes+stats.adapter_bytes;
    }

    pub fn paramCount(self: *const WhisperModel) u64 {
        const stats=self.weightStats();
        return stats.base_params+stats.adapter_params;
    }
'''+s[j:];s+='''
test "reject padded K blocks and mask heads outside the configured width" {
    const a=std.testing.allocator;
    var w=try WeightMatrix.initEmpty(a,1,384,.q4_k);
    defer w.deinit(a);
    try std.testing.expectError(error.InvalidModel,WhisperModel.checkMatrix(w,1,384));
    var m:WhisperModel=undefined;
    m.hparams=.{.n_text_head=2};
    var heads=[_]AlignmentHead{.{.layer=0,.head=1},.{.layer=0,.head=2}};
    m.alignment_heads=&heads;
    try std.testing.expectEqual(@as(u64,2),m.alignmentHeadMask(0));
}
''';open(p,'w').write(s)
p='src/model/ggml.zig';s=open(p).read().replace('    const req_align: usize = switch (qtype) {','    if(cols%qtype.blockElements()!=0) return error.InvalidModel;\n    const req_align: usize = switch (qtype) {')
i=s.index('/// Quantize bounded');s=s[:i]+'''/// A standalone export must include the effective LoRA delta. Fold it into
/// one dequantized row at a time, before any requested output quantization.
fn effectiveRow(w:*const WeightMatrix,row:usize,dst:[]f32) void {
    quant.dequantizeRow(w.qtype,w.rowSlice(row),dst);
    if(w.lora) |l| {
        for(0..l.rank) |r| {
            const scale=l.scale*l.b[row*l.rank+r];
            for(dst,l.a[r*w.cols..][0..w.cols]) |*v,delta| v.*=@mulAdd(f32,scale,delta,v.*);
        }
    }
}

'''+s[i:]
s=s.replace('    if (use_q == w.qtype) {','    if(w.cols%w.qtype.blockElements()!=0 or w.cols%use_q.blockElements()!=0) return error.InvalidModel;\n    if (use_q == w.qtype and w.lora==null) {').replace('quant.dequantizeRow(c.w.qtype, c.w.rowSlice(c.first + r), row_f32);','effectiveRow(c.w,c.first+r,row_f32);').replace('quant.dequantizeRow(w.qtype, w.rowSlice(r), row_f32);','effectiveRow(w,r,row_f32);')
i=s.index('    const blob = try saveToBytes(a, &synth, .q8_0);')
s=s[:i]+'''    const original=synth.weightStats();
    try std.testing.expectEqual(original.base_params*4,original.base_bytes);
    const w=&synth.d_layers[0].attn_q_w;
    w.lora=try tensor_mod.LoraAdapter.init(a,32,32,1,1);
    @memset(w.lora.?.a,0.5);
    @memset(w.lora.?.b,0.25);
    try std.testing.expectEqual(64,synth.weightStats().adapter_params);
    const merged=try saveToBytes(a,&synth,.f32);
    defer a.free(merged);
    var loaded=try loadFromBytes(a,merged);
    defer loaded.deinit(a);
    var base:[32]f32=undefined;
    var result:[32]f32=undefined;
    quant.dequantizeRow(.f32,w.rowSlice(0),&base);
    quant.dequantizeRow(.f32,loaded.d_layers[0].attn_q_w.rowSlice(0),&result);
    for(base,result) |x,y| try std.testing.expectApproxEqAbs(x+0.125,y,1e-6);

'''+s[i:];open(p,'w').write(s)
