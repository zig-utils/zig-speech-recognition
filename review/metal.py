p='src/tensor/metal.zig'; s=open(p).read().replace('persistent GPU weight/bias','model-owned GPU weight')
i=s.index('    // Persistent reusable');j=s.index('    fn ensureScratchLocked',i)
s=s[:i]+'''    // Independent leases let one caller encode while another waits for the GPU.
    const Scratch = struct {
        lock: std.Io.Mutex = .init,
        x: Buffer = .{}, y: Buffer = .{}, weights: Buffer = .{}, bias: Buffer = .{},
    };
    const Buffer = struct {
        buf: id = null,
        cap: usize = 0,
        fn upload(self: *Buffer, bytes: []const u8) id {
            const buf = ensureScratchLocked(&self.buf, &self.cap, bytes.len) orelse return null;
            const dst: [*]u8 = @ptrCast(send0(buf, sel_registerName("contents")) orelse return null);
            @memcpy(dst[0..bytes.len], bytes);
            return buf;
        }
    };
    var lanes: [2]Scratch = @splat(.{});
    var next_lane = std.atomic.Value(usize).init(0);

    fn frozenBuffer(storage: *Storage, bytes: []const u8) id {
        const io = std.Io.Threaded.global_single_threaded.io();
        storage.lock.lockUncancelable(io);
        defer storage.lock.unlock(io);
        if (storage.buf == null) storage.buf = sendNewBufBytes(device, sel_registerName("newBufferWithBytes:length:options:"), bytes.ptr, bytes.len, 0);
        return storage.buf;
    }

'''+s[j:]
s=s.replace('fn dispatchMatmul(\n        qtype:', 'fn dispatchMatmul(\n        storage: ?*Storage,\n        qtype:')
i=s.index('        state_lock.lock',s.index('fn dispatchMatmul'));j=s.index('        const cmd =',i)
s=s[:i]+'''        const lane = &lanes[next_lane.fetchAdd(1,.monotonic) % lanes.len];
        const io = std.Io.Threaded.global_single_threaded.io();
        lane.lock.lockUncancelable(io);
        defer lane.lock.unlock(io);

        const x_buf = lane.x.upload(std.mem.sliceAsBytes(x)) orelse return false;
        const y_buf = ensureScratchLocked(&lane.y.buf,&lane.y.cap,y.len * 4) orelse return false;
        const w_buf = (if (storage) |st| frozenBuffer(st,w_bytes) else lane.weights.upload(w_bytes)) orelse return false;
        const b_buf = if (bias) |b| lane.bias.upload(std.mem.sliceAsBytes(b)) orelse return false else dummy_bias_buf;
        const sel_contents = sel_registerName("contents");

'''+s[j:]
s=s.replace('        const contents = send0(y_buf', '''        const StatusFn = *const fn(id,SEL) callconv(.c) usize;
        const completed = 4; // MTLCommandBufferStatusCompleted
        if (@as(StatusFn,@ptrCast(&objc_msgSend))(cmd,sel_registerName("status")) != completed) return false;
        const contents = send0(y_buf''')
i=s.index('pub fn matmul(');j=s.index('    if (!enabled)',i);sig=s[i:j]
s=s[:i]+'''/// One immutable checkpoint matrix owns one GPU buffer for its lifetime.
/// Arbitrary caller buffers are uploaded afresh into the dispatch lease.
pub const Storage = struct {
    lock: std.Io.Mutex = .init,
    buf: ?*anyopaque = null,

    pub fn create(a: std.mem.Allocator) !?*Storage {
        if (!enabled) return null;
        const storage = try a.create(Storage);
        storage.* = .{};
        return storage;
    }

    pub fn destroy(self: *Storage,a: std.mem.Allocator) void {
        if (comptime enabled) {
            if (self.buf != null) Impl.send1Void(self.buf,Impl.sel_registerName("release"));
        }
        a.destroy(self);
    }
};

'''+sig+'''    return matmulStored(null,qtype,m,n,k,x,w_bytes,bias,y);
}

'''+sig.replace('matmul(', 'matmulStored(\n    storage: ?*Storage,')+'''    if (comptime !enabled) return false;
    if (!eligible(qtype,m,n,k)) return false;
    return Impl.dispatchMatmul(storage,qtype,m,n,k,x,w_bytes,bias,y);
}

pub fn eligible(qtype: quant.QuantType,m:usize,n:usize,k:usize) bool {
'''+s[j:]
s=s.replace('    return Impl.dispatchMatmul(qtype, m, n, k, x, w_bytes, bias, y);','    return switch(qtype){.f32,.f16,.bf16 => true,.q8_0,.q4_0,.q4_1,.q5_0,.q5_1 => k%32==0,.q4_k,.q6_k=>k%256==0,else=>false};')
s+='\n'+open('review/round2/metal.zig').read().split('test ',1)[1].replace('"a reused','test "a reused',1).replace('if (!metal.matmul','if (!matmul').replace('        std.debug.print("\\nweight={d} expected={d} observed={d}\\n", .{ value, value * 128, y[0] });','')
open(p,'w').write(s)
p='src/tensor/Tensor.zig';s=open(p).read().replace('    lora: ?LoraAdapter = null,','    lora: ?LoraAdapter = null,\n    gpu: ?*@import("metal.zig").Storage = null,').replace('        if (self.owned and self.bytes','        if (self.gpu) |gpu| gpu.destroy(allocator);\n        if (self.owned and self.bytes');open(p,'w').write(s)
p='src/model/ggml.zig';s=open(p).read().replace('    if (borrow and ((@intFromPtr(payload.ptr)', '''    const gpu = try @import("../tensor/metal.zig").Storage.create(allocator);
    errdefer if (gpu) |g| g.destroy(allocator);
    if (borrow and ((@intFromPtr(payload.ptr)''').replace('.bytes = payload,','.gpu = gpu,\n            .bytes = payload,').replace('.bytes = buf,','.gpu = gpu,\n        .bytes = buf,');open(p,'w').write(s)
p='src/tensor/gemm.zig';s=open(p).read().replace('metal.matmul(w.qtype','metal.matmulStored(w.gpu,w.qtype').replace('var all_quant_same = !metal.enabled;', 'var all_quant_same = true;').replace('if (t.w.cols != k or t.w.qtype == .f32)', '''if (metal.eligible(t.w.qtype,m,t.w.rows,t.w.cols)) all_quant_same = false;
        if (comptime build_options.use_accelerate and builtin.os.tag == .macos) {
            if (m >= 32 and m*t.w.rows*t.w.cols >= 262_144) all_quant_same = false;
        }
        if (t.w.cols != k or t.w.qtype == .f32)''').replace('    if (comptime build_options.use_accelerate and builtin.os.tag == .macos) {\n        if (m >= 32) all_quant_same = false;\n    }\n','');open(p,'w').write(s)
