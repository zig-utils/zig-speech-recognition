from pathlib import Path

p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('pub const StageTimings = struct {','''pub const StageTimings = struct {
    wall_ms:f64=0,
    input_ms:f64=0,
    publish_ms:f64=0,
    queue_ms:f64=0,
    inference_ms:f64=0,''')
s=s.replace('    t0_ns: u64,','''    t0_ns: u64,
    t_active_ns:u64=0,
    t_region_ns:u64=0,
    t_publish_ns:u64=0,''')
s=s.replace('        try self.push(block);','        try self.pushValidated(block);',1)
s=s.replace('''        const start = monotonicNs();
        const before = self.inferenceNs();
        try self.windows.push(block, self);
        self.t_vad_ns += (monotonicNs() -| start) -| (self.inferenceNs() -| before);''','''        try self.pushValidated(block);
    }

    // Only the checked ingest pipeline calls this entry point.
    fn pushValidated(self:*Session,block:[]const f32) !void {
        try self.check();
        errdefer self.closed=true;
        const start = monotonicNs();
        const before=self.t_region_ns;
        try self.windows.push(block,self);
        const active=monotonicNs()-|start;
        self.t_active_ns+=active;
        self.t_vad_ns+=active-|(self.t_region_ns-|before);''')
s=s.replace('    pub fn region(self: *Session, pcm_16k: []const f32, base: usize) !void {','    pub fn region(self: *Session, pcm_16k: []const f32, base: usize) !void {\n        const entered=monotonicNs();\n        defer self.t_region_ns+=monotonicNs()-|entered;')
s=s.replace('        self.published = try publishSegments(', '        const entered=monotonicNs();\n        defer self.t_publish_ns+=monotonicNs()-|entered;\n        self.published = try publishSegments(')
s=s.replace('''        const before = self.inferenceNs();
        try self.windows.finish(self);
        self.t_vad_ns += (monotonicNs() -| start) -| (self.inferenceNs() -| before);''','''        const before=self.t_region_ns;
        try self.windows.finish(self);
        self.t_vad_ns+=(monotonicNs()-|start)-|(self.t_region_ns-|before);''')
i=s.index('        const elapsed_ns = monotonicNs() -| self.t0_ns;');j=s.index('        const rtf:',i)
s=s[:i]+'''        const now=monotonicNs();
        const elapsed_ns=now-|self.t0_ns;
        const active_ns=self.t_active_ns+(now-|start);
        const other=active_ns-|(self.inferenceNs()+self.t_vad_ns+self.t_publish_ns);
        const elapsed_ms:u32=@intCast(std.math.clamp(elapsed_ns/std.time.ns_per_ms,1,std.math.maxInt(u32)));
'''+s[j:]
s=s.replace('                .vad_ms = @as(f32,','''                .input_ms=@as(f64,@floatFromInt(elapsed_ns-|active_ns))/1e6,
                .wall_ms=@as(f64,@floatFromInt(elapsed_ns))/1e6,
                .publish_ms=@as(f64,@floatFromInt(self.t_publish_ns))/1e6,
                .inference_ms=@as(f64,@floatFromInt(self.inferenceNs()))/1e6,
                .vad_ms = @as(f32,''')
p.write_text(s)
p=Path('src/export/formats.zig')
s=p.read_text().replace(r'\"timings\":{{\"vad_ms\"',r'\"timings\":{{\"wall_ms\":{d:.2},\"input_ms\":{d:.2},\"queue_ms\":{d:.2},\"inference_ms\":{d:.2},\"publish_ms\":{d:.2},\"vad_ms\"').replace('        t.timings.vad_ms,','        t.timings.wall_ms,t.timings.input_ms,t.timings.queue_ms,t.timings.inference_ms,t.timings.publish_ms,\n        t.timings.vad_ms,')
p.write_text(s)
p=Path("src/server.zig")
s=p.read_text().replace('            .req_id = req_id,','            .req_id = req_id,\n            .queued_ns=monotonicNs(),').replace('    req_id: u64,','    req_id: u64,\n    queued_ns:u64,').replace('    state.allocator.destroy(job);\n\n    _ = state.in_flight', '    const wait_ns=monotonicNs()-|job.queued_ns;\n    state.allocator.destroy(job);\n\n    _ = state.in_flight')
s=s.replace('    complete_ok: bool = false,','    complete_ok: bool = false,\n    wait_ns:u64=0,').replace('var live = LiveStream{ .a = state.allocator, .later = later };','var live = LiveStream{ .a = state.allocator, .later = later,.wait_ns=wait_ns };').replace('const transcript = infer(', 'var transcript = infer(').replace('defer transcript.deinit(a);','defer transcript.deinit(a);\n        transcript.timings.queue_ms=@as(f64,@floatFromInt(live.wait_ns))/1e6;')
p.write_text(s)

