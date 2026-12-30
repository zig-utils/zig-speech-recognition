from pathlib import Path
p=Path("src/audio/ingest.zig")
s=p.read_text()
s=s.replace('    errdefer allocator.free(dst.output);\n    defer dst.stream.deinit(allocator);','    defer dst.deinit();').replace('    errdefer a.free(dst.output);\n    defer dst.stream.deinit(a);','    defer dst.deinit();').replace('    defer dst.stream.deinit(a);\n    defer a.free(dst.output);','    defer dst.deinit();').replace('    const actual = try dst.finish(a, .{ .remove_dc = false });','    const actual = try dst.finish(.{ .remove_dc = false });\n    defer actual.deinit(a);')
s=s.replace('dst.write(allocator, ','dst.write(').replace('dst.write(a, ','dst.write(').replace('dst.finish(allocator, opts)','dst.finish(opts)').replace('dst.finish(a, opts)','dst.finish(opts)')
i=s.index('    stream: PcmStream,')
j=s.index('        var start: usize = 0;',i)
s=s[:i]+'''    allocator: std.mem.Allocator,
    stream: PcmStream = .{},
    output: std.ArrayList(f32) = .empty,
    expected: ?usize = null,

    fn init(a: std.mem.Allocator, count: u64, rate: u32, channels: u8) !Sink {
        if (count == 0 or rate == 0 or channels == 0) return error.InvalidAudio;
        const len = (@as(u128, count) * TARGET_SAMPLE_RATE + rate - 1) / rate;
        if (len > max_audio_bytes) return error.InvalidAudio;
        var self = Sink{ .allocator = a, .expected = @intCast(len) };
        errdefer self.deinit();
        try self.stream.configure(a,rate,channels);
        try self.output.ensureTotalCapacityPrecise(a,@intCast(len));
        return self;
    }

    fn deinit(self: *Sink) void {
        self.stream.deinit(self.allocator);
        self.output.deinit(self.allocator);
    }

    fn drain(self: *Sink, final:bool) !void {
        const n = self.stream.available(final);
        if (n > (self.expected orelse max_audio_bytes) - self.output.items.len) return error.InvalidAudio;
        const out = try self.output.addManyAsSlice(self.allocator,n);
        self.stream.render(out);
    }

    fn write(self: *Sink, frame: *const audio.AudioFrame) !void {
        const a=self.allocator;
'''+s[j:]
i=s.index('            if (self.stream.filter == null)')
j=s.index('/// Bulk 8-wide',i)
s=s[:i]+'''            try self.drain(false);
            start += n;
        }
    }

    fn finish(self: *Sink, opts: PreprocessOptions) !MonoAudio16k {
        try self.drain(true);
        if (self.output.items.len == 0 or (self.expected != null and self.output.items.len != self.expected.?)) return error.InvalidAudio;
        try validateSamples(self.output.items);
        applyPreprocess(self.output.items, opts);
        return .{ .samples = try self.output.toOwnedSlice(self.allocator), .original_sample_rate = self.stream.rate, .original_channels = self.stream.channels };
    }
};

'''+s[j:]
i=s.index('    pub fn push(self: *PcmStream')
j=s.index('        if (rate == 0',i)
k=s.index('        // Whole mono',j)
s=s[:i]+'''    fn configure(self: *PcmStream, a: std.mem.Allocator, rate: u32, channels: u8) !void {
'''+s[j:k]+'''    }

'''+s[i:j]+'''        try self.configure(a,rate,channels);
'''+s[k:]
i=s.index('        const f = self.filter orelse return self.frames.toOwnedSlice(a);')
j=s.index('        for (out) |*v|',i)
s=s[:i]+'''        if (self.filter == null) return self.frames.toOwnedSlice(a);
        const out = try a.alloc(f32,self.available(final));
        self.render(out);
        return out;
    }

    fn available(self: *const PcmStream, final: bool) usize {
        const f=self.filter orelse return self.frames.items.len;
        const end = if (final) self.frames.items.len else self.frames.items.len -| f.effective_half_taps;
        const distance = (end * TARGET_SAMPLE_RATE) -| self.phase;
        return (distance + self.rate - 1) / self.rate;
    }

    fn render(self: *PcmStream, out: []f32) void {
        const f=self.filter orelse {
            @memcpy(out,self.frames.items);
            self.frames.clearRetainingCapacity();
            return;
        };
        const half=f.effective_half_taps;
        const table=f.sinc_table.?;
        const scale: usize = TARGET_SAMPLE_RATE;
'''+s[j:]
s=s.replace('        self.phase -= drop * scale;\n        return out;', '        self.phase -= drop * scale;')
i=s.index('    if (channels == 1) {',s.index('pub fn fromPcmF32'))
j=s.index('    var out: []f32 = undefined;',i)
k=s.index('pub fn validateSamples',j)
s=s[:i]+'''    downmixF32(mono,pcm,channels);

'''+s[j:k]+'''fn downmixF32(mono: []f32,pcm:[]const f32,channels:u8) void {
    const n_frames=mono.len;
'''+s[i:j].rstrip()+'''
}

'''+s[k:]
p.write_text(s)
