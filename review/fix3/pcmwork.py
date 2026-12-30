from pathlib import Path
p=Path("src/audio/ingest.zig")
s=p.read_text().replace('    phase: usize = 0,','''    phase: usize = 0,
    converted:std.ArrayList(f32)=.empty,
    kernels:[]f64=&.{},
    phase_step:usize=1,''').replace('        self.frames.deinit(a);','''        self.frames.deinit(a);
        self.converted.deinit(a);
        a.free(self.kernels);''')
s=s.replace('if (rate != TARGET_SAMPLE_RATE) self.filter = try audio.processing.Resampler.init(a, rate, TARGET_SAMPLE_RATE, 1, .best);','''if(rate!=TARGET_SAMPLE_RATE){
                var filter=try audio.processing.Resampler.init(a, rate, TARGET_SAMPLE_RATE, 1, .best);
                errdefer filter.deinit();
                self.phase_step=std.math.gcd(rate,TARGET_SAMPLE_RATE);
                const phases=TARGET_SAMPLE_RATE/self.phase_step;
                const width=filter.effective_half_taps*2;
                // Keep unusual, relatively prime rates on the direct path.
                if(phases*width<=32768){
                    self.kernels=try a.alloc(f64,phases*width);
                    for(0..phases)|i|{
                        const frac=@as(f64,@floatFromInt(i))/@as(f64,@floatFromInt(phases));
                        for(0..width)|tap| self.kernels[i*width+tap]=coefficient(filter.sinc_table.?,tap+1,frac);
                    }
                }
                self.filter=filter;
            }''')
i=s.index('        try self.configure(a, rate, channels);',s.index('pub const PcmStream'))
j=s.index('    pub fn finish(self: *PcmStream',i)
s=s[:i]+'''        _=try self.pushBorrowed(a,bytes,rate,channels);
        return self.converted.toOwnedSlice(a);
    }

    /// Valid until the next operation. Only incomplete interleaved frames
    /// need copying before conversion, including on odd byte boundaries.
    pub fn pushBorrowed(self:*PcmStream,a:std.mem.Allocator,bytes:[]const u8,rate:u32,channels:u8) ![]const f32 {
        try self.configure(a,rate,channels);
        const stride=@as(usize,channels)*2;
        var rest=bytes;
        if(self.pending.items.len!=0){
            const n=@min(rest.len,stride-self.pending.items.len);
            try self.pending.appendSlice(a,rest[0..n]);
            rest=rest[n..];
            if(self.pending.items.len==stride){
                downmixS16(try self.frames.addManyAsSlice(a,1),self.pending.items,channels);
                self.pending.clearRetainingCapacity();
            }
        }
        const count=rest.len/stride;
        if(count!=0)downmixS16(try self.frames.addManyAsSlice(a,count),rest[0..count*stride],channels);
        try self.pending.appendSlice(a,rest[count*stride..]);
        try self.converted.resize(a,self.available(false));
        self.render(self.converted.items);
        self.compact();
        return self.converted.items;
    }

    fn coefficient(table:[]const f64,offset:usize,frac:f64) f64 {
        const pos=(@as(f64,@floatFromInt(offset))-frac)*256;
        const idx=@min(@as(usize,@intFromFloat(pos)),table.len-2);
        const t=pos-@as(f64,@floatFromInt(idx));
        return table[idx]*(1-t)+table[idx+1]*t;
    }

'''+s[j:]
i=s.index('                const pos =',s.index('    fn render(self: *PcmStream'))
j=s.index('                sum +=',i)
s=s[:i]+'''                const tap=i+half-center;
                const w=if(self.kernels.len>0) self.kernels[phase_base+tap-1] else coefficient(table,tap,frac);
'''+s[j:]
s=s.replace('const center = self.phase / scale;','const center = self.phase / scale;\n            const phase_base=(self.phase%scale)/self.phase_step*(2*half);')
s=s.replace('        const drop = @min(self.frames.items.len, (self.phase / scale) -| half);\n        discard(f32, &self.frames, drop);\n        self.phase -= drop * scale;','''    }

    fn compact(self:*PcmStream) void {
        const f=self.filter orelse return;
        const drop=@min(self.frames.items.len,(self.phase/TARGET_SAMPLE_RATE)-|f.effective_half_taps);
        if(drop==0)return;
        const tail=self.frames.items[drop..];
        std.mem.copyForwards(f32,self.frames.items[0..tail.len],tail);
        self.frames.items.len=tail.len;
        self.phase-=drop*TARGET_SAMPLE_RATE;''')
s=s.replace('const n = self.stream.available(final);','const n = self.stream.available(final);\n        defer self.stream.compact();')
s+='''
test "live conversion reuses storage after warmup and retains only incomplete frames" {
    var pcm:PcmStream=.{};
    defer pcm.deinit(std.testing.allocator);
    const input=[_]u8{0,2,0,4}**960;
    _=try pcm.pushBorrowed(std.testing.allocator,&input,48000,2);
    _=try pcm.pushBorrowed(std.testing.allocator,&input,48000,2);
    for(0..50)|_|{
        const converted=try pcm.pushBorrowed(std.testing.failing_allocator,&input,48000,2);
        try std.testing.expectEqual(320,converted.len);
        try std.testing.expectEqual(0,pcm.pending.items.len);
    }
}
'''
p.write_text(s)
p=Path('src/decode/stream.zig')
p.write_text(p.read_text().replace('pcm.push(a, rest[0..n], rate, channels);\n            defer a.free(block);','pcm.pushBorrowed(a, rest[0..n], rate, channels);'))
