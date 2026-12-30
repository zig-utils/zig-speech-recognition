from pathlib import Path
p=Path('src/formats/ogg.zig')
s=p.read_text()
s=s.replace('fn computeOggCrc(data: []const u8) u32 {\n    var crc: u32 = 0;', '''fn computeOggCrc(data: []const u8) u32 {
    return extendCrc(0, data);
}

fn extendCrc(initial: u32, data: []const u8) u32 {
    var crc = initial;''')
s=s.replace('    eos: bool = false,\n    table:', '''    eos: bool = false,
    crc: u32 = 0,
    expected_crc: u32 = 0,
    require_eos: bool = true,
    table:''')
s=s.replace('            if (laces.len == 0) continue;', '''            self.expected_crc = std.mem.readInt(u32, h[22..26], .little);
            @memset(h[22..26],0);
            self.crc = extendCrc(extendCrc(0,&h),laces);
            if (laces.len == 0) {
                if (self.crc != self.expected_crc) return AudioError.InvalidFrameData;
                continue;
            }''')
s=s.replace('if (continued) return AudioError.TruncatedData;', 'if (continued or (self.require_eos and self.serial != null and !self.eos)) return AudioError.TruncatedData;')
s=s.replace('''            try self.input.readSliceAll(try self.packet.addManyAsSlice(self.allocator, keep));
            try self.input.discardAll(size - keep);''','''            const part = try self.packet.addManyAsSlice(self.allocator, keep);
            try self.input.readSliceAll(part);
            self.crc = extendCrc(self.crc, part);
            var rest = size - keep;
            while (rest != 0) {
                if (self.input.bufferedLen()==0) try self.input.fillMore();
                const n = @min(rest,self.input.bufferedLen());
                self.crc = extendCrc(self.crc,self.input.buffered()[0..n]);
                self.input.toss(n);
                rest -= n;
            }
            if (self.index == self.count and self.crc != self.expected_crc) return AudioError.InvalidFrameData;''')
s=s.replace('            try self.pending.appendSlice(self.allocator, part);','            if (part.len > 16 * 1024 * 1024 - self.pending.items.len) return error.PacketTooLarge;\n            try self.pending.appendSlice(self.allocator, part);')
s+='''
const pcm = @import("../core/pcm_sink.zig");

/// Each sequential link has independent headers, granules and predictor state.
/// Ignore multiplexed streams while a selected link is active.
pub fn decodeLinks(a:std.mem.Allocator,input:*std.Io.Reader,sink:pcm.Sink,require_eos:bool) !pcm.Format {
    const Output = struct {
        target:pcm.Sink,
        format:?pcm.Format=null,
        fn write(ctx:*anyopaque,samples:[]const f32,format:pcm.Format)!void{
            const self:*@This()=@ptrCast(@alignCast(ctx));
            if(self.format)|prev| if(!std.meta.eql(prev,format)) return AudioError.UnsupportedFormat;
            self.format=format;
            try self.target.write(samples,format);
        }
    };
    var dst=Output{.target=sink};
    const output=pcm.Sink{.context=&dst,.writeFn=Output.write};
    while (try @import("../core/encoded.zig").more(input)) {
        var packets=PacketReader{.allocator=a,.input=input,.require_eos=require_eos};
        defer packets.deinit();
        const head=try packets.next() orelse break;
        if(std.mem.startsWith(u8,head,"OpusHead")){
            _=try @import("../codecs/opus_decoder.zig").decodeOggReader(a,&packets,head,output);
        } else {
            _=try @import("../codecs/vorbis_decoder.zig").decodeOggReader(a,&packets,head,output);
        }
    }
    return dst.format orelse AudioError.InvalidHeader;
}
'''
p.write_text(s)
for f,name in [('opus','decodeOggOpusTo'),('vorbis','decodeOggTo')]:
 p=Path('src/codecs/'+f+'_decoder.zig')
 s=p.read_text()
 i=s.index('\n',s.index('pub fn '+name+'('))
 j=s.index('\n}',i)
 s=s[:i]+'''
    var input = std.Io.Reader.fixed(data);
    return ogg.decodeLinks(allocator,&input,sink,true);'''+s[j:]
 p.write_text(s)
p=Path('src/audio.zig')
s=p.read_text()
i=s.index('.ogg, .opus => blk:')
j=s.index('.webm =>',i)
s=s[:i]+'''.ogg, .opus => ogg.decodeLinks(allocator,input,sink,true),
        '''+s[j:]
s+='''
test "chained Ogg resets granules and validates CRC and final page" {
    const a=std.testing.allocator;
    for ([_][]const u8{@embedFile("fixtures/tone.ogg"),@embedFile("fixtures/tone.opus")}) |bytes| {
        const data=try std.mem.concat(a,u8,&.{bytes,bytes});
        defer a.free(data);
        var probe=BlockProbe{};
        _=try decodeCompressed(a,bytes,probe.sink());
        const count = probe.frames;
        probe.frames=0;
        _=try decodeCompressed(a,data,probe.sink());
        try std.testing.expectEqual(count*2,probe.frames);
        var buf:[29]u8=undefined;
        var source=ShortReader.init(&buf,data,3);
        probe.frames=0;
        _=try decodeCompressedReader(a,&source.interface,probe.sink());
        try std.testing.expectEqual(count*2,probe.frames);
        const last=std.mem.lastIndexOf(u8,data,"OggS").?;
        try std.testing.expectError(error.TruncatedData,decodeCompressed(a,data[0..last],probe.sink()));
        data[last+22]^=1;
        try std.testing.expectError(error.InvalidFrameData,decodeCompressed(a,data,probe.sink()));
    }
}
'''
p.write_text(s)
