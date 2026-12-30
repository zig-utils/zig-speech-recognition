from pathlib import Path
p=Path('src/formats/matroska.zig')
s=p.read_text().replace('skip: u16 = 312,','''skip: usize = 0,
    gain:f32=1,
    scale:u64=1000000,
    cluster:u64=0,
    clock:u64=0,
    gap:u64=0,
    sizes:[256]usize=undefined,
    index:usize=0,
    laces:usize=0,
    rest:[]const u8=&.{},
    trim:@import("../core/pcm_sink.zig").Trim=.{},

    fn uint(data:[]const u8) !u64 {
        if(data.len>8) return AudioError.InvalidHeader;
        var n:u64=0;
        for(data)|b| n=n<<8|b;
        return n;
    }

    fn frames(ns:u128) !u64 {
        return std.math.cast(u64,(ns * 48 + 500000)/1000000) orelse AudioError.InvalidFrameData;
    }

    fn field(data:[]const u8,pos:*usize) !struct{id:u32,value:[]const u8}{
        const id=readEbmlId(data,pos.*) orelse return AudioError.InvalidHeader;
        const size=readEbmlSize(data,id.next) orelse return AudioError.InvalidHeader;
        if(size.unknown or size.val>data.len-size.next) return AudioError.InvalidHeader;
        pos.*=size.next+@as(usize,@intCast(size.val));
        return .{.id=id.val,.value=data[size.next..pos.*]};
    }
''').replace('var config: ?[]const u8 = null;', 'var config: ?[]const u8 = null;\n        var delay:?u64=null;').replace('0x63a2 => config = field,','0x63a2 => config = field,\n                0x56aa => delay=try uint(field),').replace('self.skip = head.pre_skip;', '''self.skip=if(delay)|ns| std.math.cast(usize,try frames(ns)) orelse return AudioError.InvalidHeader else head.pre_skip;
        self.gain=@floatCast(std.math.pow(f64,10,@as(f64,head.getOutputGainDb())/20));''').replace('SEGMENT_ID, TRACKS_ID => continue,','''SEGMENT_ID, TRACKS_ID => continue,
            INFO_ID=>{
                const info=try self.payload(e.size orelse return AudioError.InvalidHeader);
                var at:usize=0;
                while(at<info.len){
                    const f=try child(info,&at);
                    if(f.id==TIMECODE_SCALE_ID){
                        self.scale=try uint(f.value);
                        if(self.scale==0 or self.scale>std.math.maxInt(u32)) return AudioError.InvalidHeader;
                    }
                }
            },''').replace('fn field(data:', 'fn child(data:')
s=s[:s.index('    pub fn next(self: *OpusBlocks')]+'''    fn split(self:*OpusBlocks,data:[]const u8,mode:u8) !void {
        self.index=0;
        self.laces=1;
        var at:usize=0;
        if(mode!=0){
            if(data.len==0 or data[0]==0) return AudioError.InvalidFrameData;
            self.laces=@as(usize,data[0])+1;
            at=1;
        }
        const last=self.laces-1;
        var used:usize=0;
        for(0..last)|i|{
            var len:usize=0;
            switch(mode){
                2=>while(true){
                    if(at>=data.len) return AudioError.InvalidFrameData;
                    const b=data[at];
                    at+=1;
                    len+=b;
                    if(b!=255)break;
                },
                4=>{
                    if((data.len-1)%self.laces!=0)return AudioError.InvalidFrameData;
                    len=(data.len-1)/self.laces;
                },
                6=>{
                    const v=readEbmlSize(data,at) orelse return AudioError.InvalidFrameData;
                    const bias=(@as(i64,1)<<@intCast(7*(v.next-at)-1))-1;
                    const delta=@as(i64,@intCast(v.val))-bias;
                    len=std.math.cast(usize,if(i==0) @as(i64,@intCast(v.val)) else @as(i64,@intCast(self.sizes[i-1]))+delta) orelse return AudioError.InvalidFrameData;
                    at=v.next;
                },
                else=>return AudioError.InvalidFrameData,
            }
            if(len==0 or used>data.len-at or len>data.len-at-used) return AudioError.InvalidFrameData;
            self.sizes[i]=len;
            used+=len;
        }
        if(used>=data.len-at) return AudioError.InvalidFrameData;
        self.sizes[last]=data.len-at-used;
        self.rest=data[at..];
    }

    fn block(self:*OpusBlocks,data:[]const u8,padding:i64) !void {
        const track=readEbmlSize(data,0) orelse return AudioError.InvalidFrameData;
        if(track.val!=self.track)return;
        if(data.len<=track.next+3)return AudioError.InvalidFrameData;
        const header=data[track.next..];
        const ticks=@max(0,@as(i128,self.cluster)+std.mem.readInt(i16,header[0..2],.big));
        const pts=try frames(@as(u128,@intCast(ticks))*self.scale);
        try self.split(header[3..],header[2]&6);
        var duration:usize=0;
        var remaining=self.rest;
        for(self.sizes[0..self.laces])|n|{
            duration+=try @import("../codecs/opus_decoder.zig").packetSamples(remaining[0..n]);
            remaining=remaining[n..];
        }
        const cut=try frames(@abs(padding));
        if(cut>duration)return AudioError.InvalidFrameData;
        self.trim=.{.skip=if(padding<0) @intCast(cut) else 0,.remaining=duration-@as(usize,@intCast(cut))};
        // Rounding to container ticks can move adjacent packets apart by one tick.
        const advance=pts-|self.clock;
        self.gap=if(advance>try frames(self.scale))advance else 0;
        self.clock=std.math.add(u64,self.clock+self.gap,duration) catch return AudioError.InvalidFrameData;
    }

    pub fn next(self:*OpusBlocks) !?[]const u8 {
        self.gap=0;
        while(self.index==self.laces){
            const e=try self.element() orelse return null;
            if(e.id==CLUSTER_ID){self.cluster=0;continue;}
            const size=e.size orelse return AudioError.InvalidHeader;
            switch(e.id){
                0xe7=>self.cluster=try uint(try self.payload(size)),
                0xa3,0xa1=>try self.block(try self.payload(size),0),
                0xa0=>{
                    const group=try self.payload(size);
                    var at:usize=0;
                    var bytes:?[]const u8=null;
                    var padding:i64=0;
                    while(at<group.len){
                        const f=try child(group,&at);
                        if(f.id==0xa1)bytes=f.value;
                        if(f.id==0x75a2 and f.value.len>0){
                            const value=try uint(f.value);
                            const shift:u6=@intCast(64-f.value.len*8);
                            padding=@as(i64,@bitCast(value<<shift))>>shift;
                        }
                    }
                    try self.block(bytes orelse return AudioError.InvalidFrameData,padding);
                },
                else=>try self.input.discardAll64(size),
            }
        }
        const n=self.sizes[self.index];
        const packet=self.rest[0..n];
        self.rest=self.rest[n..];
        self.index+=1;
        return packet;
    }
};

test "WebM lacing, signed block offsets and two-sided discard" {
    var reader=std.Io.Reader.fixed(&.{});
    var blocks=OpusBlocks{.input=&reader,.allocator=std.testing.allocator,.track=1,.cluster=101};
    for([_]u8{2,4,6}) |mode|{
        const data=[_]u8{1,if(mode==6)0x82 else 2,10,11,12,13};
        const fixed=[_]u8{1,10,11,12,13};
        try blocks.split(if(mode==4)&fixed else &data,mode);
        try std.testing.expectEqualSlices(u8,&.{10,11},(try blocks.next()).?);
        try std.testing.expectEqualSlices(u8,&.{12,13},(try blocks.next()).?);
    }
    try blocks.block(&.{0x81,255,255,0,0xf8,255,254},-1000000);
    try std.testing.expectEqual(4800,blocks.gap);
    try std.testing.expectEqual(48,blocks.trim.skip);
    try blocks.block(&.{0x81,0,19,0,0xf8,255,254},1000000);
    try std.testing.expectEqual(0,blocks.gap);
    try std.testing.expectEqual(912,blocks.trim.remaining);
}
'''
p.write_text(s)
p=Path('src/codecs/opus_decoder.zig')
s=p.read_text().replace('fn parseOpusPacket(data:', '''pub fn packetSamples(data:[]const u8) !usize {
    const packet=try parseOpusPacket(data);
    return opusFrameSamples(packet.toc)*packet.frame_count;
}

fn parseOpusPacket(data:''').replace('const samples = trim.apply(buf[0 .. count * channels], channels);','''var samples=trim.apply(buf[0 .. count * channels], channels);
        if(@TypeOf(packets)==*@import("../formats/matroska.zig").OpusBlocks){
            var silence:[4096]f32=@splat(0);
            var gap=packets.gap;
            while(gap!=0){
                const n:usize=@intCast(@min(gap,silence.len/channels));
                try sink.write(silence[0..n*channels],format);
                gap-=n;
            }
            samples=packets.trim.apply(buf[0..count*channels],channels);
            const skipped=count-samples.len/channels;
            // Apply the codec delay independently of the block's discard.
            const overlap=@min(skipped,trim.skip);
            _=overlap;
        }''')
i=s.index('var samples=trim.apply');j=s.index('        for (samples)',i)
s=s[:i]+s[i:j].replace('var samples=trim.apply(buf[0 .. count * channels], channels);','var raw=buf[0..count*channels];').split('            samples=packets.trim')[0]+'''            raw=packets.trim.apply(raw,channels);
        }
        const samples=trim.apply(raw,channels);
'''+s[j:]
p.write_text(s)
p=Path('src/audio.zig')
s=p.read_text().replace('.{ .skip = blocks.skip }, 1,','. { .skip = blocks.skip }, blocks.gain,'.replace('. {','.{')).replace('.frames = 15048','.frames = 14880')
i=s.index('    var reader = try MatroskaReader.fromMemory',s.index('fn decodeWebmTo'));j=s.index('\n}',i)
s=s[:i]+'''    var reader=std.Io.Reader.fixed(data);
    return decodeCompressedReader(allocator,&reader,sink);'''+s[j:]
s=s.replace('var reader=std.Io.Reader.fixed(data);','var reader=std.Io.Reader.fixed(data);')
p.write_text(s)

