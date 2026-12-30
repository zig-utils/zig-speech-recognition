from pathlib import Path
p=Path('src/codecs/aac_decoder.zig')
s=p.read_text().replace('    fn next(self: *Mp4Iterator)', '''    fn before(self:*Mp4Iterator,format:pcm_output.Format,sink:pcm_output.Sink,n:usize) !void {
        const stream=self.stream orelse return;
        if(!stream.fragmented)return;
        if(!stream.in_fragment){
            stream.ordinary_frames=try math.add(u64,stream.ordinary_frames,n);
            return;
        }
        if(stream.gap==0)return;
        const scale=self.track.timescale;
        if(scale==0)return AudioError.InvalidHeader;
        var left=(@as(u128,stream.gap)*format.sample_rate+scale/2)/scale;
        stream.gap=0;
        const zero:[4096]f32=@splat(0);
        while(left>0){
            const frames:usize=@intCast(@min(left,zero.len/format.channels));
            try sink.write(zero[0..frames*format.channels],format);
            left-=frames;
        }
    }

    fn next(self: *Mp4Iterator)''').replace('            if (self.stream) |stream| if (stream.fragmented or t.sample_count == 0) return stream.fragmentPacket(t.id);','''            if(self.stream)|stream|if(stream.fragmented or t.sample_count==0){
                if(!stream.in_fragment){
                    if(t.sample_rate==0)return AudioError.InvalidHeader;
                    stream.clock=@intCast(@as(u128,stream.ordinary_frames)*t.timescale/t.sample_rate);
                    stream.in_fragment=true;
                }
                return stream.fragmentPacket(t.id);
            };''')
s=s.replace('        const bytes = if (self.data.len == 0) try self.stream.?.readAt','''        if(self.data.len==0 and self.stream.?.fragmented){
            const stream=self.stream.?;
            // Do not interpret another track's tail in this mdat as a box header.
            while(self.offset>=stream.position and self.offset>=stream.media_end){
                if(stream.media_end!=0)try stream.skipTo(stream.media_end);
                const b=try stream.box();
                if(std.mem.eql(u8,&b.kind,"mdat"))stream.media_end=b.end else {
                    stream.media_end=0;
                    try stream.skipTo(b.end);
                }
            }
        }
        const bytes = if (self.data.len == 0) try self.stream.?.readAt''')
s=s.replace('        decoded_frames += 1;','        if(@TypeOf(frames)==*Mp4Iterator)try frames.before(format,sink,FRAME_LEN_LONG);\n        decoded_frames += 1;',1)
s=s.replace('        try sink.write(interleaved[0 .. frame_samples * cfg.channels], format);','        try frames.before(format,sink,frame_samples);\n        try sink.write(interleaved[0 .. frame_samples * cfg.channels], format);')
s=s.replace('        const count = chunk.len / bps;','''        const count = chunk.len / bps;
        if(chunks.stream!=null and chunks.stream.?.gap!=0 and used!=0){
            try sink.write(samples[0..used],format);
            used=0;
        }
        try chunks.before(format,sink,count/channels);''')
s=s.replace('    var frames = Mp4Iterator{','    if(stream)|st|st.track=&track;\n    var frames = Mp4Iterator{')
s=s.replace('    default_size: u32 = 0,','''    track:?*const Mp4AudioTrack=null,
    mvex:[]const u8=&.{},
    in_fragment:bool=false,
    ordinary_frames:u64=0,
    clock:u64=0,
    gap:u64=0,
    duration:u32=0,
    explicit_duration:bool=false,''')
i=s.index('    fn defaults(self: *Mp4Stream');j=s.index('    fn findRuns(',i)
s=s[:i]+'''    fn defaults(self:*Mp4Stream,movie:[]const u8,_:u32)void {
        self.mvex=child(movie,"mvex") orelse return;
        self.fragmented=true;
    }

    const Defaults=struct{size:u32=0,duration:u32=0,description:u32=1};
    fn lookup(self:*Mp4Stream,id:u32) Defaults{
        var pos:usize=0;
        while(readMp4Box(self.mvex,pos,self.mvex.len)) |b|{
            pos=b.box_end;
            if(!std.mem.eql(u8,&b.box_type,"trex"))continue;
            const d=self.mvex[b.data_start..b.box_end];
            if(d.len>=24 and std.mem.readInt(u32,d[4..8],.big)==id)return .{
                .description=std.mem.readInt(u32,d[8..12],.big),
                .duration=std.mem.readInt(u32,d[12..16],.big),
                .size=std.mem.readInt(u32,d[16..20],.big),
            };
        }
        return .{};
    }

'''+s[j:]
i=s.index('        var pos: usize = 0;',s.index('    fn findRuns('));s=s[:i]+'''        var previous_end=moof.start;
'''+s[i:]
i=s.index('            if (try r.takeInt(u32, .big) != track_id)');j=s.index('            return;',i)
s=s[:i]+'''            const id=try r.takeInt(u32,.big);
            const def=self.lookup(id);
            self.base=if(flags&1!=0)try r.takeInt(u64,.big) else if(flags&0x20000!=0)moof.start else previous_end;
            const desc=if(flags&2!=0)try r.takeInt(u32,.big) else def.description;
            self.duration=if(flags&8!=0)try r.takeInt(u32,.big) else def.duration;
            self.sample_size=if(flags&16!=0)try r.takeInt(u32,.big) else def.size;
            self.runs=traf;
            self.offset=self.base;
            if(id!=track_id){
                // A following traf may inherit the end of this track's data.
                while(try self.nextRun()){
                    if(self.size_at)|at|{
                        for(0..self.remaining)|i|{
                            const n=std.mem.readInt(u32,self.entries[i*self.stride+at..][0..4],.big);
                            self.offset=try math.add(u64,self.offset,n);
                        }
                    }else self.offset=try math.add(u64,self.offset,@as(u64,self.sample_size)*self.remaining);
                    self.remaining=0;
                }
                previous_end=self.offset;
                continue;
            }
            if(self.track)|track|try track.checkDescription(desc);
            if(child(traf,"tfdt"))|d|{
                if(d.len<8 or d[0]>1 or (d[0]==1 and d.len<12))return AudioError.InvalidHeader;
                const t:u64=if(d[0]==1)std.mem.readInt(u64,d[4..12],.big) else std.mem.readInt(u32,d[4..8],.big);
                if(t<self.clock)return error.UnsupportedTimeline;
                self.gap=t-self.clock;
                self.clock=t;
            }
'''+s[j:]
s=s.replace('            } else if (self.offset == 0) self.offset = self.position;','            }').replace('            self.size_at = if (flags','            self.explicit_duration=flags&0x100!=0;\n            self.size_at = if (flags')
s=s.replace('        const bytes = try self.readAt(self.offset, size);','''        const duration=if(self.explicit_duration)std.mem.readInt(u32,self.entries[0..4],.big) else self.duration;
        if(duration==0)return error.UnsupportedTimeline;
        self.clock=try math.add(u64,self.clock,duration);
        const bytes = try self.readAt(self.offset, size);''')
s+='''
test "fragment decode-time gaps insert silence before the next packet" {
    const a=std.testing.allocator;
    const original=@embedFile("../fixtures/tone.fragmented.m4a");
    const bytes=try a.dupe(u8,original);
    defer a.free(bytes);
    var pos:usize=0;
    while(std.mem.indexOfPos(u8,bytes,pos,"tfdt")) |at|{
        pos=at+16;
        const t=std.mem.readInt(u64,bytes[at+8..][0..8],.big);
        if(t>0)std.mem.writeInt(u64,bytes[at+8..][0..8],t+4800,.big);
    }
    var base=try decodeM4a(a,original);
    defer base.deinit();
    var gap=try decodeM4a(a,bytes);
    defer gap.deinit();
    try std.testing.expectEqual(base.num_samples+4800,gap.num_samples);
    const stride=@as(usize,4)*base.channels;
    try std.testing.expect(std.mem.allEqual(u8,gap.data[4096*stride..8896*stride],0));
}
'''
p.write_text(s)
p=Path('README.md')
s=p.read_text().replace('WebM with unlaced Opus blocks','WebM with laced or unlaced Opus blocks').replace('Individual Ogg packets, MP4 indexes and MP4 access units are limited\\nto 16 MiB each.', '''Select an MP4 or WebM track with PcmSink.track_id. By default
the first supported audio track is used. Seekable MP4 inputs page sample tables
from the source. Individual Ogg packets, retained forward-only MP4 indexes,
fragment headers and MP4 access units are limited to 16 MiB each.''')
p.write_text(s)
