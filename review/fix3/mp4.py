from pathlib import Path

p=Path('src/codecs/aac_decoder.zig')
s=p.read_text().replace('''    edit_media_time: i64 = 0,
    edit_duration: u64 = 0,
    has_edit: bool = false,''','''    movie_scale: u32 = 0,
    edits: []const u8 = &.{},''')
i=s.index('                    const ver = data[ebox.data_start]');j=s.index('                }\n                if (ebox.box_end',i)
s=s[:i]+'''                    track.edits=data[ebox.data_start..ebox.box_end];
'''+s[j:]
s=s.replace('if (t.sample_count == 0) {\n            if (self.stream) |stream| return stream.fragmentPacket(t.id);\n            return AudioError.TruncatedData;\n        }\n        if (self.sample >= t.sample_count) return null;', '''if (self.sample >= t.sample_count) {
            if (self.stream) |stream| if(stream.fragmented or t.sample_count == 0) return stream.fragmentPacket(t.id);
            return null;
        }''').replace('const bytes = if (self.stream) |stream| try stream.readAt(self.offset, n) else blk: {','const bytes = if (self.data.len==0) try self.stream.?.readAt(self.offset, n) else blk: {')
s=s.replace('''            const track = try audioTrack(data[top.data_start..top.box_end]);
            return decodeTrack(allocator, track, data, null, sink);''','''            const movie=data[top.data_start..top.box_end];
            const track = try audioTrack(movie);
            var reader=std.Io.Reader.fixed(data[top.box_end..]);
            var stream=Mp4Stream{.a=allocator,.input=&reader,.position=top.box_end};
            defer stream.packet.deinit(allocator);
            defer stream.fragment.deinit(allocator);
            stream.defaults(movie,track.id);
            return decodeTrack(allocator, track, data, &stream, sink);''')
s=s.replace('if (try parseTrakForAudio(movie, box.data_start, box.box_end)) |track| return track;', '''if (try parseTrakForAudio(movie, box.data_start, box.box_end)) |found| {
                var track=found;
                if(Mp4Stream.child(movie,"mvhd")) |header| {
                    if(header.len<16 or header[0]>1) return AudioError.InvalidHeader;
                    const at:usize=if (header[0]==1) 20 else 12;
                    if(header.len<at+4) return AudioError.InvalidHeader;
                    track.movie_scale=std.mem.readInt(u32,header[at..][0..4],.big);
                }
                return track;
            }''')
s=s.replace('    default_size: u32 = 0,','    fragmented:bool=false,\n    default_size: u32 = 0,').replace('        const mvex = child(movie, "mvex") orelse return;', '        const mvex = child(movie, "mvex") orelse return;\n        self.fragmented=true;').replace('if (track.sample_count == 0) stream.defaults','stream.defaults')
i=s.index('fn decodeTrack(')
s=s[:i]+'''// Map movie presentation intervals onto decoded PCM. Empty edits advance
// the presentation clock without consuming media. Backward edits need seek.
const Presentation = struct {
    target: pcm_output.Sink,
    track: *const Mp4AudioTrack,
    source: u64=0,
    ticks:u64=0,
    from:u64=0,
    left:u64=0,
    index:usize=0,

    fn frames(t:u64, rate:u32, scale:u32) !u64 {
        if(scale==0) return AudioError.InvalidHeader;
        return math.cast(u64,(@as(u128,t)*rate+scale/2)/scale) orelse AudioError.InvalidHeader;
    }
    fn next(self:*Presentation,fmt:pcm_output.Format) !bool {
        const e=self.track.edits;
        if (e.len<8 or e[0]>1) return AudioError.InvalidHeader;
        const stride:usize=if(e[0]==1)20 else 12;
        const n=std.mem.readInt(u32,e[4..8],.big);
        if(n>(e.len-8)/stride) return AudioError.TruncatedData;
        while(self.index<n) {
            const entry=e[8+self.index*stride..][0..stride];
            self.index+=1;
            const duration:u64=if(e[0]==1)std.mem.readInt(u64,entry[0..8],.big) else std.mem.readInt(u32,entry[0..4],.big);
            const at:i64=if(e[0]==1)std.mem.readInt(i64,entry[8..16],.big) else std.mem.readInt(i32,entry[4..8],.big);
            if(std.mem.readInt(u32,entry[stride-4..][0..4],.big)!=65536) return AudioError.UnsupportedFormat;
            const start=try frames(self.ticks,fmt.sample_rate,self.track.movie_scale);
            self.ticks=try math.add(u64,self.ticks,duration);
            var count=try frames(self.ticks,fmt.sample_rate,self.track.movie_scale)-start;
            if(at == -1) {
                const zeros:[4096]f32=@splat(0);
                while(count!=0){
                    const take:usize=@intCast(@min(count,zeros.len/@as(usize,fmt.channels)));
                    try self.target.write(zeros[0..take*fmt.channels],fmt);
                    count-=take;
                }
                continue;
            }
            if(at<0) return AudioError.InvalidHeader;
            self.from=try frames(@intCast(at),fmt.sample_rate,self.track.timescale);
            if(self.from<self.source) return error.SeekRequired;
            self.left=if(duration==0 and self.index==n) math.maxInt(u64) else count;
            if(self.left!=0) return true;
        }
        return false;
    }
    fn write(ctx:*anyopaque,pcm:[]const f32,fmt:pcm_output.Format) !void {
        const self:*Presentation=@ptrCast(@alignCast(ctx));
        var rest=pcm;
        while(rest.len!=0){
            if(self.left==0 and !try self.next(fmt)) return;
            const skip:usize=@intCast(@min(rest.len/fmt.channels,self.from-|self.source));
            self.source+=skip;
            rest=rest[skip*fmt.channels..];
            const count:usize=@intCast(@min(rest.len/fmt.channels,self.left));
            try self.target.write(rest[0..count*fmt.channels],fmt);
            rest=rest[count*fmt.channels..];
            self.source+=count;
            self.left-=count;
        }
    }
};

'''+s[i:]
s=s.replace('stream: ?*Mp4Stream, sink: pcm_output.Sink) !pcm_output.Format {\n    if (track.codec', '''stream: ?*Mp4Stream, target: pcm_output.Sink) !pcm_output.Format {
    var timeline=Presentation{.track=&track,.target=target};
    const sink=if(track.edits.len>=8 and std.mem.readInt(u32,track.edits[4..8],.big)!=0) pcm_output.Sink{.context=&timeline,.writeFn=Presentation.write} else target;
    if (track.codec''')
i=s.index('        const supported_aot = switch');j=s.index('\n    }',i)
s=s[:i]+'''        if (asc.audio_object_type!=2 or asc.sbr_present or asc.ps_present or asc.depends_on_core_coder) return AudioError.UnsupportedCodec;'''+s[j:]
p.write_text(s)
p=Path('src/audio.zig')
s=p.read_text().replace('@embedFile("fixtures/tone.m4a"), .frames = 16384','@embedFile("fixtures/tone.m4a"), .frames = 14880')
s=s.replace('            probe.frames = 0;\n            _ = try codecs.aac.decodeM4aPipe(a, &fragmented.interface, no_disk, probe.sink());\n            try std.testing.expectEqual(owned.totalSamples(), probe.frames);','''            var raw=try codecs.aac.decodeM4a(a,@embedFile("fixtures/tone.fragmented.m4a"));
            defer raw.deinit();
            try std.testing.expectEqual(16384,raw.data.len/owned.channels);
            try std.testing.expectEqualSlices(f32,raw.data[@as(usize,1024)*owned.channels..][0..owned.frames.items[0].data.len],owned.frames.items[0].data);
            probe=.{.expected=raw.data};
            _ = try codecs.aac.decodeM4aPipe(a, &fragmented.interface, no_disk, probe.sink());
            try std.testing.expectEqual(16384, probe.frames);''')
p.write_text(s)

