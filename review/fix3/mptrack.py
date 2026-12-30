from pathlib import Path
p=Path('src/core/pcm_sink.zig')
p.write_text(p.read_text().replace('pub const Sink = struct {','''pub const Sink = struct {
    /// Container track ID (MP4 track_ID or Matroska TrackNumber).
    /// Null selects the first supported audio track.
    track_id:?u64=null,'''))
p=Path('src/audio.zig')
p.write_text(p.read_text().replace('matroska.OpusBlocks{ .input = input, .allocator = allocator }','matroska.OpusBlocks{ .input = input, .allocator = allocator,.selected=sink.track_id }'))
p=Path('src/formats/matroska.zig')
p.write_text(p.read_text().replace('    track: u64 = 0,','    track: u64 = 0,\n    selected:?u64=null,').replace('        if (!opus) return;','        if (!opus or (self.selected!=null and self.selected.?!=number)) return;').replace('if (@backingInt(head.mapping_family) > 1) return AudioError.UnsupportedFormat;', 'if (@backingInt(head.mapping_family) > 1 or head.channels>2) return;'))
p=Path('src/codecs/aac_decoder.zig')
s=p.read_text().replace('    sample_sizes: []const u8 = &.{}, // raw BE u32 array from stsz','''    sample_sizes: []const u8 = &.{},
    size_bits:u8=32,
    descriptions:[]const u8=&.{},
    description:u32=1,

    fn sampleSize(t:*const Mp4AudioTrack,i:usize) usize {
        if(t.uniform_sample_size!=0)return t.uniform_sample_size;
        return switch(t.size_bits){
            4=>if(i%2==0)t.sample_sizes[i/2]>>4 else t.sample_sizes[i/2]&15,
            8=>t.sample_sizes[i],
            16=>std.mem.readInt(u16,t.sample_sizes[i*2..][0..2],.big),
            else=>std.mem.readInt(u32,t.sample_sizes[i*4..][0..4],.big),
        };
    }

    fn entry(t:*const Mp4AudioTrack,index:u32) !Mp4Box {
        if(index==0 or t.descriptions.len<8 or index>std.mem.readInt(u32,t.descriptions[4..8],.big))return AudioError.InvalidHeader;
        var pos:usize=8;
        var n:u32=1;
        while(true):(n+=1){
            const e=readMp4Box(t.descriptions,pos,t.descriptions.len) orelse return AudioError.TruncatedData;
            if(n==index)return e;
            pos=e.box_end;
        }
    }

    fn checkDescription(t:*const Mp4AudioTrack,index:u32) !void {
        if(index==t.description)return;
        var next:Mp4AudioTrack=.{};
        parseSampleEntry(t.descriptions,try t.entry(index),&next);
        if(next.codec!=t.codec or next.sample_rate!=t.sample_rate or next.channels!=t.channels or next.bits_per_sample!=t.bits_per_sample or !std.mem.eql(u8,next.asc_bytes orelse &.{},t.asc_bytes orelse &.{}) or !std.mem.eql(u8,next.alac_cookie orelse &.{},t.alac_cookie orelse &.{}))return error.StreamFormatChanged;
    }
''')
i=s.index('    fn sampleSize(');j=s.index('    stsc_entries:',i)
f=s[i:j];s=s[:i]+s[j:];s=s.replace('    edits: []const u8 = &.{},','    edits: []const u8 = &.{},\n'+f,1)
s=s.replace('            self.left = std.mem.readInt(u32, t.stsc_entries','''            if(self.chunk==1 and std.mem.readInt(u32,t.stsc_entries[0..4],.big)!=1)return AudioError.InvalidHeader;
            try t.checkDescription(std.mem.readInt(u32,t.stsc_entries[self.entry+8..][0..4],.big));
            self.left = std.mem.readInt(u32, t.stsc_entries''').replace('const size: usize = if (t.uniform_sample_size != 0) t.uniform_sample_size else std.mem.readInt(u32, t.sample_sizes[self.sample * 4 ..][0..4], .big);','const size=t.sampleSize(self.sample);')
i=s.index('            if (box.data_start + 8',s.index('fn parseStbl'));j=s.index('        } else if (std.mem.eql(u8, &box.box_type, "stsc")',i)
s=s[:i]+'''            track.descriptions=data[box.data_start..box.box_end];
        } else if(std.mem.eql(u8,&box.box_type,"stsz") or std.mem.eql(u8,&box.box_type,"stz2")){
            const d=data[box.data_start..box.box_end];
            if(d.len<12)return AudioError.TruncatedData;
            const compact=box.box_type[2]=='z';
            if(compact and d[7]!=4 and d[7]!=8 and d[7]!=16)return AudioError.InvalidHeader;
            track.size_bits=if(compact)d[7] else 32;
            track.uniform_sample_size=if(compact)0 else std.mem.readInt(u32,d[4..8],.big);
            track.sample_count=std.mem.readInt(u32,d[8..12],.big);
            if(track.uniform_sample_size==0){
                const needed=(@as(u64,track.sample_count)*track.size_bits+7)/8;
                if(needed>d.len-12)return AudioError.TruncatedData;
                track.sample_sizes=d[12..];
            }
'''+s[j:]
i=s.index('    if (track.sample_rate == 0 and track.timescale')
s=s[:i]+'''    if(track.descriptions.len!=0){
        if(track.stsc_entries.len>=12)track.description=std.mem.readInt(u32,track.stsc_entries[8..12],.big);
        parseSampleEntry(track.descriptions,try track.entry(track.description),&track);
    }
'''+s[i:]
s=s.replace('try audioTrack(movie);','try audioTrack(movie,sink.track_id);').replace('try audioTrack(movie.items);','try audioTrack(movie.items,sink.track_id);').replace('fn audioTrack(movie: []const u8) !Mp4AudioTrack {','''fn supported(track:Mp4AudioTrack) bool {
    if(track.codec==.unknown or track.channels==0)return false;
    if(track.codec==.aac){
        if(track.channels>2)return false;
        if(track.asc_bytes)|b|{
            const asc=parseAudioSpecificConfig(b) catch return false;
            if(asc.frame_length_flag or asc.audio_object_type!=2 or asc.sbr_present or asc.ps_present or asc.depends_on_core_coder)return false;
        }
    }
    return track.codec!=.alac or track.alac_cookie!=null;
}

fn audioTrack(movie: []const u8,selected:?u64) !Mp4AudioTrack {
    var unsupported:?Mp4AudioTrack=null;''')
s=s.replace('                var track = found;','''                if(selected!=null and found.id!=selected.?){pos=box.box_end;continue;}
                if(!supported(found)){unsupported=found;pos=box.box_end;continue;}
                var track = found;''')
i=s.index('    return AudioError.InvalidFormat;',s.index('fn audioTrack('));s=s[:i]+'''    if(unsupported)|track|return track;
    if(selected!=null)return error.TrackNotFound;
'''+s[i:]
s=s.replace('if (sr_f64 > 0) track.sample_rate = @intFromFloat(sr_f64);','if (sr_f64 > 0 and sr_f64<=math.maxInt(u32)) track.sample_rate = @intFromFloat(sr_f64);')
s+='''
test "compact sample sizes include odd trailing nibbles" {
    for([_]u8{4,8,16}) |bits|{
        var table:[26]u8=@splat(0);
        std.mem.writeInt(u32,table[0..4],table.len,.big);
        @memcpy(table[4..8],"stz2");
        table[15]=bits;
        table[19]=3;
        switch(bits){
            4=>@memcpy(table[20..22],&[_]u8{0x12,0x30}),
            8=>@memcpy(table[20..23],&[_]u8{1,2,3}),
            else=>@memcpy(table[20..26],&[_]u8{0,1,0,2,0,3}),
        }
        var track:Mp4AudioTrack=.{};
        try parseStbl(&table,0,table.len,&track);
        for(0..3)|i|try std.testing.expectEqual(i+1,track.sampleSize(i));
    }
}

test "MP4 selection never silently substitutes another track" {
    const data=@embedFile("../fixtures/tone.m4a");
    var output=pcm_output.Collector{.allocator=std.testing.allocator};
    defer output.deinit();
    var sink=output.sink();
    sink.track_id=999;
    try std.testing.expectError(error.TrackNotFound,decodeM4aTo(std.testing.allocator,data,sink));
}
'''
p.write_text(s)
