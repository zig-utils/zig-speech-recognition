from pathlib import Path
p=Path('src/codecs/aac_decoder.zig')
s=p.read_text()
def repl(a,b,x,start=0):
 global s
 i=s.index(a,start)
 j=s.index(b,i)
 s=s[:i]+x+s[j:]
repl('fn buildAudioFrameF32(', 'const pcm_output =','')
repl('const StscEntry =','const Mp4AudioTrack =','')
repl('    stsc_entries:', '    edit_media_time:', '''    stsc_entries: []const u8 = &.{},
    chunk_offsets: []const u8 = &.{},
    offset_width: usize = 4,
''')
repl('    fn deinit(self: *Mp4AudioTrack','const Mp4Box =','''};

/// Walk stsc, stsz and stco/co64 in place. All table slices borrow the container.
const Mp4Iterator = struct {
    track: *const Mp4AudioTrack,
    data: []const u8,
    pcm: bool,
    sample: usize = 0,
    chunk: usize = 0,
    entry: usize = 0,
    left: usize = 0,
    offset: usize = 0,

    fn next(self: *Mp4Iterator) !?[]const u8 {
        const t=self.track;
        if (self.sample >= t.sample_count) return null;
        if (self.left == 0) {
            const pos=self.chunk*t.offset_width;
            if (pos >= t.chunk_offsets.len) return AudioError.TruncatedData;
            const offset:u64=if (t.offset_width==8)
                std.mem.readInt(u64,t.chunk_offsets[pos..][0..8],.big)
            else std.mem.readInt(u32,t.chunk_offsets[pos..][0..4],.big);
            if (offset > self.data.len) return AudioError.TruncatedData;
            self.offset=@intCast(offset);
            self.chunk+=1;
            while (self.entry+12 < t.stsc_entries.len and
                std.mem.readInt(u32,t.stsc_entries[self.entry+12..][0..4],.big)<=self.chunk) self.entry+=12;
            self.left=std.mem.readInt(u32,t.stsc_entries[self.entry+4..][0..4],.big);
            if (self.left==0) return AudioError.InvalidFrameData;
        }
        const count=if (self.pcm and t.uniform_sample_size!=0) @min(self.left,t.sample_count-self.sample) else 1;
        const size:usize=if (t.uniform_sample_size!=0) t.uniform_sample_size else std.mem.readInt(u32,t.sample_sizes[self.sample*4..][0..4],.big);
        if (size==0 or count > (self.data.len-self.offset)/size) return AudioError.TruncatedData;
        const bytes=self.data[self.offset..][0..count*size];
        self.offset+=bytes.len;
        self.sample+=count;
        self.left-=count;
        return bytes;
    }
};

''')
s=s.replace('fn parseStbl(allocator: Allocator, ','fn parseStbl(').replace('fn parseTrakForAudio(allocator: Allocator, ','fn parseTrakForAudio(').replace('parseTrakForAudio(allocator, data','parseTrakForAudio(data').replace('parseStbl(allocator, data','parseStbl(data').replace('    errdefer track.deinit(allocator);\n','').replace('        track.deinit(allocator);\n','').replace('    defer if (audio_track) |*t| t.deinit(allocator);\n','')
repl('        } else if (std.mem.eql(u8, &box.box_type, "stsc"))','        if (box.box_end <= pos)', '''        } else if (std.mem.eql(u8, &box.box_type, "stsc") or std.mem.eql(u8, &box.box_type, "stco") or std.mem.eql(u8, &box.box_type, "co64")) {
            if (box.box_end-box.data_start<8) return AudioError.TruncatedData;
            const table=data[box.data_start+8..box.box_end];
            const count:usize=std.mem.readInt(u32,data[box.data_start+4..][0..4],.big);
            const is_stsc=std.mem.eql(u8,&box.box_type,"stsc");
            const width:usize=if(is_stsc) 12 else if(std.mem.eql(u8,&box.box_type,"co64")) 8 else 4;
            if (count > table.len/width) return AudioError.TruncatedData;
            if (is_stsc) {
                track.stsc_entries=table[0..count*width];
            } else {
                track.chunk_offsets=table[0..count*width];
                track.offset_width=width;
            }
        }
''')
repl('    frames: []const []const u8,','    const cfg = try AlacConfig','''    frames: *Mp4Iterator,
    sink: pcm_output.Sink,
) !pcm_output.Format {
''',s.index('fn decodeAlacFrames'))
repl('    var pcm: std.ArrayList','    const pred_buf0','''    const format = pcm_output.Format{ .channels=cfg.channels,.sample_rate=cfg.sample_rate };
    const max_len: usize = @max(@as(usize, cfg.frame_length), 4096);
    const interleaved=try allocator.alloc(f32,try std.math.mul(usize,max_len,cfg.channels));
    defer allocator.free(interleaved);
''',s.index('fn decodeAlacFrames'))
s=s.replace('    for (frames) |pkt| {\n        var bits', '''    while (try frames.next()) |pkt| {
        var channel:usize=0;
        var frame_samples:usize=0;
        var bits''')
repl('            try pcm.ensureUnusedCapacity(allocator, num_samples','    const bps: usize = switch (codec)', '''            if (channel+elem_ch > cfg.channels or (channel!=0 and frame_samples!=num_samples)) return AudioError.InvalidFrameData;
            frame_samples=num_samples;
            for (0..num_samples) |idx| {
                const base=idx*cfg.channels+channel;
                interleaved[base]=math.clamp(@as(f32,@floatFromInt(out_buf0[idx]))*scale,-1.0,1.0);
                if (elem_ch==2) interleaved[base+1]=math.clamp(@as(f32,@floatFromInt(out_buf1[idx]))*scale,-1.0,1.0);
            }
            channel+=elem_ch;
        }
        if (channel!=cfg.channels) return AudioError.InvalidFrameData;
        try sink.write(interleaved[0..frame_samples*cfg.channels],format);
    }
    return format;
}

fn decodeMp4Pcm(codec: Mp4Codec, sample_rate:u32, channels:u8, chunks:*Mp4Iterator,sink:pcm_output.Sink) !pcm_output.Format {
''')
repl('    var pcm: std.ArrayList','        var pos: usize = 0;', '''    if (channels==0) return AudioError.UnsupportedChannelCount;
    const format=pcm_output.Format{.channels=channels,.sample_rate=sample_rate};
    var samples:[8192]f32=undefined;
    const capacity=samples.len - samples.len % channels;
    var used:usize=0;
    while (try chunks.next()) |chunk| {
        if (chunk.len % bps!=0) return AudioError.InvalidFrameData;
        const count=chunk.len/bps;
''',s.index('fn decodeMp4Pcm'))
s=s.replace('            pcm.appendAssumeCapacity(sample);','''            samples[used]=math.clamp(sample,-1.0,1.0);
            used+=1;
            if (used==capacity) {
                try sink.write(samples[0..used],format);
                used=0;
            }''').replace('    return buildAudioFrameF32(allocator, pcm.items, channels, sample_rate);','    try sink.write(samples[0..used],format);\n    return format;')
s=s.replace('pub fn decodeM4a(allocator: Allocator, data: []const u8) !AudioFrame {','''pub fn decodeM4a(allocator: Allocator, data: []const u8) !AudioFrame {
    return pcm_output.collect(allocator,data,decodeM4aTo);
}

pub fn decodeM4aTo(allocator: Allocator, data: []const u8,sink:pcm_output.Sink) !pcm_output.Format {''')
s=s.replace('track.chunk_offsets.items.len == 0 or track.stsc_entries.items.len == 0','track.sample_count==0 or track.chunk_offsets.len == 0 or track.stsc_entries.len == 0')
repl('    var sample_slices:', '    // AAC-LC\n', '''    var frames=Mp4Iterator{ .data=data,.track=&track,.pcm=is_pcm };
    if (is_pcm) return decodeMp4Pcm(track.codec,track.sample_rate,track.channels,&frames,sink);
    if (track.codec == .alac) {
        const cookie=track.alac_cookie orelse return AudioError.InvalidHeader;
        return decodeAlacFrames(allocator,cookie,&frames,sink);
    }

''')
s=s.replace('return decodeRawFrames(allocator, track.sample_rate, track.channels, sample_slices.items);','return decodeRawTo(allocator, track.sample_rate, track.channels, &frames,sink);')
p.write_text(s)
