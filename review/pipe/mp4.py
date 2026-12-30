from pathlib import Path
p=Path('src/codecs/aac_decoder.zig')
s=p.read_text().replace('const Mp4AudioTrack = struct {','const Mp4AudioTrack = struct {\n    id: u32 = 0,')
s=s.replace('''        if (std.mem.eql(u8, &box.box_type, "edts")) {''','''        if (std.mem.eql(u8, &box.box_type, "tkhd") and box.data_start < box.box_end) {
            const offset = box.data_start + @as(usize, if (data[box.data_start] == 1) 20 else 12);
            if (offset + 4 <= box.box_end) track.id = std.mem.readInt(u32, data[offset..][0..4], .big);
        } else if (std.mem.eql(u8, &box.box_type, "edts")) {''')
s=s.replace('    track: *const Mp4AudioTrack,\n    data:', '    track: *const Mp4AudioTrack,\n    stream: ?*Mp4Stream = null,\n    data:')
s=s.replace('        if (self.sample >= t.sample_count) return null;','''        if (t.sample_count == 0) {
            if (self.stream) |stream| return stream.fragmentPacket(t.id);
            return AudioError.TruncatedData;
        }
        if (self.sample >= t.sample_count) return null;''')
s=s.replace('if (offset > self.data.len) return AudioError.TruncatedData;', 'if (offset > math.maxInt(usize)) return AudioError.TruncatedData;')
s=s.replace('''        const count = if (self.pcm and t.uniform_sample_size != 0) @min(self.left, t.sample_count - self.sample) else 1;
        const size: usize = if (t.uniform_sample_size != 0) t.uniform_sample_size else std.mem.readInt(u32, t.sample_sizes[self.sample * 4 ..][0..4], .big);
        if (size == 0 or count > (self.data.len - self.offset) / size) return AudioError.TruncatedData;
        const bytes = self.data[self.offset..][0 .. count * size];''','''        const size: usize = if (t.uniform_sample_size != 0) t.uniform_sample_size else std.mem.readInt(u32, t.sample_sizes[self.sample * 4 ..][0..4], .big);
        if (size == 0) return AudioError.InvalidFrameData;
        const count = if (self.pcm and t.uniform_sample_size != 0) @min(self.left, t.sample_count - self.sample, @max(1, 65536 / size)) else 1;
        const n = count * size;
        if (n > math.maxInt(usize) - self.offset) return AudioError.TruncatedData;
        const bytes = if (self.stream) |stream| try stream.readAt(self.offset, n) else blk: {
            if (self.offset + n > self.data.len) return AudioError.TruncatedData;
            break :blk self.data[self.offset..][0..n];
        };''')
s=s.replace('    const max_len: usize = @max(@as(usize, cfg.frame_length), 4096);','''    if (cfg.frame_length > 65536) return AudioError.InvalidFrameData;
    const max_len: usize = @max(@as(usize, cfg.frame_length), 4096);''')
i=s.index('    var audio_track: ?Mp4AudioTrack')
j=s.index('    if (track.codec == .unknown)',i)
s=s[:i]+'''    var pos: usize = 0;
    while (readMp4Box(data, pos, data.len)) |top| {
        if (std.mem.eql(u8, &top.box_type, "moov")) {
            const track = try audioTrack(data[top.data_start..top.box_end]);
            return decodeTrack(allocator, track, data, null, sink);
        }
        pos = top.box_end;
    }
    return AudioError.InvalidFormat;
}

fn audioTrack(movie: []const u8) !Mp4AudioTrack {
    var pos: usize = 0;
    while (readMp4Box(movie, pos, movie.len)) |box| {
        if (std.mem.eql(u8, &box.box_type, "trak")) {
            if (try parseTrakForAudio(movie, box.data_start, box.box_end)) |track| return track;
        }
        pos = box.box_end;
    }
    return AudioError.InvalidFormat;
}

fn decodeTrack(allocator: Allocator, track: Mp4AudioTrack, data: []const u8, stream: ?*Mp4Stream, sink: pcm_output.Sink) !pcm_output.Format {
'''+s[j:]
s=s.replace('    if (track.sample_count == 0 or track.chunk_offsets.len == 0 or track.stsc_entries.len == 0) return AudioError.TruncatedData;','''    if (track.sample_count == 0) {
        if (stream == null or track.id == 0) return AudioError.TruncatedData;
    } else if (track.chunk_offsets.len == 0 or track.stsc_entries.len == 0) return AudioError.TruncatedData;''').replace('var frames = Mp4Iterator{ .data = data,', 'var frames = Mp4Iterator{ .stream = stream, .data = data,')
p.write_text(s)
