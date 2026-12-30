from pathlib import Path
p=Path('src/codecs/aac_decoder.zig')
s=p.read_text()
i=s.index('/// Read absolute sample offsets')
s=s[:i]+'''/// Explicitly allow temporary storage for media preceding the movie index
/// on a non-seekable input. No directory is opened for an indexed stream.
pub const Mp4PipeOptions = struct {
    io: std.Io,
    temp_dir: ?[]const u8 = null,
    cancelled: ?*const std.atomic.Value(bool) = null,

    fn check(self: Mp4PipeOptions) !void {
        if (self.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
        try self.io.checkCancel();
    }

    fn create(self: Mp4PipeOptions, a: Allocator) !std.Io.File {
        const temp = @import("../io/temporary.zig");
        if (self.temp_dir) |path| return temp.create(self.io, path);
        if (@import("builtin").os.tag == .windows) {
            const env = std.process.Environ{ .block = .global };
            const path = try env.getAlloc(a, "TEMP");
            defer a.free(path);
            return temp.create(self.io, path);
        }
        return temp.create(self.io, "/tmp");
    }
};

/// Keep original file offsets relative to the first mdat payload, including
/// gaps between boxes. Offsets in stco and co64 need no rewriting.
const SavedMedia = struct {
    file: std.Io.File,
    base: u64,
    end: u64,
};

'''+s[i:]
s=s.replace('    file: ?*std.Io.File.Reader = null,','''    file: ?*std.Io.File.Reader = null,
    pipe: ?Mp4PipeOptions = null,
    saved: ?SavedMedia = null,''')
i=s.index('    fn box(self: *Mp4Stream)')
s=s[:i]+'''    fn check(self: *const Mp4Stream) !void {
        if (self.pipe) |options| try options.check();
    }

    fn saveMedia(self: *Mp4Stream, end: u64) !void {
        if (end == self.position) return;
        const options = self.pipe orelse return error.SeekRequired;
        // A size-zero mdat extends to EOF, leaving no space for a later moov.
        if (end == math.maxInt(u64)) return AudioError.InvalidHeader;
        try options.check();
        if (self.saved == null) self.saved = .{
            .file = try options.create(self.a),
            .base = self.position,
            .end = self.position,
        };
        const saved = &self.saved.?;
        while (self.position < end) {
            try options.check();
            if (self.input.bufferedLen() == 0) try self.input.fillMore();
            const n: usize = @intCast(@min(end - self.position, self.input.bufferedLen(), 65536));
            try options.check();
            try saved.file.writePositionalAll(options.io, self.input.buffered()[0..n], self.position - saved.base);
            self.input.toss(n);
            self.position += n;
        }
        saved.end = end;
    }

'''+s[i:]
s=s.replace('        const start = self.position;\n        var size: u64', '        try self.check();\n        const start = self.position;\n        var size: u64')
s=s.replace('            try self.input.discardAll64(target - self.position);','''            while (target > self.position) {
                try self.check();
                const n = @min(target - self.position, 65536);
                try self.input.discardAll64(n);
                self.position += n;
            }''')
s=s.replace('        try self.input.readSliceAll(dest.items);\n        self.position = end;', '''        var offset: usize = 0;
        while (offset < dest.items.len) {
            try self.check();
            const n = @min(dest.items.len - offset, 65536);
            try self.input.readSliceAll(dest.items[offset..][0..n]);
            offset += n;
        }
        self.position = end;''')
s=s.replace('''        try self.skipTo(offset);
        try self.packet.resize(self.a, len);''','''        try self.check();
        if (self.saved) |saved| {
            if (offset < self.position) {
                if (offset < saved.base or offset >= saved.end or len > saved.end - offset) return AudioError.TruncatedData;
                try self.packet.resize(self.a, len);
                const n = try saved.file.readPositionalAll(self.pipe.?.io, self.packet.items, offset - saved.base);
                if (n != len) return AudioError.TruncatedData;
                return self.packet.items;
            }
        }
        try self.skipTo(offset);
        try self.packet.resize(self.a, len);''')
s=s.replace('    return readMovie(a, input, null, sink);','''    return readMovie(a, input, null, null, sink);
}

/// Decode non-seekable MP4. Only mdat payloads before moov go to disk.
/// Reading stops at the last required sample, without waiting for EOF.
pub fn decodeM4aPipe(a: Allocator, input: *std.Io.Reader, options: Mp4PipeOptions, sink: pcm_output.Sink) !pcm_output.Format {
    return readMovie(a, input, null, options, sink);''')
s=s.replace('return readMovie(a, &file.interface, file, sink);','return readMovie(a, &file.interface, file, null, sink);')
s=s.replace('file: ?*std.Io.File.Reader, sink: pcm_output.Sink)', 'file: ?*std.Io.File.Reader, pipe: ?Mp4PipeOptions, sink: pcm_output.Sink)')
s=s.replace('var stream = Mp4Stream{ .a = a, .input = input, .file = file };','''var stream = Mp4Stream{ .a = a, .input = input, .file = file, .pipe = pipe };
    defer if (stream.saved) |saved| saved.file.close(pipe.?.io);''')
s=s.replace('        if (file == null and std.mem.eql(u8, &b.kind, "mdat")) return error.SeekRequired;','''        if (file == null and std.mem.eql(u8, &b.kind, "mdat")) {
            try stream.saveMedia(b.end);
            continue;
        }''')
p.write_text(s)
