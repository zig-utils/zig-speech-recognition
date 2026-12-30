from pathlib import Path

p=Path('src/codecs/aac_decoder.zig')
s=p.read_text().replace('pub const Mp4PipeOptions = struct {','''pub const ReplayStats = struct { stored_bytes:u64=0, reads:u64=0 };

pub const Mp4PipeOptions = struct {
    /// Total file size including the extent headers. Unlimited unless set.
    storage_limit: u64 = math.maxInt(u64),
    stats:?*ReplayStats=null,''')
i=s.index('/// Keep original file offsets');j=s.index('/// Read absolute sample',i)
s=s[:i]+'''/// Store the extent directory alongside each payload. Only the current
/// mapping and read-ahead block are resident, even for millions of boxes.
const SavedMedia = struct {
    file: std.Io.File,
    length:u64=0,
    base:u64=0,
    end:u64=0,
    disk:u64=0,
    cached:u64=0,
    valid:usize=0,

    fn locate(self:*SavedMedia,options:Mp4PipeOptions,offset:u64) !void {
        if(offset<self.base){self.disk=0;self.end=0;}
        while(offset>=self.end){
            try options.check();
            if(self.end!=0) self.disk+=self.end-self.base;
            var header:[16]u8=undefined;
            if(self.disk>=self.length or try self.file.readPositionalAll(options.io,&header,self.disk)!=header.len) return AudioError.TruncatedData;
            self.base=std.mem.readInt(u64,header[0..8],.little);
            self.end=std.mem.readInt(u64,header[8..16],.little);
            self.disk+=header.len;
        }
        if(offset<self.base) return AudioError.TruncatedData;
    }
};

'''+s[j:]
s=s.replace('        if (self.saved == null) {','''        const previous=if(self.saved) |saved| saved.length else 0;
        if(options.storage_limit -| previous < 16 or end-self.position > options.storage_limit-previous-16) return error.TemporaryStorageLimit;
        if (self.saved == null) {''',1).replace('.{ .file = file, .base = self.position, .end = self.position }','.{ .file = file }')
s=s.replace('        const saved = &self.saved.?;\n        while (self.position < end)', '''        const saved = &self.saved.?;
        var header:[16]u8=undefined;
        std.mem.writeInt(u64,header[0..8],self.position,.little);
        std.mem.writeInt(u64,header[8..16],end,.little);
        try saved.file.writePositionalAll(options.io,&header,saved.length);
        saved.length+=header.len;
        if(options.stats) |stats| stats.stored_bytes=saved.length;
        while (self.position < end)''').replace('self.position - saved.base);','saved.length);\n            saved.length+=n;\n            if(options.stats) |stats| stats.stored_bytes=saved.length;').replace('        saved.end = end;\n','')
i=s.index('        if (self.saved) |saved| {',s.index('    fn readAt('));j=s.index('        try self.skipTo(offset);',i)
s=s[:i]+'''        if (self.saved) |*saved| {
            if (offset < self.position) {
                const options=self.pipe.?;
                try saved.locate(options,offset);
                if (len > saved.end - offset) return AudioError.TruncatedData;
                const within=offset-|saved.cached;
                if(offset>=saved.cached and within<=saved.valid and len<=saved.valid-within)
                    return self.packet.items[@intCast(within)..][0..len];
                const size:usize=@intCast(@min(saved.end-offset,@max(len,32768)));
                try self.packet.resize(self.a,size);
                const n = try saved.file.readPositionalAll(options.io,self.packet.items,saved.disk+(offset-saved.base));
                if(options.stats) |stats| stats.reads+=1;
                if (n != size) return AudioError.TruncatedData;
                saved.cached=offset;
                saved.valid=n;
                return self.packet.items[0..len];
            }
            saved.valid=0;
        }
'''+s[j:]
s=s.replace('    return readMovie(a, input, null, options, sink);','    if(options.stats) |stats| stats.*=.{};\n    return readMovie(a, input, null, options, sink);')
p.write_text(s)
p=Path('src/audio.zig')
s=p.read_text().replace('''        const index = std.mem.indexOf(u8, bytes, "moov").? - 4;''','''        var bounded=opts;
        bounded.storage_limit=16;
        source=ShortReader.init(&buf,bytes,37);
        try std.testing.expectError(error.TemporaryStorageLimit,decode(a,&source.interface,bounded,probe.sink()));
        var stats:codecs.aac.ReplayStats=.{};
        bounded.storage_limit=bytes.len;
        bounded.stats=&stats;
        probe.frames=0;
        source=ShortReader.init(&buf,bytes,97);
        _=try decode(a,&source.interface,bounded,probe.sink());
        try std.testing.expect(stats.stored_bytes>16 and stats.stored_bytes<=bytes.len);
        if (std.mem.eql(u8,bytes,@embedFile("fixtures/tone.m4a"))) try std.testing.expectEqual(1,stats.reads);
        const index = std.mem.indexOf(u8, bytes, "moov").? - 4;''')
s=s.replace('    try std.testing.expectEqual(owned.totalSamples(), probe.frames);\n    var iter = tmp.dir.iterate();','''    try std.testing.expectEqual(owned.totalSamples(), probe.frames);
    // The second mdat header lies between two saved payloads.
    std.mem.writeInt(u32,encoded[table+12..][0..4],@intCast(start+extra),.big);
    source=ShortReader.init(&buf,encoded,4093);
    try std.testing.expectError(error.TruncatedData,codecs.aac.decodeM4aPipe(a,&source.interface,.{.io=io_context,.temp_dir=path},probe.sink()));
    var iter = tmp.dir.iterate();''')
p.write_text(s)
p=Path('src/io/temporary.zig')
s=p.read_text().replace('    var nonce: u128 = undefined;','''    if (@import("builtin").os.tag==.linux and @hasField(std.os.linux.O,"TMPFILE")) {
        const linux=std.os.linux;
        const fd=linux.openat(dir.handle,".",.{.ACCMODE=.RDWR,.TMPFILE=true,.DIRECTORY=true,.CLOEXEC=true,.EXCL=true},0o600);
        if(linux.errno(fd)==.SUCCESS) return .{.handle=@intCast(fd),.flags=.{.nonblocking=false}};
        // Filesystems without anonymous files use the protected unlink path.
    }
    var nonce: u128 = undefined;''').replace('    try dir.deleteFile(io, &name);','    errdefer dir.deleteFile(io,&name) catch {};\n    try dir.deleteFile(io, &name);')
p.write_text(s)

