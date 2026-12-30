from pathlib import Path

p=Path('src/audio/ingest.zig')
s=p.read_text().replace('    pipe: FileSource,','    pipe: FileSource,\n    reader: ReaderSource,').replace('            .pipe => |f| _ = try f.decodePipe(a, .{}, target),','''            .pipe => |f| _ = try f.decodePipe(a, .{}, target),
            .reader=>|f| _=try f.decodeReader(a,null,.{},target),''')
s=s.replace('    file: std.Io.File,\n    io: std.Io,','    file: std.Io.File,\n    io: std.Io,\n    storage_limit:u64=std.math.maxInt(u64),')
s=s.replace('        return self.decodeReader(a, &reader, regular, opts, target) catch |err| switch (err) {','''        const src=ReaderSource{.io=self.io,.input=&reader.interface,.temp_dir=self.temp_dir,.storage_limit=self.storage_limit};
        const seekable=if(regular) &reader else null;
        const decoded=if(target!=null and target.?.cancelled!=null)
            audio.interruptible.run(self.io,target.?.cancelled.?,ReaderSource.decodeReader,.{src,a,seekable,opts,target})
        else src.decodeReader(a,seekable,opts,target);
        return decoded catch |err| switch (err) {''')
s=s.replace('''    fn decodeReader(self: FileSource, a: std.mem.Allocator, reader: *std.Io.File.Reader, regular: bool, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {
        const input = &reader.interface;''','''};

/// A borrowed forward-only reader. Encoded input is probed incrementally.
/// Raw PCM uses complete interleaved frames and shares the same resampler.
pub const ReaderSource=struct {
    input:*std.Io.Reader,
    io:std.Io,
    temp_dir:?[]const u8=null,
    storage_limit:u64=std.math.maxInt(u64),
    raw:?struct{rate:u32,channels:u8}=null,

    fn decodeReader(self: ReaderSource, a: std.mem.Allocator, reader: ?*std.Io.File.Reader, opts: PreprocessOptions, target: ?MonoSink) anyerror!MonoAudio16k {
        const input = self.input;
        if(self.raw) |pcm| {
            if(pcm.rate==0 or pcm.channels==0) return error.InvalidAudioFormat;
            return readPcm(a,input,.s16le,pcm.channels,pcm.rate,std.math.maxInt(u64),opts,target);
        }''')
s=s.replace('.m4a, .alac => if (regular)\n                    audio.codecs.aac.decodeM4aFile(a, reader, sink)', '.m4a, .alac => if (reader) |file|\n                    audio.codecs.aac.decodeM4aFile(a, file, sink)').replace('.cancelled = if (target) |consumer| consumer.cancelled else null,','.storage_limit=self.storage_limit,')
s=s.replace('error.SeekRequired, error.PacketTooLarge','error.TemporaryStorageLimit, error.SeekRequired, error.PacketTooLarge')
s=s.replace('        if (stride == 0) return error.InvalidAudio;\n        var dst = Sink', '        if (stride == 0 or stride>input.buffer.len) return error.InvalidAudio;\n        var dst = Sink')
p.write_text(s)

