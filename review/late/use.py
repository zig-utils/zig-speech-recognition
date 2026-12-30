from pathlib import Path
p=Path('src/audio/ingest.zig')
s=p.read_text().replace('file: struct { io: std.Io, path: []const u8 },','file: struct { io: std.Io, path: []const u8, temp_dir: ?[]const u8 = null },')
s=s.replace('try decodeFile(a, f.io, f.path, .{}, target)', 'try decodeFile(a, f.io, f.path, .{}, target, f.temp_dir)')
s=s.replace('    io: std.Io,\n\n    fn decodePipe', '    io: std.Io,\n    temp_dir: ?[]const u8 = null,\n\n    fn decodePipe')
s=s.replace('return decodeReader(a, &reader, regular, opts, target)', 'return self.decodeReader(a, &reader, regular, opts, target)').replace('fn decodeReader(a: std.mem.Allocator, reader:', 'fn decodeReader(self: FileSource, a: std.mem.Allocator, reader:')
s=s.replace('''            const result = if (regular and (kind == .m4a or kind == .alac))
                audio.codecs.aac.decodeM4aFile(a, reader, sink)
            else
                audio.decodeCompressedReader(a, input, sink);''','''            const result = switch (kind) {
                .m4a, .alac => if (regular)
                    audio.codecs.aac.decodeM4aFile(a, reader, sink)
                else
                    audio.codecs.aac.decodeM4aPipe(a, input, .{
                        .io = self.io,
                        .temp_dir = self.temp_dir,
                        .cancelled = if (target) |consumer| consumer.cancelled else null,
                    }, sink),
                else => audio.decodeCompressedReader(a, input, sink),
            };''')
s=s.replace('                    error.SeekRequired, error.PacketTooLarge, error.IndexTooLarge, error.OutOfMemory, error.ReadFailed => err,','''                    error.SeekRequired, error.PacketTooLarge, error.IndexTooLarge, error.OutOfMemory, error.ReadFailed, error.Cancelled, error.Canceled, error.NoSpaceLeft, error.DiskQuota, error.InputOutput => err,
                    error.TemporaryFileUnavailable, error.AccessDenied, error.PermissionDenied, error.ReadOnlyFileSystem, error.FileNotFound, error.NotDir, error.PathAlreadyExists, error.EnvironmentVariableMissing => error.TemporaryFileUnavailable,''')
s=s.replace('decodeFile(allocator, io, path, opts, null);','decodeFile(allocator, io, path, opts, null, null);').replace('path: []const u8, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {','path: []const u8, opts: PreprocessOptions, target: ?MonoSink, temp_dir: ?[]const u8) !MonoAudio16k {')
s=s.replace('FileSource{ .file = file, .io = io }','FileSource{ .file = file, .io = io, .temp_dir = temp_dir }')
p.write_text(s)
p=Path('src/main.zig')
s=p.read_text().replace('powered by Pantry `zig-cli`','powered by `zig-cli`')
s=s.replace('''    if (std.mem.eql(u8, path, "-")) return .{ .pipe = .{ .file = std.Io.File.stdin(), .io = app.io } };
    return .{ .file = .{ .io = app.io, .path = path } };''','''    const env = app.environ_map;
    const temp_dir = env.get("TMPDIR") orelse if (@import("builtin").os.tag == .windows) env.get("TEMP") orelse env.get("TMP") else null;
    if (std.mem.eql(u8, path, "-")) return .{ .pipe = .{ .file = std.Io.File.stdin(), .io = app.io, .temp_dir = temp_dir } };
    return .{ .file = .{ .io = app.io, .path = path, .temp_dir = temp_dir } };''')
s=s.replace('        error.SeekRequired => ctx.setDiagnostic("The container requires a backward seek. A pipe needs its audio index and configuration before the media."),','''        error.SeekRequired => ctx.setDiagnostic("The container requires a backward seek outside the buffered MP4 media."),
        error.TemporaryFileUnavailable => ctx.setDiagnostic("Cannot open private temporary storage for MP4 media preceding the index."),
        error.NoSpaceLeft, error.DiskQuota => ctx.setDiagnostic("Insufficient disk space for temporary MP4 media."),''')
p.write_text(s)
