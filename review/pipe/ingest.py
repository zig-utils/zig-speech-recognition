from pathlib import Path
p=Path('src/audio/ingest.zig')
s=p.read_text().replace('Zero-workaround ASR audio ingestion built directly on Pantry `zig-audio`:', 'ASR audio ingestion built directly on `zig-audio`:').replace('AIFF, CAF, plus raw PCM', 'AIFF, plus raw PCM')
i=s.index('    fn read(self: FileSource')
j=s.index('        // Walk RIFF',i)
s=s[:i]+'''    fn decodePipe(self: FileSource, a: std.mem.Allocator, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {
        const regular = if (self.file.stat(self.io)) |st| st.kind == .file else |_| false;
        return self.decodeInput(a, opts, target, regular);
    }

    fn decodeInput(self: FileSource, a: std.mem.Allocator, opts: PreprocessOptions, target: ?MonoSink, regular: bool) !MonoAudio16k {
        var buffer: [32768]u8 = undefined;
        var reader = if (regular) self.file.reader(self.io, &buffer) else self.file.readerStreaming(self.io, &buffer);
        return decodeReader(a, &reader, regular, opts, target) catch |err| switch (err) {
            error.ReadFailed => return reader.err orelse error.ReadFailed,
            error.EndOfStream => return error.InvalidAudio,
            else => return err,
        };
    }

    fn decodeReader(a: std.mem.Allocator, reader: *std.Io.File.Reader, regular: bool, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {
        const input = &reader.interface;
        const kind = audio.AudioFormat.fromMagicBytes(try input.peek(12));
        if (kind == .aiff) {
            const h = try audio.AiffHeader.read(input);
            if (h.channels <= 0 or h.channels > 255 or !std.math.isFinite(h.sample_rate) or h.sample_rate < 1 or h.sample_rate > std.math.maxInt(u32)) return error.InvalidAudio;
            const format = h.getSampleFormat() orelse return error.InvalidAudio;
            const bytes = @as(u64, h.num_frames) * @as(u64, @intCast(h.channels)) * format.bytesPerSample();
            if (bytes > h.data_size) return error.InvalidAudio;
            return readPcm(a, input, format, @intCast(h.channels), @intFromFloat(h.sample_rate), bytes, opts, target);
        }
        if (kind != .wav) {
            var dst = Sink{ .allocator = a, .target = target };
            defer dst.deinit();
            const sink = audio.PcmSink{ .context = &dst, .writeFn = Sink.writeCompressed };
            const result = if (regular and (kind == .m4a or kind == .alac))
                audio.codecs.aac.decodeM4aFile(a, reader, sink)
            else
                audio.decodeCompressedReader(a, input, sink);
            _ = result catch |err| {
                if (dst.consumer_error) |consumer| return consumer;
                return switch (err) {
                    error.SeekRequired, error.PacketTooLarge, error.IndexTooLarge, error.OutOfMemory, error.ReadFailed => err,
                    else => error.InvalidAudio,
                };
            };
            return dst.finish(opts);
        }
        input.toss(12);
        var scratch: [40]u8 = undefined;
'''+s[j:]
s=s.replace('try self.exact(&chunk);','try input.readSliceAll(&chunk);').replace('try self.exact(scratch[0..prefix]);','try input.readSliceAll(scratch[0..prefix]);')
i=s.index('            var skip = size + size % 2 - prefix;')
j=s.index('        const fmt = header',i)
s=s[:i]+'''            try input.discardAll64(size + size % 2 - prefix);
        }
'''+s[j:]
i=s.index('        var dst = Sink',s.index('const fmt = header'))
j=s.index('        return dst.finish(opts);',i)
s=s[:i]+'''        return readPcm(a, input, format, @intCast(fmt.channels), fmt.sample_rate, remaining, opts, target);
    }

    fn readPcm(a: std.mem.Allocator, input: *std.Io.Reader, format: audio.SampleFormat, channels: u8, rate: u32, size: u64, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {
        const stride = @as(usize, channels) * format.bytesPerSample();
        if (stride == 0) return error.InvalidAudio;
        var dst = Sink{ .allocator = a, .target = target };
        defer dst.deinit();
        try dst.stream.configure(a, rate, channels);
        const unknown = size == std.math.maxInt(u64);
        var remaining = size;
        while (remaining != 0) {
            if (remaining < stride) return error.TruncatedPcmFrame;
            input.fill(stride) catch |err| switch (err) {
                error.EndOfStream => {
                    if (input.bufferedLen() != 0) return error.TruncatedPcmFrame;
                    if (!unknown) return error.InvalidAudio;
                    break;
                },
                else => return err,
            };
            const available: usize = @intCast(@min(remaining, input.bufferedLen()));
            const complete = available - available % stride;
            const frame = audio.AudioFrame.initFromData(a, input.buffered()[0..complete], complete / stride, format, channels, rate);
            try dst.write(&frame);
            input.toss(complete);
            remaining -= complete;
        }
'''+s[j:]
s=s.replace('decodeContainer(allocator, bytes, opts, null, null)','decodeContainer(allocator, bytes, opts, null)').replace('decodeContainer(a, data, .{}, null, target)','decodeContainer(a, data, .{}, target)').replace('opts: PreprocessOptions, source: ?FileSource, target:', 'opts: PreprocessOptions, target:').replace('(source == null and bytes.len > max_audio_bytes)','bytes.len > max_audio_bytes').replace('bytes.len, opts, source, target','bytes.len, opts, target')
i=s.index('    if (source) |src|')
j=s.index('    while (reader.readFrames',i)
s=s[:i]+s[j:]
i=s.index('    if (stat.kind != .file)',s.index('fn decodeFile'))
j=s.index('\n}',i)
s=s[:i]+'''    if (target == null and stat.size > max_audio_bytes) return error.StreamTooLong;
    return (FileSource{ .file = file, .io = io }).decodeInput(allocator, opts, target, stat.kind == .file);'''+s[j:]
p.write_text(s)
