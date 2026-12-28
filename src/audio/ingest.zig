//! ASR audio ingestion built directly on `zig-audio`:
//! Decodes WAV/RF64, FLAC, MP3, OGG (Vorbis & Opus), MP4/M4A (AAC-LC & ALAC), WebM/Matroska,
//! AIFF, plus raw PCM (`s16le`, `f32le`), downmixes to mono, resamples via `zig-audio`'s
//! anti-aliased 32-tap sinc `Resampler` to 16,000 Hz float32, and applies optional DC removal,
//! 80 Hz speech high-pass filtering, and RMS normalization.
const std = @import("std");
const builtin = @import("builtin");
const audio = @import("audio");

pub const max_audio_bytes: usize = 512 * 1024 * 1024; // 512 MiB cap
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Dialogue honors a WAV speaker mask, drops LFE, favors front center
/// and follows the left channel during sustained stereo phase cancellation.
pub const Mix = union(enum) { mean, dialogue, channel: u8 };
pub const PreprocessOptions = struct {
    track_id: ?u64 = null,
    mix: Mix = .dialogue,
    remove_dc: bool = true,
    highpass_80hz: bool = false,
    normalize_peak: bool = false,
    /// Normalize speech loudness toward target RMS (`-20 dBFS ~= 0.10`) with soft limiter to prevent clipping.
    normalize_rms: bool = false,
};

pub const MonoAudio16k = struct {
    samples: []f32,
    original_sample_rate: u32,
    original_channels: u8,

    pub fn deinit(self: *const MonoAudio16k, allocator: std.mem.Allocator) void {
        allocator.free(self.samples);
    }

    pub fn durationMs(self: *const MonoAudio16k) u32 {
        return @intCast((self.samples.len * 1000) / TARGET_SAMPLE_RATE);
    }
};

/// Decode any audio container/codec supported by `zig-audio` into canonical 16 kHz mono float32.
pub fn loadMono16kFromBytes(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    opts: PreprocessOptions,
) !MonoAudio16k {
    return decodeContainer(allocator, bytes, opts, null);
}

/// A synchronous consumer. The slice is valid until write returns.
pub const MonoSink = struct {
    track_id: ?u64 = null,
    mix: Mix = .dialogue,
    ctx: *anyopaque,
    cancelled: ?*const std.atomic.Value(bool) = null,
    write: *const fn (*anyopaque, []const f32) anyerror!void,

    pub fn send(self: MonoSink, samples: []const f32) !void {
        if (self.cancelled) |flag| if (flag.load(.acquire)) return error.Cancelled;
        if (samples.len != 0) try self.write(self.ctx, samples);
    }
};

/// Input is borrowed throughout the call. No source-rate or target-rate
/// recording is owned by the streaming path.
pub const Source = union(enum) {
    file: struct { io: std.Io, path: []const u8, temp_dir: ?[]const u8 = null },
    pipe: FileSource,
    reader: ReaderSource,
    bytes: []const u8,
    f32_pcm: struct { samples: []const f32, rate: u32, channels: u8 },
    s16le: struct { bytes: []const u8, rate: u32, channels: u8 },
    mono: []const f32,

    pub fn stream(self: Source, a: std.mem.Allocator, target: MonoSink) !void {
        switch (self) {
            .bytes => |data| _ = try decodeContainer(a, data, .{}, target),
            .pipe => |f| _ = try f.decodePipe(a, .{}, target),
            .reader => |f| _ = try f.decodeReader(a, null, .{}, target),
            .file => |f| _ = try decodeFile(a, f.io, f.path, .{}, target, f.temp_dir),
            .mono => |samples| {
                var rest = samples;
                while (rest.len > 0) {
                    const n = @min(8192, rest.len);
                    try validateSamples(rest[0..n]);
                    try target.send(rest[0..n]);
                    rest = rest[n..];
                }
            },
            .f32_pcm => |f| {
                if (f.channels == 0 or f.rate == 0 or f.samples.len == 0) return error.InvalidAudio;
                if (f.samples.len % f.channels != 0) return error.TruncatedPcmFrame;
                var dst = Sink{ .allocator = a, .target = target, .mix = target.mix };
                defer dst.deinit();
                try Sink.writeCompressed(&dst, f.samples, .{ .sample_rate = f.rate, .channels = f.channels });
                _ = try dst.finish(.{});
            },
            .s16le => |f| {
                if (f.channels == 0 or f.rate == 0 or f.bytes.len == 0) return error.InvalidAudio;
                const stride = @as(usize, f.channels) * 2;
                if (f.bytes.len % stride != 0) return error.TruncatedPcmFrame;
                var dst = Sink{ .allocator = a, .target = target, .mix = target.mix };
                defer dst.deinit();
                try dst.stream.configure(a, f.rate, f.channels);
                var rest = f.bytes;
                while (rest.len != 0) {
                    const n = @min(8192, rest.len / stride);
                    const mono = try dst.stream.frames.addManyAsSlice(a, n);
                    try mixS16(mono, rest[0 .. n * stride], f.channels, dst.mix, &dst.stereo);
                    try dst.drain(false);
                    rest = rest[n * stride ..];
                }
                _ = try dst.finish(.{});
            },
        }
    }

    /// Filtering is continuous. Only level measurement needs a whole block.
    pub fn conditioned(self: Source, a: std.mem.Allocator, opts: PreprocessOptions, target: MonoSink) !void {
        if (!opts.remove_dc and !opts.normalize_peak and !opts.normalize_rms and !opts.highpass_80hz) return self.stream(a, .{ .ctx = target.ctx, .write = target.write, .cancelled = target.cancelled, .track_id = opts.track_id, .mix = opts.mix });
        var pre = Conditioner{ .a = a, .opts = opts, .target = target };
        defer pre.samples.deinit(a);
        try self.stream(a, .{ .track_id = opts.track_id, .mix = opts.mix, .ctx = &pre, .write = Conditioner.push, .cancelled = target.cancelled });
        try pre.flush();
    }

    /// Language detection only consumes the first model window.
    pub fn prefix(self: Source, a: std.mem.Allocator, limit: usize) ![]f32 {
        const Head = struct {
            data: []f32,
            used: usize = 0,
            fn write(ctx: *anyopaque, samples: []const f32) !void {
                const head: *@This() = @ptrCast(@alignCast(ctx));
                const n = @min(samples.len, head.data.len - head.used);
                @memcpy(head.data[head.used..][0..n], samples[0..n]);
                head.used += n;
                if (head.used == head.data.len) return error.PrefixComplete;
            }
        };
        var head = Head{ .data = try a.alloc(f32, limit) };
        errdefer a.free(head.data);
        self.stream(a, .{ .ctx = &head, .write = Head.write }) catch |err| if (err != error.PrefixComplete) return err;
        const result = try a.realloc(head.data, head.used);
        applyPreprocess(result, .{});
        return result;
    }
};

pub const FileSource = struct {
    file: std.Io.File,
    io: std.Io,
    storage_limit: u64 = std.math.maxInt(u64),
    temp_dir: ?[]const u8 = null,

    fn decodePipe(self: FileSource, a: std.mem.Allocator, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {
        const regular = if (self.file.stat(self.io)) |st| st.kind == .file else |_| false;
        return self.decodeInput(a, opts, target, regular);
    }

    fn decodeInput(self: FileSource, a: std.mem.Allocator, opts: PreprocessOptions, target: ?MonoSink, regular: bool) !MonoAudio16k {
        var buffer: [32768]u8 = undefined;
        var reader = if (regular) self.file.reader(self.io, &buffer) else self.file.readerStreaming(self.io, &buffer);
        const src = ReaderSource{ .io = self.io, .input = &reader.interface, .temp_dir = self.temp_dir, .storage_limit = self.storage_limit };
        const seekable = if (regular) &reader else null;
        const decoded = if (target != null and target.?.cancelled != null)
            audio.interruptible.run(self.io, target.?.cancelled.?, ReaderSource.decodeReader, .{ src, a, seekable, opts, target })
        else
            src.decodeReader(a, seekable, opts, target);
        return decoded catch |err| switch (err) {
            error.ReadFailed => return reader.err orelse error.ReadFailed,
            error.EndOfStream => return error.InvalidAudio,
            else => return err,
        };
    }
};

/// A borrowed forward-only reader. Encoded input is probed incrementally.
/// Raw PCM uses complete interleaved frames and shares the same resampler.
pub const ReaderSource = struct {
    input: *std.Io.Reader,
    io: std.Io,
    temp_dir: ?[]const u8 = null,
    storage_limit: u64 = std.math.maxInt(u64),
    raw: ?struct { rate: u32, channels: u8 } = null,

    fn decodeReader(self: ReaderSource, a: std.mem.Allocator, reader: ?*std.Io.File.Reader, opts: PreprocessOptions, target: ?MonoSink) anyerror!MonoAudio16k {
        if (target) |t| if (t.cancelled) |flag| {
            var buffer: [32768]u8 = undefined;
            var guard = Checked{ .input = self.input, .flag = flag, .reader = .{ .buffer = &buffer, .seek = 0, .end = 0, .vtable = &.{ .stream = Checked.stream } } };
            var source = self;
            source.input = &guard.reader;
            return source.decodeBody(a, reader, opts, target) catch |err| {
                if (flag.load(.acquire)) return error.Cancelled;
                return err;
            };
        };
        return self.decodeBody(a, reader, opts, target);
    }

    // Check at source boundaries as well as at PCM delivery. Container
    // parsers can skip arbitrarily many metadata bytes before the first frame.
    const Checked = struct {
        input: *std.Io.Reader,
        flag: *const std.atomic.Value(bool),
        reader: std.Io.Reader,
        fn stream(r: *std.Io.Reader, w: *std.Io.Writer, limit: std.Io.Limit) std.Io.Reader.StreamError!usize {
            const self: *Checked = @fieldParentPtr("reader", r);
            if (self.flag.load(.acquire)) return error.ReadFailed;
            return self.input.stream(w, .limited(limit.minInt(32768)));
        }
    };

    fn decodeBody(self: ReaderSource, a: std.mem.Allocator, reader: ?*std.Io.File.Reader, opts: PreprocessOptions, target: ?MonoSink) anyerror!MonoAudio16k {
        const input = self.input;
        if (self.raw) |pcm| {
            if (pcm.rate == 0 or pcm.channels == 0) return error.InvalidAudioFormat;
            return readPcm(a, input, .s16le, pcm.channels, pcm.rate, std.math.maxInt(u64), opts, target);
        }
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
            var dst = Sink{ .allocator = a, .target = target, .mix = if (target) |t| t.mix else opts.mix };
            defer dst.deinit();
            const sink = audio.PcmSink{ .track_id = if (target) |t| t.track_id else opts.track_id, .context = &dst, .writeFn = Sink.writeCompressed };
            const result = switch (kind) {
                .m4a, .alac => if (reader) |file|
                    audio.codecs.aac.decodeM4aFile(a, file, sink)
                else
                    audio.codecs.aac.decodeM4aPipe(a, input, .{
                        .io = self.io,
                        .temp_dir = self.temp_dir,
                        .storage_limit = self.storage_limit,
                    }, sink),
                else => audio.decodeCompressedReader(a, input, sink),
            };
            _ = result catch |err| {
                if (dst.consumer_error) |consumer| return consumer;
                return switch (err) {
                    error.TrackNotFound, error.StreamFormatChanged, error.UnsupportedTimeline, error.TemporaryStorageLimit, error.SeekRequired, error.PacketTooLarge, error.IndexTooLarge, error.OutOfMemory, error.ReadFailed, error.Cancelled, error.Canceled, error.NoSpaceLeft, error.DiskQuota, error.InputOutput => err,
                    error.TemporaryFileUnavailable, error.AccessDenied, error.PermissionDenied, error.ReadOnlyFileSystem, error.FileNotFound, error.NotDir, error.PathAlreadyExists, error.EnvironmentVariableMissing => error.TemporaryFileUnavailable,
                    else => error.InvalidAudio,
                };
            };
            return dst.finish(opts);
        }
        return readWave(a, input, opts, target);
    }

    fn skip(input: *std.Io.Reader, n: u64, target: ?MonoSink) !void {
        var left = n;
        while (left > 0) {
            if (target) |t| try t.send(&.{});
            const part = @min(left, 32768);
            try input.discardAll64(part);
            left -= part;
        }
    }

    fn readWave(a: std.mem.Allocator, input: *std.Io.Reader, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {
        const riff = try input.take(12);
        if (!std.mem.eql(u8, riff[8..12], "WAVE")) return error.InvalidAudio;
        const unknown = std.math.maxInt(u32);
        const declared = std.mem.readInt(u32, riff[4..8], .little);
        var left: ?u64 = if (declared == unknown) null else if (declared >= 4) declared - 4 else return error.InvalidAudio;
        var dst = Sink{ .allocator = a, .target = target, .mix = if (target) |t| t.mix else opts.mix };
        defer dst.deinit();
        var sample_format: ?audio.SampleFormat = null;
        var extended: ?u64 = null;
        var payload = false;
        while (left == null or left.? != 0) {
            if (target) |t| try t.send(&.{});
            if (left != null and left.? < 8) return error.InvalidAudio;
            var chunk: [8]u8 = undefined;
            const n = try input.readSliceShort(&chunk);
            if (n == 0 and left == null) break;
            if (n != 8) return error.InvalidAudio;
            const id = chunk[0..4];
            const data = std.mem.eql(u8, id, "data");
            var size: u64 = std.mem.readInt(u32, chunk[4..8], .little);
            if (data and size == unknown) {
                size = extended orelse if (left) |rem| rem - 8 else std.math.maxInt(u64);
                extended = null;
            }
            const open = size == std.math.maxInt(u64) and left == null;
            if (!open and size > std.math.maxInt(u64) - 9) return error.InvalidAudio;
            const total = if (open) 0 else 8 + size + size % 2;
            if (left) |rem| {
                if (total > rem) return error.InvalidAudio;
                left = rem - total;
            }
            if (data) {
                try feedPcm(&dst, input, sample_format orelse return error.InvalidAudio, size);
                payload = true;
                if (open) break;
                if (size % 2 != 0) try input.discardAll(1);
                continue;
            }
            var scratch: [40]u8 = undefined;
            const prefix: usize = @intCast(@min(size, scratch.len));
            try input.readSliceAll(scratch[0..prefix]);
            if (std.mem.eql(u8, id, "fmt ")) {
                if (sample_format != null or size < 16) return error.InvalidAudio;
                var code = std.mem.readInt(u16, scratch[0..2], .little);
                const channels = std.mem.readInt(u16, scratch[2..4], .little);
                const bits = std.mem.readInt(u16, scratch[14..16], .little);
                if (code == 0xfffe) {
                    if (size < 40) return error.InvalidAudio;
                    const extension = std.mem.readInt(u16, scratch[16..18], .little);
                    if (extension < 22 or extension > size - 18) return error.InvalidAudio;
                    if (!std.mem.eql(u8, scratch[26..40], "\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71")) return error.InvalidAudio;
                    code = std.mem.readInt(u16, scratch[24..26], .little);
                    const valid = std.mem.readInt(u16, scratch[18..20], .little);
                    if (valid == 0 or valid > bits or (code != 1 and (code != 3 or valid != bits))) return error.InvalidAudio;
                    // Valid PCM bits are left justified in the container.
                    const mask = std.mem.readInt(u32, scratch[20..24], .little);
                    if (mask != 0 and @popCount(mask) != channels) return error.InvalidAudio;
                    dst.channel_mask = mask;
                }
                const fmt = audio.WavHeader{ .format_code = code, .channels = channels, .bits_per_sample = bits, .sample_rate = std.mem.readInt(u32, scratch[4..8], .little), .byte_rate = std.mem.readInt(u32, scratch[8..12], .little), .block_align = std.mem.readInt(u16, scratch[12..14], .little), .data_size = 0, .data_offset = 0, .num_samples = null };
                if (channels == 0 or channels > 255 or fmt.sample_rate == 0) return error.InvalidAudio;
                sample_format = fmt.getSampleFormat() orelse return error.InvalidAudio;
                if (@as(usize, channels) * sample_format.?.bytesPerSample() != fmt.block_align) return error.InvalidAudio;
                try dst.stream.configure(a, fmt.sample_rate, @intCast(channels));
            } else if (std.mem.eql(u8, id, "ds64")) {
                if (size < 28 or payload) return error.InvalidAudio;
                const length = std.mem.readInt(u64, scratch[0..8], .little);
                if (length != 0 and length != std.math.maxInt(u64)) {
                    if (length < 4 + total) return error.InvalidAudio;
                    left = length - 4 - total;
                }
                extended = std.mem.readInt(u64, scratch[8..16], .little);
            } else if (std.mem.eql(u8, id, "LIST") and size >= 4 and std.mem.eql(u8, scratch[0..4], "wavl")) return error.UnsupportedWaveList;
            try skip(input, size + size % 2 - prefix, target);
        }
        if (!payload) return error.InvalidAudio;
        return dst.finish(opts);
    }

    fn readPcm(a: std.mem.Allocator, input: *std.Io.Reader, format: audio.SampleFormat, channels: u8, rate: u32, size: u64, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {
        var dst = Sink{ .allocator = a, .target = target, .mix = if (target) |t| t.mix else opts.mix };
        defer dst.deinit();
        try dst.stream.configure(a, rate, channels);
        try feedPcm(&dst, input, format, size);
        return dst.finish(opts);
    }

    fn feedPcm(dst: *Sink, input: *std.Io.Reader, format: audio.SampleFormat, size: u64) !void {
        const a = dst.allocator;
        const channels = dst.stream.channels;
        const rate = dst.stream.rate;
        const stride = @as(usize, channels) * format.bytesPerSample();
        if (stride == 0 or stride > input.buffer.len) return error.InvalidAudio;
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
    }
};

fn decodeContainer(allocator: std.mem.Allocator, bytes: []const u8, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {
    if (bytes.len == 0 or bytes.len > max_audio_bytes) return error.InvalidAudio;

    switch (audio.AudioFormat.fromMagicBytes(bytes)) {
        .wav => {
            var input = std.Io.Reader.fixed(bytes);
            return ReaderSource.readWave(allocator, &input, opts, target) catch |err| switch (err) {
                error.EndOfStream => error.InvalidAudio,
                else => err,
            };
        },
        .aiff => {
            var reader = audio.AiffReader.fromMemory(allocator, bytes) catch return error.InvalidAudio;
            const rate = reader.header.sample_rate;
            if (!std.math.isFinite(rate) or rate < 1 or rate > std.math.maxInt(u32)) return error.InvalidAudio;
            return readFrames(allocator, &reader, reader.header.num_frames, @intFromFloat(rate), bytes.len, opts, target);
        },
        else => {},
    }

    var dst = Sink{ .allocator = allocator, .target = target, .mix = if (target) |t| t.mix else opts.mix };
    defer dst.deinit();
    _ = audio.decodeCompressed(allocator, bytes, .{ .track_id = if (target) |t| t.track_id else opts.track_id, .context = &dst, .writeFn = Sink.writeCompressed }) catch |err| switch (err) {
        error.OutOfMemory, error.TrackNotFound, error.StreamFormatChanged, error.UnsupportedTimeline => return err,
        else => return dst.consumer_error orelse error.InvalidAudio,
    };
    return dst.finish(opts);
}

fn readFrames(a: std.mem.Allocator, reader: anytype, count: u64, rate: u32, size: usize, opts: PreprocessOptions, target: ?MonoSink) !MonoAudio16k {
    const ch = reader.header.channels;
    if (ch <= 0 or ch > 255 or count > size / @as(usize, @intCast(ch))) return error.InvalidAudio;
    var dst = try Sink.init(a, count, rate, @intCast(ch), target);
    defer dst.deinit();
    while (reader.readFrames(8192) catch return error.InvalidAudio) |f| {
        var frame = f;
        defer frame.deinit();
        try dst.write(&frame);
    }
    return dst.finish(opts);
}

const Sink = struct {
    allocator: std.mem.Allocator,
    stream: PcmStream = .{},
    output: std.ArrayList(f32) = .empty,
    expected: ?usize = null,
    target: ?MonoSink = null,
    delivered: usize = 0,
    consumer_error: ?anyerror = null,
    channel_mask: u32 = 0,
    mix: Mix = .dialogue,
    stereo: Stereo = .{},

    fn init(a: std.mem.Allocator, count: u64, rate: u32, channels: u8, target: ?MonoSink) !Sink {
        if (count == 0 or rate == 0 or channels == 0) return error.InvalidAudio;
        const len = (@as(u128, count) * TARGET_SAMPLE_RATE + rate - 1) / rate;
        if (len > std.math.maxInt(usize) or (target == null and len > max_audio_bytes)) return error.InvalidAudio;
        var self = Sink{ .allocator = a, .expected = @intCast(len), .target = target };
        errdefer self.deinit();
        try self.stream.configure(a, rate, channels);
        if (target == null) try self.output.ensureTotalCapacityPrecise(a, @intCast(len));
        return self;
    }

    fn deinit(self: *Sink) void {
        self.stream.deinit(self.allocator);
        self.output.deinit(self.allocator);
    }

    fn drain(self: *Sink, final: bool) !void {
        const n = self.stream.available(final);
        defer self.stream.compact();
        if (self.target) |target| {
            var left = n;
            while (left > 0) {
                const size = @min(left, 8192);
                try self.output.resize(self.allocator, size);
                self.stream.render(self.output.items);
                try validateSamples(self.output.items);
                target.send(self.output.items) catch |err| {
                    self.consumer_error = err;
                    return err;
                };
                self.delivered = try std.math.add(usize, self.delivered, size);
                left -= size;
            }
            // Even a downsampling block with no output can release old history.
            if (n == 0) self.stream.render(&.{});
            return;
        }
        if (n > (self.expected orelse max_audio_bytes) - self.output.items.len) return error.InvalidAudio;
        const out = try self.output.addManyAsSlice(self.allocator, n);
        self.stream.render(out);
    }

    /// Consume borrowed native floats before the decoder reuses its packet buffer.
    fn writeCompressed(ctx: *anyopaque, samples: []const f32, format: audio.PcmFormat) !void {
        const self: *Sink = @ptrCast(@alignCast(ctx));
        const a = self.allocator;
        const channels = format.channels;
        try self.stream.configure(a, format.sample_rate, channels);
        if (samples.len % channels != 0) return error.InvalidAudio;
        var remaining = samples;
        while (remaining.len != 0) {
            const n = @min(8192, remaining.len / channels);
            const block = remaining[0 .. n * channels];
            const mono = try self.stream.frames.addManyAsSlice(a, n);
            try mixF32(mono, block, channels, self.mix, &self.stereo);
            try validateSamples(mono);
            try self.drain(false);
            remaining = remaining[block.len..];
        }
    }

    fn write(self: *Sink, frame: *const audio.AudioFrame) !void {
        const a = self.allocator;
        var start: usize = 0;
        while (start < frame.num_samples) {
            const n: usize = @intCast(@min(8192, frame.num_samples - start));
            const mono = try self.stream.frames.addManyAsSlice(a, n);
            if (self.mix == .channel) {
                const c = self.mix.channel;
                if (c >= frame.channels) return error.InvalidChannel;
                for (mono, 0..) |*v, i| v.* = frame.getSampleF32(start + i, c);
            } else if (self.mix == .dialogue and self.channel_mask != 0 and frame.channels > 2) {
                for (mono, 0..) |*v, i| {
                    var mask = self.channel_mask;
                    var sum: f32 = 0;
                    var scale: f32 = 0;
                    for (0..frame.channels) |c| {
                        const bit = @ctz(mask);
                        mask &= mask - 1;
                        const w: f32 = switch (bit) {
                            2 => 1,
                            3 => 0,
                            0, 1 => 0.5,
                            else => 0.25,
                        };
                        sum += w * frame.getSampleF32(start + i, @intCast(c));
                        scale += w;
                    }
                    v.* = sum / @max(1, scale);
                }
            } else if (frame.is_planar and frame.channels > 1) {
                for (mono, 0..) |*v, i| {
                    var sum: f32 = 0;
                    for (0..frame.channels) |c| sum += frame.getSampleF32(start + i, @intCast(c));
                    v.* = sum / @as(f32, @floatFromInt(frame.channels));
                }
            } else {
                var slice = frame.*;
                slice.data = frame.data[start * frame.channels * frame.format.bytesPerSample() ..];
                slice.num_samples = n;
                extractFrameToMono(&slice, mono);
            }
            if (frame.channels == 2 and self.mix == .dialogue) {
                for (mono, 0..) |*v, i| v.* = self.stereo.protect(v.*, frame.getSampleF32(start + i, 0));
            }
            try validateSamples(mono);
            try self.drain(false);
            start += n;
        }
    }

    fn finish(self: *Sink, opts: PreprocessOptions) !MonoAudio16k {
        try self.drain(true);
        if (self.target != null) {
            if (self.delivered == 0 or (self.expected != null and self.delivered != self.expected.?)) return error.InvalidAudio;
            return .{ .samples = &.{}, .original_sample_rate = self.stream.rate, .original_channels = self.stream.channels };
        }
        if (self.output.items.len == 0 or (self.expected != null and self.output.items.len != self.expected.?)) return error.InvalidAudio;
        try validateSamples(self.output.items);
        applyPreprocess(self.output.items, opts);
        return .{ .samples = try self.output.toOwnedSlice(self.allocator), .original_sample_rate = self.stream.rate, .original_channels = self.stream.channels };
    }
};

/// Bulk 8-wide SIMD `AudioFrame` -> mono `f32` extraction (10-20x faster than per-sample
/// `getSampleF32` switching for WAV/FLAC/MP3/Vorbis/Opus/AAC/M4A/WebM!).
pub fn extractFrameToMono(f: *const audio.AudioFrame, dst: []f32) void {
    const n = dst.len;
    if (n == 0) return;
    const V8 = @Vector(8, f32);

    if (comptime builtin.cpu.arch.endian() == .little) {
        if (f.format == .s16le) {
            if (f.channels == 1 and f.data.len >= n * 2) {
                const inv: f32 = 1.0 / 32768.0;
                const inv_v: V8 = @splat(inv);
                var i: usize = 0;
                while (i + 8 <= n) : (i += 8) {
                    var raw: [8]i16 = undefined;
                    @memcpy(std.mem.asBytes(&raw), f.data[i * 2 ..][0..16]);
                    dst[i..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i16), raw))) * inv_v;
                }
                while (i < n) : (i += 1) {
                    dst[i] = @as(f32, @floatFromInt(std.mem.readInt(i16, f.data[i * 2 ..][0..2], .little))) * inv;
                }
                return;
            } else if (f.channels == 2 and f.data.len >= n * 4) {
                const inv: f32 = 1.0 / 65536.0;
                const inv_v: V8 = @splat(inv);
                var i: usize = 0;
                if (!f.is_planar) {
                    while (i + 8 <= n) : (i += 8) {
                        var raw0: [8]i16 = undefined;
                        var raw1: [8]i16 = undefined;
                        @memcpy(std.mem.asBytes(&raw0), f.data[i * 4 ..][0..16]);
                        @memcpy(std.mem.asBytes(&raw1), f.data[i * 4 + 16 ..][0..16]);
                        const f0: V8 = @floatFromInt(@as(@Vector(8, i16), raw0));
                        const f1: V8 = @floatFromInt(@as(@Vector(8, i16), raw1));
                        const left = @shuffle(f32, f0, f1, [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 });
                        const right = @shuffle(f32, f0, f1, [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 });
                        dst[i..][0..8].* = (left + right) * inv_v;
                    }
                    while (i < n) : (i += 1) {
                        const l = std.mem.readInt(i16, f.data[i * 4 ..][0..2], .little);
                        const r = std.mem.readInt(i16, f.data[i * 4 + 2 ..][0..2], .little);
                        dst[i] = (@as(f32, @floatFromInt(l)) + @as(f32, @floatFromInt(r))) * inv;
                    }
                } else {
                    const plane_bytes = n * 2;
                    while (i + 8 <= n) : (i += 8) {
                        var rl: [8]i16 = undefined;
                        var rr: [8]i16 = undefined;
                        @memcpy(std.mem.asBytes(&rl), f.data[i * 2 ..][0..16]);
                        @memcpy(std.mem.asBytes(&rr), f.data[plane_bytes + i * 2 ..][0..16]);
                        dst[i..][0..8].* = (@as(V8, @floatFromInt(@as(@Vector(8, i16), rl))) + @as(V8, @floatFromInt(@as(@Vector(8, i16), rr)))) * inv_v;
                    }
                    while (i < n) : (i += 1) {
                        const l = std.mem.readInt(i16, f.data[i * 2 ..][0..2], .little);
                        const r = std.mem.readInt(i16, f.data[plane_bytes + i * 2 ..][0..2], .little);
                        dst[i] = (@as(f32, @floatFromInt(l)) + @as(f32, @floatFromInt(r))) * inv;
                    }
                }
                return;
            }
        } else if (f.format == .f32le) {
            if (f.channels == 1 and f.data.len >= n * 4) {
                @memcpy(std.mem.sliceAsBytes(dst), f.data[0 .. n * 4]);
                return;
            } else if (f.channels == 2 and f.data.len >= n * 8) {
                const half_v: V8 = @splat(0.5);
                var i: usize = 0;
                if (!f.is_planar) {
                    while (i + 8 <= n) : (i += 8) {
                        var r0: [8]f32 = undefined;
                        var r1: [8]f32 = undefined;
                        @memcpy(std.mem.asBytes(&r0), f.data[i * 8 ..][0..32]);
                        @memcpy(std.mem.asBytes(&r1), f.data[i * 8 + 32 ..][0..32]);
                        const f0: V8 = r0;
                        const f1: V8 = r1;
                        const left = @shuffle(f32, f0, f1, [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 });
                        const right = @shuffle(f32, f0, f1, [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 });
                        dst[i..][0..8].* = (left + right) * half_v;
                    }
                    while (i < n) : (i += 1) {
                        const l: f32 = @bitCast(std.mem.readInt(u32, f.data[i * 8 ..][0..4], .little));
                        const r: f32 = @bitCast(std.mem.readInt(u32, f.data[i * 8 + 4 ..][0..4], .little));
                        dst[i] = 0.5 * (l + r);
                    }
                } else {
                    const plane_bytes = n * 4;
                    while (i + 8 <= n) : (i += 8) {
                        var rl: [8]f32 = undefined;
                        var rr: [8]f32 = undefined;
                        @memcpy(std.mem.asBytes(&rl), f.data[i * 4 ..][0..32]);
                        @memcpy(std.mem.asBytes(&rr), f.data[plane_bytes + i * 4 ..][0..32]);
                        dst[i..][0..8].* = (@as(V8, rl) + @as(V8, rr)) * half_v;
                    }
                    while (i < n) : (i += 1) {
                        const l: f32 = @bitCast(std.mem.readInt(u32, f.data[i * 4 ..][0..4], .little));
                        const r: f32 = @bitCast(std.mem.readInt(u32, f.data[plane_bytes + i * 4 ..][0..4], .little));
                        dst[i] = 0.5 * (l + r);
                    }
                }
                return;
            }
        } else if (f.format == .s32le) {
            if (f.channels == 1 and f.data.len >= n * 4) {
                const inv: f32 = 1.0 / 2147483648.0;
                const inv_v: V8 = @splat(inv);
                var i: usize = 0;
                while (i + 8 <= n) : (i += 8) {
                    var raw: [8]i32 = undefined;
                    @memcpy(std.mem.asBytes(&raw), f.data[i * 4 ..][0..32]);
                    dst[i..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i32), raw))) * inv_v;
                }
                while (i < n) : (i += 1) {
                    dst[i] = @as(f32, @floatFromInt(std.mem.readInt(i32, f.data[i * 4 ..][0..4], .little))) * inv;
                }
                return;
            } else if (f.channels == 2 and f.data.len >= n * 8) {
                const inv: f32 = 0.5 / 2147483648.0;
                const inv_v: V8 = @splat(inv);
                var i: usize = 0;
                if (!f.is_planar) {
                    while (i + 8 <= n) : (i += 8) {
                        var raw0: [8]i32 = undefined;
                        var raw1: [8]i32 = undefined;
                        @memcpy(std.mem.asBytes(&raw0), f.data[i * 8 ..][0..32]);
                        @memcpy(std.mem.asBytes(&raw1), f.data[i * 8 + 32 ..][0..32]);
                        const f0: V8 = @floatFromInt(@as(@Vector(8, i32), raw0));
                        const f1: V8 = @floatFromInt(@as(@Vector(8, i32), raw1));
                        const left = @shuffle(f32, f0, f1, [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 });
                        const right = @shuffle(f32, f0, f1, [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 });
                        dst[i..][0..8].* = (left + right) * inv_v;
                    }
                    while (i < n) : (i += 1) {
                        const l = std.mem.readInt(i32, f.data[i * 8 ..][0..4], .little);
                        const r = std.mem.readInt(i32, f.data[i * 8 + 4 ..][0..4], .little);
                        dst[i] = (@as(f32, @floatFromInt(l)) + @as(f32, @floatFromInt(r))) * inv;
                    }
                } else {
                    const plane_bytes = n * 4;
                    while (i + 8 <= n) : (i += 8) {
                        var rl: [8]i32 = undefined;
                        var rr: [8]i32 = undefined;
                        @memcpy(std.mem.asBytes(&rl), f.data[i * 4 ..][0..32]);
                        @memcpy(std.mem.asBytes(&rr), f.data[plane_bytes + i * 4 ..][0..32]);
                        dst[i..][0..8].* = (@as(V8, @floatFromInt(@as(@Vector(8, i32), rl))) + @as(V8, @floatFromInt(@as(@Vector(8, i32), rr)))) * inv_v;
                    }
                    while (i < n) : (i += 1) {
                        const l = std.mem.readInt(i32, f.data[i * 4 ..][0..4], .little);
                        const r = std.mem.readInt(i32, f.data[plane_bytes + i * 4 ..][0..4], .little);
                        dst[i] = (@as(f32, @floatFromInt(l)) + @as(f32, @floatFromInt(r))) * inv;
                    }
                }
                return;
            }
        }
    }

    if (f.channels == 1) {
        for (0..n) |s| dst[s] = f.getSampleF32(s, 0);
    } else if (f.channels == 2) {
        for (0..n) |s| dst[s] = 0.5 * (f.getSampleF32(s, 0) + f.getSampleF32(s, 1));
    } else {
        const inv_ch: f32 = 1.0 / @as(f32, @floatFromInt(f.channels));
        for (0..n) |s| {
            var acc: f32 = 0.0;
            for (0..f.channels) |ch| acc += f.getSampleF32(s, @intCast(ch));
            dst[s] = acc * inv_ch;
        }
    }
}

pub fn loadMono16kFromFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    opts: PreprocessOptions,
) !MonoAudio16k {
    return decodeFile(allocator, io, path, opts, null, null);
}

fn decodeFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, opts: PreprocessOptions, target: ?MonoSink, temp_dir: ?[]const u8) !MonoAudio16k {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    if (target == null and stat.size > max_audio_bytes) return error.StreamTooLong;
    return (FileSource{ .file = file, .io = io, .temp_dir = temp_dir }).decodeInput(allocator, opts, target, stat.kind == .file);
}

/// Convert raw little-endian 16-bit signed PCM (`s16le`) at `sample_rate` / `channels` to 16 kHz mono f32.
pub fn fromRawS16Le(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    sample_rate: u32,
    channels: u8,
    opts: PreprocessOptions,
) !MonoAudio16k {
    if (channels == 0 or sample_rate == 0) return error.InvalidAudio;
    const frame_bytes = @as(usize, channels) * 2;
    if (bytes.len % frame_bytes != 0) return error.TruncatedPcmFrame;
    const n_frames = bytes.len / frame_bytes;
    if (n_frames == 0) return error.InvalidAudio;

    const mono = try allocator.alloc(f32, n_frames);
    var stereo: Stereo = .{};
    mixS16(mono, bytes, channels, opts.mix, &stereo) catch |err| {
        allocator.free(mono);
        return err;
    };
    var out: []f32 = undefined;
    if (sample_rate == TARGET_SAMPLE_RATE) {
        out = mono;
    } else {
        defer allocator.free(mono);
        out = try audio.processing.resample(allocator, mono, sample_rate, TARGET_SAMPLE_RATE, 1, .best);
    }
    applyPreprocess(out, opts);
    return .{ .samples = out, .original_sample_rate = sample_rate, .original_channels = channels };
}

const Stereo = struct {
    mid: f32 = 0,
    side: f32 = 0,
    // Estimate energy continuously, independent of input chunk boundaries.
    fn protect(self: *Stereo, m: f32, left: f32) f32 {
        const d = left - m;
        self.mid = self.mid * 0.995 + m * m;
        self.side = self.side * 0.995 + d * d;
        if (self.side <= 1e-12 or self.side < 100 * self.mid) return m;
        return m + d * std.math.clamp(2 - 200 * self.mid / self.side, 0, 1);
    }
};
fn mixS16(out: []f32, bytes: []const u8, ch: u8, mix: Mix, st: *Stereo) !void {
    if (mix == .channel) {
        if (mix.channel >= ch) return error.InvalidChannel;
        for (out, 0..) |*v, i| v.* = @as(f32, @floatFromInt(std.mem.readInt(i16, bytes[(i * ch + mix.channel) * 2 ..][0..2], .little))) / 32768;
        return;
    }
    downmixS16(out, bytes, ch);
    if (mix == .dialogue and ch == 2) {
        for (out, 0..) |*v, i| v.* = st.protect(v.*, @as(f32, @floatFromInt(std.mem.readInt(i16, bytes[i * 4 ..][0..2], .little))) / 32768);
    }
}
fn mixF32(out: []f32, data: []const f32, ch: u8, mix: Mix, st: *Stereo) !void {
    if (mix == .channel) {
        if (mix.channel >= ch) return error.InvalidChannel;
        for (out, 0..) |*v, i| v.* = data[i * ch + mix.channel];
        return;
    }
    downmixF32(out, data, ch);
    if (mix == .dialogue and ch == 2) {
        for (out, 0..) |*v, i| v.* = st.protect(v.*, data[i * 2]);
    }
}

fn downmixS16(mono: []f32, bytes: []const u8, channels: u8) void {
    const n_frames = mono.len;
    const inv: f32 = 1.0 / (32768.0 * @as(f32, @floatFromInt(channels)));
    const V8 = @Vector(8, f32);
    const inv_v: V8 = @splat(inv);
    if (channels == 1) {
        var i: usize = 0;
        if (comptime builtin.cpu.arch.endian() == .little) {
            while (i + 8 <= n_frames) : (i += 8) {
                var raw: [8]i16 = undefined;
                @memcpy(std.mem.asBytes(&raw), bytes[i * 2 ..][0..16]);
                const fv: V8 = @floatFromInt(@as(@Vector(8, i16), raw));
                mono[i..][0..8].* = fv * inv_v;
            }
        }
        while (i < n_frames) : (i += 1) {
            const s = std.mem.readInt(i16, bytes[i * 2 ..][0..2], .little);
            mono[i] = @as(f32, @floatFromInt(s)) * inv;
        }
    } else if (channels == 2) {
        var i: usize = 0;
        if (comptime builtin.cpu.arch.endian() == .little) {
            while (i + 8 <= n_frames) : (i += 8) {
                var raw0: [8]i16 = undefined;
                var raw1: [8]i16 = undefined;
                @memcpy(std.mem.asBytes(&raw0), bytes[i * 4 ..][0..16]);
                @memcpy(std.mem.asBytes(&raw1), bytes[i * 4 + 16 ..][0..16]);
                const f0: V8 = @floatFromInt(@as(@Vector(8, i16), raw0));
                const f1: V8 = @floatFromInt(@as(@Vector(8, i16), raw1));
                const left = @shuffle(f32, f0, f1, [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 });
                const right = @shuffle(f32, f0, f1, [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 });
                mono[i..][0..8].* = (left + right) * inv_v;
            }
        }
        while (i < n_frames) : (i += 1) {
            const l = std.mem.readInt(i16, bytes[i * 4 ..][0..2], .little);
            const r = std.mem.readInt(i16, bytes[i * 4 + 2 ..][0..2], .little);
            mono[i] = (@as(f32, @floatFromInt(l)) + @as(f32, @floatFromInt(r))) * inv;
        }
    } else {
        for (0..n_frames) |i| {
            var acc: f32 = 0.0;
            for (0..channels) |ch| {
                const off = (i * channels + ch) * 2;
                const s = std.mem.readInt(i16, bytes[off..][0..2], .little);
                acc += @floatFromInt(s);
            }
            mono[i] = acc * inv;
        }
    }
}

/// Convert raw float32 PCM (`f32le`) at arbitrary sample rate to canonical 16 kHz mono f32.
pub fn fromPcmF32(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    sample_rate: u32,
    channels: u8,
    opts: PreprocessOptions,
) !MonoAudio16k {
    if (channels == 0 or sample_rate == 0 or pcm.len < channels) return error.InvalidAudio;
    if (pcm.len % channels != 0) return error.TruncatedPcmFrame;
    try validateSamples(pcm);
    const n_frames = pcm.len / channels;
    const mono = try allocator.alloc(f32, n_frames);
    var stereo: Stereo = .{};
    mixF32(mono, pcm, channels, opts.mix, &stereo) catch |err| {
        allocator.free(mono);
        return err;
    };

    var out: []f32 = undefined;
    if (sample_rate == TARGET_SAMPLE_RATE) {
        out = mono;
    } else {
        defer allocator.free(mono);
        out = try audio.processing.resample(allocator, mono, sample_rate, TARGET_SAMPLE_RATE, 1, .best);
    }
    applyPreprocess(out, opts);
    return .{ .samples = out, .original_sample_rate = sample_rate, .original_channels = channels };
}

fn downmixF32(mono: []f32, pcm: []const f32, channels: u8) void {
    const n_frames = mono.len;
    if (channels == 1) {
        @memcpy(mono, pcm[0..n_frames]);
    } else if (channels == 2) {
        const V8 = @Vector(8, f32);
        const half_v: V8 = @splat(0.5);
        var i: usize = 0;
        while (i + 8 <= n_frames) : (i += 8) {
            const f0: V8 = pcm[i * 2 ..][0..8].*;
            const f1: V8 = pcm[i * 2 + 8 ..][0..8].*;
            const left = @shuffle(f32, f0, f1, [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 });
            const right = @shuffle(f32, f0, f1, [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 });
            mono[i..][0..8].* = (left + right) * half_v;
        }
        while (i < n_frames) : (i += 1) {
            mono[i] = 0.5 * (pcm[i * 2] + pcm[i * 2 + 1]);
        }
    } else {
        const inv: f32 = 1.0 / @as(f32, @floatFromInt(channels));
        for (0..n_frames) |i| {
            var acc: f32 = 0.0;
            for (0..channels) |ch| acc += pcm[i * channels + ch];
            mono[i] = acc * inv;
        }
    }
}

pub fn validateSamples(samples: []const f32) !void {
    _ = try validatedPeak(samples);
}

/// Positive IEEE-754 bit patterns are ordered by magnitude. Infinity and
/// every NaN sort above the greatest finite value, including in SIMD lanes.
pub fn validatedPeak(samples: []const f32) !f32 {
    const U = @Vector(8, u32);
    const mask: U = @splat(0x7fffffff);
    var peaks: U = @splat(0);
    var i: usize = 0;
    while (i + 8 <= samples.len) : (i += 8) {
        const bits: U = @bitCast(samples[i..][0..8].*);
        peaks = @max(peaks, bits & mask);
    }
    var peak = @reduce(.Max, peaks);
    for (samples[i..]) |v| peak = @max(peak, @as(u32, @bitCast(v)) & 0x7fffffff);
    if (peak >= 0x7f800000) return error.InvalidAudio;
    return @bitCast(peak);
}

const Conditioner = struct {
    a: std.mem.Allocator,
    opts: PreprocessOptions,
    samples: std.ArrayList(f32) = .empty,
    filter: Highpass = .{},
    target: MonoSink,

    fn push(ctx: *anyopaque, block: []const f32) !void {
        const self: *Conditioner = @ptrCast(@alignCast(ctx));
        var rest = block;
        const window = if (self.opts.normalize_peak or self.opts.normalize_rms) level_window else @min(block.len, 4096);
        while (rest.len > 0) {
            const n = @min(window - self.samples.items.len, rest.len);
            try self.samples.appendSlice(self.a, rest[0..n]);
            rest = rest[n..];
            if (self.samples.items.len == window or (!self.opts.normalize_peak and !self.opts.normalize_rms)) try self.flush();
        }
    }

    fn flush(self: *Conditioner) !void {
        if (self.samples.items.len == 0) return;
        preprocess(self.samples.items, self.opts, &self.filter);
        try validateSamples(self.samples.items);
        try self.target.send(self.samples.items);
        self.samples.clearRetainingCapacity();
    }
};

const level_window: usize = TARGET_SAMPLE_RATE;
const Highpass = struct { x: ?f32 = null, y: f32 = 0 };

pub fn applyPreprocess(samples: []f32, opts: PreprocessOptions) void {
    var filter = Highpass{};
    var i: usize = 0;
    while (i < samples.len) : (i += level_window) preprocess(samples[i..@min(samples.len, i + level_window)], opts, &filter);
}

fn preprocess(samples: []f32, opts: PreprocessOptions, filter: *Highpass) void {
    if (samples.len == 0) return;
    const V8 = @Vector(8, f32);

    if (opts.highpass_80hz or opts.remove_dc) {
        // A single continuous RC filter rejects DC at 10 Hz or rumble at 80 Hz.
        const alpha: f32 = if (opts.highpass_80hz) 0.9695 else 0.9960884;
        var prev_x: f32 = filter.x orelse samples[0];
        var prev_y: f32 = filter.y;
        for (samples) |*s| {
            const x = s.*;
            const response = alpha * (prev_y + x - prev_x);
            // Round a fully decayed filter state to zero instead of recycling subnormals.
            const y = if (@abs(response) < std.math.floatMin(f32)) 0 else response;
            prev_x = x;
            prev_y = y;
            s.* = y;
        }
        filter.* = .{ .x = prev_x, .y = prev_y };
    }

    if (opts.normalize_rms) {
        var sq_v: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= samples.len) : (i += 8) {
            const sv: V8 = samples[i..][0..8].*;
            sq_v = @mulAdd(V8, sv, sv, sq_v);
        }
        var sq: f64 = @reduce(.Add, sq_v);
        while (i < samples.len) : (i += 1) sq += @as(f64, samples[i]) * @as(f64, samples[i]);
        const rms: f32 = @floatCast(@sqrt(sq / @as(f64, @floatFromInt(samples.len))));
        if (rms > 1e-4) {
            // Target -20 dBFS (0.10 RMS), capped at 10x (+20 dB) gain with SIMD soft-clipping guard
            const gain = @min(@as(f32, 10.0), 0.10 / rms);
            const gv: V8 = @splat(gain);
            const lo_v: V8 = @splat(-0.98);
            const hi_v: V8 = @splat(0.98);
            i = 0;
            while (i + 8 <= samples.len) : (i += 8) {
                const scaled = @as(V8, samples[i..][0..8].*) * gv;
                samples[i..][0..8].* = @min(hi_v, @max(lo_v, scaled));
            }
            while (i < samples.len) : (i += 1) samples[i] = std.math.clamp(samples[i] * gain, -0.98, 0.98);
        }
    } else if (opts.normalize_peak) {
        var pk_v: V8 = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= samples.len) : (i += 8) {
            pk_v = @max(pk_v, @abs(@as(V8, samples[i..][0..8].*)));
        }
        var peak: f32 = @reduce(.Max, pk_v);
        while (i < samples.len) : (i += 1) peak = @max(peak, @abs(samples[i]));
        if (peak > 1e-4) {
            const gain = 0.95 / peak;
            const gv: V8 = @splat(gain);
            i = 0;
            while (i + 8 <= samples.len) : (i += 8) {
                samples[i..][0..8].* = @as(V8, samples[i..][0..8].*) * gv;
            }
            while (i < samples.len) : (i += 1) samples[i] *= gain;
        }
    }
}

test "SIMD fromRawS16Le and fromPcmF32 mono/stereo exact conversion" {
    const a = std.testing.allocator;
    // 19 frames (2x8 SIMD + 3 scalar tail)
    var s16_mono: [19 * 2]u8 = undefined;
    var s16_stereo: [19 * 4]u8 = undefined;
    var f32_stereo: [19 * 2]f32 = undefined;
    for (0..19) |i| {
        const l: i16 = @intCast(@as(i32, @intCast(i)) * 1000 - 9000);
        const r: i16 = @intCast(-@as(i32, @intCast(i)) * 500 + 4000);
        std.mem.writeInt(i16, s16_mono[i * 2 ..][0..2], l, .little);
        std.mem.writeInt(i16, s16_stereo[i * 4 ..][0..2], l, .little);
        std.mem.writeInt(i16, s16_stereo[i * 4 + 2 ..][0..2], r, .little);
        f32_stereo[i * 2] = @as(f32, @floatFromInt(l)) / 32768.0;
        f32_stereo[i * 2 + 1] = @as(f32, @floatFromInt(r)) / 32768.0;
    }

    const m1 = try fromRawS16Le(a, &s16_mono, TARGET_SAMPLE_RATE, 1, .{ .remove_dc = false });
    defer m1.deinit(a);
    const m2 = try fromRawS16Le(a, &s16_stereo, TARGET_SAMPLE_RATE, 2, .{ .remove_dc = false });
    defer m2.deinit(a);
    const mf = try fromPcmF32(a, &f32_stereo, TARGET_SAMPLE_RATE, 2, .{ .remove_dc = false });
    defer mf.deinit(a);

    try std.testing.expectEqual(@as(usize, 19), m1.samples.len);
    for (0..19) |i| {
        const l: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) * 1000 - 9000)) / 32768.0;
        const r: f32 = @as(f32, @floatFromInt(-@as(i32, @intCast(i)) * 500 + 4000)) / 32768.0;
        try std.testing.expectApproxEqAbs(l, m1.samples[i], 1e-6);
        try std.testing.expectApproxEqAbs(0.5 * (l + r), m2.samples[i], 1e-6);
        try std.testing.expectApproxEqAbs(0.5 * (l + r), mf.samples[i], 1e-6);
    }

    // Verify bulk SIMD extractFrameToMono parity across interleaved & planar s16le/f32le/s32le frames
    const formats = [_]audio.SampleFormat{ .s16le, .f32le, .s32le };
    const planar_modes = [_]bool{ false, true };
    const ch_modes = [_]u8{ 1, 2 };
    for (formats) |fmt| {
        for (planar_modes) |planar| {
            for (ch_modes) |ch| {
                var frame = try audio.AudioFrame.init(a, 19, fmt, ch, TARGET_SAMPLE_RATE);
                defer frame.deinit();
                frame.is_planar = planar;
                for (0..19) |s| {
                    frame.setSampleF32(s, 0, @as(f32, @floatFromInt(@as(i32, @intCast(s)) - 9)) * 0.08);
                    if (ch == 2) frame.setSampleF32(s, 1, @as(f32, @floatFromInt(9 - @as(i32, @intCast(s)))) * 0.05);
                }
                var out: [19]f32 = undefined;
                extractFrameToMono(&frame, &out);
                for (0..19) |s| {
                    const expected = if (ch == 1)
                        frame.getSampleF32(s, 0)
                    else
                        0.5 * (frame.getSampleF32(s, 0) + frame.getSampleF32(s, 1));
                    try std.testing.expectApproxEqAbs(expected, out[s], 1e-6);
                }
            }
        }
    }
}

/// Interleaved s16le input with a rational source clock. Keep the left
/// filter support and wait for the right support until end of input.
pub const PcmStream = struct {
    rate: u32 = 0,
    channels: u8 = 0,
    filter: ?audio.processing.Resampler = null,
    pending: std.ArrayList(u8) = .empty,
    frames: std.ArrayList(f32) = .empty,
    phase: usize = 0,
    converted: std.ArrayList(f32) = .empty,
    kernels: []f64 = &.{},
    phase_step: usize = 1,
    mix: Mix = .dialogue,
    stereo: Stereo = .{},

    pub fn deinit(self: *PcmStream, a: std.mem.Allocator) void {
        if (self.filter) |*f| f.deinit();
        self.pending.deinit(a);
        self.frames.deinit(a);
        self.converted.deinit(a);
        a.free(self.kernels);
        self.* = .{};
    }

    fn configure(self: *PcmStream, a: std.mem.Allocator, rate: u32, channels: u8) !void {
        if (rate == 0 or channels == 0) return error.InvalidAudioFormat;
        if (self.rate == 0) {
            if (rate != TARGET_SAMPLE_RATE) {
                var filter = try audio.processing.Resampler.init(a, rate, TARGET_SAMPLE_RATE, 1, .best);
                errdefer filter.deinit();
                self.phase_step = std.math.gcd(rate, TARGET_SAMPLE_RATE);
                const phases = TARGET_SAMPLE_RATE / self.phase_step;
                const width = filter.effective_half_taps * 2;
                // Keep unusual, relatively prime rates on the direct path.
                if (phases * width <= 32768) {
                    self.kernels = try a.alloc(f64, phases * width);
                    for (0..phases) |i| {
                        const frac = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(phases));
                        for (0..width) |tap| self.kernels[i * width + tap] = coefficient(filter.sinc_table.?, tap + 1, frac);
                    }
                }
                self.filter = filter;
            }
            self.rate = rate;
            self.channels = channels;
        } else if (self.rate != rate or self.channels != channels) return error.StreamFormatChanged;
    }

    pub fn push(self: *PcmStream, a: std.mem.Allocator, bytes: []const u8, rate: u32, channels: u8) ![]f32 {
        _ = try self.pushBorrowed(a, bytes, rate, channels);
        return self.converted.toOwnedSlice(a);
    }

    /// Valid until the next operation. Only incomplete interleaved frames
    /// need copying before conversion, including on odd byte boundaries.
    pub fn pushBorrowed(self: *PcmStream, a: std.mem.Allocator, bytes: []const u8, rate: u32, channels: u8) ![]const f32 {
        try self.configure(a, rate, channels);
        const stride = @as(usize, channels) * 2;
        var rest = bytes;
        if (self.pending.items.len != 0) {
            const n = @min(rest.len, stride - self.pending.items.len);
            try self.pending.appendSlice(a, rest[0..n]);
            rest = rest[n..];
            if (self.pending.items.len == stride) {
                try mixS16(try self.frames.addManyAsSlice(a, 1), self.pending.items, channels, self.mix, &self.stereo);
                self.pending.clearRetainingCapacity();
            }
        }
        const count = rest.len / stride;
        if (count != 0) try mixS16(try self.frames.addManyAsSlice(a, count), rest[0 .. count * stride], channels, self.mix, &self.stereo);
        try self.pending.appendSlice(a, rest[count * stride ..]);
        try self.converted.resize(a, self.available(false));
        self.render(self.converted.items);
        self.compact();
        return self.converted.items;
    }

    fn coefficient(table: []const f32, offset: usize, frac: f64) f64 {
        const pos = (@as(f64, @floatFromInt(offset)) - frac) * 256;
        const idx = @min(@as(usize, @intFromFloat(pos)), table.len - 2);
        const t = pos - @as(f64, @floatFromInt(idx));
        return table[idx] * (1 - t) + table[idx + 1] * t;
    }

    pub fn finish(self: *PcmStream, a: std.mem.Allocator) ![]f32 {
        if (self.pending.items.len != 0) return error.TruncatedPcmFrame;
        const out = try self.emit(a, true);
        self.deinit(a);
        return out;
    }

    fn emit(self: *PcmStream, a: std.mem.Allocator, final: bool) ![]f32 {
        if (self.filter == null) return self.frames.toOwnedSlice(a);
        const out = try a.alloc(f32, self.available(final));
        self.render(out);
        return out;
    }

    fn available(self: *const PcmStream, final: bool) usize {
        const f = self.filter orelse return self.frames.items.len;
        const end = if (final) self.frames.items.len else self.frames.items.len -| f.effective_half_taps;
        const distance = (end * TARGET_SAMPLE_RATE) -| self.phase;
        return (distance + self.rate - 1) / self.rate;
    }

    fn render(self: *PcmStream, out: []f32) void {
        const f = self.filter orelse {
            @memcpy(out, self.frames.items);
            self.frames.clearRetainingCapacity();
            return;
        };
        const half = f.effective_half_taps;
        const table = f.sinc_table.?;
        const scale: usize = TARGET_SAMPLE_RATE;
        for (out) |*v| {
            const center = self.phase / scale;
            const phase_base = (self.phase % scale) / self.phase_step * (2 * half);
            const frac = @as(f64, @floatFromInt(self.phase % scale)) / TARGET_SAMPLE_RATE;
            var sum: f64 = 0;
            var weights: f64 = 0;
            for ((center + 1) -| half..@min(center + half + 1, self.frames.items.len)) |i| {
                const tap = i + half - center;
                const w = if (self.kernels.len > 0) self.kernels[phase_base + tap - 1] else coefficient(table, tap, frac);
                sum += self.frames.items[i] * w;
                weights += w;
            }
            v.* = if (weights > 1e-6) @floatCast(sum / weights) else 0;
            self.phase += self.rate;
        }
    }

    fn compact(self: *PcmStream) void {
        const f = self.filter orelse return;
        const drop = @min(self.frames.items.len, (self.phase / TARGET_SAMPLE_RATE) -| f.effective_half_taps);
        if (drop == 0) return;
        const tail = self.frames.items[drop..];
        std.mem.copyForwards(f32, self.frames.items[0..tail.len], tail);
        self.frames.items.len = tail.len;
        self.phase -= drop * TARGET_SAMPLE_RATE;
    }
};

test "streaming stereo resampling matches uninterrupted sinc across odd splits" {
    const a = std.testing.allocator;
    var pcm: [4096]i16 = undefined;
    for (&pcm, 0..) |*v, i| v.* = @intCast(i * 7);
    const bytes = std.mem.sliceAsBytes(&pcm);
    for ([_]u32{ 44100, 48000, 8000, 16000 }) |rate| {
        const ref = try fromRawS16Le(a, bytes, rate, 2, .{ .remove_dc = false });
        defer ref.deinit(a);
        var stream: PcmStream = .{};
        defer stream.deinit(a);
        var off: usize = 0;
        var seen: usize = 0;
        while (off < bytes.len) {
            const n = @min(157, bytes.len - off);
            const out = try stream.push(a, bytes[off..][0..n], rate, 2);
            defer a.free(out);
            for (out, 0..) |v, i| try std.testing.expectApproxEqAbs(ref.samples[seen + i], v, 1e-5);
            off += n;
            seen += out.len;
        }
        const tail = try stream.finish(a);
        defer a.free(tail);
        try std.testing.expectEqual(ref.samples.len, seen + tail.len);
        for (tail, 0..) |v, i| try std.testing.expectApproxEqAbs(ref.samples[seen + i], v, 1e-5);
    }
}

test "offline PCM rejects incomplete frames and nonfinite channel samples" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.TruncatedPcmFrame, fromRawS16Le(a, &.{ 0, 1, 2 }, 16000, 1, .{}));
    try std.testing.expectError(error.TruncatedPcmFrame, fromPcmF32(a, &.{ 0, 1, 2 }, 16000, 2, .{}));
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |v| {
        try std.testing.expectError(error.InvalidAudio, fromPcmF32(a, &.{ v, 0 }, 16000, 2, .{}));
        try std.testing.expectError(error.InvalidAudio, fromPcmF32(a, &.{ 0, v }, 16000, 2, .{}));
    }
}

test "bounded stereo frame ingestion preserves sinc phase across blocks" {
    const a = std.testing.allocator;
    const n = 33721;
    const pcm = try a.alloc(i16, n * 2);
    defer a.free(pcm);
    for (pcm, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i % 50000)) - 25000);
    const bytes = std.mem.sliceAsBytes(pcm);
    const ref = try fromRawS16Le(a, bytes, 48000, 2, .{ .remove_dc = false });
    defer ref.deinit(a);
    var dst = try Sink.init(a, n, 48000, 2, null);
    defer dst.deinit();
    const frame = audio.AudioFrame.initFromData(a, bytes, n, .s16le, 2, 48000);
    try dst.write(&frame);
    const actual = try dst.finish(.{ .remove_dc = false });
    defer actual.deinit(a);
    for (ref.samples, actual.samples) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-5);
    try std.testing.expect(dst.stream.frames.capacity < n);
}

test "compressed ingestion releases decoder, resampler and output on allocation failure" {
    const Check = struct {
        fn run(a: std.mem.Allocator) !void {
            const result = try loadMono16kFromBytes(a, @embedFile("fixtures/pulse.flac"), .{});
            defer result.deinit(a);
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Check.run, .{});
}

test "compressed stereo file and byte ingestion preserve gapless trim and sinc phase" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const opts = PreprocessOptions{ .remove_dc = true, .highpass_80hz = true, .normalize_rms = true };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cases = [_]struct { data: []const u8, rate: u32, count: usize }{
        .{ .data = @embedFile("fixtures/stereo.mp3"), .rate = 44100, .count = 7200 },
        .{ .data = @embedFile("fixtures/pulse.flac"), .rate = 96000, .count = 32000 },
    };
    for (cases) |case| {
        var decoded = try audio.Audio.loadFromMemory(a, case.data);
        defer decoded.deinit();
        var reference = try Sink.init(a, decoded.totalSamples(), decoded.sample_rate, decoded.channels, null);
        defer reference.deinit();
        for (decoded.frames.items) |*frame| try reference.write(frame);
        const expected = try reference.finish(opts);
        defer expected.deinit(a);

        try tmp.dir.writeFile(io, .{ .sub_path = "test.audio", .data = case.data });
        const path = try tmp.dir.realPathFileAlloc(io, "test.audio", a);
        defer a.free(path);
        const file = try loadMono16kFromFile(a, io, path, opts);
        defer file.deinit(a);
        const bytes = try loadMono16kFromBytes(a, case.data, opts);
        defer bytes.deinit(a);
        for ([_]MonoAudio16k{ file, bytes }) |actual| {
            try std.testing.expectEqual(case.rate, actual.original_sample_rate);
            try std.testing.expectEqual(2, actual.original_channels);
            try std.testing.expectEqual(case.count, actual.samples.len);
            try std.testing.expectEqualSlices(f32, expected.samples, actual.samples);
        }
    }
}

test "compressed decoding fits below the full source PCM size" {
    const a = std.testing.allocator;
    // Two seconds of 96 kHz stereo would require 1,536,000 bytes for source PCM alone.
    const scratch = try a.alloc(u8, 768 * 1024);
    defer a.free(scratch);
    var fixed = std.heap.FixedBufferAllocator.init(scratch);
    const result = try loadMono16kFromBytes(fixed.allocator(), @embedFile("fixtures/pulse.flac"), .{});
    defer result.deinit(fixed.allocator());
    try std.testing.expectEqual(32000, result.samples.len);
}

test "compressed blocks reject invalid samples and format changes" {
    var sink = Sink{ .allocator = std.testing.allocator };
    defer sink.deinit();
    const format = audio.PcmFormat{ .sample_rate = 16000, .channels = 2 };
    try Sink.writeCompressed(&sink, &.{ 0.25, 0.75 }, format);
    try std.testing.expectEqualSlices(f32, &.{0.5}, sink.output.items);
    try std.testing.expectError(error.StreamFormatChanged, Sink.writeCompressed(&sink, &.{ 0, 0 }, .{ .sample_rate = 48000, .channels = 2 }));
    try std.testing.expectError(error.InvalidAudio, Sink.writeCompressed(&sink, &.{0}, format));
    try std.testing.expectError(error.InvalidAudio, Sink.writeCompressed(&sink, &.{ 0, std.math.nan(f32) }, format));
}

test "streamed container samples match owned output and stop on consumer errors" {
    const Compare = struct {
        remaining: []const f32,
        fn write(ctx: *anyopaque, block: []const f32) !void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try std.testing.expect(block.len <= 8192);
            try std.testing.expectEqualSlices(f32, self.remaining[0..block.len], block);
            self.remaining = self.remaining[block.len..];
        }
    };
    const a = std.testing.allocator;
    for ([_][]const u8{ @embedFile("fixtures/stereo.mp3"), @embedFile("fixtures/pulse.flac") }) |data| {
        const full = try loadMono16kFromBytes(a, data, .{ .remove_dc = false });
        defer full.deinit(a);
        const source = Source{ .bytes = data };
        var check = Compare{ .remaining = full.samples };
        try source.stream(a, .{ .ctx = &check, .write = Compare.write });
        try std.testing.expectEqual(0, check.remaining.len);
        const prefix_samples = try source.prefix(a, 217);
        defer a.free(prefix_samples);
        applyPreprocess(full.samples[0..217], .{});
        try std.testing.expectEqualSlices(f32, full.samples[0..217], prefix_samples);
    }
}

test "peak validation rejects nonfinite values in vector lanes and the scalar tail" {
    var block: [19]f32 = @splat(-0.25);
    try std.testing.expectEqual(0.25, try validatedPeak(&block));
    for (&block) |*v| {
        v.* = -std.math.inf(f32);
        try std.testing.expectError(error.InvalidAudio, validatedPeak(&block));
        v.* = std.math.nan(f32);
        try std.testing.expectError(error.InvalidAudio, validatedPeak(&block));
        v.* = 0;
    }
    try std.testing.expectEqual(0, try validatedPeak(&block));
}

test "live conversion reuses storage after warmup and retains only incomplete frames" {
    var pcm: PcmStream = .{};
    defer pcm.deinit(std.testing.allocator);
    const input: [3840]u8 = @splat(2);
    _ = try pcm.pushBorrowed(std.testing.allocator, &input, 48000, 2);
    _ = try pcm.pushBorrowed(std.testing.allocator, &input, 48000, 2);
    for (0..50) |_| {
        const converted = try pcm.pushBorrowed(std.testing.failing_allocator, &input, 48000, 2);
        try std.testing.expectEqual(320, converted.len);
        try std.testing.expectEqual(0, pcm.pending.items.len);
    }
}

test "WAV payloads share one clock and reject malformed extensible GUIDs" {
    const a = std.testing.allocator;
    const bytes = "RIFF\x34\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x02\x00\x00\x00\x00\x20data\x06\x00\x00\x00\x00\x40\x00\x60\x00\x20";
    const pcm = try loadMono16kFromBytes(a, bytes, .{ .remove_dc = false });
    defer pcm.deinit(a);
    try std.testing.expectEqualSlices(f32, &.{ 0.25, 0.5, 0.75, 0.25 }, pcm.samples);
    const ext = "RIFF\x40\x00\x00\x00WAVEfmt \x28\x00\x00\x00\xfe\xff\x01\x00\x80\x3e\x00\x00\x00\xfa\x00\x00\x04\x00\x20\x00\x16\x00\x18\x00\x04\x00\x00\x00\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71data\x04\x00\x00\x00\x00\x00\x00\x40";
    var buf = ext.*;
    const sample = try loadMono16kFromBytes(a, &buf, .{ .remove_dc = false });
    defer sample.deinit(a);
    try std.testing.expectEqualSlices(f32, &.{0.5}, sample.samples);
    buf[59] = 0;
    try std.testing.expectError(error.InvalidAudio, loadMono16kFromBytes(a, &buf, .{}));
}

test "stereo polarity cancellation and channel selection" {
    var data: [128]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = if (i % 2 == 0) 0.75 else -0.75;
    var out: [64]f32 = undefined;
    var st: Stereo = .{};
    try mixF32(&out, &data, 2, .dialogue, &st);
    for (out, 0..) |v, i| try std.testing.expectEqual(data[i * 2], v);
    try mixF32(&out, &data, 2, .{ .channel = 1 }, &st);
    for (out, 0..) |v, i| try std.testing.expectEqual(data[i * 2 + 1], v);
    try mixF32(&out, &data, 2, .mean, &st);
    for (out) |v| try std.testing.expectEqual(0, v);
}

test "cancellation stops WebM metadata skipping before the next source transfer" {
    const Input = struct {
        reader: std.Io.Reader,
        cancel: std.atomic.Value(bool) = .init(false),
        calls: usize = 0,
        fn read(r: *std.Io.Reader, w: *std.Io.Writer, limit: std.Io.Limit) std.Io.Reader.StreamError!usize {
            const self: *@This() = @fieldParentPtr("reader", r);
            self.calls += 1;
            const bytes = "\x1a\x45\xdf\xa3\x10\x30\x00\x00webm";
            if (self.calls > 1) return error.EndOfStream;
            self.cancel.store(true, .release);
            return w.write(bytes[0..limit.minInt(bytes.len)]);
        }
        fn write(_: *anyopaque, _: []const f32) !void {
            return error.UnexpectedSamples;
        }
    };
    var buf: [64]u8 = undefined;
    var input = Input{ .reader = .{ .buffer = &buf, .seek = 0, .end = 0, .vtable = &.{ .stream = Input.read } } };
    const source = Source{ .reader = .{ .input = &input.reader, .io = std.testing.io } };
    try std.testing.expectError(error.Cancelled, source.stream(std.testing.allocator, .{ .ctx = &input, .write = Input.write, .cancelled = &input.cancel }));
    try std.testing.expectEqual(1, input.calls);
}
