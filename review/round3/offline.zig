const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
const print = std.debug.print;
pub fn main(init: std.process.Init) !void {
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args.next().?, a, .limited(100_000_000));
    defer a.free(bytes);
    var m = try s.model.ggml.loadFromBytesBorrowed(a, bytes);
    defer m.deinit(a);
    const samples = try std.Io.Dir.cwd().readFileAlloc(init.io, args.next().?, a, .limited(2_000_000));
    defer a.free(samples);
    const pcm = try a.alloc(f32, samples.len / 2);
    defer a.free(pcm);
    for (pcm, 0..) |*v, i| v.* = @as(f32, @floatFromInt(std.mem.readInt(i16, samples[2 * i ..][0..2], .little))) / 32768;
    for ([_][2][]const u8{ .{ "test@example", ".com" }, .{ "https://", "example.org" }, .{ "192.168", ".0.1" }, .{ "example@example.com", "." } }) |parts| {
        var ss = try s.decode.Transcriber.Session.init(a, &m, .{ .redact = &.{ .email, .url, .ip } });
        defer ss.deinit();
        for (parts, 0..) |part, i| try ss.segments.append(a, .{ .text = try a.dupe(u8, part), .id = @intCast(i), .start_ms = 0, .end_ms = 1 });
        ss.segment_count = 2;
        const tr = try ss.finish();
        defer tr.deinit(a);
        var r = try s.decode.redact.Redactor.init(a, &.{ .email, .url, .ip });
        defer r.deinit();
        const second = try r.redact(a, tr.text);
        defer a.free(second);
        print("joined [{s}] [{s}] => [{s}] rescan=[{s}]\n", .{ parts[0], parts[1], tr.text, second });
    }
    for (0..8) |i| {
        const gain: f32 = if (i == 2 or i == 3) 0.01 else 1;
        const b = try a.alloc(f32, pcm.len);
        defer a.free(b);
        for (pcm, b) |x, *v| v.* = x * gain;
        const opts: s.TranscribeOptions = .{ .n_threads = 1, .temperature_fallback = false, .use_vad = i % 2 == 1, .max_tokens = if (i == 4) 0 else 224, .word_timestamps = i == 5, .without_timestamps = i != 6 and i != 7 };
        const tr = try s.decode.Transcriber.transcribePcm16k(a, &m, b, opts);
        defer tr.deinit(a);
        print("case={d} gain={d:.3} vad={} budget={d} words={} ts={} duration={d} elapsed={d} enc={d:.2} decode={d:.2} align={d:.2} [{s}]\n", .{ i, gain, opts.use_vad, opts.max_tokens, opts.word_timestamps, !opts.without_timestamps, tr.duration_ms, tr.processing_ms, tr.timings.encode_ms, tr.timings.decode_ms, tr.timings.align_ms, tr.text });
    }
}
