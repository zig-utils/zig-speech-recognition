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
    while (args.next()) |mode| {
        var opt: s.TranscribeOptions = .{ .use_vad = false, .temperature_fallback = false };
        for (mode) |c| switch (c) {
            'v' => opt.use_vad = true,
            'f' => opt.dynamic_audio_ctx = false,
            'w' => opt.word_timestamps = true,
            'b' => opt.beam_size = 3,
            's' => opt.draft_model = &m,
            'n' => opt.without_timestamps = true,
            't' => opt.temperature_fallback = true,
            '1' => opt.n_threads = 1,
            '8' => opt.n_threads = 8,
            else => {},
        };
        const r = try s.decode.Transcriber.transcribePcm16k(a, &m, pcm, opt);
        defer r.deinit(a);
        const x = r.timings;
        print("{s} {d}ms mel={d:.1} enc={d:.1} kv={d:.1} dec={d:.1} align={d:.1} {s}\n", .{ mode, r.processing_ms, x.mel_ms, x.encode_ms, x.cross_kv_ms, x.decode_ms, x.align_ms, r.text });
        for (r.segments) |seg| {
            print(" [{d},{d}] lp={d:.3} ns={d:.6} {s}\n", .{ seg.start_ms, seg.end_ms, seg.avg_logprob, seg.no_speech_prob, seg.text });
            for (seg.words) |w| print(" {s}({d},{d})", .{ w.text, w.start_ms, w.end_ms });
            if (seg.words.len > 0) print("\n", .{});
        }
    }
}
