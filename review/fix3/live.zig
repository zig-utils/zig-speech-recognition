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
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }) |mode| {
        const opts: s.StreamOptions = .{
            .step_ms = if (mode == 4) 500 else if (mode == 5) 5000 else 1000,
            .max_window_ms = if (mode == 3) 2000 else 24000,
            .silence_commit_ms = if (mode == 2) 0 else 1200,
            .agreement_n = if (mode == 6) 3 else 2,
            .decode = .{ .n_threads = 1, .without_timestamps = true, .temperature_fallback = false, .max_tokens = if (mode == 7) 4 else 224 },
        };
        var stream = s.StreamSession.init(a, &m, opts);
        defer stream.deinit();
        const gain: f32 = if (mode >= 8) (if (mode == 8) 0.03 else 0.01) else 1;
        const buf = try a.alloc(f32, pcm.len);
        defer a.free(buf);
        for (pcm, buf) |v, *y| y.* = v * gain;
        const stride: usize = if (mode == 1) 320 else 16000;
        const total = std.Io.Clock.awake.now(init.io).nanoseconds;
        var seen: usize = 0;
        var n: usize = 0;
        for (0..if (mode == 2) @as(usize, 3) else 1) |_| {
            var i: usize = 0;
            while (i < buf.len) : (i += stride) {
                const u = try stream.pushPcm(buf[i..@min(buf.len, i + stride)]);
                defer u.deinit(a);
                if (u.confirmed_text.len > 0 or stride == 16000) print("{d} t={d} window={d} confirmed=[{s}] tentative=[{s}]\n", .{ mode, u.audio_cursor_ms, stream.pcm_buf.items.len / 16, u.confirmed_text, u.tentative_text });
                seen += u.tentative_text.len;
                n += 1;
            }
        }
        const u = try stream.flush();
        defer u.deinit(a);
        print("{d} flush=[{s}] {d}ms tentative_bytes={d} updates={d}\n", .{ mode, u.confirmed_text, @divTrunc(std.Io.Clock.awake.now(init.io).nanoseconds - total, 1000000), seen, n });
    }
}
