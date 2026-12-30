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
    for (0..5) |mode| {
        var meter = std.testing.FailingAllocator.init(a, .{});
        const ma = meter.allocator();
        {
            var session = try s.decode.Transcriber.Session.init(ma, &m, .{
                .n_threads = 1,
                .use_vad = false,
                .temperature_fallback = false,
                .without_timestamps = true,
                .condition_on_previous_text = false,
                .word_timestamps = mode == 1,
                .beam_size = if (mode == 2) 3 else 1,
                .draft_model = if (mode == 3) &m else null,
                .diarize = mode == 4,
            });
            defer session.deinit();
            for (0..3) |i| {
                const alloc = meter.allocations;
                const bytes0 = meter.allocated_bytes;
                try session.region(pcm, pcm.len * i);
                print("mode={d} turn={d} allocations={d} bytes={d} retained={d} segments={d}\n", .{ mode, i, meter.allocations - alloc, meter.allocated_bytes - bytes0, meter.allocated_bytes - meter.freed_bytes, session.segment_count });
            }
        }
        print("after deinit={d}\n", .{meter.allocated_bytes - meter.freed_bytes});
    }
    for ([_]usize{ 320, 16000 }) |step| {
        var meter = std.testing.FailingAllocator.init(a, .{});
        const ma = meter.allocator();
        var stream = s.StreamSession.init(ma, &m, .{ .decode = .{ .n_threads = 1, .without_timestamps = true, .temperature_fallback = false } });
        defer stream.deinit();
        var n: usize = 0;
        while (n < pcm.len) : (n += step) {
            const u = try stream.pushPcm(pcm[n..@min(pcm.len, n + step)]);
            defer u.deinit(ma);
        }
        const end = try stream.flush();
        defer end.deinit(ma);
        print("live chunk={d} allocations={d} bytes={d} retained={d}\n", .{ step, meter.allocations, meter.allocated_bytes, meter.allocated_bytes - meter.freed_bytes });
    }
}
