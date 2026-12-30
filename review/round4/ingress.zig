const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
const Sink = struct {
    io: std.Io,
    fn send(ctx: *anyopaque, samples: []const f32) !void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        try std.Io.File.stdout().writeStreamingAll(self.io, std.mem.sliceAsBytes(samples));
    }
};
pub fn main(init: std.process.Init) !void {
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();
    const file = args.next().?;
    const source: s.audio.ingest.Source = if (std.mem.eql(u8, file, "-")) .{ .pipe = .{ .io = init.io, .file = std.Io.File.stdin() } } else if (std.mem.eql(u8, file, "bytes")) .{ .bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args.next().?, a, .limited(50000000)) } else .{ .file = .{ .path = file, .io = init.io } };
    var sink = Sink{ .io = init.io };
    source.stream(a, .{ .ctx = &sink, .write = Sink.send }) catch |e| {
        std.debug.print("{s}\n", .{@errorName(e)});
        std.process.exit(2);
    };
}
