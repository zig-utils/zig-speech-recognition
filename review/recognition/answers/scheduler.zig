//! Check the actual energy detector without loading a recognition model.
const std = @import("std");
const audio = @import("speech").audio;
const Windows = audio.windows.Windows;
const alloc = std.heap.c_allocator;

const Result = struct {
    count: usize = 0,
    start: usize = 0,
    end: usize = 0,
    reply: bool = false,
    active: u64 = 0,
    faint: u64 = 0,
};

const Receiver = struct {
    windows: *const Windows,
    result: Result = .{},

    pub fn region(self: *@This(), samples: []const f32, start: usize) !void {
        const r = &self.result;
        if (r.reply) return error.RegionAfterReply;
        r.reply = self.windows.reply == .decoding;
        if (r.reply and (r.count == 0 or start != r.end)) return error.InvalidReply;
        r.count += 1;
        r.start = start;
        r.end = start + samples.len;
    }
};

fn check(pcm: []const f32, step: usize) !Result {
    var windows = Windows{ .a = alloc, .context = 480000, .options = .{}, .preserve_faint = true, .reply = .listening };
    defer windows.deinit();
    var receiver = Receiver{ .windows = &windows };
    var pos: usize = 0;
    while (pos < pcm.len) : (pos += step) try windows.push(pcm[pos..@min(pos + step, pcm.len)], &receiver);
    try windows.finish(&receiver);
    receiver.result.active = windows.active_frames;
    receiver.result.faint = windows.faint_frames;
    return receiver.result;
}

pub fn main(init: std.process.Init) !void {
    var buf: [65536]u8 = undefined;
    var file = std.Io.File.stdin().readerStreaming(init.io, &buf);
    const input = &file.interface;
    var replies: usize = 0;
    // Length-prefixed WAV edits followed by original FLAC recordings.
    for (0..102 + 2620) |i| {
        const n = try input.takeInt(u32, .little);
        if (n == 0 or n > 1048576) return error.InvalidSize;
        const data = try alloc.alloc(u8, n);
        defer alloc.free(data);
        try input.readSliceAll(data);
        const clip = try audio.ingest.loadMono16kFromBytes(alloc, data, .{});
        defer clip.deinit(alloc);
        if (clip.original_sample_rate != 16000 or clip.original_channels != 1 or clip.samples.len == 0) return error.InvalidFormat;
        const result = try check(clip.samples, clip.samples.len);
        if (i < 102) {
            for ([_]usize{ 317, 8000 }) |step| {
                if (!std.meta.eql(result, try check(clip.samples, step))) return error.PacketMismatch;
            }
            replies += @intFromBool(result.reply);
        } else if (result.reply) return error.UnexpectedReply;
    }
    std.debug.print("{d} searches on 102 edits, none on 2620 originals\n", .{replies});
}
