//! Compare a short reply to a different sentence using the real persistent
//! speaker bank. The input has eight rounds of twenty speakers per split.
const std = @import("std");
const d = @import("speech").decode.diarize;
const alloc = std.heap.page_allocator;
const Clip = struct {
    reference: [d.EMBED_DIM]f32,
    reply: []const f32,
};

fn samples(data: []const u8, cursor: *usize) ![]f32 {
    if (data.len - cursor.* < 4) return error.ShortHeader;
    const size = std.mem.readInt(u32, data[cursor.*..][0..4], .little);
    cursor.* += 4;
    if (size > 35200 or size == 0 or size > (data.len - cursor.*) / 2) return error.InvalidLength;
    const pcm = try alloc.alloc(f32, size);
    for (pcm) |*v| {
        v.* = @as(f32, @floatFromInt(std.mem.readInt(i16, data[cursor.*..][0..2], .little))) / 32768;
        cursor.* += 2;
    }
    return pcm;
}

fn run(data: []const u8, cursor: *usize, split: usize) !void {
    var clips: [160]Clip = undefined;
    var loaded: usize = 0;
    defer for (clips[0..loaded]) |c| alloc.free(c.reply);
    for (&clips) |*clip| {
        const sentence = try samples(data, cursor);
        defer alloc.free(sentence);
        clip.reference = try d.extractSpeakerEmbedding(alloc, sentence);
        clip.reply = try samples(data, cursor);
        loaded += 1;
    }
    var bank = d.Speakers{};
    defer bank.deinit(alloc);
    for (clips, 0..) |clip, index| {
        const round = index / 20;
        const speaker = index % 20;
        const span = d.SegmentSpan{ .start_ms = 0, .end_ms = @intCast(clip.reply.len / 16) };
        for (1..8) |shift| {
            const first = ((round + shift) % 8) * 20;
            const other = (speaker + shift) % 20;
            // Three independent trials: a returning voice, a new voice,
            // and a choice between two known speakers. Reverse their order.
            for (0..3) |mode| {
                bank.sums.clearRetainingCapacity();
                bank.weights.clearRetainingCapacity();
                const reversed = (index + shift) % 2 == 0;
                const refs = if (reversed) [2]usize{ other, speaker } else [2]usize{ speaker, other };
                for (refs) |ref| {
                    if ((mode == 0 and ref != speaker) or (mode == 1 and ref != other)) continue;
                    try bank.sums.append(alloc, clips[first + ref].reference);
                    try bank.weights.append(alloc, 1);
                }
                bank.ambiguous_windows = 0;
                const labels = try d.diarizeWindow(alloc, clip.reply, &.{span}, .{}, &bank);
                defer alloc.free(labels);
                const id = labels[0];
                const expected: u32 = if (mode == 2) @intFromBool(reversed) else @intCast(mode);
                std.debug.print("{d},{d},{d},{d},{d},{d},{d}\n", .{ split, index, shift, mode, expected, id, bank.ambiguous_windows });
            }
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.MissingFile;
    const data = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], alloc, .limited(32 * 1024 * 1024));
    defer alloc.free(data);
    var cursor: usize = 0;
    for (0..2) |split| try run(data, &cursor, split);
    if (cursor != data.len) return error.TrailingData;
}
