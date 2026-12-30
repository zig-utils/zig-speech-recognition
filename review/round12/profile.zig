//! Compare paired passes in one process with a preloaded model.
const std = @import("std");
const speech = @import("speech");
const a = std.heap.page_allocator;
const Trie = speech.decode.hotwords.HotwordTrie;
pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var m = try speech.model.hub.loadFromFile(a, init.io, args[1]);
    defer m.deinit(a);
    var base = try Trie.init(a, &m.tokenizer, &.{ "NASA", "nasa" }, 2.5);
    defer base.deinit(a);
    var repeated = try Trie.init(a, &m.tokenizer, &.{ "NASA", " NASA ", "nasa", "nasa ", " NASA" }, 2.5);
    defer repeated.deinit(a);
    if (base.tokenizer_calls != repeated.tokenizer_calls or base.sequences.len != repeated.sequences.len) return error.Duplicate;
    for (base.sequences, repeated.sequences) |x, y| if (!std.mem.eql(u32, x, y)) return error.SequenceMismatch;
    std.debug.print("hints\t{d}\t{d}\t{d}\n", .{ base.tokenizer_calls, repeated.tokenizer_calls, base.sequences.len });
    for (args[2..], 0..) |filename, index| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, filename, a, .limited(512000));
        defer a.free(bytes);
        const pcm = try a.alloc(f32, bytes.len / 2);
        defer a.free(pcm);
        for (pcm, 0..) |*x, i| x.* = @as(f32, @floatFromInt(std.mem.readInt(i16, bytes[i * 2 ..][0..2], .little))) / 32768;
        if (index == 0) {
            for ([_]usize{ 500, 1000, 1700 }) |step| for ([_]usize{ 300, step }) |first| {
                var session = speech.StreamSession.init(a, &m, .{ .step_ms = @intCast(first), .changes_only = true, .recovery_beam = 3, .decode = .{ .n_threads = 2, .temperature_fallback = false, .without_timestamps = true } });
                defer session.deinit();
                var pos: usize = 0;
                while (pos < pcm.len) {
                    const end = @min(pcm.len, pos + session.opts.step_ms * 16);
                    const update = try session.pushPcm(pcm[pos..end]);
                    defer update.deinit(a);
                    std.debug.print("step\t{d}\t{d}\t{d}\t{s}\t{s}\n", .{ step, first, update.audio_cursor_ms, update.confirmed_text, update.tentative_text });
                    session.opts.step_ms = @intCast(step);
                    pos = end;
                }
                const final = try session.flush();
                defer final.deinit(a);
                std.debug.print("flush\t{d}\t{d}\t{d}\t{s}\t\n", .{ step, first, final.audio_cursor_ms, final.confirmed_text });
            };
            continue;
        }
        for (0..5) |trial| for (0..2) |run| {
            const expansion = (trial + run) % 2 == 0;
            const t = try speech.decode.Transcriber.transcribePcm16k(a, &m, pcm, .{ .allow_expansion = expansion, .n_threads = 2, .word_timestamps = true });
            defer t.deinit(a);
            std.debug.print("command\t{d}\t{d}\t{}\t{d:.2}\t{d}\t{s}\n", .{ index, trial, expansion, t.timings.wall_ms, t.timings.expanded_passes, t.text });
        };
    }
}
