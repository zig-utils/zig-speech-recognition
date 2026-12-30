const std = @import("std");
const s = @import("speech");
const a = std.testing.allocator;
const print = std.debug.print;

test "threaded mel" {
    const samples: [79513]f32 = @splat(0.2);
    const r = try s.audio.mel.computeLogMelEx(a, &samples, 80, null, 696, 4);
    defer r.deinit(a);
}
test "boundary probes" {
    for ([_][]const u8{ "aaaaaaaaaaaaaaaaaaaaaaaa", "this is the song this is the song this is the song this is the song", "hello hello hello hello hello hello hello hello" }) |txt| print("\n{s} {d:.4}", .{ txt, s.decode.decoder.compressionRatio(a, txt) });
    var starts: [3]usize = undefined;
    var ends: [3]usize = undefined;
    try s.decode.align_mod.dtwAlign(a, &.{ 1, 1, 1 }, 1, 3, 1, &starts, &ends);
    print("\nstarts {any} ends {any}\n", .{ starts, ends });
    const pieces = try a.alloc([]u8, 2);
    pieces[0] = try a.dupe(u8, "\xe4\xb8");
    pieces[1] = try a.dupe(u8, "\xad");
    var tok = try s.model.tokenizer.Tokenizer.initFromTokens(a, pieces, 64);
    defer tok.deinit(a);
    const out = try tok.decode(a, &.{0});
    defer a.free(out);
    print("partial token UTF8 valid={}\n", .{std.unicode.utf8ValidateSlice(out)});
}
fn workerType(threads: usize, work: usize) void {
    const max_workers = @min(@max(threads, 1), s.tensor.thread_pool.MaxWorkers);
    const eff_workers = @min(max_workers, work / 786_432 + 1);
    print("max_workers={s}, eff_workers={s}, denominator type={s}\n", .{ @typeName(@TypeOf(max_workers)), @typeName(@TypeOf(eff_workers)), @typeName(@TypeOf(eff_workers * 12)) });
}
test "tile divisor and evaluation" {
    workerType(4, 696 * 384 * 240);
    for ([_][2][]const u8{ .{ "3.14", "3 14" }, .{ "-10", "10" }, .{ "a hundred and five", "105" }, .{ "he paid $1.50", "he paid one dollar fifty" }, .{ "one two three", "123" }, .{ "ΜΉΛΟ", "μήλο" }, .{ "I need a cab", "I need a cab" } }) |pair| {
        const score = try s.eval.evaluate(a, pair[0], pair[1]);
        const norm = try s.eval.normalizeWhisperText(a, pair[0]);
        defer a.free(norm);
        print("\n{s} -> {s} vs {s}, WER {d:.2}", .{ pair[0], norm, pair[1], score.wer });
    }
}

test "VAD boundary probes" {
    const pcm = try a.alloc(f32, 32 * 16000);
    defer a.free(pcm);
    @memset(pcm, 0.125);
    @memset(pcm[15 * 16000 .. 15 * 16000 + 7040], 0.0);
    const spans = try s.audio.vad.detectSpeechSpans(a, pcm, .{});
    defer a.free(spans);
    for (spans) |sp| print("\n{d}-{d}ms", .{ sp.startMs(), sp.endMs() });
    @memset(pcm, 0.125);
    const over = try s.audio.vad.detectSpeechSpans(a, pcm, .{ .max_chunk_ms = 0 });
    defer a.free(over);
    print("\nzero cap -> {d}ms\n", .{over[0].endMs()});
}
