//! Diagnostic output for the repository review. Compare values with the expected behavior in README.md.

const std = @import("std");
const s = @import("speech");
const a = std.testing.allocator;
const print = std.debug.print;

test "redaction examples" {
    const red = s.decode.redact;
    for ([_][]const u8{ "4111111111111111", "4111 1111 1111 1111", "bob@example.org,ann@example.com", "555 867", "5309" }) |txt| {
        const result = try red.redactText(a, txt, &red.RedactCategory.all_default);
        defer a.free(result);
        print("\n{s} -> {s}", .{ txt, result });
    }
    var w = try a.alloc(s.decode.align_mod.WordTiming, 1);
    w[0] = .{ .text = try a.dupe(u8, "bob@example.org,ann@example.com"), .start_ms = 0, .end_ms = 400, .probability = 0.9 };
    defer {
        for (w) |each| each.deinit(a);
        a.free(w);
    }
    var r = try red.Redactor.init(a, &.{.email});
    defer r.deinit();
    try r.redactWords(a, &w);
    print("\nword -> {s}\n", .{w[0].text});
}

test "synthetic ASR" {
    var m = try s.model.WhisperModel.initSynthetic(a, .{
        .n_vocab = 64,
        .n_audio_ctx = 8,
        .n_audio_state = 16,
        .n_audio_head = 2,
        .n_audio_layer = 1,
        .n_text_ctx = 16,
        .n_text_state = 16,
        .n_text_head = 2,
        .n_text_layer = 1,
        .n_mels = 80,
    });
    defer m.deinit(a);
    const e = s.model.Engine;
    const mel: [80 * 16]f32 = @splat(0.1);
    const enc = try e.encodeMel(a, &m, &mel, 16, 8, 1);
    defer enc.deinit(a);
    var cross = try s.tensor.kv_cache.CrossKVCache.init(a, 1, 8, 16);
    defer cross.deinit(a);
    e.precomputeCrossKV(&m, &enc, &cross, 1);
    for ([_]usize{ 0, 4, 14 }) |n| {
        for ([_]bool{ false, true }) |draft| {
            const res = try s.decode.decoder.decodeChunk(a, &m, &cross, 100, .{
                .temperature_fallback = false,
                .without_timestamps = true,
                .max_tokens = n,
                .n_threads = 1,
                .draft_model = if (draft) &m else null,
                .draft_cross_kv = if (draft) &cross else null,
            });
            defer res.deinit(a);
            print("\nmax={} draft={} avg={d:.4} fallback={} loop={} tokens={any}", .{ n, draft, res.avg_logprob, res.fallback_triggered, s.decode.decoder.hasRepetitionLoop(res.tokens), res.tokens });
        }
    }
    var sess = s.StreamSession.init(a, &m, .{});
    defer sess.deinit();
    var pcm: [32000]f32 = @splat(0.0);
    @memset(pcm[0..16000], 0.2);
    const u = try sess.pushPcm(&pcm);
    defer u.deinit(a);
    print("\n2s push -> retained={} samples peak={d}, cache initialized={}\n", .{ sess.pcm_buf.items.len, std.mem.max(f32, sess.pcm_buf.items), sess.cross_kv != null });
}

test "word boundaries inside a UTF-8 character" {
    // The two pieces together encode the single character 中.
    const pieces = try a.alloc([]u8, 2);
    pieces[0] = try a.dupe(u8, "\xe4\xb8");
    pieces[1] = try a.dupe(u8, "\xad");
    var tok = try s.model.tokenizer.Tokenizer.initFromTokens(a, pieces, 64);
    defer tok.deinit(a);
    const words = try s.decode.align_mod.groupTokensIntoWords(a, &tok, &.{ 0, 1 }, &.{ 1, 1 }, &.{ 0, 1 }, &.{ 1, 2 }, 0, 40, "zh");
    defer {
        for (words) |w| w.deinit(a);
        a.free(words);
    }
    for (words) |w| print("\nword bytes={any} valid UTF-8={}\n", .{ w.text, std.unicode.utf8ValidateSlice(w.text) });
}
