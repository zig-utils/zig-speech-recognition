const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
pub fn main(init: std.process.Init) !void {
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args.next().?, a, .limited(100_000_000));
    defer a.free(bytes);
    var m = try s.model.ggml.loadFromBytesBorrowed(a, bytes);
    defer m.deinit(a);
    const pcm: [48000]f32 = @splat(0);
    const mel = try m.logMel(a, &pcm, 500, 1);
    defer mel.deinit(a);
    const e = s.model.Engine;
    const enc = try e.encodeMel(a, &m, mel.data, 500, 250, 1);
    defer enc.deinit(a);
    const h = m.hparams;
    var cross = try s.tensor.kv_cache.CrossKVCache.init(a, h.n_text_layer, 250, h.n_text_state);
    defer cross.deinit(a);
    e.precomputeCrossKV(&m, &enc, &cross, 1);
    var kv = try s.tensor.kv_cache.SelfKVCache.init(a, h.n_text_layer, h.n_text_ctx, h.n_text_state);
    defer kv.deinit(a);
    const logits = try a.alloc(f32, h.n_vocab * 2);
    defer a.free(logits);
    const sp = m.tokenizer.special;
    try e.decodeTokens(a, &m, &.{ sp.sot, sp.no_timestamps }, &cross, &kv, logits, true, null, 1);
    for (0..2) |i| {
        const row = logits[i * h.n_vocab ..][0..h.n_vocab];
        const mx = std.mem.max(f32, row);
        var sum: f64 = 0;
        for (row) |v| sum += @exp(@as(f64, v - mx));
        std.debug.print("row {d} no_speech={d:.6}\n", .{ i, @exp(@as(f64, row[sp.no_speech] - mx)) / sum });
    }
}
