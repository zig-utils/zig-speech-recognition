//! `zig build bench -- zig-out/bench.json`: benchmarks Log-Mel, VAD, SGEMM,
//! quantized Q8_0/Q4_0 matvec, and Flash-Style Attention using Pantry `zig-bench`.
const std = @import("std");
const bench = @import("bench");
const speech = @import("speech");

const MEL_SAMPLES: usize = 16_000 * 5; // 5 seconds of 16 kHz audio

var g_alloc: std.mem.Allocator = undefined;
var g_pcm: [MEL_SAMPLES]f32 = undefined;
var g_mel_filters: []f32 = &.{};

var g_a: [64 * 384]f32 = undefined;
var g_b_f32: [384 * 384]f32 = undefined;
var g_c: [64 * 384]f32 = undefined;

const vocab = 51865;
var inputs: [4][384]f32 = undefined;
var qinputs: [4][12 * 34]u8 = undefined;
var q8: [][12 * 34]u8 = undefined;
var q4: [384][12 * 18]u8 = undefined;
var q5: [384][12 * 22]u8 = undefined;
var gelu_input: [64 * 1536]f32 = undefined;
var g_gelu_buf: [64 * 1536]f32 = undefined;

var g_attn_q: [64 * 384]f32 = undefined;
var g_attn_k: [150 * 384]f32 = undefined;
var g_attn_v: [150 * 384]f32 = undefined;
var g_attn_o: [64 * 384]f32 = undefined;
var g_sink: f32 = 0.0;

fn initFixtures() !void {
    var prng = std.Random.DefaultPrng.init(0x5a53_5231);
    const rng = prng.random();
    for (&g_pcm, 0..) |*s, i| {
        s.* = 0.25 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    }
    g_mel_filters = try speech.audio.mel.computeSlaneyMelFilters(g_alloc, 80);
    for (&g_a) |*v| v.* = rng.float(f32) - 0.5;
    for (&g_b_f32) |*v| v.* = rng.float(f32) - 0.5;
    for (&inputs, &qinputs) |*x, *qx| {
        for (x) |*v| v.* = rng.float(f32) - 0.5;
        speech.tensor.quant.quantizeRowQ8_0(x, qx);
    }
    q8 = try g_alloc.alloc([12 * 34]u8, vocab);
    for (q8, 0..) |*row, i| {
        var x: [384]f32 = undefined;
        for (&x) |*v| v.* = rng.float(f32) - 0.5;
        speech.tensor.quant.quantizeRowQ8_0(&x, row);
        if (i < 384) {
            speech.tensor.quant.quantizeRowQ4_0(&x, &q4[i]);
            speech.tensor.quant.quantizeRowQ5_0(&x, &q5[i]);
        }
    }
    for (&gelu_input) |*v| v.* = rng.float(f32) * 2 - 1;
    for (&g_attn_q) |*v| v.* = rng.float(f32) - 0.5;
    for (&g_attn_k) |*v| v.* = rng.float(f32) - 0.5;
    for (&g_attn_v) |*v| v.* = rng.float(f32) - 0.5;
}

fn benchLogMel5s() void {
    const mel = speech.audio.mel.computeLogMel(g_alloc, &g_pcm, 80, g_mel_filters, false) catch unreachable;
    g_sink += mel.data[0];
    mel.deinit(g_alloc);
}

fn benchVad5s() void {
    const spans = speech.audio.vad.detectSpeechSpans(g_alloc, &g_pcm, .{}) catch unreachable;
    g_sink += @floatFromInt(spans.len);
    g_alloc.free(spans);
}

fn benchSgemm64x384x384() void {
    speech.tensor.gemm.sgemm(false, true, 64, 384, 384, 1.0, &g_a, 384, &g_b_f32, 384, 0.0, &g_c, 384);
    g_sink += g_c[0];
}

fn benchMatvecQ8_0() void {
    matvec(.q8_0, q8[0..384]);
}
var vocab_logits: [vocab]f32 = undefined;
fn projectVocab(threads: usize, start: usize, end: usize) void {
    const matrix = speech.tensor.Tensor.WeightMatrix{ .rows = vocab, .cols = 384, .qtype = .q8_0, .bytes = std.mem.sliceAsBytes(q8), .owned = false };
    speech.tensor.gemm.linearForwardEx(1, &matrix, &inputs[0], null, &vocab_logits, start, end, null, threads);
    g_sink += vocab_logits[end - 1];
}
fn benchVocab() void {
    projectVocab(4, 0, vocab);
}

// Compare all scheduled rows to a single-thread projection. Sentinel
// rows detect writes beyond a pruned interval. Exclude setup from timing.
fn profileVocab(io: std.Io) !void {
    const reference = try g_alloc.alloc(f32, vocab);
    defer g_alloc.free(reference);
    for ([_][2]usize{ .{ 0, vocab }, .{ 0, 50257 }, .{ 50364, vocab } }) |range| {
        const start = range[0];
        const end = range[1];
        @memset(&vocab_logits, -123456);
        projectVocab(1, start, end);
        @memcpy(reference, &vocab_logits);
        var checksum: f64 = 0;
        for (reference[start..end]) |v| {
            if (!std.math.isFinite(v) or v == -123456) return error.IncompleteProjection;
            checksum += v;
        }
        for (1..9) |threads| {
            @memset(&vocab_logits, -123456);
            projectVocab(threads, start, end);
            if (!std.mem.eql(f32, reference, &vocab_logits)) return error.ProjectionMismatch;
            if (!std.mem.allEqual(f32, vocab_logits[0..start], -123456) or !std.mem.allEqual(f32, vocab_logits[end..], -123456)) return error.PruningMismatch;
            var samples: [21]u64 = undefined;
            for (&samples) |*elapsed| {
                const t = std.Io.Clock.awake.now(io).nanoseconds;
                projectVocab(threads, start, end);
                elapsed.* = @intCast(std.Io.Clock.awake.now(io).nanoseconds - t);
            }
            std.mem.sort(u64, &samples, {}, std.sort.asc(u64));
            std.debug.print("vocab rows={d}..{d} threads={d} checksum={d:.6} p50_ns={d} p95_ns={d}\n", .{ start, end, threads, checksum, samples[10], samples[19] });
        }
    }
}
fn benchMatvecQ4_0() void {
    matvec(.q4_0, &q4);
}
fn matvec(comptime kind: speech.tensor.quant.QuantType, rows: anytype) void {
    var acc: f32 = 0;
    for (rows) |*row| acc += speech.tensor.quant.vecDot(kind, row, &inputs[0], &qinputs[0]);
    g_sink += acc;
}

fn benchMatmul4x4Q8_0() void {
    matmul(.q8_0, q8[0..384]);
}
fn benchMatmul4x4Q5_0() void {
    matmul(.q5_0, &q5);
}
fn matmul(comptime kind: speech.tensor.quant.QuantType, rows: anytype) void {
    var acc: f32 = 0;
    for (0..rows.len / 4) |i| {
        const w = rows[i * 4 ..];
        const block = speech.tensor.quant.matMul4x4(kind, &w[0], &w[1], &w[2], &w[3], &inputs[0], &inputs[1], &inputs[2], &inputs[3], &qinputs[0], &qinputs[1], &qinputs[2], &qinputs[3]);
        for (block) |row| for (row) |v| {
            acc += v;
        };
    }
    g_sink += acc;
}

fn benchGeluSimd() void {
    speech.tensor.ops.geluMT(&gelu_input, &g_gelu_buf, 4);
    std.mem.doNotOptimizeAway(&g_gelu_buf);
    g_sink += g_gelu_buf[0];
}

fn benchFlashAttention() void {
    speech.tensor.ops.flashAttentionMT(&g_attn_q, &g_attn_k, &g_attn_v, &g_attn_o, 64, 150, 6, 64, false, 0, null, 4);
    g_sink += g_attn_o[0];
}

pub fn main(init: std.process.Init) !void {
    g_alloc = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const out_path = if (args.len > 1) args[1] else "zig-out/bench.json";
    if (std.fs.path.dirname(out_path)) |dir| try std.Io.Dir.cwd().createDirPath(init.io, dir);

    try initFixtures();
    defer g_alloc.free(g_mel_filters);
    defer g_alloc.free(q8);
    const builtin = @import("builtin");
    std.debug.print("Zig {s} CPU {s} Accelerate={} Metal={} workers=1..8 (vocabulary), 4 (GELU, attention, Mel), 1 (dot kernels)\n", .{ builtin.zig_version_string, builtin.cpu.model.name, speech.use_accelerate, speech.use_metal });

    try profileStream(init.io, out_path);
    try profileHtml();
    try profileVocab(init.io);
    var suite = bench.BenchmarkSuite.init(init.gpa, init.io);
    defer suite.deinit();
    try suite.add("log-mel 5s 80bins", benchLogMel5s);
    try suite.add("vad 5s spectral", benchVad5s);
    try suite.add("sgemm 64x384x384", benchSgemm64x384x384);
    try suite.add("vocabulary q8_0 51865x384", benchVocab);
    try suite.add("hot matvec q8_0 384x384", benchMatvecQ8_0);
    try suite.add("matvec q4_0 384x384", benchMatvecQ4_0);
    try suite.add("matmul4x4 q8_0 sdot", benchMatmul4x4Q8_0);
    try suite.add("matmul4x4 q5_0 sdot", benchMatmul4x4Q5_0);
    try suite.add("gelu simd 98k mt", benchGeluSimd);
    try suite.add("flash-attn 64x150 h6 d64", benchFlashAttention);
    suite.setBaseline(out_path);
    try suite.run();
    std.mem.doNotOptimizeAway(g_sink);
}

// Exercise rolling inference with deterministic weights and 20 ms producer
// blocks. Cursor times measure audio consumed. Wall time includes a producer
// stall, while per-push timing measures processing only.
fn profileStream(io: std.Io, out_path: []const u8) !void {
    var model = try speech.model.WhisperModel.initSyntheticTerminating(g_alloc, .{
        .n_vocab = 64,
        .n_audio_ctx = 64,
        .n_audio_state = 16,
        .n_audio_head = 2,
        .n_audio_layer = 1,
        .n_text_ctx = 32,
        .n_text_state = 16,
        .n_text_head = 2,
        .n_text_layer = 1,
        .n_mels = 80,
    });
    defer model.deinit(g_alloc);
    var meter = std.testing.FailingAllocator.init(g_alloc, .{});
    const a = meter.allocator();
    var session = speech.StreamSession.init(a, &model, .{ .step_ms = 200, .max_window_ms = 1200, .changes_only = true, .decode = .{ .n_threads = 1, .without_timestamps = true, .temperature_fallback = false } });
    defer session.deinit();
    var first: u64 = 0;
    var confirmed: u64 = 0;
    var revisions: usize = 0;
    var last_ns: i96 = 0;
    var retained: usize = 0;
    var prefix_ns: i96 = 0;
    var timings: [MEL_SAMPLES / 320]u64 = undefined;
    const start = std.Io.Clock.awake.now(io).nanoseconds;
    var previous: std.ArrayList(u8) = .empty;
    defer previous.deinit(g_alloc);
    for (&timings, 0..) |*elapsed, i| {
        if (i == 4) try io.sleep(.fromMilliseconds(10), .awake);
        const t = std.Io.Clock.awake.now(io).nanoseconds;
        {
            const update = try session.pushPcm(g_pcm[i * 320 ..][0..320]);
            defer update.deinit(a);
            const now = std.Io.Clock.awake.now(io).nanoseconds;
            elapsed.* = @intCast(now - t);
            if (first == 0 and update.tentative_text.len + update.confirmed_text.len != 0) {
                first = update.audio_cursor_ms;
                prefix_ns = now - start;
            }
            if (update.confirmed_text.len != 0) {
                if (confirmed == 0) confirmed = update.audio_cursor_ms;
                last_ns = now - start;
            }
            if (update.tentative_changed or update.confirmed_text.len != 0) {
                const accepted = std.mem.trimStart(u8, update.confirmed_text, " ");
                const rest = if (std.mem.startsWith(u8, previous.items, accepted)) std.mem.trimStart(u8, previous.items[accepted.len..], " ") else previous.items;
                const current = if (update.tentative_changed) update.tentative_text else previous.items;
                if (!std.mem.startsWith(u8, accepted, previous.items) and
                    (!std.mem.startsWith(u8, previous.items, accepted) or !std.mem.startsWith(u8, std.mem.trimStart(u8, current, " "), rest))) revisions += 1;
            }
            if (update.tentative_changed) {
                previous.clearRetainingCapacity();
                try previous.appendSlice(g_alloc, update.tentative_text);
            }
        }
        retained = @max(retained, meter.allocated_bytes - meter.freed_bytes);
    }
    const flush_start = std.Io.Clock.awake.now(io).nanoseconds;
    const final = try session.flush();
    const finish = std.Io.Clock.awake.now(io).nanoseconds;
    if (final.confirmed_text.len != 0) {
        if (confirmed == 0) confirmed = final.audio_cursor_ms;
        if (first == 0) {
            first = confirmed;
            prefix_ns = finish - start;
        }
        last_ns = finish - start;
        if (!std.mem.startsWith(u8, std.mem.trimStart(u8, final.confirmed_text, " "), previous.items)) revisions += 1;
    }
    defer final.deinit(a);
    if (first == 0 or confirmed == 0 or confirmed < first or final.audio_cursor_ms != 5000) return error.MissingStreamOutput;
    std.mem.sort(u64, &timings, {}, std.sort.asc(u64));
    const line = try std.fmt.allocPrint(g_alloc, "{{\"synthetic\":true,\"completed\":true,\"flush_ns\":{d},\"last_confirmed_ns\":{d},\"total_wall_ns\":{d},\"block_ms\":20,\"source_stall_ms\":10,\"first_audio_ms\":{d},\"first_wall_ns\":{d},\"confirmed_audio_ms\":{d},\"confirmation_delay_ms\":{d},\"revisions\":{d},\"peak_retained_bytes\":{d},\"allocated_bytes\":{d},\"allocations\":{d},\"push_p95_ns\":{d},\"push_max_ns\":{d}}}\n", .{ finish - flush_start, last_ns, finish - start, first, prefix_ns, confirmed, confirmed - first, revisions, retained, meter.allocated_bytes, meter.allocations, timings[timings.len * 95 / 100], timings[timings.len - 1] });
    defer g_alloc.free(line);
    const path = try std.fmt.allocPrint(g_alloc, "{s}.stream.json", .{out_path});
    defer g_alloc.free(path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = line });
    std.debug.print("Rolling inference {s}", .{line});
}

// Track live allocation sizes at the renderer boundary, including temporary
// growth while the previous output buffer is still owned.
const PeakAllocator = struct {
    inner: std.mem.Allocator,
    current: usize = 0,
    peak: usize = 0,
    total: usize = 0,

    fn allocator(self: *PeakAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn change(self: *PeakAllocator, old: usize, new: usize) void {
        self.current = self.current - old + new;
        self.total += new -| old;
        self.peak = @max(self.peak, self.current);
    }
    fn alloc(ctx: *anyopaque, size: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        const result = self.inner.rawAlloc(size, alignment, ra) orelse return null;
        self.change(0, size);
        return result;
    }
    fn resize(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, size: usize, ra: usize) bool {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        if (!self.inner.rawResize(buf, alignment, size, ra)) return false;
        self.change(buf.len, size);
        return true;
    }
    fn remap(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, size: usize, ra: usize) ?[*]u8 {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        const result = self.inner.rawRemap(buf, alignment, size, ra) orelse return null;
        self.change(buf.len, size);
        return result;
    }
    fn free(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        self.inner.rawFree(buf, alignment, ra);
        self.change(buf.len, 0);
    }
};

fn profileHtml() !void {
    const text = "This recording has a long transcript. ";
    const count = 3600;
    const segments = try g_alloc.alloc(speech.Segment, count);
    defer g_alloc.free(segments);
    const all = try g_alloc.alloc(u8, text.len * count);
    defer g_alloc.free(all);
    for (segments, 0..) |*seg, i| {
        const part = all[i * text.len ..][0..text.len];
        @memcpy(part, text);
        seg.* = .{ .id = @intCast(i), .start_ms = @intCast(i * 2000), .end_ms = @intCast((i + 1) * 2000), .text = part };
    }
    var meter = PeakAllocator{ .inner = g_alloc };
    const a = meter.allocator();
    const html = try speech.formats.renderHtml(a, .{ .text = all, .language = @constCast("en"), .language_prob = 1, .duration_ms = count * 2000, .processing_ms = 0, .rtf = 0, .segments = segments });
    defer a.free(html);
    std.debug.print("HTML {d} segments, {d} output bytes, {d} peak bytes, {d} total allocated bytes\n", .{ count, html.len, meter.peak, meter.total });
}
