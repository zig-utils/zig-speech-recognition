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
