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

var g_q_vec: [384]f32 = undefined;
var g_q8_row: [12 * 34]u8 = undefined;
var g_q4_row: [12 * 18]u8 = undefined;
var g_q5_row: [12 * 22]u8 = undefined;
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
    for (&g_q_vec) |*v| v.* = rng.float(f32) - 0.5;
    speech.tensor.quant.quantizeRowQ8_0(&g_q_vec, &g_q8_row);
    speech.tensor.quant.quantizeRowQ4_0(&g_q_vec, &g_q4_row);
    speech.tensor.quant.quantizeRowQ5_0(&g_q_vec, &g_q5_row);
    for (&g_gelu_buf) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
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
    var acc: f32 = 0.0;
    for (0..384) |_| {
        acc += speech.tensor.quant.vecDot(.q8_0, &g_q8_row, &g_q_vec, &g_q8_row);
    }
    g_sink += acc;
}

fn benchMatvecQ4_0() void {
    var acc: f32 = 0.0;
    for (0..384) |_| {
        acc += speech.tensor.quant.vecDot(.q4_0, &g_q4_row, &g_q_vec, &g_q8_row);
    }
    g_sink += acc;
}

fn benchMatmul4x4Q8_0() void {
    var acc: f32 = 0.0;
    for (0..96) |_| {
        const blk = speech.tensor.quant.matMul4x4(.q8_0, &g_q8_row, &g_q8_row, &g_q8_row, &g_q8_row, &g_q_vec, &g_q_vec, &g_q_vec, &g_q_vec, &g_q8_row, &g_q8_row, &g_q8_row, &g_q8_row);
        acc += blk[0][0];
    }
    g_sink += acc;
}

fn benchMatmul4x4Q5_0() void {
    var acc: f32 = 0.0;
    for (0..96) |_| {
        const blk = speech.tensor.quant.matMul4x4(.q5_0, &g_q5_row, &g_q5_row, &g_q5_row, &g_q5_row, &g_q_vec, &g_q_vec, &g_q_vec, &g_q_vec, &g_q8_row, &g_q8_row, &g_q8_row, &g_q8_row);
        acc += blk[0][0];
    }
    g_sink += acc;
}

fn benchGeluSimd() void {
    speech.tensor.ops.geluInplaceMT(&g_gelu_buf, 4);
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

    var suite = bench.BenchmarkSuite.init(init.gpa, init.io);
    defer suite.deinit();
    try suite.add("log-mel 5s 80bins", benchLogMel5s);
    try suite.add("vad 5s spectral", benchVad5s);
    try suite.add("sgemm 64x384x384", benchSgemm64x384x384);
    try suite.add("matvec q8_0 384x384", benchMatvecQ8_0);
    try suite.add("matvec q4_0 384x384", benchMatvecQ4_0);
    try suite.add("matmul4x4 q8_0 sdot", benchMatmul4x4Q8_0);
    try suite.add("matmul4x4 q5_0 sdot", benchMatmul4x4Q5_0);
    try suite.add("gelu simd 98k mt", benchGeluSimd);
    try suite.add("flash-attn 64x150 h6 d64", benchFlashAttention);
    suite.setBaseline(out_path);
    try suite.run();
    std.mem.doNotOptimizeAway(g_sink);
}
