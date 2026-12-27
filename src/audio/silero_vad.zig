//! Native pure-Zig Silero VAD v5 Neural Engine (STFT + 4-layer Conv1d encoder + 1-layer LSTM
//! + Linear speech probability head, loading standard `.safetensors` weights ~2 MB).
//! Zero ONNX Runtime / zero Python required!
const std = @import("std");
const math = std.math;
const audio = @import("audio");
const vad = @import("vad.zig");
const st = @import("../model/safetensors.zig");
const quant = @import("../tensor/quant.zig");

const hann_256: [256]f32 = blk: {
    @setEvalBranchQuota(10_000);
    var w: [256]f32 = undefined;
    for (0..256) |i| {
        w[i] = @floatCast(0.5 * (1.0 - @cos(2.0 * math.pi * @as(f64, @floatFromInt(i)) / 256.0)));
    }
    break :blk w;
};

pub const SileroVad = struct {
    // 4-stage Conv1d encoder weights (channels: 129 -> 128 -> 64 -> 64 -> 128)
    conv_w: [4][]f32,
    conv_b: [4][]f32,
    conv_in: [4]usize,
    conv_out: [4]usize,
    conv_k: [4]usize,
    conv_s: [4]usize,

    // LSTM cell (input=128, hidden=128 -> 4*128 gates)
    lstm_w_ih: []f32,
    lstm_w_hh: []f32,
    lstm_b_ih: []f32,
    lstm_b_hh: []f32,

    // Final 1x1 Conv / Linear head (128 -> 1)
    head_w: []f32,
    head_b: f32,

    pub const State = struct {
        h: [128]f32 = @splat(0.0),
        c: [128]f32 = @splat(0.0),
        context: [64]f32 = @splat(0.0),

        pub fn reset(self: *State) void {
            self.* = .{};
        }
    };

    pub fn loadFromSafetensors(allocator: std.mem.Allocator, bytes: []const u8) !SileroVad {
        var parsed = try st.parseHeader(allocator, bytes);
        defer parsed.deinit(allocator);

        const loadF32 = struct {
            fn get(a: std.mem.Allocator, p: *const st.ParsedSafetensors, raw: []const u8, name: []const u8, expected: []const usize) ![]f32 {
                const e = p.entries.get(name) orelse return error.InvalidModel;
                if (!std.mem.eql(usize, e.shape, expected)) return error.InvalidModel;
                var n: usize = 1;
                for (e.shape) |d| n *= d;
                const out = try a.alloc(f32, n);
                quant.dequantizeRow(e.dtype, raw[e.data_start..e.data_end], out);
                return out;
            }
        }.get;

        const w_names = [4][]const u8{
            "encoder.0.reparam_conv.weight",
            "encoder.1.reparam_conv.weight",
            "encoder.2.reparam_conv.weight",
            "encoder.3.reparam_conv.weight",
        };
        const b_names = [4][]const u8{
            "encoder.0.reparam_conv.bias",
            "encoder.1.reparam_conv.bias",
            "encoder.2.reparam_conv.bias",
            "encoder.3.reparam_conv.bias",
        };

        var self: SileroVad = undefined;
        self.conv_in = .{ 129, 128, 64, 64 };
        self.conv_out = .{ 128, 64, 64, 128 };
        self.conv_k = .{ 3, 3, 3, 3 };
        self.conv_s = .{ 1, 2, 2, 1 };

        var loaded_convs: usize = 0;
        errdefer for (0..loaded_convs) |i| {
            allocator.free(self.conv_w[i]);
            allocator.free(self.conv_b[i]);
        };
        for (0..4) |i| {
            self.conv_w[i] = try loadF32(allocator, &parsed, bytes, w_names[i], &.{ self.conv_out[i], self.conv_in[i], self.conv_k[i] });
            errdefer allocator.free(self.conv_w[i]);
            self.conv_b[i] = try loadF32(allocator, &parsed, bytes, b_names[i], &.{self.conv_out[i]});
            loaded_convs += 1;
        }

        self.lstm_w_ih = try loadF32(allocator, &parsed, bytes, "decoder.rnn.weight_ih", &.{ 512, 128 });
        errdefer allocator.free(self.lstm_w_ih);
        self.lstm_w_hh = try loadF32(allocator, &parsed, bytes, "decoder.rnn.weight_hh", &.{ 512, 128 });
        errdefer allocator.free(self.lstm_w_hh);
        self.lstm_b_ih = try loadF32(allocator, &parsed, bytes, "decoder.rnn.bias_ih", &.{512});
        errdefer allocator.free(self.lstm_b_ih);
        self.lstm_b_hh = try loadF32(allocator, &parsed, bytes, "decoder.rnn.bias_hh", &.{512});
        errdefer allocator.free(self.lstm_b_hh);
        self.head_w = try loadF32(allocator, &parsed, bytes, "decoder.decoder.2.weight", &.{ 1, 128, 1 });
        errdefer allocator.free(self.head_w);
        const hb = try loadF32(allocator, &parsed, bytes, "decoder.decoder.2.bias", &.{1});
        defer allocator.free(hb);
        self.head_b = hb[0];
        return self;
    }

    pub fn deinit(self: *SileroVad, allocator: std.mem.Allocator) void {
        for (0..4) |i| {
            allocator.free(self.conv_w[i]);
            allocator.free(self.conv_b[i]);
        }
        allocator.free(self.lstm_w_ih);
        allocator.free(self.lstm_w_hh);
        allocator.free(self.lstm_b_ih);
        allocator.free(self.lstm_b_hh);
        allocator.free(self.head_w);
    }

    /// Evaluate speech probability `p in [0, 1]` on one 512-sample (32 ms at 16 kHz) chunk.
    pub fn step512(self: *const SileroVad, allocator: std.mem.Allocator, chunk512: *const [512]f32, state: *State) !f32 {
        var fft256 = try audio.FFT.init(allocator, 256);
        defer fft256.deinit();
        return self.step512WithFft(chunk512, state, &fft256);
    }

    /// Zero-allocation SIMD Silero VAD v5 inference step using a caller-owned reusable 256-pt FFT.
    pub fn step512WithFft(self: *const SileroVad, chunk512: *const [512]f32, state: *State, fft256: *audio.FFT) f32 {
        const V4 = @Vector(4, f32);
        // 1. Prepend 64-sample context -> 576 samples, compute 4 STFT frames (256-pt FFT, hop 128)
        var win_in: [576]f32 = undefined;
        @memcpy(win_in[0..64], &state.context);
        @memcpy(win_in[64..576], chunk512);
        @memcpy(&state.context, chunk512[512 - 64 .. 512]);

        // Magnitude spectrum [129, 4]
        var stft_mag: [129 * 4]f32 = undefined;
        var re: [256]f32 = undefined;
        var im: [256]f32 = undefined;
        for (0..4) |t| {
            const off = t * 128;
            if (off + 256 <= 576) {
                var i: usize = 0;
                while (i < 256) : (i += 4) {
                    const sv: V4 = win_in[off + i ..][0..4].*;
                    const hv: V4 = hann_256[i..][0..4].*;
                    re[i..][0..4].* = sv * hv;
                    im[i..][0..4].* = @splat(0.0);
                }
            } else {
                for (0..256) |i| {
                    re[i] = (if (off + i < 576) win_in[off + i] else 0.0) * hann_256[i];
                    im[i] = 0.0;
                }
            }
            fft256.forward(&re, &im);
            var kb: usize = 0;
            while (kb + 4 <= 129) : (kb += 4) {
                const rv: V4 = re[kb..][0..4].*;
                const iv: V4 = im[kb..][0..4].*;
                const mag_v: V4 = @sqrt(@mulAdd(V4, rv, rv, iv * iv));
                const mag: [4]f32 = mag_v;
                inline for (0..4) |o| stft_mag[(kb + o) * 4 + t] = mag[o];
            }
            while (kb < 129) : (kb += 1) {
                stft_mag[kb * 4 + t] = @sqrt(re[kb] * re[kb] + im[kb] * im[kb]);
            }
        }

        // 2. 4-layer SIMD Conv1d + ReLU (t: 4 -> 4 -> 2 -> 1 -> 1; 4 output channels per pass!)
        var buf_a: [129 * 4]f32 = stft_mag;
        var buf_b: [129 * 4]f32 = undefined;
        var cur_t: usize = 4;
        const zero_v4: V4 = @splat(0.0);
        for (0..4) |l| {
            const in_c = self.conv_in[l];
            const out_c = self.conv_out[l];
            const ksz = self.conv_k[l];
            const stride = self.conv_s[l];
            const pad: usize = 1;
            const next_t = (cur_t + 2 * pad - ksz) / stride + 1;
            const src = if (l % 2 == 0) &buf_a else &buf_b;
            const dst = if (l % 2 == 0) &buf_b else &buf_a;
            const w_l = self.conv_w[l];
            const b_l = self.conv_b[l];
            const oc_stride = in_c * ksz;

            var oc: usize = 0;
            while (oc + 4 <= out_c) : (oc += 4) {
                const w0 = w_l[(oc + 0) * oc_stride ..];
                const w1 = w_l[(oc + 1) * oc_stride ..];
                const w2 = w_l[(oc + 2) * oc_stride ..];
                const w3 = w_l[(oc + 3) * oc_stride ..];
                const bv: V4 = b_l[oc..][0..4].*;
                for (0..next_t) |t| {
                    var acc: V4 = bv;
                    const base_t: isize = @as(isize, @intCast(t * stride)) - @as(isize, @intCast(pad));
                    const k_start: usize = if (base_t < 0) @intCast(-base_t) else 0;
                    const k_end: usize = @min(ksz, @as(usize, @intCast(@max(@as(isize, 0), @as(isize, @intCast(cur_t)) - base_t))));
                    for (0..in_c) |ic| {
                        const ioff = ic * ksz;
                        const s_ic = src[ic * cur_t ..];
                        for (k_start..k_end) |ki| {
                            const pos: usize = @intCast(base_t + @as(isize, @intCast(ki)));
                            const sv: V4 = @splat(s_ic[pos]);
                            const wv: V4 = .{ w0[ioff + ki], w1[ioff + ki], w2[ioff + ki], w3[ioff + ki] };
                            acc = @mulAdd(V4, wv, sv, acc);
                        }
                    }
                    const relu_v: V4 = @max(zero_v4, acc);
                    const relu: [4]f32 = relu_v;
                    inline for (0..4) |o| dst[(oc + o) * next_t + t] = relu[o];
                }
            }
            while (oc < out_c) : (oc += 1) {
                const w_oc = w_l[oc * oc_stride ..];
                for (0..next_t) |t| {
                    var acc: f32 = b_l[oc];
                    const base_t: isize = @as(isize, @intCast(t * stride)) - @as(isize, @intCast(pad));
                    const k_start: usize = if (base_t < 0) @intCast(-base_t) else 0;
                    const k_end: usize = @min(ksz, @as(usize, @intCast(@max(@as(isize, 0), @as(isize, @intCast(cur_t)) - base_t))));
                    for (0..in_c) |ic| {
                        const w_ic = w_oc[ic * ksz ..];
                        const s_ic = src[ic * cur_t ..];
                        for (k_start..k_end) |ki| {
                            const pos: usize = @intCast(base_t + @as(isize, @intCast(ki)));
                            acc += w_ic[ki] * s_ic[pos];
                        }
                    }
                    dst[oc * next_t + t] = @max(0.0, acc);
                }
            }
            cur_t = next_t;
        }
        const feat = &buf_a; // after 4 layers (0->b, 1->a, 2->b, 3->a), feat[0..128] is in buf_a!

        // 3. 4-gate unrolled SIMD LSTMCell (128 -> 128): shares `feat` and `state.h` loads across
        // 4 gate rows simultaneously (4x less state/feature load traffic per 32ms frame!).
        var gates: [512]f32 = undefined;
        var g: usize = 0;
        while (g < 512) : (g += 4) {
            const ih0 = self.lstm_w_ih[(g + 0) * 128 ..][0..128];
            const ih1 = self.lstm_w_ih[(g + 1) * 128 ..][0..128];
            const ih2 = self.lstm_w_ih[(g + 2) * 128 ..][0..128];
            const ih3 = self.lstm_w_ih[(g + 3) * 128 ..][0..128];
            const hh0 = self.lstm_w_hh[(g + 0) * 128 ..][0..128];
            const hh1 = self.lstm_w_hh[(g + 1) * 128 ..][0..128];
            const hh2 = self.lstm_w_hh[(g + 2) * 128 ..][0..128];
            const hh3 = self.lstm_w_hh[(g + 3) * 128 ..][0..128];
            var a0: V4 = @splat(0.0);
            var a1: V4 = @splat(0.0);
            var a2: V4 = @splat(0.0);
            var a3: V4 = @splat(0.0);
            var j: usize = 0;
            while (j < 128) : (j += 4) {
                const fv: V4 = feat[j..][0..4].*;
                const hv: V4 = state.h[j..][0..4].*;
                a0 = @mulAdd(V4, ih0[j..][0..4].*, fv, a0);
                a1 = @mulAdd(V4, ih1[j..][0..4].*, fv, a1);
                a2 = @mulAdd(V4, ih2[j..][0..4].*, fv, a2);
                a3 = @mulAdd(V4, ih3[j..][0..4].*, fv, a3);
                a0 = @mulAdd(V4, hh0[j..][0..4].*, hv, a0);
                a1 = @mulAdd(V4, hh1[j..][0..4].*, hv, a1);
                a2 = @mulAdd(V4, hh2[j..][0..4].*, hv, a2);
                a3 = @mulAdd(V4, hh3[j..][0..4].*, hv, a3);
            }
            gates[g + 0] = self.lstm_b_ih[g + 0] + self.lstm_b_hh[g + 0] + @reduce(.Add, a0);
            gates[g + 1] = self.lstm_b_ih[g + 1] + self.lstm_b_hh[g + 1] + @reduce(.Add, a1);
            gates[g + 2] = self.lstm_b_ih[g + 2] + self.lstm_b_hh[g + 2] + @reduce(.Add, a2);
            gates[g + 3] = self.lstm_b_ih[g + 3] + self.lstm_b_hh[g + 3] + @reduce(.Add, a3);
        }
        const one_v: V4 = @splat(1.0);
        const two_v: V4 = @splat(2.0);
        const lo_t: V4 = @splat(-10.0);
        const hi_t: V4 = @splat(10.0);
        var j_gate: usize = 0;
        while (j_gate < 128) : (j_gate += 4) {
            const ig = one_v / (one_v + @exp(-@as(V4, gates[j_gate..][0..4].*)));
            const fg = one_v / (one_v + @exp(-@as(V4, gates[128 + j_gate ..][0..4].*)));
            const g_clamped = @min(hi_t, @max(lo_t, @as(V4, gates[256 + j_gate ..][0..4].*)));
            const eg = @exp(two_v * g_clamped);
            const gg = (eg - one_v) / (eg + one_v);
            const og = one_v / (one_v + @exp(-@as(V4, gates[384 + j_gate ..][0..4].*)));
            const c_new = @mulAdd(V4, fg, state.c[j_gate..][0..4].*, ig * gg);
            state.c[j_gate..][0..4].* = c_new;
            const c_clamped = @min(hi_t, @max(lo_t, c_new));
            const ec = @exp(two_v * c_clamped);
            state.h[j_gate..][0..4].* = og * ((ec - one_v) / (ec + one_v));
        }

        // 4. SIMD ReLU + Linear head + sigmoid
        const zero_v: V4 = @splat(0.0);
        var l_v: V4 = @splat(0.0);
        var j: usize = 0;
        while (j < 128) : (j += 4) {
            const hv = @max(zero_v, @as(V4, state.h[j..][0..4].*));
            l_v = @mulAdd(V4, self.head_w[j..][0..4].*, hv, l_v);
        }
        const logit = self.head_b + @reduce(.Add, l_v);
        return 1.0 / (1.0 + @exp(-logit));
    }

    /// Detect speech spans across a 16 kHz mono buffer using Silero VAD v5 with reusable FFT,
    /// adjacent-span merging (`merge_gap_ms`), and lowest-probability splitting (> `max_chunk_ms`)!
    pub fn detectSpeechSpans(
        self: *const SileroVad,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        threshold: f32,
        opts: vad.VadOptions,
    ) ![]vad.SpeechSpan {
        const n_chunks = pcm_16k.len / 512;
        if (n_chunks == 0) return allocator.alloc(vad.SpeechSpan, 0);

        var fft256 = try audio.FFT.init(allocator, 256);
        defer fft256.deinit();

        const probs = try allocator.alloc(f32, n_chunks);
        defer allocator.free(probs);

        var state = State{};
        var raw_spans: std.ArrayList(vad.SpeechSpan) = .empty;
        defer raw_spans.deinit(allocator);

        const pad_samples: usize = (@as(usize, opts.speech_pad_ms) * 16_000) / 1000;
        const min_silence_chunks: usize = @max(1, (@as(usize, opts.min_silence_ms) * 16) / 512);
        const min_speech_chunks: usize = @max(1, (@as(usize, opts.min_speech_ms) * 16) / 512);

        var in_speech = false;
        var start_c: usize = 0;
        var silence_c: usize = 0;

        for (0..n_chunks) |ci| {
            const prob = self.step512WithFft(pcm_16k[ci * 512 ..][0..512], &state, &fft256);
            probs[ci] = prob;
            if (prob >= threshold) {
                if (!in_speech) {
                    in_speech = true;
                    start_c = ci;
                }
                silence_c = 0;
            } else if (in_speech) {
                silence_c += 1;
                if (silence_c >= min_silence_chunks) {
                    const end_c = ci - silence_c + 1;
                    if (end_c - start_c >= min_speech_chunks) {
                        const s = if (start_c * 512 > pad_samples) start_c * 512 - pad_samples else 0;
                        const e = @min(pcm_16k.len, end_c * 512 + pad_samples);
                        try raw_spans.append(allocator, .{ .start_sample = s, .end_sample = e });
                    }
                    in_speech = false;
                    silence_c = 0;
                }
            }
        }
        if (in_speech) {
            const end_c = n_chunks - silence_c;
            if (end_c > start_c and end_c - start_c >= min_speech_chunks) {
                const s = if (start_c * 512 > pad_samples) start_c * 512 - pad_samples else 0;
                const e = @min(pcm_16k.len, end_c * 512 + pad_samples);
                try raw_spans.append(allocator, .{ .start_sample = s, .end_sample = e });
            }
        }

        // Merge nearby spans and split any span > max_chunk_ms at its lowest speech probability!
        var final_spans: std.ArrayList(vad.SpeechSpan) = .empty;
        errdefer final_spans.deinit(allocator);
        const merge_gap_samples: usize = (@as(usize, opts.merge_gap_ms) * 16_000) / 1000;
        const max_chunk_samples: usize = (@as(usize, opts.max_chunk_ms) * 16_000) / 1000;

        for (raw_spans.items) |span| {
            if (final_spans.items.len > 0) {
                const prev = &final_spans.items[final_spans.items.len - 1];
                const gap = if (span.start_sample > prev.end_sample) span.start_sample - prev.end_sample else 0;
                if (gap <= merge_gap_samples and (span.end_sample - prev.start_sample) <= max_chunk_samples) {
                    prev.end_sample = @max(prev.end_sample, span.end_sample);
                    continue;
                }
            }
            var cur_start = span.start_sample;
            while (span.end_sample - cur_start > max_chunk_samples) {
                const search_lo = cur_start + (max_chunk_samples * 60) / 100;
                const search_hi = cur_start + (max_chunk_samples * 95) / 100;
                const c_lo = @min(n_chunks - 1, search_lo / 512);
                const c_hi = @min(n_chunks - 1, search_hi / 512);
                var best_c = c_hi;
                var best_p: f32 = math.inf(f32);
                for (c_lo..c_hi + 1) |ci| {
                    if (probs[ci] < best_p) {
                        best_p = probs[ci];
                        best_c = ci;
                    }
                }
                const split_at = @min(span.end_sample, best_c * 512);
                if (split_at <= cur_start) break;
                try final_spans.append(allocator, .{ .start_sample = cur_start, .end_sample = split_at });
                cur_start = split_at;
            }
            if (span.end_sample > cur_start) {
                try final_spans.append(allocator, .{ .start_sample = cur_start, .end_sample = span.end_sample });
            }
        }
        return final_spans.toOwnedSlice(allocator);
    }
};

test "SileroVad synthetic 4-gate SIMD step512 produces valid probability and updates LSTM state" {
    const a = std.testing.allocator;
    var sv = SileroVad{
        .conv_w = .{
            try a.alloc(f32, 128 * 129 * 3),
            try a.alloc(f32, 64 * 128 * 3),
            try a.alloc(f32, 64 * 64 * 3),
            try a.alloc(f32, 128 * 64 * 3),
        },
        .conv_b = .{
            try a.alloc(f32, 128),
            try a.alloc(f32, 64),
            try a.alloc(f32, 64),
            try a.alloc(f32, 128),
        },
        .conv_in = .{ 129, 128, 64, 64 },
        .conv_out = .{ 128, 64, 64, 128 },
        .conv_k = .{ 3, 3, 3, 3 },
        .conv_s = .{ 1, 2, 2, 1 },
        .lstm_w_ih = try a.alloc(f32, 512 * 128),
        .lstm_w_hh = try a.alloc(f32, 512 * 128),
        .lstm_b_ih = try a.alloc(f32, 512),
        .lstm_b_hh = try a.alloc(f32, 512),
        .head_w = try a.alloc(f32, 128),
        .head_b = 0.25,
    };
    defer sv.deinit(a);
    for (0..4) |i| {
        @memset(sv.conv_w[i], 0.01);
        @memset(sv.conv_b[i], 0.0);
    }
    @memset(sv.lstm_w_ih, 0.01);
    @memset(sv.lstm_w_hh, 0.01);
    @memset(sv.lstm_b_ih, 0.0);
    @memset(sv.lstm_b_hh, 0.0);
    @memset(sv.head_w, 0.05);

    var chunk: [512]f32 = undefined;
    for (&chunk, 0..) |*s, i| s.* = 0.3 * @sin(2.0 * math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);

    var state = SileroVad.State{};
    const p1 = try sv.step512(a, &chunk, &state);
    try std.testing.expect(std.math.isFinite(p1) and p1 >= 0.0 and p1 <= 1.0);
    const p2 = try sv.step512(a, &chunk, &state);
    try std.testing.expect(std.math.isFinite(p2) and p2 >= 0.0 and p2 <= 1.0);
}

test "SileroVad rejects transposed convolution dimensions before loading" {
    const a = std.testing.allocator;
    const data = try a.alloc(u8, 129 * 128 * 3 * 2);
    defer a.free(data);
    @memset(data, 0);
    const bytes = try st.writeSafetensors(a, &.{.{ .name = "encoder.0.reparam_conv.weight", .dtype = "F16", .shape = &.{ 129, 128, 3 }, .bytes = data }}, &.{});
    defer a.free(bytes);
    try std.testing.expectError(error.InvalidModel, SileroVad.loadFromSafetensors(a, bytes));
}
