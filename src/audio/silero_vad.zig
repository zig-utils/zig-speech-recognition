//! Native pure-Zig Silero VAD v5 Neural Engine (STFT + 4-layer Conv1d encoder + 1-layer LSTM
//! + Linear speech probability head, loading standard `.safetensors` weights ~2 MB).
//! Zero ONNX Runtime / zero Python required!
const std = @import("std");
const math = std.math;
const audio = @import("audio");
const vad = @import("vad.zig");
const st = @import("../model/safetensors.zig");
const quant = @import("../tensor/quant.zig");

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
            fn get(a: std.mem.Allocator, p: *const st.ParsedSafetensors, raw: []const u8, name: []const u8) ![]f32 {
                const e = p.entries.get(name) orelse return error.InvalidModel;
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
            self.conv_w[i] = try loadF32(allocator, &parsed, bytes, w_names[i]);
            errdefer allocator.free(self.conv_w[i]);
            self.conv_b[i] = try loadF32(allocator, &parsed, bytes, b_names[i]);
            loaded_convs += 1;
        }

        self.lstm_w_ih = try loadF32(allocator, &parsed, bytes, "decoder.rnn.weight_ih");
        errdefer allocator.free(self.lstm_w_ih);
        self.lstm_w_hh = try loadF32(allocator, &parsed, bytes, "decoder.rnn.weight_hh");
        errdefer allocator.free(self.lstm_w_hh);
        self.lstm_b_ih = try loadF32(allocator, &parsed, bytes, "decoder.rnn.bias_ih");
        errdefer allocator.free(self.lstm_b_ih);
        self.lstm_b_hh = try loadF32(allocator, &parsed, bytes, "decoder.rnn.bias_hh");
        errdefer allocator.free(self.lstm_b_hh);
        self.head_w = try loadF32(allocator, &parsed, bytes, "decoder.decoder.2.weight");
        errdefer allocator.free(self.head_w);
        const hb = try loadF32(allocator, &parsed, bytes, "decoder.decoder.2.bias");
        defer allocator.free(hb);
        self.head_b = if (hb.len > 0) hb[0] else 0.0;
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
        // 1. Prepend 64-sample context -> 576 samples, compute 4 STFT frames (256-pt FFT, hop 128)
        var win_in: [576]f32 = undefined;
        @memcpy(win_in[0..64], &state.context);
        @memcpy(win_in[64..576], chunk512);
        @memcpy(&state.context, chunk512[512 - 64 .. 512]);

        var fft256 = try audio.FFT.init(allocator, 256);
        defer fft256.deinit();

        // Magnitude spectrum [129, 4]
        var stft_mag: [129 * 4]f32 = undefined;
        var re: [256]f32 = undefined;
        var im: [256]f32 = undefined;
        for (0..4) |t| {
            const off = t * 128;
            for (0..256) |i| {
                const w: f32 = @floatCast(0.5 * (1.0 - @cos(2.0 * math.pi * @as(f64, @floatFromInt(i)) / 256.0)));
                re[i] = (if (off + i < 576) win_in[off + i] else 0.0) * w;
                im[i] = 0.0;
            }
            fft256.forward(&re, &im);
            for (0..129) |k| {
                stft_mag[k * 4 + t] = @sqrt(re[k] * re[k] + im[k] * im[k]);
            }
        }

        // 2. 4-layer Conv1d + ReLU (t: 4 -> 4 -> 2 -> 1 -> 1)
        var buf_a: [129 * 4]f32 = stft_mag;
        var buf_b: [129 * 4]f32 = undefined;
        var cur_t: usize = 4;
        for (0..4) |l| {
            const in_c = self.conv_in[l];
            const out_c = self.conv_out[l];
            const ksz = self.conv_k[l];
            const stride = self.conv_s[l];
            const pad: usize = 1;
            const next_t = (cur_t + 2 * pad - ksz) / stride + 1;
            const src = if (l % 2 == 0) &buf_a else &buf_b;
            const dst = if (l % 2 == 0) &buf_b else &buf_a;

            for (0..out_c) |oc| {
                for (0..next_t) |t| {
                    var acc: f32 = self.conv_b[l][oc];
                    const base_t: isize = @as(isize, @intCast(t * stride)) - @as(isize, @intCast(pad));
                    for (0..in_c) |ic| {
                        for (0..ksz) |ki| {
                            const pos = base_t + @as(isize, @intCast(ki));
                            if (pos >= 0 and pos < @as(isize, @intCast(cur_t))) {
                                const w_idx = (oc * in_c + ic) * ksz + ki;
                                acc += self.conv_w[l][w_idx] * src[ic * cur_t + @as(usize, @intCast(pos))];
                            }
                        }
                    }
                    dst[oc * next_t + t] = @max(0.0, acc);
                }
            }
            cur_t = next_t;
        }
        const feat = &buf_a; // after 4 layers (0->b, 1->a, 2->b, 3->a), feat[0..128] is in buf_a!

        // 3. LSTMCell (128 -> 128)
        var gates: [512]f32 = undefined;
        for (0..512) |g| {
            var acc = self.lstm_b_ih[g] + self.lstm_b_hh[g];
            const ih_row = self.lstm_w_ih[g * 128 .. (g + 1) * 128];
            const hh_row = self.lstm_w_hh[g * 128 .. (g + 1) * 128];
            for (0..128) |j| {
                acc += ih_row[j] * feat[j] + hh_row[j] * state.h[j];
            }
            gates[g] = acc;
        }
        for (0..128) |j| {
            const ig = 1.0 / (1.0 + @exp(-gates[j]));
            const fg = 1.0 / (1.0 + @exp(-gates[128 + j]));
            const gg = math.tanh(gates[256 + j]);
            const og = 1.0 / (1.0 + @exp(-gates[384 + j]));
            state.c[j] = fg * state.c[j] + ig * gg;
            state.h[j] = og * math.tanh(state.c[j]);
        }

        // 4. ReLU + Linear head + sigmoid
        var logit = self.head_b;
        for (0..128) |j| logit += self.head_w[j] * @max(0.0, state.h[j]);
        return 1.0 / (1.0 + @exp(-logit));
    }

    /// Detect speech spans across a 16 kHz mono buffer using Silero VAD v5.
    pub fn detectSpeechSpans(
        self: *const SileroVad,
        allocator: std.mem.Allocator,
        pcm_16k: []const f32,
        threshold: f32,
        opts: vad.VadOptions,
    ) ![]vad.SpeechSpan {
        var state = State{};
        var spans: std.ArrayList(vad.SpeechSpan) = .empty;
        errdefer spans.deinit(allocator);

        const n_chunks = pcm_16k.len / 512;
        const pad_samples: usize = (@as(usize, opts.speech_pad_ms) * 16_000) / 1000;
        const min_silence_chunks: usize = @max(1, (@as(usize, opts.min_silence_ms) * 16) / 512);
        const min_speech_chunks: usize = @max(1, (@as(usize, opts.min_speech_ms) * 16) / 512);

        var in_speech = false;
        var start_c: usize = 0;
        var silence_c: usize = 0;

        for (0..n_chunks) |ci| {
            const prob = try self.step512(allocator, pcm_16k[ci * 512 ..][0..512], &state);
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
                        try spans.append(allocator, .{ .start_sample = s, .end_sample = e });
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
                try spans.append(allocator, .{ .start_sample = s, .end_sample = e });
            }
        }
        return spans.toOwnedSlice(allocator);
    }
};
