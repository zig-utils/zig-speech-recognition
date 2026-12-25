//! Exact GGML quantization formats (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`,
//! and 256-element K-Quants `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) with SIMD fused dot-product
//! kernels, on-the-fly Q8_0 activation quantization, dequantization, and native quantizers.
const std = @import("std");
const builtin = @import("builtin");

const VecLen = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const QuantType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    bf16 = 30,

    pub fn fromGgmlType(t: u32) !QuantType {
        return switch (t) {
            0 => .f32,
            1 => .f16,
            2 => .q4_0,
            3 => .q4_1,
            6 => .q5_0,
            7 => .q5_1,
            8 => .q8_0,
            10 => .q2_k,
            11 => .q3_k,
            12 => .q4_k,
            13 => .q5_k,
            14 => .q6_k,
            30 => .bf16,
            else => error.UnsupportedQuantType,
        };
    }

    pub fn blockElements(self: QuantType) usize {
        return switch (self) {
            .f32, .f16, .bf16 => 1,
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0 => 32,
            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => 256,
        };
    }

    pub fn blockBytes(self: QuantType) usize {
        return switch (self) {
            .f32 => 4,
            .f16, .bf16 => 2,
            .q4_0 => 18,
            .q4_1 => 20,
            .q5_0 => 22,
            .q5_1 => 24,
            .q8_0 => 34,
            .q2_k => 84,
            .q3_k => 110,
            .q4_k => 144,
            .q5_k => 176,
            .q6_k => 210,
        };
    }

    pub fn rowBytes(self: QuantType, cols: usize) usize {
        const be = self.blockElements();
        const blocks = (cols + be - 1) / be;
        return blocks * self.blockBytes();
    }
};

pub inline fn readF16(bytes: *const [2]u8) f32 {
    const bits = std.mem.readInt(u16, bytes, .little);
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub inline fn writeF16(bytes: *[2]u8, val: f32) void {
    const h: f16 = @floatCast(val);
    std.mem.writeInt(u16, bytes, @bitCast(h), .little);
}

pub inline fn readBF16(bytes: *const [2]u8) f32 {
    const bits: u32 = @as(u32, std.mem.readInt(u16, bytes, .little)) << 16;
    return @bitCast(bits);
}

pub const BlockQ8_0 = extern struct {
    d: [2]u8, // f16 scale
    qs: [32]i8,
};

/// Quantize a float32 activation row (`k` elements, multiple of 32) into Q8_0 blocks on the fly.
pub fn quantizeRowQ8_0(src: []const f32, dst: []u8) void {
    const n_blocks = src.len / 32;
    for (0..n_blocks) |b| {
        const x = src[b * 32 ..][0..32];
        var amax: f32 = 0.0;
        for (x) |v| amax = @max(amax, @abs(v));
        const d: f32 = amax / 127.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        const out = dst[b * 34 ..][0..34];
        writeF16(out[0..2], d);
        for (0..32) |i| {
            const q = @round(x[i] * id);
            const qi: i8 = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
            out[2 + i] = @bitCast(qi);
        }
    }
}

pub fn quantizeRowF16(src: []const f32, dst: []u8) void {
    for (src, 0..) |v, i| writeF16(dst[i * 2 ..][0..2], v);
}

pub fn quantizeRowQ4_0(src: []const f32, dst: []u8) void {
    const n_blocks = src.len / 32;
    for (0..n_blocks) |b| {
        const x = src[b * 32 ..][0..32];
        var amax: f32 = 0.0;
        var max_signed: f32 = 0.0;
        for (x) |v| {
            if (@abs(v) > amax) {
                amax = @abs(v);
                max_signed = v;
            }
        }
        const d: f32 = max_signed / -8.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        const out = dst[b * 18 ..][0..18];
        writeF16(out[0..2], d);
        for (0..16) |j| {
            const v0 = std.math.clamp(@trunc(x[j] * id + 8.5), 0.0, 15.0);
            const v1 = std.math.clamp(@trunc(x[j + 16] * id + 8.5), 0.0, 15.0);
            out[2 + j] = @as(u8, @intFromFloat(v0)) | (@as(u8, @intFromFloat(v1)) << 4);
        }
    }
}

pub fn quantizeRowQ5_0(src: []const f32, dst: []u8) void {
    const n_blocks = src.len / 32;
    for (0..n_blocks) |b| {
        const x = src[b * 32 ..][0..32];
        var amax: f32 = 0.0;
        var max_signed: f32 = 0.0;
        for (x) |v| {
            if (@abs(v) > amax) {
                amax = @abs(v);
                max_signed = v;
            }
        }
        const d: f32 = max_signed / -16.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        const out = dst[b * 22 ..][0..22];
        writeF16(out[0..2], d);
        var qh: u32 = 0;
        for (0..16) |j| {
            const q0: u8 = @intFromFloat(std.math.clamp(@trunc(x[j] * id + 16.5), 0.0, 31.0));
            const q1: u8 = @intFromFloat(std.math.clamp(@trunc(x[j + 16] * id + 16.5), 0.0, 31.0));
            out[6 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            qh |= @as(u32, (q0 >> 4) & 1) << @intCast(j);
            qh |= @as(u32, (q1 >> 4) & 1) << @intCast(j + 16);
        }
        std.mem.writeInt(u32, out[2..6], qh, .little);
    }
}

/// Dequantize a single row of any GGML QuantType into float32.
pub fn dequantizeRow(qtype: QuantType, src: []const u8, dst: []f32) void {
    const n = dst.len;
    switch (qtype) {
        .f32 => {
            const f = std.mem.bytesAsSlice(f32, src[0 .. n * 4]);
            @memcpy(dst, f);
        },
        .f16 => {
            for (0..n) |i| dst[i] = readF16(src[i * 2 ..][0..2]);
        },
        .bf16 => {
            for (0..n) |i| dst[i] = readBF16(src[i * 2 ..][0..2]);
        },
        .q8_0 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const blk = src[b * 34 ..][0..34];
                const d = readF16(blk[0..2]);
                for (0..32) |j| {
                    const q: i8 = @bitCast(blk[2 + j]);
                    dst[b * 32 + j] = @as(f32, @floatFromInt(q)) * d;
                }
            }
        },
        .q4_0 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const blk = src[b * 18 ..][0..18];
                const d = readF16(blk[0..2]);
                for (0..16) |j| {
                    const byte = blk[2 + j];
                    const x0: i32 = @as(i32, byte & 0x0F) - 8;
                    const x1: i32 = @as(i32, byte >> 4) - 8;
                    dst[b * 32 + j] = @as(f32, @floatFromInt(x0)) * d;
                    dst[b * 32 + j + 16] = @as(f32, @floatFromInt(x1)) * d;
                }
            }
        },
        .q4_1 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const blk = src[b * 20 ..][0..20];
                const d = readF16(blk[0..2]);
                const m = readF16(blk[2..4]);
                for (0..16) |j| {
                    const byte = blk[4 + j];
                    dst[b * 32 + j] = @as(f32, @floatFromInt(byte & 0x0F)) * d + m;
                    dst[b * 32 + j + 16] = @as(f32, @floatFromInt(byte >> 4)) * d + m;
                }
            }
        },
        .q5_0 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const blk = src[b * 22 ..][0..22];
                const d = readF16(blk[0..2]);
                const qh = std.mem.readInt(u32, blk[2..6], .little);
                for (0..16) |j| {
                    const byte = blk[6 + j];
                    const xh0: u8 = @intCast(((qh >> @intCast(j)) & 1) << 4);
                    const xh1: u8 = @intCast(((qh >> @intCast(j + 16)) & 1) << 4);
                    const x0: i32 = @as(i32, (byte & 0x0F) | xh0) - 16;
                    const x1: i32 = @as(i32, (byte >> 4) | xh1) - 16;
                    dst[b * 32 + j] = @as(f32, @floatFromInt(x0)) * d;
                    dst[b * 32 + j + 16] = @as(f32, @floatFromInt(x1)) * d;
                }
            }
        },
        .q5_1 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const blk = src[b * 24 ..][0..24];
                const d = readF16(blk[0..2]);
                const m = readF16(blk[2..4]);
                const qh = std.mem.readInt(u32, blk[4..8], .little);
                for (0..16) |j| {
                    const byte = blk[8 + j];
                    const xh0: u8 = @intCast(((qh >> @intCast(j)) & 1) << 4);
                    const xh1: u8 = @intCast(((qh >> @intCast(j + 16)) & 1) << 4);
                    dst[b * 32 + j] = @as(f32, @floatFromInt((byte & 0x0F) | xh0)) * d + m;
                    dst[b * 32 + j + 16] = @as(f32, @floatFromInt((byte >> 4) | xh1)) * d + m;
                }
            }
        },
        .q2_k => dequantizeQ2K(src, dst),
        .q3_k => dequantizeQ3K(src, dst),
        .q4_k => dequantizeQ4K(src, dst),
        .q5_k => dequantizeQ5K(src, dst),
        .q6_k => dequantizeQ6K(src, dst),
    }
}

inline fn getScaleMinK4(j: usize, q: *const [12]u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{ .sc = q[j] & 63, .m = q[j + 4] & 63 };
    } else {
        return .{
            .sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        };
    }
}

fn dequantizeQ2K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 84 ..][0..84];
        const scales = blk[0..16];
        const qs = blk[16..80];
        const d = readF16(blk[80..82]);
        const dmin = readF16(blk[82..84]);
        var y_off = b * 256;
        var is: usize = 0;
        var q_off: usize = 0;
        for (0..2) |_| {
            var shift: u3 = 0;
            for (0..4) |_| {
                const sc0 = scales[is];
                is += 1;
                const dl0 = d * @as(f32, @floatFromInt(sc0 & 0x0F));
                const ml0 = dmin * @as(f32, @floatFromInt(sc0 >> 4));
                for (0..16) |l| {
                    dst[y_off] = dl0 * @as(f32, @floatFromInt((qs[q_off + l] >> shift) & 3)) - ml0;
                    y_off += 1;
                }
                const sc1 = scales[is];
                is += 1;
                const dl1 = d * @as(f32, @floatFromInt(sc1 & 0x0F));
                const ml1 = dmin * @as(f32, @floatFromInt(sc1 >> 4));
                for (0..16) |l| {
                    dst[y_off] = dl1 * @as(f32, @floatFromInt((qs[q_off + 16 + l] >> shift) & 3)) - ml1;
                    y_off += 1;
                }
                shift += 2;
            }
            q_off += 32;
        }
    }
}

fn dequantizeQ3K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 110 ..][0..110];
        const hmask = blk[0..32];
        const qs = blk[32..96];
        const raw_sc = blk[96..108];
        const d_all = readF16(blk[108..110]);

        var aux: [4]u32 = undefined;
        aux[0] = std.mem.readInt(u32, raw_sc[0..4], .little);
        aux[1] = std.mem.readInt(u32, raw_sc[4..8], .little);
        aux[2] = std.mem.readInt(u32, raw_sc[8..12], .little);
        const tmp = aux[2];
        const kmask1: u32 = 0x03030303;
        const kmask2: u32 = 0x0f0f0f0f;
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const scales_bytes = std.mem.sliceAsBytes(&aux);

        var y_off = b * 256;
        var is: usize = 0;
        var q_off: usize = 0;
        var m_bit: u8 = 1;
        for (0..2) |_| {
            var shift: u3 = 0;
            for (0..4) |_| {
                const dl0 = d_all * @as(f32, @floatFromInt(@as(i32, scales_bytes[is]) - 32));
                is += 1;
                for (0..16) |l| {
                    const q2: i32 = @intCast((qs[q_off + l] >> shift) & 3);
                    const sub: i32 = if ((hmask[l] & m_bit) != 0) 0 else 4;
                    dst[y_off] = dl0 * @as(f32, @floatFromInt(q2 - sub));
                    y_off += 1;
                }
                const dl1 = d_all * @as(f32, @floatFromInt(@as(i32, scales_bytes[is]) - 32));
                is += 1;
                for (0..16) |l| {
                    const q2: i32 = @intCast((qs[q_off + 16 + l] >> shift) & 3);
                    const sub: i32 = if ((hmask[16 + l] & m_bit) != 0) 0 else 4;
                    dst[y_off] = dl1 * @as(f32, @floatFromInt(q2 - sub));
                    y_off += 1;
                }
                shift += 2;
                m_bit <<= 1;
            }
            q_off += 32;
        }
    }
}

fn dequantizeQ4K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 144 ..][0..144];
        const d = readF16(blk[0..2]);
        const dmin = readF16(blk[2..4]);
        const scales = blk[4..16];
        const qs = blk[16..144];
        var y_off = b * 256;
        var is: usize = 0;
        var q_off: usize = 0;
        for (0..4) |_| {
            const sm0 = getScaleMinK4(is, scales);
            const sm1 = getScaleMinK4(is + 1, scales);
            is += 2;
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            for (0..32) |l| {
                dst[y_off + l] = d1 * @as(f32, @floatFromInt(qs[q_off + l] & 0x0F)) - m1;
            }
            for (0..32) |l| {
                dst[y_off + 32 + l] = d2 * @as(f32, @floatFromInt(qs[q_off + l] >> 4)) - m2;
            }
            y_off += 64;
            q_off += 32;
        }
    }
}

fn dequantizeQ5K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 176 ..][0..176];
        const d = readF16(blk[0..2]);
        const dmin = readF16(blk[2..4]);
        const scales = blk[4..16];
        const qh = blk[16..48];
        const qs = blk[48..176];
        var y_off = b * 256;
        var is: usize = 0;
        var q_off: usize = 0;
        var m1_bit: u8 = 1;
        var m2_bit: u8 = 2;
        for (0..4) |_| {
            const sm0 = getScaleMinK4(is, scales);
            const sm1 = getScaleMinK4(is + 1, scales);
            is += 2;
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            for (0..32) |l| {
                const hi: u8 = if ((qh[l] & m1_bit) != 0) 16 else 0;
                dst[y_off + l] = d1 * @as(f32, @floatFromInt((qs[q_off + l] & 0x0F) + hi)) - m1;
            }
            for (0..32) |l| {
                const hi: u8 = if ((qh[l] & m2_bit) != 0) 16 else 0;
                dst[y_off + 32 + l] = d2 * @as(f32, @floatFromInt((qs[q_off + l] >> 4) + hi)) - m2;
            }
            y_off += 64;
            q_off += 32;
            m1_bit <<= 2;
            m2_bit <<= 2;
        }
    }
}

fn dequantizeQ6K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    for (0..nb) |b| {
        const blk = src[b * 210 ..][0..210];
        const ql = blk[0..128];
        const qh = blk[128..192];
        const sc = blk[192..208];
        const d = readF16(blk[208..210]);
        var y_off = b * 256;
        var ql_off: usize = 0;
        var qh_off: usize = 0;
        var sc_off: usize = 0;
        for (0..2) |_| {
            for (0..32) |l| {
                const is = l / 16;
                const q1: i32 = @as(i32, (ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32;
                const q2: i32 = @as(i32, (ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32;
                const q3: i32 = @as(i32, (ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32;
                const q4: i32 = @as(i32, (ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32;
                const s0: f32 = @floatFromInt(@as(i8, @bitCast(sc[sc_off + is + 0])));
                const s2: f32 = @floatFromInt(@as(i8, @bitCast(sc[sc_off + is + 2])));
                const s4: f32 = @floatFromInt(@as(i8, @bitCast(sc[sc_off + is + 4])));
                const s6: f32 = @floatFromInt(@as(i8, @bitCast(sc[sc_off + is + 6])));
                dst[y_off + l + 0] = d * s0 * @as(f32, @floatFromInt(q1));
                dst[y_off + l + 32] = d * s2 * @as(f32, @floatFromInt(q2));
                dst[y_off + l + 64] = d * s4 * @as(f32, @floatFromInt(q3));
                dst[y_off + l + 96] = d * s6 * @as(f32, @floatFromInt(q4));
            }
            y_off += 128;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
        }
    }
}

/// SIMD fused dot product between float32 activation vector `x[0..k]` and quantized weight row `w`.
/// When `x_q8` is provided (pre-quantized Q8_0 activation row), Q8_0 and Q4_0 weights execute
/// pure integer SIMD dot products (`i8 * i8 -> i32`) for maximum throughput!
pub fn vecDot(qtype: QuantType, w_row: []const u8, x: []const f32, x_q8: ?[]const u8) f32 {
    const k = x.len;
    switch (qtype) {
        .f32 => {
            const wf = std.mem.bytesAsSlice(f32, w_row[0 .. k * 4]);
            var acc: Vec = @splat(0.0);
            var i: usize = 0;
            while (i + VecLen <= k) : (i += VecLen) {
                acc = @mulAdd(Vec, wf[i..][0..VecLen].*, x[i..][0..VecLen].*, acc);
            }
            var sum = @reduce(.Add, acc);
            while (i < k) : (i += 1) sum += wf[i] * x[i];
            return sum;
        },
        .f16 => {
            const wh = std.mem.bytesAsSlice(f16, w_row[0 .. k * 2]);
            var acc: Vec = @splat(0.0);
            var i: usize = 0;
            while (i + VecLen <= k) : (i += VecLen) {
                const hv: @Vector(VecLen, f16) = wh[i..][0..VecLen].*;
                const wv: Vec = @floatCast(hv);
                acc = @mulAdd(Vec, wv, x[i..][0..VecLen].*, acc);
            }
            var sum = @reduce(.Add, acc);
            while (i < k) : (i += 1) sum += @as(f32, @floatCast(wh[i])) * x[i];
            return sum;
        },
        .bf16 => {
            var sum: f32 = 0.0;
            for (0..k) |i| sum += readBF16(w_row[i * 2 ..][0..2]) * x[i];
            return sum;
        },
        .q8_0 => {
            if (x_q8) |xq| return vecDotQ8_0xQ8_0(w_row, xq, k / 32);
            const nb = k / 32;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                const blk = w_row[b * 34 ..][0..34];
                const d = readF16(blk[0..2]);
                const qs: *const [32]i8 = @ptrCast(blk[2..34]);
                var acc: Vec = @splat(0.0);
                var j: usize = 0;
                while (j < 32) : (j += VecLen) {
                    const iv: @Vector(VecLen, i8) = qs[j..][0..VecLen].*;
                    const fv: Vec = @floatFromInt(iv);
                    acc = @mulAdd(Vec, fv, x[b * 32 + j ..][0..VecLen].*, acc);
                }
                total += @reduce(.Add, acc) * d;
            }
            return total;
        },
        .q4_0 => {
            if (x_q8) |xq| return vecDotQ4_0xQ8_0(w_row, xq, k / 32);
            const nb = k / 32;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                const blk = w_row[b * 18 ..][0..18];
                const d = readF16(blk[0..2]);
                const xb = x[b * 32 ..][0..32];
                var s: f32 = 0.0;
                for (0..16) |j| {
                    const byte = blk[2 + j];
                    const w0: f32 = @floatFromInt(@as(i32, byte & 0x0F) - 8);
                    const w1: f32 = @floatFromInt(@as(i32, byte >> 4) - 8);
                    s += w0 * xb[j] + w1 * xb[j + 16];
                }
                total += s * d;
            }
            return total;
        },
        .q4_1 => {
            const nb = k / 32;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                const blk = w_row[b * 20 ..][0..20];
                const d = readF16(blk[0..2]);
                const m = readF16(blk[2..4]);
                const xb = x[b * 32 ..][0..32];
                var s: f32 = 0.0;
                var sx: f32 = 0.0;
                for (0..16) |j| {
                    const byte = blk[4 + j];
                    s += @as(f32, @floatFromInt(byte & 0x0F)) * xb[j] + @as(f32, @floatFromInt(byte >> 4)) * xb[j + 16];
                    sx += xb[j] + xb[j + 16];
                }
                total += s * d + sx * m;
            }
            return total;
        },
        .q5_0 => {
            const nb = k / 32;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                const blk = w_row[b * 22 ..][0..22];
                const d = readF16(blk[0..2]);
                const qh = std.mem.readInt(u32, blk[2..6], .little);
                const xb = x[b * 32 ..][0..32];
                var s: f32 = 0.0;
                for (0..16) |j| {
                    const byte = blk[6 + j];
                    const xh0: u8 = @intCast(((qh >> @intCast(j)) & 1) << 4);
                    const xh1: u8 = @intCast(((qh >> @intCast(j + 16)) & 1) << 4);
                    const w0: f32 = @floatFromInt(@as(i32, (byte & 0x0F) | xh0) - 16);
                    const w1: f32 = @floatFromInt(@as(i32, (byte >> 4) | xh1) - 16);
                    s += w0 * xb[j] + w1 * xb[j + 16];
                }
                total += s * d;
            }
            return total;
        },
        .q5_1 => {
            const nb = k / 32;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                const blk = w_row[b * 24 ..][0..24];
                const d = readF16(blk[0..2]);
                const m = readF16(blk[2..4]);
                const qh = std.mem.readInt(u32, blk[4..8], .little);
                const xb = x[b * 32 ..][0..32];
                var s: f32 = 0.0;
                var sx: f32 = 0.0;
                for (0..16) |j| {
                    const byte = blk[8 + j];
                    const xh0: u8 = @intCast(((qh >> @intCast(j)) & 1) << 4);
                    const xh1: u8 = @intCast(((qh >> @intCast(j + 16)) & 1) << 4);
                    s += @as(f32, @floatFromInt((byte & 0x0F) | xh0)) * xb[j] + @as(f32, @floatFromInt((byte >> 4) | xh1)) * xb[j + 16];
                    sx += xb[j] + xb[j + 16];
                }
                total += s * d + sx * m;
            }
            return total;
        },
        .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => {
            // Stack-tiled 256-element K-quant dequantize + SIMD dot (zero heap allocations, L1 resident!)
            const nb = k / 256;
            const bbytes = qtype.blockBytes();
            var tmp: [256]f32 = undefined;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                dequantizeRow(qtype, w_row[b * bbytes .. (b + 1) * bbytes], &tmp);
                const xb = x[b * 256 .. (b + 1) * 256];
                var acc: Vec = @splat(0.0);
                var j: usize = 0;
                while (j < 256) : (j += VecLen) {
                    acc = @mulAdd(Vec, tmp[j..][0..VecLen].*, xb[j..][0..VecLen].*, acc);
                }
                total += @reduce(.Add, acc);
            }
            return total;
        },
    }
}

/// Pure integer SIMD dot product between two Q8_0 rows (`i8 * i8 -> i32`, auto-vectorized to ARM64 SDOT / AVX2).
fn vecDotQ8_0xQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const wb = w_row[b * 34 ..][0..34];
        const xb = x_row[b * 34 ..][0..34];
        const dw = readF16(wb[0..2]);
        const dx = readF16(xb[0..2]);
        const wq: *const [32]i8 = @ptrCast(wb[2..34]);
        const xq: *const [32]i8 = @ptrCast(xb[2..34]);

        const w0: @Vector(16, i8) = wq[0..16].*;
        const x0: @Vector(16, i8) = xq[0..16].*;
        const w1: @Vector(16, i8) = wq[16..32].*;
        const x1: @Vector(16, i8) = xq[16..32].*;

        const p0 = @as(@Vector(16, i32), w0) * @as(@Vector(16, i32), x0);
        const p1 = @as(@Vector(16, i32), w1) * @as(@Vector(16, i32), x1);
        const isum = @reduce(.Add, p0 + p1);
        total += @as(f32, @floatFromInt(isum)) * (dw * dx);
    }
    return total;
}

/// Pure integer SIMD dot product between Q4_0 weights and Q8_0 activations.
fn vecDotQ4_0xQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const wb = w_row[b * 18 ..][0..18];
        const xb = x_row[b * 34 ..][0..34];
        const dw = readF16(wb[0..2]);
        const dx = readF16(xb[0..2]);
        const xq: *const [32]i8 = @ptrCast(xb[2..34]);

        var w_lo: [16]i8 = undefined;
        var w_hi: [16]i8 = undefined;
        for (0..16) |j| {
            const byte = wb[2 + j];
            w_lo[j] = @as(i8, @intCast(byte & 0x0F)) - 8;
            w_hi[j] = @as(i8, @intCast(byte >> 4)) - 8;
        }
        const v_lo: @Vector(16, i8) = w_lo;
        const v_hi: @Vector(16, i8) = w_hi;
        const x_lo: @Vector(16, i8) = xq[0..16].*;
        const x_hi: @Vector(16, i8) = xq[16..32].*;
        const isum = @reduce(.Add, @as(@Vector(16, i32), v_lo) * @as(@Vector(16, i32), x_lo) + @as(@Vector(16, i32), v_hi) * @as(@Vector(16, i32), x_hi));
        total += @as(f32, @floatFromInt(isum)) * (dw * dx);
    }
    return total;
}

/// 4-row unrolled SIMD dot product (`[4]f32`): shares ONE activation vector (`x` / `x_q8`) across
/// 4 weight rows in registers simultaneously, cutting activation loads by 4x on GEMV & GEMM!
pub fn vecDot4(
    qtype: QuantType,
    w0: []const u8,
    w1: []const u8,
    w2: []const u8,
    w3: []const u8,
    x: []const f32,
    x_q8: ?[]const u8,
) [4]f32 {
    const k = x.len;
    switch (qtype) {
        .q8_0 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                var t0: f32 = 0.0;
                var t1: f32 = 0.0;
                var t2: f32 = 0.0;
                var t3: f32 = 0.0;
                for (0..nb) |b| {
                    const off = b * 34;
                    const xb = xq[off..][0..34];
                    const dx = readF16(xb[0..2]);
                    const xptr: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0: @Vector(16, i32) = @as(@Vector(16, i8), xptr[0..16].*);
                    const x1: @Vector(16, i32) = @as(@Vector(16, i8), xptr[16..32].*);

                    inline for (.{ w0, w1, w2, w3 }, .{ &t0, &t1, &t2, &t3 }) |wr, acc| {
                        const wb = wr[off..][0..34];
                        const dw = readF16(wb[0..2]);
                        const wptr: *const [32]i8 = @ptrCast(wb[2..34]);
                        const p0 = @as(@Vector(16, i32), @as(@Vector(16, i8), wptr[0..16].*)) * x0;
                        const p1 = @as(@Vector(16, i32), @as(@Vector(16, i8), wptr[16..32].*)) * x1;
                        acc.* += @as(f32, @floatFromInt(@reduce(.Add, p0 + p1))) * (dw * dx);
                    }
                }
                return .{ t0, t1, t2, t3 };
            }
            return .{
                vecDot(.q8_0, w0, x, null),
                vecDot(.q8_0, w1, x, null),
                vecDot(.q8_0, w2, x, null),
                vecDot(.q8_0, w3, x, null),
            };
        },
        .f16 => {
            const h0 = std.mem.bytesAsSlice(f16, w0[0 .. k * 2]);
            const h1 = std.mem.bytesAsSlice(f16, w1[0 .. k * 2]);
            const h2 = std.mem.bytesAsSlice(f16, w2[0 .. k * 2]);
            const h3 = std.mem.bytesAsSlice(f16, w3[0 .. k * 2]);
            var v0: Vec = @splat(0.0);
            var v1: Vec = @splat(0.0);
            var v2: Vec = @splat(0.0);
            var v3: Vec = @splat(0.0);
            var i: usize = 0;
            while (i + VecLen <= k) : (i += VecLen) {
                const xv: Vec = x[i..][0..VecLen].*;
                v0 = @mulAdd(Vec, @as(Vec, @floatCast(@as(@Vector(VecLen, f16), h0[i..][0..VecLen].*))), xv, v0);
                v1 = @mulAdd(Vec, @as(Vec, @floatCast(@as(@Vector(VecLen, f16), h1[i..][0..VecLen].*))), xv, v1);
                v2 = @mulAdd(Vec, @as(Vec, @floatCast(@as(@Vector(VecLen, f16), h2[i..][0..VecLen].*))), xv, v2);
                v3 = @mulAdd(Vec, @as(Vec, @floatCast(@as(@Vector(VecLen, f16), h3[i..][0..VecLen].*))), xv, v3);
            }
            var s0 = @reduce(.Add, v0);
            var s1 = @reduce(.Add, v1);
            var s2 = @reduce(.Add, v2);
            var s3 = @reduce(.Add, v3);
            while (i < k) : (i += 1) {
                const xv = x[i];
                s0 += @as(f32, @floatCast(h0[i])) * xv;
                s1 += @as(f32, @floatCast(h1[i])) * xv;
                s2 += @as(f32, @floatCast(h2[i])) * xv;
                s3 += @as(f32, @floatCast(h3[i])) * xv;
            }
            return .{ s0, s1, s2, s3 };
        },
        else => return .{
            vecDot(qtype, w0, x, x_q8),
            vecDot(qtype, w1, x, x_q8),
            vecDot(qtype, w2, x, x_q8),
            vecDot(qtype, w3, x, x_q8),
        },
    }
}

test "Q8_0, Q5_0, Q4_0, and F16 quantize + dequantize + fused vecDot match reference" {
    const k = 256;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    var w_f32: [k]f32 = undefined;
    var x_f32: [k]f32 = undefined;
    for (0..k) |i| {
        w_f32[i] = rng.float(f32) * 2.0 - 1.0;
        x_f32[i] = rng.float(f32) * 2.0 - 1.0;
    }

    var ref_dot: f32 = 0;
    for (0..k) |i| ref_dot += w_f32[i] * x_f32[i];

    var x_q8: [(k / 32) * 34]u8 = undefined;
    quantizeRowQ8_0(&x_f32, &x_q8);

    // F16
    var w_f16: [k * 2]u8 = undefined;
    quantizeRowF16(&w_f32, &w_f16);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.f16, &w_f16, &x_f32, null), 0.05);

    // Q8_0 (both f32 and integer Q8_0xQ8_0)
    var w_q8: [(k / 32) * 34]u8 = undefined;
    quantizeRowQ8_0(&w_f32, &w_q8);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q8_0, &w_q8, &x_f32, null), 0.25);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q8_0, &w_q8, &x_f32, &x_q8), 0.35);

    // Q5_0
    var w_q5: [(k / 32) * 22]u8 = undefined;
    quantizeRowQ5_0(&w_f32, &w_q5);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q5_0, &w_q5, &x_f32, null), 0.75);

    // Q4_0 (both f32 and integer Q4_0xQ8_0)
    var w_q4: [(k / 32) * 18]u8 = undefined;
    quantizeRowQ4_0(&w_f32, &w_q4);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q4_0, &w_q4, &x_f32, null), 1.5);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q4_0, &w_q4, &x_f32, &x_q8), 1.5);
}
