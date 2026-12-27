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

/// Quantize a float32 activation row (`k` elements, multiple of 32) into Q8_0 blocks on the fly (SIMD).
pub fn quantizeRowQ8_0(src: []const f32, dst: []u8) void {
    const n_blocks = src.len / 32;
    const V8 = @Vector(8, f32);
    const min_v: V8 = @splat(-127.0);
    const max_v: V8 = @splat(127.0);
    for (0..n_blocks) |b| {
        const x = src[b * 32 ..][0..32];
        const v0: V8 = x[0..8].*;
        const v1: V8 = x[8..16].*;
        const v2: V8 = x[16..24].*;
        const v3: V8 = x[24..32].*;
        const m01 = @max(@abs(v0), @abs(v1));
        const m23 = @max(@abs(v2), @abs(v3));
        const amax = @reduce(.Max, @max(m01, m23));

        const d: f32 = amax / 127.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        const idv: V8 = @splat(id);
        const out = dst[b * 34 ..][0..34];
        writeF16(out[0..2], d);

        inline for (.{ v0, v1, v2, v3 }, .{ 0, 8, 16, 24 }) |vx, off| {
            const clamped = @min(max_v, @max(min_v, @round(vx * idv)));
            const qi: @Vector(8, i8) = @intFromFloat(clamped);
            const qu: @Vector(8, u8) = @bitCast(qi);
            out[2 + off ..][0..8].* = qu;
        }
    }
}

pub fn quantizeRowF16(src: []const f32, dst: []u8) void {
    const out_h = std.mem.bytesAsSlice(f16, dst[0 .. src.len * 2]);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const fv: @Vector(8, f32) = src[i..][0..8].*;
        const hv: @Vector(8, f16) = @floatCast(fv);
        out_h[i..][0..8].* = hv;
    }
    while (i < src.len) : (i += 1) writeF16(dst[i * 2 ..][0..2], src[i]);
}

/// 8-wide SIMD IEEE-754 round-to-nearest-even `f32 -> bf16` quantizer (PyTorch/GGUF exact!).
pub fn quantizeRowBF16(src: []const f32, dst: []u8) void {
    const out_u = std.mem.bytesAsSlice(u16, dst[0 .. src.len * 2]);
    const bias_v: @Vector(8, u32) = @splat(0x7FFF);
    const one_v: @Vector(8, u32) = @splat(1);
    const sh16: @Vector(8, u5) = @splat(16);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const bits: @Vector(8, u32) = @bitCast(@as(@Vector(8, f32), src[i..][0..8].*));
        const lsb = (bits >> sh16) & one_v;
        const rounded = bits +% bias_v +% lsb;
        const bf: @Vector(8, u16) = @truncate(rounded >> sh16);
        out_u[i..][0..8].* = bf;
    }
    while (i < src.len) : (i += 1) {
        const bits: u32 = @bitCast(src[i]);
        const rounded = bits +% 0x7FFF +% ((bits >> 16) & 1);
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], @truncate(rounded >> 16), .little);
    }
}

pub fn quantizeRowQ4_0(src: []const f32, dst: []u8) void {
    const n_blocks = src.len / 32;
    const V8 = @Vector(8, f32);
    const half8: V8 = @splat(8.5);
    const lo_c: V8 = @splat(0.0);
    const hi_c: V8 = @splat(15.0);
    for (0..n_blocks) |b| {
        const x = src[b * 32 ..][0..32];
        const v0: V8 = x[0..8].*;
        const v1: V8 = x[8..16].*;
        const v2: V8 = x[16..24].*;
        const v3: V8 = x[24..32].*;
        const vmax = @reduce(.Max, @max(@max(v0, v1), @max(v2, v3)));
        const vmin = @reduce(.Min, @min(@min(v0, v1), @min(v2, v3)));
        const max_signed: f32 = if (-vmin > vmax) vmin else vmax;

        const d: f32 = max_signed / -8.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        const idv: V8 = @splat(id);
        const out = dst[b * 18 ..][0..18];
        writeF16(out[0..2], d);
        inline for (.{ v0, v1 }, .{ v2, v3 }, .{ 0, 8 }) |va, vb, off| {
            const qa: @Vector(8, u8) = @intFromFloat(@min(hi_c, @max(lo_c, @trunc(@mulAdd(V8, va, idv, half8)))));
            const qb: @Vector(8, u8) = @intFromFloat(@min(hi_c, @max(lo_c, @trunc(@mulAdd(V8, vb, idv, half8)))));
            out[2 + off ..][0..8].* = qa | (qb << @splat(4));
        }
    }
}

pub fn quantizeRowQ5_0(src: []const f32, dst: []u8) void {
    const n_blocks = src.len / 32;
    const V8 = @Vector(8, f32);
    const half16: V8 = @splat(16.5);
    const lo_c: V8 = @splat(0.0);
    const hi_c: V8 = @splat(31.0);
    const mask4: @Vector(8, u8) = @splat(0x0F);
    const bit4: @Vector(8, u8) = @splat(0x10);
    const z8: @Vector(8, u8) = @splat(0);
    const wts: @Vector(8, u8) = .{ 1, 2, 4, 8, 16, 32, 64, 128 };
    for (0..n_blocks) |b| {
        const x = src[b * 32 ..][0..32];
        const v0: V8 = x[0..8].*;
        const v1: V8 = x[8..16].*;
        const v2: V8 = x[16..24].*;
        const v3: V8 = x[24..32].*;
        const vmax = @reduce(.Max, @max(@max(v0, v1), @max(v2, v3)));
        const vmin = @reduce(.Min, @min(@min(v0, v1), @min(v2, v3)));
        const max_signed: f32 = if (-vmin > vmax) vmin else vmax;

        const d: f32 = max_signed / -16.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        const idv: V8 = @splat(id);
        const out = dst[b * 22 ..][0..22];
        writeF16(out[0..2], d);
        var qh_bytes: [4]u8 = undefined;
        inline for (.{ v0, v1 }, .{ v2, v3 }, .{ 0, 1 }) |va, vb, g| {
            const qa: @Vector(8, u8) = @intFromFloat(@min(hi_c, @max(lo_c, @trunc(@mulAdd(V8, va, idv, half16)))));
            const qb: @Vector(8, u8) = @intFromFloat(@min(hi_c, @max(lo_c, @trunc(@mulAdd(V8, vb, idv, half16)))));
            out[6 + g * 8 ..][0..8].* = (qa & mask4) | ((qb & mask4) << @splat(4));
            qh_bytes[g] = @reduce(.Or, @select(u8, (qa & bit4) != z8, wts, z8));
            qh_bytes[g + 2] = @reduce(.Or, @select(u8, (qb & bit4) != z8, wts, z8));
        }
        out[2..6].* = qh_bytes;
    }
}

pub fn quantizeRowQ4_1(src: []const f32, dst: []u8) void {
    const n_blocks = src.len / 32;
    const V8 = @Vector(8, f32);
    const half_v: V8 = @splat(0.5);
    const lo_c: V8 = @splat(0.0);
    const hi_c: V8 = @splat(15.0);
    for (0..n_blocks) |b| {
        const x = src[b * 32 ..][0..32];
        const v0: V8 = x[0..8].*;
        const v1: V8 = x[8..16].*;
        const v2: V8 = x[16..24].*;
        const v3: V8 = x[24..32].*;
        const vmax = @reduce(.Max, @max(@max(v0, v1), @max(v2, v3)));
        const vmin = @reduce(.Min, @min(@min(v0, v1), @min(v2, v3)));

        const d: f32 = (vmax - vmin) / 15.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        const idv: V8 = @splat(id);
        const minv: V8 = @splat(vmin);
        const out = dst[b * 20 ..][0..20];
        writeF16(out[0..2], d);
        writeF16(out[2..4], vmin);
        inline for (.{ v0, v1 }, .{ v2, v3 }, .{ 0, 8 }) |va, vb, off| {
            const qa: @Vector(8, u8) = @intFromFloat(@min(hi_c, @max(lo_c, @trunc(@mulAdd(V8, va - minv, idv, half_v)))));
            const qb: @Vector(8, u8) = @intFromFloat(@min(hi_c, @max(lo_c, @trunc(@mulAdd(V8, vb - minv, idv, half_v)))));
            out[4 + off ..][0..8].* = qa | (qb << @splat(4));
        }
    }
}

pub fn quantizeRowQ5_1(src: []const f32, dst: []u8) void {
    const n_blocks = src.len / 32;
    const V8 = @Vector(8, f32);
    const half_v: V8 = @splat(0.5);
    const lo_c: V8 = @splat(0.0);
    const hi_c: V8 = @splat(31.0);
    const mask4: @Vector(8, u8) = @splat(0x0F);
    const bit4: @Vector(8, u8) = @splat(0x10);
    const z8: @Vector(8, u8) = @splat(0);
    const wts: @Vector(8, u8) = .{ 1, 2, 4, 8, 16, 32, 64, 128 };
    for (0..n_blocks) |b| {
        const x = src[b * 32 ..][0..32];
        const v0: V8 = x[0..8].*;
        const v1: V8 = x[8..16].*;
        const v2: V8 = x[16..24].*;
        const v3: V8 = x[24..32].*;
        const vmax = @reduce(.Max, @max(@max(v0, v1), @max(v2, v3)));
        const vmin = @reduce(.Min, @min(@min(v0, v1), @min(v2, v3)));

        const d: f32 = (vmax - vmin) / 31.0;
        const id: f32 = if (d != 0.0) 1.0 / d else 0.0;
        const idv: V8 = @splat(id);
        const minv: V8 = @splat(vmin);
        const out = dst[b * 24 ..][0..24];
        writeF16(out[0..2], d);
        writeF16(out[2..4], vmin);
        var qh_bytes: [4]u8 = undefined;
        inline for (.{ v0, v1 }, .{ v2, v3 }, .{ 0, 1 }) |va, vb, g| {
            const qa: @Vector(8, u8) = @intFromFloat(@min(hi_c, @max(lo_c, @trunc(@mulAdd(V8, va - minv, idv, half_v)))));
            const qb: @Vector(8, u8) = @intFromFloat(@min(hi_c, @max(lo_c, @trunc(@mulAdd(V8, vb - minv, idv, half_v)))));
            out[8 + g * 8 ..][0..8].* = (qa & mask4) | ((qb & mask4) << @splat(4));
            qh_bytes[g] = @reduce(.Or, @select(u8, (qa & bit4) != z8, wts, z8));
            qh_bytes[g + 2] = @reduce(.Or, @select(u8, (qb & bit4) != z8, wts, z8));
        }
        out[4..8].* = qh_bytes;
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
            const wh = std.mem.bytesAsSlice(f16, src[0 .. n * 2]);
            var i: usize = 0;
            while (i + VecLen <= n) : (i += VecLen) {
                const hv: @Vector(VecLen, f16) = wh[i..][0..VecLen].*;
                const fv: Vec = @floatCast(hv);
                dst[i..][0..VecLen].* = fv;
            }
            while (i < n) : (i += 1) dst[i] = @floatCast(wh[i]);
        },
        .bf16 => {
            const wu = std.mem.bytesAsSlice(u16, src[0 .. n * 2]);
            var i: usize = 0;
            while (i + VecLen <= n) : (i += VecLen) {
                const u16v: @Vector(VecLen, u16) = wu[i..][0..VecLen].*;
                const u32v: @Vector(VecLen, u32) = @as(@Vector(VecLen, u32), u16v) << @splat(16);
                const fv: Vec = @bitCast(u32v);
                dst[i..][0..VecLen].* = fv;
            }
            while (i < n) : (i += 1) dst[i] = readBF16(src[i * 2 ..][0..2]);
        },
        .q8_0 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const blk = src[b * 34 ..][0..34];
                const dv: @Vector(8, f32) = @splat(readF16(blk[0..2]));
                const qs: *const [32]i8 = @ptrCast(blk[2..34]);
                inline for (0..4) |g| {
                    const iv: @Vector(8, i8) = qs[g * 8 ..][0..8].*;
                    dst[b * 32 + g * 8 ..][0..8].* = @as(@Vector(8, f32), @floatFromInt(iv)) * dv;
                }
            }
        },
        .q4_0 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const blk = src[b * 18 ..][0..18];
                const dv: @Vector(8, f32) = @splat(readF16(blk[0..2]));
                const u = unpackQ4_0(blk[2..18]);
                const lo_arr: [16]i8 = u.lo;
                const hi_arr: [16]i8 = u.hi;
                inline for (0..2) |g| {
                    dst[b * 32 + g * 8 ..][0..8].* = @as(@Vector(8, f32), @floatFromInt(@as(@Vector(8, i8), lo_arr[g * 8 ..][0..8].*))) * dv;
                    dst[b * 32 + 16 + g * 8 ..][0..8].* = @as(@Vector(8, f32), @floatFromInt(@as(@Vector(8, i8), hi_arr[g * 8 ..][0..8].*))) * dv;
                }
            }
        },
        .q4_1 => {
            const nb = n / 32;
            const mask: @Vector(16, u8) = @splat(0x0F);
            for (0..nb) |b| {
                const blk = src[b * 20 ..][0..20];
                const dv: @Vector(8, f32) = @splat(readF16(blk[0..2]));
                const mv: @Vector(8, f32) = @splat(readF16(blk[2..4]));
                const raw: @Vector(16, u8) = blk[4..20].*;
                const lo_arr: [16]u8 = raw & mask;
                const hi_arr: [16]u8 = raw >> @splat(4);
                inline for (0..2) |g| {
                    const lv: @Vector(8, f32) = @floatFromInt(@as(@Vector(8, u8), lo_arr[g * 8 ..][0..8].*));
                    const hv: @Vector(8, f32) = @floatFromInt(@as(@Vector(8, u8), hi_arr[g * 8 ..][0..8].*));
                    dst[b * 32 + g * 8 ..][0..8].* = @mulAdd(@Vector(8, f32), lv, dv, mv);
                    dst[b * 32 + 16 + g * 8 ..][0..8].* = @mulAdd(@Vector(8, f32), hv, dv, mv);
                }
            }
        },
        .q5_0 => {
            const nb = n / 32;
            const mask: @Vector(16, u8) = @splat(0x0F);
            const sixteen: @Vector(16, i8) = @splat(16);
            for (0..nb) |b| {
                const blk = src[b * 22 ..][0..22];
                const dv: @Vector(8, f32) = @splat(readF16(blk[0..2]));
                const qh = std.mem.readInt(u32, blk[2..6], .little);
                const raw: @Vector(16, u8) = blk[6..22].*;
                const hi = unpackQ5HiBits(qh);
                const lo_arr: [16]i8 = (@as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0) - sixteen;
                const hi_arr: [16]i8 = (@as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1) - sixteen;
                inline for (0..2) |g| {
                    dst[b * 32 + g * 8 ..][0..8].* = @as(@Vector(8, f32), @floatFromInt(@as(@Vector(8, i8), lo_arr[g * 8 ..][0..8].*))) * dv;
                    dst[b * 32 + 16 + g * 8 ..][0..8].* = @as(@Vector(8, f32), @floatFromInt(@as(@Vector(8, i8), hi_arr[g * 8 ..][0..8].*))) * dv;
                }
            }
        },
        .q5_1 => {
            const nb = n / 32;
            const mask: @Vector(16, u8) = @splat(0x0F);
            for (0..nb) |b| {
                const blk = src[b * 24 ..][0..24];
                const dv: @Vector(8, f32) = @splat(readF16(blk[0..2]));
                const mv: @Vector(8, f32) = @splat(readF16(blk[2..4]));
                const qh = std.mem.readInt(u32, blk[4..8], .little);
                const raw: @Vector(16, u8) = blk[8..24].*;
                const hi = unpackQ5HiBits(qh);
                const lo_arr: [16]i8 = @as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0;
                const hi_arr: [16]i8 = @as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1;
                inline for (0..2) |g| {
                    const lv: @Vector(8, f32) = @floatFromInt(@as(@Vector(8, i8), lo_arr[g * 8 ..][0..8].*));
                    const hv: @Vector(8, f32) = @floatFromInt(@as(@Vector(8, i8), hi_arr[g * 8 ..][0..8].*));
                    dst[b * 32 + g * 8 ..][0..8].* = @mulAdd(@Vector(8, f32), lv, dv, mv);
                    dst[b * 32 + 16 + g * 8 ..][0..8].* = @mulAdd(@Vector(8, f32), hv, dv, mv);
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
    const mask2: @Vector(16, u8) = @splat(3);
    const V8 = @Vector(8, f32);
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
            const raw0: @Vector(16, u8) = qs[q_off..][0..16].*;
            const raw1: @Vector(16, u8) = qs[q_off + 16 ..][0..16].*;
            var shift: u3 = 0;
            for (0..4) |_| {
                const sc0 = scales[is];
                is += 1;
                const dl0v: V8 = @splat(d * @as(f32, @floatFromInt(sc0 & 0x0F)));
                const ml0v: V8 = @splat(-(dmin * @as(f32, @floatFromInt(sc0 >> 4))));
                const shv: @Vector(16, u3) = @splat(shift);
                const q0_arr: [16]u8 = (raw0 >> shv) & mask2;
                dst[y_off..][0..8].* = @mulAdd(V8, @as(V8, @floatFromInt(@as(@Vector(8, u8), q0_arr[0..8].*))), dl0v, ml0v);
                dst[y_off + 8 ..][0..8].* = @mulAdd(V8, @as(V8, @floatFromInt(@as(@Vector(8, u8), q0_arr[8..16].*))), dl0v, ml0v);
                y_off += 16;

                const sc1 = scales[is];
                is += 1;
                const dl1v: V8 = @splat(d * @as(f32, @floatFromInt(sc1 & 0x0F)));
                const ml1v: V8 = @splat(-(dmin * @as(f32, @floatFromInt(sc1 >> 4))));
                const q1_arr: [16]u8 = (raw1 >> shv) & mask2;
                dst[y_off..][0..8].* = @mulAdd(V8, @as(V8, @floatFromInt(@as(@Vector(8, u8), q1_arr[0..8].*))), dl1v, ml1v);
                dst[y_off + 8 ..][0..8].* = @mulAdd(V8, @as(V8, @floatFromInt(@as(@Vector(8, u8), q1_arr[8..16].*))), dl1v, ml1v);
                y_off += 16;
                shift +%= 2;
            }
            q_off += 32;
        }
    }
}

fn dequantizeQ3K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    const mask2: @Vector(16, u8) = @splat(3);
    const zero_u8: @Vector(16, u8) = @splat(0);
    const zero_i8: @Vector(16, i8) = @splat(0);
    const four_i8: @Vector(16, i8) = @splat(4);
    const V8 = @Vector(8, f32);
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

        const hm0: @Vector(16, u8) = hmask[0..16].*;
        const hm1: @Vector(16, u8) = hmask[16..32].*;
        var y_off = b * 256;
        var is: usize = 0;
        var q_off: usize = 0;
        var m_bit: u8 = 1;
        for (0..2) |_| {
            const raw0: @Vector(16, u8) = qs[q_off..][0..16].*;
            const raw1: @Vector(16, u8) = qs[q_off + 16 ..][0..16].*;
            var shift: u3 = 0;
            for (0..4) |_| {
                const shv: @Vector(16, u3) = @splat(shift);
                const mv: @Vector(16, u8) = @splat(m_bit);

                const dl0v: V8 = @splat(d_all * @as(f32, @floatFromInt(@as(i32, scales_bytes[is]) - 32)));
                is += 1;
                const q0_i8: [16]i8 = @as(@Vector(16, i8), @bitCast((raw0 >> shv) & mask2)) - @select(i8, (hm0 & mv) != zero_u8, zero_i8, four_i8);
                dst[y_off..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i8), q0_i8[0..8].*))) * dl0v;
                dst[y_off + 8 ..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i8), q0_i8[8..16].*))) * dl0v;
                y_off += 16;

                const dl1v: V8 = @splat(d_all * @as(f32, @floatFromInt(@as(i32, scales_bytes[is]) - 32)));
                is += 1;
                const q1_i8: [16]i8 = @as(@Vector(16, i8), @bitCast((raw1 >> shv) & mask2)) - @select(i8, (hm1 & mv) != zero_u8, zero_i8, four_i8);
                dst[y_off..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i8), q1_i8[0..8].*))) * dl1v;
                dst[y_off + 8 ..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i8), q1_i8[8..16].*))) * dl1v;
                y_off += 16;

                shift +%= 2;
                m_bit <<= 1;
            }
            q_off += 32;
        }
    }
}

fn dequantizeQ4K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    const mask16: @Vector(16, u8) = @splat(0x0F);
    const V8 = @Vector(8, f32);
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
            const d1v: V8 = @splat(d * @as(f32, @floatFromInt(sm0.sc)));
            const m1v: V8 = @splat(-(dmin * @as(f32, @floatFromInt(sm0.m))));
            const d2v: V8 = @splat(d * @as(f32, @floatFromInt(sm1.sc)));
            const m2v: V8 = @splat(-(dmin * @as(f32, @floatFromInt(sm1.m))));
            inline for (0..2) |half| {
                const raw: @Vector(16, u8) = qs[q_off + half * 16 ..][0..16].*;
                const lo_arr: [16]u8 = raw & mask16;
                const hi_arr: [16]u8 = raw >> @splat(4);
                inline for (0..2) |g| {
                    const lv: V8 = @floatFromInt(@as(@Vector(8, u8), lo_arr[g * 8 ..][0..8].*));
                    const hv: V8 = @floatFromInt(@as(@Vector(8, u8), hi_arr[g * 8 ..][0..8].*));
                    dst[y_off + half * 16 + g * 8 ..][0..8].* = @mulAdd(V8, lv, d1v, m1v);
                    dst[y_off + 32 + half * 16 + g * 8 ..][0..8].* = @mulAdd(V8, hv, d2v, m2v);
                }
            }
            y_off += 64;
            q_off += 32;
        }
    }
}

fn dequantizeQ5K(src: []const u8, dst: []f32) void {
    const nb = dst.len / 256;
    const mask16: @Vector(16, u8) = @splat(0x0F);
    const zero16: @Vector(16, u8) = @splat(0);
    const bit16: @Vector(16, u8) = @splat(16);
    const V8 = @Vector(8, f32);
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
            const d1v: V8 = @splat(d * @as(f32, @floatFromInt(sm0.sc)));
            const m1v: V8 = @splat(-(dmin * @as(f32, @floatFromInt(sm0.m))));
            const d2v: V8 = @splat(d * @as(f32, @floatFromInt(sm1.sc)));
            const m2v: V8 = @splat(-(dmin * @as(f32, @floatFromInt(sm1.m))));
            const m1_mask: @Vector(16, u8) = @splat(m1_bit);
            const m2_mask: @Vector(16, u8) = @splat(m2_bit);
            inline for (0..2) |half| {
                const raw: @Vector(16, u8) = qs[q_off + half * 16 ..][0..16].*;
                const qhv: @Vector(16, u8) = qh[half * 16 ..][0..16].*;
                const h1 = @select(u8, (qhv & m1_mask) != zero16, bit16, zero16);
                const h2 = @select(u8, (qhv & m2_mask) != zero16, bit16, zero16);
                const lo_arr: [16]u8 = (raw & mask16) + h1;
                const hi_arr: [16]u8 = (raw >> @splat(4)) + h2;
                inline for (0..2) |g| {
                    const lv: V8 = @floatFromInt(@as(@Vector(8, u8), lo_arr[g * 8 ..][0..8].*));
                    const hv: V8 = @floatFromInt(@as(@Vector(8, u8), hi_arr[g * 8 ..][0..8].*));
                    dst[y_off + half * 16 + g * 8 ..][0..8].* = @mulAdd(V8, lv, d1v, m1v);
                    dst[y_off + 32 + half * 16 + g * 8 ..][0..8].* = @mulAdd(V8, hv, d2v, m2v);
                }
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
    const mask4: @Vector(16, u8) = @splat(0x0F);
    const mask2: @Vector(16, u8) = @splat(0x03);
    const thirty2: @Vector(16, i8) = @splat(32);
    const V8 = @Vector(8, f32);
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
            const ql0a: @Vector(16, u8) = ql[ql_off..][0..16].*;
            const ql0b: @Vector(16, u8) = ql[ql_off + 16 ..][0..16].*;
            const ql1a: @Vector(16, u8) = ql[ql_off + 32 ..][0..16].*;
            const ql1b: @Vector(16, u8) = ql[ql_off + 48 ..][0..16].*;
            const qha: @Vector(16, u8) = qh[qh_off..][0..16].*;
            const qhb: @Vector(16, u8) = qh[qh_off + 16 ..][0..16].*;

            const qa_arr = [4][16]i8{
                @as(@Vector(16, i8), @bitCast((ql0a & mask4) | ((qha & mask2) << @splat(4)))) - thirty2,
                @as(@Vector(16, i8), @bitCast((ql1a & mask4) | (((qha >> @splat(2)) & mask2) << @splat(4)))) - thirty2,
                @as(@Vector(16, i8), @bitCast((ql0a >> @splat(4)) | (((qha >> @splat(4)) & mask2) << @splat(4)))) - thirty2,
                @as(@Vector(16, i8), @bitCast((ql1a >> @splat(4)) | (((qha >> @splat(6)) & mask2) << @splat(4)))) - thirty2,
            };
            const qb_arr = [4][16]i8{
                @as(@Vector(16, i8), @bitCast((ql0b & mask4) | ((qhb & mask2) << @splat(4)))) - thirty2,
                @as(@Vector(16, i8), @bitCast((ql1b & mask4) | (((qhb >> @splat(2)) & mask2) << @splat(4)))) - thirty2,
                @as(@Vector(16, i8), @bitCast((ql0b >> @splat(4)) | (((qhb >> @splat(4)) & mask2) << @splat(4)))) - thirty2,
                @as(@Vector(16, i8), @bitCast((ql1b >> @splat(4)) | (((qhb >> @splat(6)) & mask2) << @splat(4)))) - thirty2,
            };
            inline for (0..4) |g| {
                const dsa: V8 = @splat(d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc[sc_off + g * 2])))));
                const dsb: V8 = @splat(d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc[sc_off + g * 2 + 1])))));
                const base = y_off + g * 32;
                dst[base..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i8), qa_arr[g][0..8].*))) * dsa;
                dst[base + 8 ..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i8), qa_arr[g][8..16].*))) * dsa;
                dst[base + 16 ..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i8), qb_arr[g][0..8].*))) * dsb;
                dst[base + 24 ..][0..8].* = @as(V8, @floatFromInt(@as(@Vector(8, i8), qb_arr[g][8..16].*))) * dsb;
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
            const wu = std.mem.bytesAsSlice(u16, w_row[0 .. k * 2]);
            var acc: Vec = @splat(0.0);
            var i: usize = 0;
            while (i + VecLen <= k) : (i += VecLen) {
                const u16v: @Vector(VecLen, u16) = wu[i..][0..VecLen].*;
                const u32v: @Vector(VecLen, u32) = @as(@Vector(VecLen, u32), u16v) << @splat(16);
                const wv: Vec = @bitCast(u32v);
                acc = @mulAdd(Vec, wv, x[i..][0..VecLen].*, acc);
            }
            var sum = @reduce(.Add, acc);
            while (i < k) : (i += 1) sum += readBF16(w_row[i * 2 ..][0..2]) * x[i];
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
            if (x_q8) |xq| return vecDotQ4_1xQ8_0(w_row, xq, k / 32);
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
            if (x_q8) |xq| return vecDotQ5_0xQ8_0(w_row, xq, k / 32);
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
            if (x_q8) |xq| return vecDotQ5_1xQ8_0(w_row, xq, k / 32);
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
        .q4_k => {
            if (x_q8) |xq| return vecDotQ4_KxQ8_0(w_row, xq, k / 256);
            return vecDotKQuantFallback(.q4_k, w_row, x);
        },
        .q5_k => {
            if (x_q8) |xq| return vecDotQ5_KxQ8_0(w_row, xq, k / 256);
            return vecDotKQuantFallback(.q5_k, w_row, x);
        },
        .q6_k => {
            if (x_q8) |xq| return vecDotQ6_KxQ8_0(w_row, xq, k / 256);
            return vecDotKQuantFallback(.q6_k, w_row, x);
        },
        .q2_k => return dotLowK(.q2_k, w_row, x),
        .q3_k => return dotLowK(.q3_k, w_row, x),
    }
}

/// Decode one 16-value scale group directly into vector accumulators.
/// Q3 stores a separate high-bit plane and packed six-bit signed scales.
fn dotLowK(comptime kind: QuantType, bytes: []const u8, x: []const f32) f32 {
    const q3 = kind == .q3_k;
    const V = @Vector(8, f32);
    const U = @Vector(8, u8);
    var acc: V = @splat(0);
    for (0..x.len / 256) |b| {
        const block = bytes[b * kind.blockBytes() ..][0..kind.blockBytes()];
        const d = if (q3) readF16(block[108..110]) else readF16(block[80..82]);
        const qs = block[if (q3) @as(usize, 32) else 16..];
        for (0..16) |i| {
            const sc = if (q3) ((block[96 + i % 8] >> @intCast(i / 8 * 4)) & 15) | (((block[104 + i % 4] >> @intCast(i / 4 * 2)) & 3) << 4) else block[i] & 15;
            const scale: V = @splat(d * @as(f32, @floatFromInt(@as(i32, sc) - @as(i32, if (q3) 32 else 0))));
            const bias: V = if (q3) @splat(0) else @splat(-readF16(block[82..84]) * @as(f32, @floatFromInt(block[i] >> 4)));
            const shift: @Vector(8, u3) = @splat(@intCast((i / 2) % 4 * 2));
            inline for (0..2) |half| {
                const lane = i % 2 * 16 + half * 8;
                const raw: U = qs[i / 8 * 32 + lane ..][0..8].*;
                var values: V = @floatFromInt((raw >> shift) & @as(U, @splat(3)));
                if (q3) {
                    const high: U = block[lane..][0..8].*;
                    const mask: U = @splat(@as(u8, 1) << @intCast(i / 2));
                    values -= @select(f32, (high & mask) == @as(U, @splat(0)), @as(V, @splat(4)), @as(V, @splat(0)));
                }
                acc = @mulAdd(V, @mulAdd(V, values, scale, bias), x[b * 256 + i * 16 + half * 8 ..][0..8].*, acc);
            }
        }
    }
    return @reduce(.Add, acc);
}

fn vecDotKQuantFallback(qtype: QuantType, w_row: []const u8, x: []const f32) f32 {
    const nb = x.len / 256;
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
}

/// Hardware ARM64 `SDOT` / x86-64 AVX2 `VPMADDWD` 16-element `i8 * i8 -> i32` dot product!
inline fn dot16I8(w: @Vector(16, i8), x: @Vector(16, i8)) i32 {
    if (comptime has_arm64_dotprod) {
        var acc: @Vector(4, i32) = @splat(0);
        asm ("sdot %[acc].4s, %[w].16b, %[x].16b"
            : [acc] "+w" (acc),
            : [w] "w" (w),
              [x] "w" (x),
        );
        return @reduce(.Add, acc);
    } else if (comptime has_x86_avx2) {
        const w16: @Vector(16, i16) = w;
        const x16: @Vector(16, i16) = x;
        const p = asm ("vpmaddwd %[x], %[w], %[out]"
            : [out] "=x" (-> @Vector(8, i32)),
            : [w] "x" (w16),
              [x] "x" (x16),
        );
        return @reduce(.Add, p);
    } else {
        const p = @as(@Vector(16, i16), w) * @as(@Vector(16, i16), x);
        return @reduce(.Add, @as(@Vector(16, i32), p));
    }
}

/// Pure integer SIMD `Q4_K × Q8_0` dot product (hardware ARM64 SDOT / x86-64 AVX2 VPMADDWD!).
fn vecDotQ4_KxQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    const mask: @Vector(16, u8) = @splat(0x0F);
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = w_row[b * 144 ..][0..144];
        const d = readF16(blk[0..2]);
        const dmin = readF16(blk[2..4]);
        const scales = blk[4..16];
        const qs = blk[16..144];
        var is: usize = 0;
        var q_off: usize = 0;
        var xb_idx: usize = b * 8;
        for (0..4) |_| {
            const sm0 = getScaleMinK4(is, scales);
            const sm1 = getScaleMinK4(is + 1, scales);
            is += 2;
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));

            const r0: @Vector(16, u8) = qs[q_off..][0..16].*;
            const r1: @Vector(16, u8) = qs[q_off + 16 ..][0..16].*;
            const w_lo0: @Vector(16, i8) = @bitCast(r0 & mask);
            const w_lo1: @Vector(16, i8) = @bitCast(r1 & mask);
            const w_hi0: @Vector(16, i8) = @bitCast(r0 >> @splat(4));
            const w_hi1: @Vector(16, i8) = @bitCast(r1 >> @splat(4));

            const xb0 = x_row[xb_idx * 34 ..][0..34];
            const dx0 = readF16(xb0[0..2]);
            const xq0: *const [32]i8 = @ptrCast(xb0[2..34]);
            const x0_lo = loadI8x16(xq0[0..16]);
            const x0_hi = loadI8x16(xq0[16..32]);
            total += (@as(f32, @floatFromInt(dot32I8(w_lo0, w_lo1, x0_lo, x0_hi))) * d1 -
                @as(f32, @floatFromInt(sum32I8(x0_lo, x0_hi))) * m1) * dx0;

            const xb1 = x_row[(xb_idx + 1) * 34 ..][0..34];
            const dx1 = readF16(xb1[0..2]);
            const xq1: *const [32]i8 = @ptrCast(xb1[2..34]);
            const x1_lo = loadI8x16(xq1[0..16]);
            const x1_hi = loadI8x16(xq1[16..32]);
            total += (@as(f32, @floatFromInt(dot32I8(w_hi0, w_hi1, x1_lo, x1_hi))) * d2 -
                @as(f32, @floatFromInt(sum32I8(x1_lo, x1_hi))) * m2) * dx1;

            q_off += 32;
            xb_idx += 2;
        }
    }
    return total;
}

/// Pure integer SIMD `Q5_K × Q8_0` dot product (hardware ARM64 SDOT / x86-64 AVX2 VPMADDWD!).
fn vecDotQ5_KxQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    const mask: @Vector(16, u8) = @splat(0x0F);
    const zero_u8: @Vector(16, u8) = @splat(0);
    const zero_i8: @Vector(16, i8) = @splat(0);
    const bit16: @Vector(16, i8) = @splat(16);
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = w_row[b * 176 ..][0..176];
        const d = readF16(blk[0..2]);
        const dmin = readF16(blk[2..4]);
        const scales = blk[4..16];
        const qh = blk[16..48];
        const qs = blk[48..176];
        const qh0: @Vector(16, u8) = qh[0..16].*;
        const qh1: @Vector(16, u8) = qh[16..32].*;
        var is: usize = 0;
        var q_off: usize = 0;
        var xb_idx: usize = b * 8;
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
            const m1v: @Vector(16, u8) = @splat(m1_bit);
            const m2v: @Vector(16, u8) = @splat(m2_bit);

            const r0: @Vector(16, u8) = qs[q_off..][0..16].*;
            const r1: @Vector(16, u8) = qs[q_off + 16 ..][0..16].*;
            const w_lo0 = @as(@Vector(16, i8), @bitCast(r0 & mask)) + @select(i8, (qh0 & m1v) != zero_u8, bit16, zero_i8);
            const w_lo1 = @as(@Vector(16, i8), @bitCast(r1 & mask)) + @select(i8, (qh1 & m1v) != zero_u8, bit16, zero_i8);
            const w_hi0 = @as(@Vector(16, i8), @bitCast(r0 >> @splat(4))) + @select(i8, (qh0 & m2v) != zero_u8, bit16, zero_i8);
            const w_hi1 = @as(@Vector(16, i8), @bitCast(r1 >> @splat(4))) + @select(i8, (qh1 & m2v) != zero_u8, bit16, zero_i8);

            const xb0 = x_row[xb_idx * 34 ..][0..34];
            const dx0 = readF16(xb0[0..2]);
            const xq0: *const [32]i8 = @ptrCast(xb0[2..34]);
            const x0_lo = loadI8x16(xq0[0..16]);
            const x0_hi = loadI8x16(xq0[16..32]);
            total += (@as(f32, @floatFromInt(dot32I8(w_lo0, w_lo1, x0_lo, x0_hi))) * d1 -
                @as(f32, @floatFromInt(sum32I8(x0_lo, x0_hi))) * m1) * dx0;

            const xb1 = x_row[(xb_idx + 1) * 34 ..][0..34];
            const dx1 = readF16(xb1[0..2]);
            const xq1: *const [32]i8 = @ptrCast(xb1[2..34]);
            const x1_lo = loadI8x16(xq1[0..16]);
            const x1_hi = loadI8x16(xq1[16..32]);
            total += (@as(f32, @floatFromInt(dot32I8(w_hi0, w_hi1, x1_lo, x1_hi))) * d2 -
                @as(f32, @floatFromInt(sum32I8(x1_lo, x1_hi))) * m2) * dx1;

            q_off += 32;
            xb_idx += 2;
            m1_bit <<= 2;
            m2_bit <<= 2;
        }
    }
    return total;
}

/// Pure integer SIMD `Q6_K × Q8_0` dot product (hardware ARM64 SDOT / x86-64 AVX2 VPMADDWD!).
fn vecDotQ6_KxQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    const mask4: @Vector(16, u8) = @splat(0x0F);
    const mask2: @Vector(16, u8) = @splat(0x03);
    const thirty2: @Vector(16, i8) = @splat(32);
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const blk = w_row[b * 210 ..][0..210];
        const ql = blk[0..128];
        const qh = blk[128..192];
        const sc = blk[192..208];
        const d = readF16(blk[208..210]);
        var ql_off: usize = 0;
        var qh_off: usize = 0;
        var sc_off: usize = 0;
        var xb_base: usize = b * 8;
        for (0..2) |_| {
            const ql0a: @Vector(16, u8) = ql[ql_off..][0..16].*;
            const ql0b: @Vector(16, u8) = ql[ql_off + 16 ..][0..16].*;
            const ql1a: @Vector(16, u8) = ql[ql_off + 32 ..][0..16].*;
            const ql1b: @Vector(16, u8) = ql[ql_off + 48 ..][0..16].*;
            const qha: @Vector(16, u8) = qh[qh_off..][0..16].*;
            const qhb: @Vector(16, u8) = qh[qh_off + 16 ..][0..16].*;

            const q1a = @as(@Vector(16, i8), @bitCast((ql0a & mask4) | ((qha & mask2) << @splat(4)))) - thirty2;
            const q1b = @as(@Vector(16, i8), @bitCast((ql0b & mask4) | ((qhb & mask2) << @splat(4)))) - thirty2;
            const q2a = @as(@Vector(16, i8), @bitCast((ql1a & mask4) | (((qha >> @splat(2)) & mask2) << @splat(4)))) - thirty2;
            const q2b = @as(@Vector(16, i8), @bitCast((ql1b & mask4) | (((qhb >> @splat(2)) & mask2) << @splat(4)))) - thirty2;
            const q3a = @as(@Vector(16, i8), @bitCast((ql0a >> @splat(4)) | (((qha >> @splat(4)) & mask2) << @splat(4)))) - thirty2;
            const q3b = @as(@Vector(16, i8), @bitCast((ql0b >> @splat(4)) | (((qhb >> @splat(4)) & mask2) << @splat(4)))) - thirty2;
            const q4a = @as(@Vector(16, i8), @bitCast((ql1a >> @splat(4)) | (((qha >> @splat(6)) & mask2) << @splat(4)))) - thirty2;
            const q4b = @as(@Vector(16, i8), @bitCast((ql1b >> @splat(4)) | (((qhb >> @splat(6)) & mask2) << @splat(4)))) - thirty2;

            const qa_arr = [4]@Vector(16, i8){ q1a, q2a, q3a, q4a };
            const qb_arr = [4]@Vector(16, i8){ q1b, q2b, q3b, q4b };
            var half_sum: f32 = 0.0;
            inline for (0..4) |g| {
                const xb = x_row[(xb_base + g) * 34 ..][0..34];
                const dx = readF16(xb[0..2]);
                const xq: *const [32]i8 = @ptrCast(xb[2..34]);
                const sa: f32 = @floatFromInt(@as(i8, @bitCast(sc[sc_off + g * 2])));
                const sb: f32 = @floatFromInt(@as(i8, @bitCast(sc[sc_off + g * 2 + 1])));
                const da: f32 = @floatFromInt(dot16I8(qa_arr[g], loadI8x16(xq[0..16])));
                const db: f32 = @floatFromInt(dot16I8(qb_arr[g], loadI8x16(xq[16..32])));
                half_sum += dx * (sa * da + sb * db);
            }
            total += d * half_sum;
            ql_off += 64;
            qh_off += 32;
            sc_off += 8;
            xb_base += 4;
        }
    }
    return total;
}

const has_arm64_dotprod: bool = (builtin.cpu.arch == .aarch64) and
    std.Target.aarch64.featureSetHas(builtin.cpu.features, .dotprod);

const has_x86_avx2: bool = (builtin.cpu.arch == .x86_64) and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);

/// Hardware ARM64 `SDOT` / x86-64 AVX2 `VPMADDWD` 32-element `i8 * i8 -> i32` dot product!
/// Executes 32 multiply-accumulates in TWO 1-cycle NEON `sdot` instructions on Apple Silicon
/// & ARM64 dotprod CPUs, TWO 256-bit `vpmaddwd` instructions on x86-64 AVX2, or overflow-free
/// portable `i16` SIMD elsewhere.
inline fn dot32I8(w0: @Vector(16, i8), w1: @Vector(16, i8), x0: @Vector(16, i8), x1: @Vector(16, i8)) i32 {
    if (comptime has_arm64_dotprod) {
        var acc: @Vector(4, i32) = @splat(0);
        asm ("sdot %[acc].4s, %[w].16b, %[x].16b"
            : [acc] "+w" (acc),
            : [w] "w" (w0),
              [x] "w" (x0),
        );
        asm ("sdot %[acc].4s, %[w].16b, %[x].16b"
            : [acc] "+w" (acc),
            : [w] "w" (w1),
              [x] "w" (x1),
        );
        return @reduce(.Add, acc);
    } else if (comptime has_x86_avx2) {
        const w0_16: @Vector(16, i16) = w0;
        const w1_16: @Vector(16, i16) = w1;
        const x0_16: @Vector(16, i16) = x0;
        const x1_16: @Vector(16, i16) = x1;
        const p0 = asm ("vpmaddwd %[x], %[w], %[out]"
            : [out] "=x" (-> @Vector(8, i32)),
            : [w] "x" (w0_16),
              [x] "x" (x0_16),
        );
        const p1 = asm ("vpmaddwd %[x], %[w], %[out]"
            : [out] "=x" (-> @Vector(8, i32)),
            : [w] "x" (w1_16),
              [x] "x" (x1_16),
        );
        return @reduce(.Add, p0 + p1);
    } else {
        const p0 = @as(@Vector(16, i16), w0) * @as(@Vector(16, i16), x0);
        const p1 = @as(@Vector(16, i16), w1) * @as(@Vector(16, i16), x1);
        return @reduce(.Add, @as(@Vector(16, i32), p0) + @as(@Vector(16, i32), p1));
    }
}

/// 4-way parallel hardware ARM64 `SDOT` + `ADDP` reduction: computes 4 independent 32-element
/// `i8 * i8 -> i32` dot products against ONE shared activation vector and returns all 4 sums in
/// a single `@Vector(4, i32)` register with ZERO `addv` and ZERO NEON-to-GPR transfers!
inline fn dot32I8x4(
    w0_lo: @Vector(16, i8),
    w0_hi: @Vector(16, i8),
    w1_lo: @Vector(16, i8),
    w1_hi: @Vector(16, i8),
    w2_lo: @Vector(16, i8),
    w2_hi: @Vector(16, i8),
    w3_lo: @Vector(16, i8),
    w3_hi: @Vector(16, i8),
    x_lo: @Vector(16, i8),
    x_hi: @Vector(16, i8),
) @Vector(4, i32) {
    if (comptime has_arm64_dotprod) {
        var a0: @Vector(4, i32) = @splat(0);
        var a1: @Vector(4, i32) = @splat(0);
        var a2: @Vector(4, i32) = @splat(0);
        var a3: @Vector(4, i32) = @splat(0);
        var t0: @Vector(4, i32) = undefined;
        var t1: @Vector(4, i32) = undefined;
        var out: @Vector(4, i32) = undefined;
        asm (
            \\sdot %[a0].4s, %[w0l].16b, %[xl].16b
            \\sdot %[a1].4s, %[w1l].16b, %[xl].16b
            \\sdot %[a2].4s, %[w2l].16b, %[xl].16b
            \\sdot %[a3].4s, %[w3l].16b, %[xl].16b
            \\sdot %[a0].4s, %[w0h].16b, %[xh].16b
            \\sdot %[a1].4s, %[w1h].16b, %[xh].16b
            \\sdot %[a2].4s, %[w2h].16b, %[xh].16b
            \\sdot %[a3].4s, %[w3h].16b, %[xh].16b
            \\addp %[t0].4s, %[a0].4s, %[a1].4s
            \\addp %[t1].4s, %[a2].4s, %[a3].4s
            \\addp %[out].4s, %[t0].4s, %[t1].4s
            : [a0] "+w" (a0),
              [a1] "+w" (a1),
              [a2] "+w" (a2),
              [a3] "+w" (a3),
              [t0] "=&w" (t0),
              [t1] "=&w" (t1),
              [out] "=&w" (out),
            : [w0l] "w" (w0_lo),
              [w0h] "w" (w0_hi),
              [w1l] "w" (w1_lo),
              [w1h] "w" (w1_hi),
              [w2l] "w" (w2_lo),
              [w2h] "w" (w2_hi),
              [w3l] "w" (w3_lo),
              [w3h] "w" (w3_hi),
              [xl] "w" (x_lo),
              [xh] "w" (x_hi),
        );
        return out;
    } else if (comptime has_x86_avx2) {
        // Widen shared activation vector ONCE (4x fewer vpmovsxbw instructions on x86-64 AVX2!)
        const xl16: @Vector(16, i16) = x_lo;
        const xh16: @Vector(16, i16) = x_hi;
        const wls = [4]@Vector(16, i8){ w0_lo, w1_lo, w2_lo, w3_lo };
        const whs = [4]@Vector(16, i8){ w0_hi, w1_hi, w2_hi, w3_hi };
        var res: [4]i32 = undefined;
        inline for (0..4) |ri| {
            const wl16: @Vector(16, i16) = wls[ri];
            const wh16: @Vector(16, i16) = whs[ri];
            const p0 = asm ("vpmaddwd %[x], %[w], %[out]"
                : [out] "=x" (-> @Vector(8, i32)),
                : [w] "x" (wl16),
                  [x] "x" (xl16),
            );
            const p1 = asm ("vpmaddwd %[x], %[w], %[out]"
                : [out] "=x" (-> @Vector(8, i32)),
                : [w] "x" (wh16),
                  [x] "x" (xh16),
            );
            res[ri] = @reduce(.Add, p0 + p1);
        }
        return res;
    } else {
        return .{
            dot32I8(w0_lo, w0_hi, x_lo, x_hi),
            dot32I8(w1_lo, w1_hi, x_lo, x_hi),
            dot32I8(w2_lo, w2_hi, x_lo, x_hi),
            dot32I8(w3_lo, w3_hi, x_lo, x_hi),
        };
    }
}

inline fn sum32I8(x0: @Vector(16, i8), x1: @Vector(16, i8)) i32 {
    if (comptime has_arm64_dotprod) {
        const ones: @Vector(16, i8) = @splat(1);
        return dot32I8(ones, ones, x0, x1);
    }
    return @reduce(.Add, @as(@Vector(16, i32), @as(@Vector(16, i16), x0) + @as(@Vector(16, i16), x1)));
}

inline fn loadI8x16(ptr: *const [16]i8) @Vector(16, i8) {
    return ptr.*;
}

/// Pure integer SIMD dot product between two Q8_0 rows (`i8 * i8 -> i32`, ARM64 SDOT accelerated!).
fn vecDotQ8_0xQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const wb = w_row[b * 34 ..][0..34];
        const xb = x_row[b * 34 ..][0..34];
        const dw = readF16(wb[0..2]);
        const dx = readF16(xb[0..2]);
        const wq: *const [32]i8 = @ptrCast(wb[2..34]);
        const xq: *const [32]i8 = @ptrCast(xb[2..34]);
        const isum = dot32I8(loadI8x16(wq[0..16]), loadI8x16(wq[16..32]), loadI8x16(xq[0..16]), loadI8x16(xq[16..32]));
        total += @as(f32, @floatFromInt(isum)) * (dw * dx);
    }
    return total;
}

/// Unpack a 16-byte Q4_0 block into two 16-lane `i8` vectors (`[-8..7]`) for direct ARM64 SDOT!
inline fn unpackQ4_0(bytes: *const [16]u8) struct { lo: @Vector(16, i8), hi: @Vector(16, i8) } {
    const raw: @Vector(16, u8) = bytes.*;
    const mask: @Vector(16, u8) = @splat(0x0F);
    const eight: @Vector(16, i8) = @splat(8);
    const lo: @Vector(16, i8) = @as(@Vector(16, i8), @bitCast(raw & mask)) - eight;
    const hi: @Vector(16, i8) = @as(@Vector(16, i8), @bitCast(raw >> @splat(4))) - eight;
    return .{ .lo = lo, .hi = hi };
}

/// Pure integer SIMD dot product between Q4_0 weights and Q8_0 activations (ARM64 SDOT accelerated!).
fn vecDotQ4_0xQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const wb = w_row[b * 18 ..][0..18];
        const xb = x_row[b * 34 ..][0..34];
        const dw = readF16(wb[0..2]);
        const dx = readF16(xb[0..2]);
        const xq: *const [32]i8 = @ptrCast(xb[2..34]);
        const u = unpackQ4_0(wb[2..18]);
        const isum = dot32I8(u.lo, u.hi, loadI8x16(xq[0..16]), loadI8x16(xq[16..32]));
        total += @as(f32, @floatFromInt(isum)) * (dw * dx);
    }
    return total;
}

/// Pure integer SIMD dot product between Q4_1 weights and Q8_0 activations (ARM64 SDOT accelerated!).
fn vecDotQ4_1xQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    const mask: @Vector(16, u8) = @splat(0x0F);
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const wb = w_row[b * 20 ..][0..20];
        const xb = x_row[b * 34 ..][0..34];
        const dw = readF16(wb[0..2]);
        const mw = readF16(wb[2..4]);
        const dx = readF16(xb[0..2]);
        const xq: *const [32]i8 = @ptrCast(xb[2..34]);
        const x0 = loadI8x16(xq[0..16]);
        const x1 = loadI8x16(xq[16..32]);
        const raw: @Vector(16, u8) = wb[4..20].*;
        const w0: @Vector(16, i8) = @bitCast(raw & mask);
        const w1: @Vector(16, i8) = @bitCast(raw >> @splat(4));
        const isum = dot32I8(w0, w1, x0, x1);
        const xsum = sum32I8(x0, x1);
        total += (@as(f32, @floatFromInt(isum)) * dw + @as(f32, @floatFromInt(xsum)) * mw) * dx;
    }
    return total;
}

/// Pure 16-lane SIMD unpack of 32 Q5 high bits into `{0, 16}` masks (zero scalar bit loops!).
inline fn unpackQ5HiBits(qh: u32) struct { h0: @Vector(16, i8), h1: @Vector(16, i8) } {
    const b0: u8 = @truncate(qh);
    const b1: u8 = @truncate(qh >> 8);
    const b2: u8 = @truncate(qh >> 16);
    const b3: u8 = @truncate(qh >> 24);
    const v0: @Vector(16, u8) = .{ b0, b0, b0, b0, b0, b0, b0, b0, b1, b1, b1, b1, b1, b1, b1, b1 };
    const v1: @Vector(16, u8) = .{ b2, b2, b2, b2, b2, b2, b2, b2, b3, b3, b3, b3, b3, b3, b3, b3 };
    const bit_mask: @Vector(16, u8) = .{ 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    const zero_u8: @Vector(16, u8) = @splat(0);
    const zero_i8: @Vector(16, i8) = @splat(0);
    const bit16: @Vector(16, i8) = @splat(16);
    return .{
        .h0 = @select(i8, (v0 & bit_mask) != zero_u8, bit16, zero_i8),
        .h1 = @select(i8, (v1 & bit_mask) != zero_u8, bit16, zero_i8),
    };
}

/// Pure integer SIMD dot product between Q5_0 weights and Q8_0 activations (ARM64 SDOT accelerated!).
fn vecDotQ5_0xQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    const mask: @Vector(16, u8) = @splat(0x0F);
    const sixteen: @Vector(16, i8) = @splat(16);
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const wb = w_row[b * 22 ..][0..22];
        const xb = x_row[b * 34 ..][0..34];
        const dw = readF16(wb[0..2]);
        const qh = std.mem.readInt(u32, wb[2..6], .little);
        const dx = readF16(xb[0..2]);
        const xq: *const [32]i8 = @ptrCast(xb[2..34]);
        const raw: @Vector(16, u8) = wb[6..22].*;
        const hi = unpackQ5HiBits(qh);
        const w0 = (@as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0) - sixteen;
        const w1 = (@as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1) - sixteen;
        const isum = dot32I8(w0, w1, loadI8x16(xq[0..16]), loadI8x16(xq[16..32]));
        total += @as(f32, @floatFromInt(isum)) * (dw * dx);
    }
    return total;
}

/// Pure integer SIMD dot product between Q5_1 weights and Q8_0 activations (ARM64 SDOT accelerated!).
fn vecDotQ5_1xQ8_0(w_row: []const u8, x_row: []const u8, nb: usize) f32 {
    const mask: @Vector(16, u8) = @splat(0x0F);
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const wb = w_row[b * 24 ..][0..24];
        const xb = x_row[b * 34 ..][0..34];
        const dw = readF16(wb[0..2]);
        const mw = readF16(wb[2..4]);
        const qh = std.mem.readInt(u32, wb[4..8], .little);
        const dx = readF16(xb[0..2]);
        const xq: *const [32]i8 = @ptrCast(xb[2..34]);
        const x0 = loadI8x16(xq[0..16]);
        const x1 = loadI8x16(xq[16..32]);
        const raw: @Vector(16, u8) = wb[8..24].*;
        const hi = unpackQ5HiBits(qh);
        const w0 = @as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0;
        const w1 = @as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1;
        const isum = dot32I8(w0, w1, x0, x1);
        const xsum = sum32I8(x0, x1);
        total += (@as(f32, @floatFromInt(isum)) * dw + @as(f32, @floatFromInt(xsum)) * mw) * dx;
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
    const V4 = @Vector(4, f32);
    switch (qtype) {
        .q8_0 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                var acc: V4 = @splat(0.0);
                for (0..nb) |b| {
                    const off = b * 34;
                    const xb = xq[off..][0..34];
                    const dx: V4 = @splat(readF16(xb[0..2]));
                    const xptr: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0 = loadI8x16(xptr[0..16]);
                    const x1 = loadI8x16(xptr[16..32]);
                    const wb0 = w0[off..][0..34];
                    const wb1 = w1[off..][0..34];
                    const wb2 = w2[off..][0..34];
                    const wb3 = w3[off..][0..34];
                    const dw: V4 = .{ readF16(wb0[0..2]), readF16(wb1[0..2]), readF16(wb2[0..2]), readF16(wb3[0..2]) };
                    const p0: *const [32]i8 = @ptrCast(wb0[2..34]);
                    const p1: *const [32]i8 = @ptrCast(wb1[2..34]);
                    const p2: *const [32]i8 = @ptrCast(wb2[2..34]);
                    const p3: *const [32]i8 = @ptrCast(wb3[2..34]);
                    const isums = dot32I8x4(
                        loadI8x16(p0[0..16]),
                        loadI8x16(p0[16..32]),
                        loadI8x16(p1[0..16]),
                        loadI8x16(p1[16..32]),
                        loadI8x16(p2[0..16]),
                        loadI8x16(p2[16..32]),
                        loadI8x16(p3[0..16]),
                        loadI8x16(p3[16..32]),
                        x0,
                        x1,
                    );
                    acc = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw * dx, acc);
                }
                return acc;
            }
            return .{
                vecDot(.q8_0, w0, x, null),
                vecDot(.q8_0, w1, x, null),
                vecDot(.q8_0, w2, x, null),
                vecDot(.q8_0, w3, x, null),
            };
        },
        .q4_0 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                var acc: V4 = @splat(0.0);
                for (0..nb) |b| {
                    const xb = xq[b * 34 ..][0..34];
                    const dx: V4 = @splat(readF16(xb[0..2]));
                    const xptr: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0 = loadI8x16(xptr[0..16]);
                    const x1 = loadI8x16(xptr[16..32]);
                    const woff = b * 18;
                    const wb0 = w0[woff..][0..18];
                    const wb1 = w1[woff..][0..18];
                    const wb2 = w2[woff..][0..18];
                    const wb3 = w3[woff..][0..18];
                    const dw: V4 = .{ readF16(wb0[0..2]), readF16(wb1[0..2]), readF16(wb2[0..2]), readF16(wb3[0..2]) };
                    const q0 = unpackQ4_0(wb0[2..18]);
                    const q1 = unpackQ4_0(wb1[2..18]);
                    const q2 = unpackQ4_0(wb2[2..18]);
                    const q3 = unpackQ4_0(wb3[2..18]);
                    const isums = dot32I8x4(q0.lo, q0.hi, q1.lo, q1.hi, q2.lo, q2.hi, q3.lo, q3.hi, x0, x1);
                    acc = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw * dx, acc);
                }
                return acc;
            }
            return .{ vecDot(.q4_0, w0, x, null), vecDot(.q4_0, w1, x, null), vecDot(.q4_0, w2, x, null), vecDot(.q4_0, w3, x, null) };
        },
        .q5_0 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                const mask: @Vector(16, u8) = @splat(0x0F);
                const sixteen: @Vector(16, i8) = @splat(16);
                var acc: V4 = @splat(0.0);
                for (0..nb) |b| {
                    const xb = xq[b * 34 ..][0..34];
                    const dx: V4 = @splat(readF16(xb[0..2]));
                    const xptr: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0 = loadI8x16(xptr[0..16]);
                    const x1 = loadI8x16(xptr[16..32]);
                    const woff = b * 22;
                    const ws = [4][]const u8{ w0, w1, w2, w3 };
                    var dw_arr: [4]f32 = undefined;
                    var wl: [4]@Vector(16, i8) = undefined;
                    var wh: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |wi| {
                        const wb = ws[wi][woff..][0..22];
                        dw_arr[wi] = readF16(wb[0..2]);
                        const qh = std.mem.readInt(u32, wb[2..6], .little);
                        const raw: @Vector(16, u8) = wb[6..22].*;
                        const hi = unpackQ5HiBits(qh);
                        wl[wi] = (@as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0) - sixteen;
                        wh[wi] = (@as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1) - sixteen;
                    }
                    const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], x0, x1);
                    acc = @mulAdd(V4, @as(V4, @floatFromInt(isums)), @as(V4, dw_arr) * dx, acc);
                }
                return acc;
            }
            return .{ vecDot(.q5_0, w0, x, null), vecDot(.q5_0, w1, x, null), vecDot(.q5_0, w2, x, null), vecDot(.q5_0, w3, x, null) };
        },
        .q5_1 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                const mask: @Vector(16, u8) = @splat(0x0F);
                var acc: V4 = @splat(0.0);
                for (0..nb) |b| {
                    const xb = xq[b * 34 ..][0..34];
                    const dx: V4 = @splat(readF16(xb[0..2]));
                    const xptr: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0 = loadI8x16(xptr[0..16]);
                    const x1 = loadI8x16(xptr[16..32]);
                    const xsum_v: V4 = @splat(@floatFromInt(sum32I8(x0, x1)));
                    const woff = b * 24;
                    const ws = [4][]const u8{ w0, w1, w2, w3 };
                    var dw_arr: [4]f32 = undefined;
                    var mw_arr: [4]f32 = undefined;
                    var wl: [4]@Vector(16, i8) = undefined;
                    var wh: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |wi| {
                        const wb = ws[wi][woff..][0..24];
                        dw_arr[wi] = readF16(wb[0..2]);
                        mw_arr[wi] = readF16(wb[2..4]);
                        const qh = std.mem.readInt(u32, wb[4..8], .little);
                        const raw: @Vector(16, u8) = wb[8..24].*;
                        const hi = unpackQ5HiBits(qh);
                        wl[wi] = @as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0;
                        wh[wi] = @as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1;
                    }
                    const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], x0, x1);
                    const term = @mulAdd(V4, @as(V4, @floatFromInt(isums)), @as(V4, dw_arr), xsum_v * @as(V4, mw_arr));
                    acc = @mulAdd(V4, term, dx, acc);
                }
                return acc;
            }
            return .{ vecDot(.q5_1, w0, x, null), vecDot(.q5_1, w1, x, null), vecDot(.q5_1, w2, x, null), vecDot(.q5_1, w3, x, null) };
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
        .bf16 => {
            const b0 = std.mem.bytesAsSlice(u16, w0[0 .. k * 2]);
            const b1 = std.mem.bytesAsSlice(u16, w1[0 .. k * 2]);
            const b2 = std.mem.bytesAsSlice(u16, w2[0 .. k * 2]);
            const b3 = std.mem.bytesAsSlice(u16, w3[0 .. k * 2]);
            const sh: @Vector(VecLen, u5) = @splat(16);
            var v0: Vec = @splat(0.0);
            var v1: Vec = @splat(0.0);
            var v2: Vec = @splat(0.0);
            var v3: Vec = @splat(0.0);
            var i: usize = 0;
            while (i + VecLen <= k) : (i += VecLen) {
                const xv: Vec = x[i..][0..VecLen].*;
                const f0: Vec = @bitCast(@as(@Vector(VecLen, u32), @as(@Vector(VecLen, u16), b0[i..][0..VecLen].*)) << sh);
                const f1: Vec = @bitCast(@as(@Vector(VecLen, u32), @as(@Vector(VecLen, u16), b1[i..][0..VecLen].*)) << sh);
                const f2: Vec = @bitCast(@as(@Vector(VecLen, u32), @as(@Vector(VecLen, u16), b2[i..][0..VecLen].*)) << sh);
                const f3: Vec = @bitCast(@as(@Vector(VecLen, u32), @as(@Vector(VecLen, u16), b3[i..][0..VecLen].*)) << sh);
                v0 = @mulAdd(Vec, f0, xv, v0);
                v1 = @mulAdd(Vec, f1, xv, v1);
                v2 = @mulAdd(Vec, f2, xv, v2);
                v3 = @mulAdd(Vec, f3, xv, v3);
            }
            var s0 = @reduce(.Add, v0);
            var s1 = @reduce(.Add, v1);
            var s2 = @reduce(.Add, v2);
            var s3 = @reduce(.Add, v3);
            while (i < k) : (i += 1) {
                const xv = x[i];
                s0 += readBF16(w0[i * 2 ..][0..2]) * xv;
                s1 += readBF16(w1[i * 2 ..][0..2]) * xv;
                s2 += readBF16(w2[i * 2 ..][0..2]) * xv;
                s3 += readBF16(w3[i * 2 ..][0..2]) * xv;
            }
            return .{ s0, s1, s2, s3 };
        },
        .q4_k => {
            if (x_q8) |xq| {
                const nb = k / 256;
                const mask: @Vector(16, u8) = @splat(0x0F);
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                var acc: V4 = @splat(0.0);
                for (0..nb) |b| {
                    var ds: [4]f32 = undefined;
                    var dmins: [4]f32 = undefined;
                    inline for (0..4) |wi| {
                        const blk = ws[wi][b * 144 ..][0..144];
                        ds[wi] = readF16(blk[0..2]);
                        dmins[wi] = readF16(blk[2..4]);
                    }
                    var is: usize = 0;
                    var q_off: usize = 0;
                    var xb_idx: usize = b * 8;
                    for (0..4) |_| {
                        const xb0 = xq[xb_idx * 34 ..][0..34];
                        const dx0: V4 = @splat(readF16(xb0[0..2]));
                        const xq0: *const [32]i8 = @ptrCast(xb0[2..34]);
                        const x0_lo = loadI8x16(xq0[0..16]);
                        const x0_hi = loadI8x16(xq0[16..32]);
                        const xsum0: V4 = @splat(-@as(f32, @floatFromInt(sum32I8(x0_lo, x0_hi))));

                        const xb1 = xq[(xb_idx + 1) * 34 ..][0..34];
                        const dx1: V4 = @splat(readF16(xb1[0..2]));
                        const xq1: *const [32]i8 = @ptrCast(xb1[2..34]);
                        const x1_lo = loadI8x16(xq1[0..16]);
                        const x1_hi = loadI8x16(xq1[16..32]);
                        const xsum1: V4 = @splat(-@as(f32, @floatFromInt(sum32I8(x1_lo, x1_hi))));

                        var d1_arr: [4]f32 = undefined;
                        var m1_arr: [4]f32 = undefined;
                        var d2_arr: [4]f32 = undefined;
                        var m2_arr: [4]f32 = undefined;
                        var w_lo0: [4]@Vector(16, i8) = undefined;
                        var w_lo1: [4]@Vector(16, i8) = undefined;
                        var w_hi0: [4]@Vector(16, i8) = undefined;
                        var w_hi1: [4]@Vector(16, i8) = undefined;
                        inline for (0..4) |wi| {
                            const blk = ws[wi][b * 144 ..][0..144];
                            const scales = blk[4..16];
                            const sm0 = getScaleMinK4(is, scales);
                            const sm1 = getScaleMinK4(is + 1, scales);
                            d1_arr[wi] = ds[wi] * @as(f32, @floatFromInt(sm0.sc));
                            m1_arr[wi] = dmins[wi] * @as(f32, @floatFromInt(sm0.m));
                            d2_arr[wi] = ds[wi] * @as(f32, @floatFromInt(sm1.sc));
                            m2_arr[wi] = dmins[wi] * @as(f32, @floatFromInt(sm1.m));
                            const qs = blk[16..144];
                            const r0: @Vector(16, u8) = qs[q_off..][0..16].*;
                            const r1: @Vector(16, u8) = qs[q_off + 16 ..][0..16].*;
                            w_lo0[wi] = @bitCast(r0 & mask);
                            w_lo1[wi] = @bitCast(r1 & mask);
                            w_hi0[wi] = @bitCast(r0 >> @splat(4));
                            w_hi1[wi] = @bitCast(r1 >> @splat(4));
                        }
                        const isums0 = dot32I8x4(w_lo0[0], w_lo1[0], w_lo0[1], w_lo1[1], w_lo0[2], w_lo1[2], w_lo0[3], w_lo1[3], x0_lo, x0_hi);
                        const isums1 = dot32I8x4(w_hi0[0], w_hi1[0], w_hi0[1], w_hi1[1], w_hi0[2], w_hi1[2], w_hi0[3], w_hi1[3], x1_lo, x1_hi);
                        const t0 = @mulAdd(V4, @as(V4, @floatFromInt(isums0)), @as(V4, d1_arr), xsum0 * @as(V4, m1_arr));
                        const t1 = @mulAdd(V4, @as(V4, @floatFromInt(isums1)), @as(V4, d2_arr), xsum1 * @as(V4, m2_arr));
                        acc = @mulAdd(V4, t0, dx0, acc);
                        acc = @mulAdd(V4, t1, dx1, acc);
                        is += 2;
                        q_off += 32;
                        xb_idx += 2;
                    }
                }
                return acc;
            }
            return .{ vecDot(.q4_k, w0, x, null), vecDot(.q4_k, w1, x, null), vecDot(.q4_k, w2, x, null), vecDot(.q4_k, w3, x, null) };
        },
        .q5_k => {
            if (x_q8) |xq| {
                const nb = k / 256;
                const mask: @Vector(16, u8) = @splat(0x0F);
                const zero_u8: @Vector(16, u8) = @splat(0);
                const zero_i8: @Vector(16, i8) = @splat(0);
                const bit16: @Vector(16, i8) = @splat(16);
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                var acc: V4 = @splat(0.0);
                for (0..nb) |b| {
                    var ds: [4]f32 = undefined;
                    var dmins: [4]f32 = undefined;
                    var qh0s: [4]@Vector(16, u8) = undefined;
                    var qh1s: [4]@Vector(16, u8) = undefined;
                    inline for (0..4) |wi| {
                        const blk = ws[wi][b * 176 ..][0..176];
                        ds[wi] = readF16(blk[0..2]);
                        dmins[wi] = readF16(blk[2..4]);
                        qh0s[wi] = blk[16..32].*;
                        qh1s[wi] = blk[32..48].*;
                    }
                    var is: usize = 0;
                    var q_off: usize = 0;
                    var xb_idx: usize = b * 8;
                    var m1_bit: u8 = 1;
                    var m2_bit: u8 = 2;
                    for (0..4) |_| {
                        const xb0 = xq[xb_idx * 34 ..][0..34];
                        const dx0: V4 = @splat(readF16(xb0[0..2]));
                        const xq0: *const [32]i8 = @ptrCast(xb0[2..34]);
                        const x0_lo = loadI8x16(xq0[0..16]);
                        const x0_hi = loadI8x16(xq0[16..32]);
                        const xsum0: V4 = @splat(-@as(f32, @floatFromInt(sum32I8(x0_lo, x0_hi))));

                        const xb1 = xq[(xb_idx + 1) * 34 ..][0..34];
                        const dx1: V4 = @splat(readF16(xb1[0..2]));
                        const xq1: *const [32]i8 = @ptrCast(xb1[2..34]);
                        const x1_lo = loadI8x16(xq1[0..16]);
                        const x1_hi = loadI8x16(xq1[16..32]);
                        const xsum1: V4 = @splat(-@as(f32, @floatFromInt(sum32I8(x1_lo, x1_hi))));

                        const m1v: @Vector(16, u8) = @splat(m1_bit);
                        const m2v: @Vector(16, u8) = @splat(m2_bit);
                        var d1_arr: [4]f32 = undefined;
                        var m1_arr: [4]f32 = undefined;
                        var d2_arr: [4]f32 = undefined;
                        var m2_arr: [4]f32 = undefined;
                        var w_lo0: [4]@Vector(16, i8) = undefined;
                        var w_lo1: [4]@Vector(16, i8) = undefined;
                        var w_hi0: [4]@Vector(16, i8) = undefined;
                        var w_hi1: [4]@Vector(16, i8) = undefined;
                        inline for (0..4) |wi| {
                            const blk = ws[wi][b * 176 ..][0..176];
                            const scales = blk[4..16];
                            const sm0 = getScaleMinK4(is, scales);
                            const sm1 = getScaleMinK4(is + 1, scales);
                            d1_arr[wi] = ds[wi] * @as(f32, @floatFromInt(sm0.sc));
                            m1_arr[wi] = dmins[wi] * @as(f32, @floatFromInt(sm0.m));
                            d2_arr[wi] = ds[wi] * @as(f32, @floatFromInt(sm1.sc));
                            m2_arr[wi] = dmins[wi] * @as(f32, @floatFromInt(sm1.m));
                            const qs = blk[48..176];
                            const r0: @Vector(16, u8) = qs[q_off..][0..16].*;
                            const r1: @Vector(16, u8) = qs[q_off + 16 ..][0..16].*;
                            w_lo0[wi] = @as(@Vector(16, i8), @bitCast(r0 & mask)) + @select(i8, (qh0s[wi] & m1v) != zero_u8, bit16, zero_i8);
                            w_lo1[wi] = @as(@Vector(16, i8), @bitCast(r1 & mask)) + @select(i8, (qh1s[wi] & m1v) != zero_u8, bit16, zero_i8);
                            w_hi0[wi] = @as(@Vector(16, i8), @bitCast(r0 >> @splat(4))) + @select(i8, (qh0s[wi] & m2v) != zero_u8, bit16, zero_i8);
                            w_hi1[wi] = @as(@Vector(16, i8), @bitCast(r1 >> @splat(4))) + @select(i8, (qh1s[wi] & m2v) != zero_u8, bit16, zero_i8);
                        }
                        const isums0 = dot32I8x4(w_lo0[0], w_lo1[0], w_lo0[1], w_lo1[1], w_lo0[2], w_lo1[2], w_lo0[3], w_lo1[3], x0_lo, x0_hi);
                        const isums1 = dot32I8x4(w_hi0[0], w_hi1[0], w_hi0[1], w_hi1[1], w_hi0[2], w_hi1[2], w_hi0[3], w_hi1[3], x1_lo, x1_hi);
                        const t0 = @mulAdd(V4, @as(V4, @floatFromInt(isums0)), @as(V4, d1_arr), xsum0 * @as(V4, m1_arr));
                        const t1 = @mulAdd(V4, @as(V4, @floatFromInt(isums1)), @as(V4, d2_arr), xsum1 * @as(V4, m2_arr));
                        acc = @mulAdd(V4, t0, dx0, acc);
                        acc = @mulAdd(V4, t1, dx1, acc);
                        is += 2;
                        q_off += 32;
                        xb_idx += 2;
                        m1_bit <<= 2;
                        m2_bit <<= 2;
                    }
                }
                return acc;
            }
            return .{ vecDot(.q5_k, w0, x, null), vecDot(.q5_k, w1, x, null), vecDot(.q5_k, w2, x, null), vecDot(.q5_k, w3, x, null) };
        },
        .q6_k => {
            if (x_q8) |xq| {
                const nb = k / 256;
                const mask4: @Vector(16, u8) = @splat(0x0F);
                const mask2: @Vector(16, u8) = @splat(0x03);
                const thirty2: @Vector(16, i8) = @splat(32);
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                var acc: V4 = @splat(0.0);
                for (0..nb) |b| {
                    var ds: [4]f32 = undefined;
                    inline for (0..4) |wi| ds[wi] = readF16(ws[wi][b * 210 + 208 ..][0..2]);
                    const d_v: V4 = ds;
                    var ql_off: usize = 0;
                    var qh_off: usize = 0;
                    var sc_off: usize = 0;
                    var xb_base: usize = b * 8;
                    for (0..2) |_| {
                        var qa_rows: [4][4]@Vector(16, i8) = undefined;
                        var qb_rows: [4][4]@Vector(16, i8) = undefined;
                        inline for (0..4) |wi| {
                            const blk = ws[wi][b * 210 ..][0..210];
                            const ql = blk[0..128];
                            const qh = blk[128..192];
                            const ql0a: @Vector(16, u8) = ql[ql_off..][0..16].*;
                            const ql0b: @Vector(16, u8) = ql[ql_off + 16 ..][0..16].*;
                            const ql1a: @Vector(16, u8) = ql[ql_off + 32 ..][0..16].*;
                            const ql1b: @Vector(16, u8) = ql[ql_off + 48 ..][0..16].*;
                            const qha: @Vector(16, u8) = qh[qh_off..][0..16].*;
                            const qhb: @Vector(16, u8) = qh[qh_off + 16 ..][0..16].*;
                            qa_rows[wi] = .{
                                @as(@Vector(16, i8), @bitCast((ql0a & mask4) | ((qha & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql1a & mask4) | (((qha >> @splat(2)) & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql0a >> @splat(4)) | (((qha >> @splat(4)) & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql1a >> @splat(4)) | (((qha >> @splat(6)) & mask2) << @splat(4)))) - thirty2,
                            };
                            qb_rows[wi] = .{
                                @as(@Vector(16, i8), @bitCast((ql0b & mask4) | ((qhb & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql1b & mask4) | (((qhb >> @splat(2)) & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql0b >> @splat(4)) | (((qhb >> @splat(4)) & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql1b >> @splat(4)) | (((qhb >> @splat(6)) & mask2) << @splat(4)))) - thirty2,
                            };
                        }
                        var half_sum: V4 = @splat(0.0);
                        inline for (0..4) |g| {
                            const xb = xq[(xb_base + g) * 34 ..][0..34];
                            const dx_v: V4 = @splat(readF16(xb[0..2]));
                            const xq_ptr: *const [32]i8 = @ptrCast(xb[2..34]);
                            const x_lo = loadI8x16(xq_ptr[0..16]);
                            const x_hi = loadI8x16(xq_ptr[16..32]);
                            var sa_arr: [4]f32 = undefined;
                            var sb_arr: [4]f32 = undefined;
                            var da_arr: [4]f32 = undefined;
                            var db_arr: [4]f32 = undefined;
                            inline for (0..4) |wi| {
                                const sc = ws[wi][b * 210 + 192 ..][0..16];
                                sa_arr[wi] = @floatFromInt(@as(i8, @bitCast(sc[sc_off + g * 2])));
                                sb_arr[wi] = @floatFromInt(@as(i8, @bitCast(sc[sc_off + g * 2 + 1])));
                                da_arr[wi] = @floatFromInt(dot16I8(qa_rows[wi][g], x_lo));
                                db_arr[wi] = @floatFromInt(dot16I8(qb_rows[wi][g], x_hi));
                            }
                            const term = @mulAdd(V4, @as(V4, sa_arr), @as(V4, da_arr), @as(V4, sb_arr) * @as(V4, db_arr));
                            half_sum = @mulAdd(V4, dx_v, term, half_sum);
                        }
                        acc = @mulAdd(V4, d_v, half_sum, acc);
                        ql_off += 64;
                        qh_off += 32;
                        sc_off += 8;
                        xb_base += 4;
                    }
                }
                return acc;
            }
            return .{ vecDot(.q6_k, w0, x, null), vecDot(.q6_k, w1, x, null), vecDot(.q6_k, w2, x, null), vecDot(.q6_k, w3, x, null) };
        },
        else => return .{
            vecDot(qtype, w0, x, x_q8),
            vecDot(qtype, w1, x, x_q8),
            vecDot(qtype, w2, x, x_q8),
            vecDot(qtype, w3, x, x_q8),
        },
    }
}

/// Ultra-fast stride-direct 8-row `Q8_0 × Q8_0` GEMV kernel with hardware software prefetch!
/// Avoids constructing `[8][]const u8` fat-slice arrays on every 8 rows of the 51,865-row vocab head.
pub fn vecDot8Q8_0Stride(w_base: [*]const u8, row_bytes: usize, x_q8: []const u8, k: usize, prefetch_next: bool) [8]f32 {
    const V4 = @Vector(4, f32);
    const nb = k / 32;
    const p0 = w_base;
    const p1 = w_base + row_bytes;
    const p2 = w_base + row_bytes * 2;
    const p3 = w_base + row_bytes * 3;
    const p4 = w_base + row_bytes * 4;
    const p5 = w_base + row_bytes * 5;
    const p6 = w_base + row_bytes * 6;
    const p7 = w_base + row_bytes * 7;

    if (prefetch_next) {
        const next_base = w_base + row_bytes * 8;
        @prefetch(next_base, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 2, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 4, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 6, .{ .rw = .read, .locality = 1, .cache = .data });
    }

    var acc_lo: V4 = @splat(0.0);
    var acc_hi: V4 = @splat(0.0);
    for (0..nb) |b| {
        const off = b * 34;
        const xb = x_q8[off..][0..34];
        const dx: V4 = @splat(readF16(xb[0..2]));
        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
        const x0 = loadI8x16(xp[0..16]);
        const x1 = loadI8x16(xp[16..32]);

        {
            const wb0 = (p0 + off)[0..34];
            const wb1 = (p1 + off)[0..34];
            const wb2 = (p2 + off)[0..34];
            const wb3 = (p3 + off)[0..34];
            const dw: V4 = .{ readF16(wb0[0..2]), readF16(wb1[0..2]), readF16(wb2[0..2]), readF16(wb3[0..2]) };
            const q0: *const [32]i8 = @ptrCast(wb0[2..34]);
            const q1: *const [32]i8 = @ptrCast(wb1[2..34]);
            const q2: *const [32]i8 = @ptrCast(wb2[2..34]);
            const q3: *const [32]i8 = @ptrCast(wb3[2..34]);
            const isums = dot32I8x4(
                loadI8x16(q0[0..16]),
                loadI8x16(q0[16..32]),
                loadI8x16(q1[0..16]),
                loadI8x16(q1[16..32]),
                loadI8x16(q2[0..16]),
                loadI8x16(q2[16..32]),
                loadI8x16(q3[0..16]),
                loadI8x16(q3[16..32]),
                x0,
                x1,
            );
            acc_lo = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw * dx, acc_lo);
        }
        {
            const wb0 = (p4 + off)[0..34];
            const wb1 = (p5 + off)[0..34];
            const wb2 = (p6 + off)[0..34];
            const wb3 = (p7 + off)[0..34];
            const dw: V4 = .{ readF16(wb0[0..2]), readF16(wb1[0..2]), readF16(wb2[0..2]), readF16(wb3[0..2]) };
            const q0: *const [32]i8 = @ptrCast(wb0[2..34]);
            const q1: *const [32]i8 = @ptrCast(wb1[2..34]);
            const q2: *const [32]i8 = @ptrCast(wb2[2..34]);
            const q3: *const [32]i8 = @ptrCast(wb3[2..34]);
            const isums = dot32I8x4(
                loadI8x16(q0[0..16]),
                loadI8x16(q0[16..32]),
                loadI8x16(q1[0..16]),
                loadI8x16(q1[16..32]),
                loadI8x16(q2[0..16]),
                loadI8x16(q2[16..32]),
                loadI8x16(q3[0..16]),
                loadI8x16(q3[16..32]),
                x0,
                x1,
            );
            acc_hi = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw * dx, acc_hi);
        }
    }
    const lo: [4]f32 = acc_lo;
    const hi: [4]f32 = acc_hi;
    return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
}

/// Ultra-fast stride-direct 8-row `Q4_0 × Q8_0` GEMV kernel with hardware software prefetch!
pub fn vecDot8Q4_0Stride(w_base: [*]const u8, row_bytes: usize, x_q8: []const u8, k: usize, prefetch_next: bool) [8]f32 {
    const V4 = @Vector(4, f32);
    const nb = k / 32;
    const p = [8][*]const u8{
        w_base,
        w_base + row_bytes,
        w_base + row_bytes * 2,
        w_base + row_bytes * 3,
        w_base + row_bytes * 4,
        w_base + row_bytes * 5,
        w_base + row_bytes * 6,
        w_base + row_bytes * 7,
    };
    if (prefetch_next) {
        const next_base = w_base + row_bytes * 8;
        @prefetch(next_base, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 2, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 4, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 6, .{ .rw = .read, .locality = 1, .cache = .data });
    }
    var acc_lo: V4 = @splat(0.0);
    var acc_hi: V4 = @splat(0.0);
    for (0..nb) |b| {
        const xb = x_q8[b * 34 ..][0..34];
        const dx: V4 = @splat(readF16(xb[0..2]));
        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
        const x0 = loadI8x16(xp[0..16]);
        const x1 = loadI8x16(xp[16..32]);
        const woff = b * 18;
        inline for (.{ 0, 4 }, .{ &acc_lo, &acc_hi }) |base, acc_ptr| {
            const wb0 = (p[base + 0] + woff)[0..18];
            const wb1 = (p[base + 1] + woff)[0..18];
            const wb2 = (p[base + 2] + woff)[0..18];
            const wb3 = (p[base + 3] + woff)[0..18];
            const dw: V4 = .{ readF16(wb0[0..2]), readF16(wb1[0..2]), readF16(wb2[0..2]), readF16(wb3[0..2]) };
            const q0 = unpackQ4_0(wb0[2..18]);
            const q1 = unpackQ4_0(wb1[2..18]);
            const q2 = unpackQ4_0(wb2[2..18]);
            const q3 = unpackQ4_0(wb3[2..18]);
            const isums = dot32I8x4(q0.lo, q0.hi, q1.lo, q1.hi, q2.lo, q2.hi, q3.lo, q3.hi, x0, x1);
            acc_ptr.* = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw * dx, acc_ptr.*);
        }
    }
    const lo: [4]f32 = acc_lo;
    const hi: [4]f32 = acc_hi;
    return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
}

/// Ultra-fast stride-direct 8-row `Q5_0 × Q8_0` GEMV kernel with hardware software prefetch!
pub fn vecDot8Q5_0Stride(w_base: [*]const u8, row_bytes: usize, x_q8: []const u8, k: usize, prefetch_next: bool) [8]f32 {
    const V4 = @Vector(4, f32);
    const mask: @Vector(16, u8) = @splat(0x0F);
    const sixteen: @Vector(16, i8) = @splat(16);
    const nb = k / 32;
    const p = [8][*]const u8{
        w_base,
        w_base + row_bytes,
        w_base + row_bytes * 2,
        w_base + row_bytes * 3,
        w_base + row_bytes * 4,
        w_base + row_bytes * 5,
        w_base + row_bytes * 6,
        w_base + row_bytes * 7,
    };
    if (prefetch_next) {
        const next_base = w_base + row_bytes * 8;
        @prefetch(next_base, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 2, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 4, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 6, .{ .rw = .read, .locality = 1, .cache = .data });
    }
    var acc_lo: V4 = @splat(0.0);
    var acc_hi: V4 = @splat(0.0);
    for (0..nb) |b| {
        const xb = x_q8[b * 34 ..][0..34];
        const dx: V4 = @splat(readF16(xb[0..2]));
        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
        const x0 = loadI8x16(xp[0..16]);
        const x1 = loadI8x16(xp[16..32]);
        const woff = b * 22;
        inline for (.{ 0, 4 }, .{ &acc_lo, &acc_hi }) |base, acc_ptr| {
            var dw_arr: [4]f32 = undefined;
            var wl: [4]@Vector(16, i8) = undefined;
            var wh: [4]@Vector(16, i8) = undefined;
            inline for (0..4) |wi| {
                const wb = (p[base + wi] + woff)[0..22];
                dw_arr[wi] = readF16(wb[0..2]);
                const qh = std.mem.readInt(u32, wb[2..6], .little);
                const raw: @Vector(16, u8) = wb[6..22].*;
                const hi = unpackQ5HiBits(qh);
                wl[wi] = (@as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0) - sixteen;
                wh[wi] = (@as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1) - sixteen;
            }
            const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], x0, x1);
            acc_ptr.* = @mulAdd(V4, @as(V4, @floatFromInt(isums)), @as(V4, dw_arr) * dx, acc_ptr.*);
        }
    }
    const lo: [4]f32 = acc_lo;
    const hi: [4]f32 = acc_hi;
    return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
}

/// Ultra-fast stride-direct 8-row `F16` GEMV kernel with hardware software prefetch!
pub fn vecDot8F16Stride(w_base: [*]const u8, row_bytes: usize, x: []const f32, prefetch_next: bool) [8]f32 {
    const k = x.len;
    const p = [8][*]align(1) const f16{
        @ptrCast(w_base),
        @ptrCast(w_base + row_bytes),
        @ptrCast(w_base + row_bytes * 2),
        @ptrCast(w_base + row_bytes * 3),
        @ptrCast(w_base + row_bytes * 4),
        @ptrCast(w_base + row_bytes * 5),
        @ptrCast(w_base + row_bytes * 6),
        @ptrCast(w_base + row_bytes * 7),
    };
    if (prefetch_next) {
        const next_base = w_base + row_bytes * 8;
        @prefetch(next_base, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 2, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 4, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 6, .{ .rw = .read, .locality = 1, .cache = .data });
    }
    var vs: [8]Vec = @splat(@as(Vec, @splat(0.0)));
    var i: usize = 0;
    while (i + VecLen <= k) : (i += VecLen) {
        const xv: Vec = x[i..][0..VecLen].*;
        inline for (0..8) |wi| {
            const hv: @Vector(VecLen, f16) = p[wi][i..][0..VecLen].*;
            vs[wi] = @mulAdd(Vec, @as(Vec, @floatCast(hv)), xv, vs[wi]);
        }
    }
    var out: [8]f32 = undefined;
    inline for (0..8) |wi| out[wi] = @reduce(.Add, vs[wi]);
    while (i < k) : (i += 1) {
        const xv = x[i];
        inline for (0..8) |wi| out[wi] += @as(f32, @floatCast(p[wi][i])) * xv;
    }
    return out;
}

/// Ultra-fast stride-direct 8-row `BF16` GEMV kernel with hardware software prefetch!
pub fn vecDot8BF16Stride(w_base: [*]const u8, row_bytes: usize, x: []const f32, prefetch_next: bool) [8]f32 {
    const k = x.len;
    const p = [8][*]align(1) const u16{
        @ptrCast(w_base),
        @ptrCast(w_base + row_bytes),
        @ptrCast(w_base + row_bytes * 2),
        @ptrCast(w_base + row_bytes * 3),
        @ptrCast(w_base + row_bytes * 4),
        @ptrCast(w_base + row_bytes * 5),
        @ptrCast(w_base + row_bytes * 6),
        @ptrCast(w_base + row_bytes * 7),
    };
    if (prefetch_next) {
        const next_base = w_base + row_bytes * 8;
        @prefetch(next_base, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 2, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 4, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 6, .{ .rw = .read, .locality = 1, .cache = .data });
    }
    const sh: @Vector(VecLen, u5) = @splat(16);
    var vs: [8]Vec = @splat(@as(Vec, @splat(0.0)));
    var i: usize = 0;
    while (i + VecLen <= k) : (i += VecLen) {
        const xv: Vec = x[i..][0..VecLen].*;
        inline for (0..8) |wi| {
            const uv: @Vector(VecLen, u16) = p[wi][i..][0..VecLen].*;
            const fw: Vec = @bitCast(@as(@Vector(VecLen, u32), uv) << sh);
            vs[wi] = @mulAdd(Vec, fw, xv, vs[wi]);
        }
    }
    var out: [8]f32 = undefined;
    inline for (0..8) |wi| out[wi] = @reduce(.Add, vs[wi]);
    while (i < k) : (i += 1) {
        const xv = x[i];
        inline for (0..8) |wi| {
            const fw: f32 = @bitCast(@as(u32, p[wi][i]) << 16);
            out[wi] += fw * xv;
        }
    }
    return out;
}

/// Ultra-fast stride-direct 8-row `Q4_1 × Q8_0` GEMV kernel with hardware software prefetch!
pub fn vecDot8Q4_1Stride(w_base: [*]const u8, row_bytes: usize, x_q8: []const u8, k: usize, prefetch_next: bool) [8]f32 {
    const V4 = @Vector(4, f32);
    const mask: @Vector(16, u8) = @splat(0x0F);
    const nb = k / 32;
    const p = [8][*]const u8{
        w_base,
        w_base + row_bytes,
        w_base + row_bytes * 2,
        w_base + row_bytes * 3,
        w_base + row_bytes * 4,
        w_base + row_bytes * 5,
        w_base + row_bytes * 6,
        w_base + row_bytes * 7,
    };
    if (prefetch_next) {
        const next_base = w_base + row_bytes * 8;
        @prefetch(next_base, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 2, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 4, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 6, .{ .rw = .read, .locality = 1, .cache = .data });
    }
    var acc_lo: V4 = @splat(0.0);
    var acc_hi: V4 = @splat(0.0);
    for (0..nb) |b| {
        const xb = x_q8[b * 34 ..][0..34];
        const dx: V4 = @splat(readF16(xb[0..2]));
        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
        const x0 = loadI8x16(xp[0..16]);
        const x1 = loadI8x16(xp[16..32]);
        const xsum_v: V4 = @splat(@floatFromInt(sum32I8(x0, x1)));
        const woff = b * 20;
        inline for (.{ 0, 4 }, .{ &acc_lo, &acc_hi }) |base, acc_ptr| {
            var dw_arr: [4]f32 = undefined;
            var mw_arr: [4]f32 = undefined;
            var wl: [4]@Vector(16, i8) = undefined;
            var wh: [4]@Vector(16, i8) = undefined;
            inline for (0..4) |wi| {
                const wb = (p[base + wi] + woff)[0..20];
                dw_arr[wi] = readF16(wb[0..2]);
                mw_arr[wi] = readF16(wb[2..4]);
                const raw: @Vector(16, u8) = wb[4..20].*;
                wl[wi] = @bitCast(raw & mask);
                wh[wi] = @bitCast(raw >> @splat(4));
            }
            const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], x0, x1);
            const term = @mulAdd(V4, @as(V4, @floatFromInt(isums)), @as(V4, dw_arr), xsum_v * @as(V4, mw_arr));
            acc_ptr.* = @mulAdd(V4, term, dx, acc_ptr.*);
        }
    }
    const lo: [4]f32 = acc_lo;
    const hi: [4]f32 = acc_hi;
    return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
}

/// Ultra-fast stride-direct 8-row `Q5_1 × Q8_0` GEMV kernel with hardware software prefetch!
pub fn vecDot8Q5_1Stride(w_base: [*]const u8, row_bytes: usize, x_q8: []const u8, k: usize, prefetch_next: bool) [8]f32 {
    const V4 = @Vector(4, f32);
    const mask: @Vector(16, u8) = @splat(0x0F);
    const nb = k / 32;
    const p = [8][*]const u8{
        w_base,
        w_base + row_bytes,
        w_base + row_bytes * 2,
        w_base + row_bytes * 3,
        w_base + row_bytes * 4,
        w_base + row_bytes * 5,
        w_base + row_bytes * 6,
        w_base + row_bytes * 7,
    };
    if (prefetch_next) {
        const next_base = w_base + row_bytes * 8;
        @prefetch(next_base, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 2, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 4, .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(next_base + row_bytes * 6, .{ .rw = .read, .locality = 1, .cache = .data });
    }
    var acc_lo: V4 = @splat(0.0);
    var acc_hi: V4 = @splat(0.0);
    for (0..nb) |b| {
        const xb = x_q8[b * 34 ..][0..34];
        const dx: V4 = @splat(readF16(xb[0..2]));
        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
        const x0 = loadI8x16(xp[0..16]);
        const x1 = loadI8x16(xp[16..32]);
        const xsum_v: V4 = @splat(@floatFromInt(sum32I8(x0, x1)));
        const woff = b * 24;
        inline for (.{ 0, 4 }, .{ &acc_lo, &acc_hi }) |base, acc_ptr| {
            var dw_arr: [4]f32 = undefined;
            var mw_arr: [4]f32 = undefined;
            var wl: [4]@Vector(16, i8) = undefined;
            var wh: [4]@Vector(16, i8) = undefined;
            inline for (0..4) |wi| {
                const wb = (p[base + wi] + woff)[0..24];
                dw_arr[wi] = readF16(wb[0..2]);
                mw_arr[wi] = readF16(wb[2..4]);
                const qh = std.mem.readInt(u32, wb[4..8], .little);
                const raw: @Vector(16, u8) = wb[8..24].*;
                const hi = unpackQ5HiBits(qh);
                wl[wi] = @as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0;
                wh[wi] = @as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1;
            }
            const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], x0, x1);
            const term = @mulAdd(V4, @as(V4, @floatFromInt(isums)), @as(V4, dw_arr), xsum_v * @as(V4, mw_arr));
            acc_ptr.* = @mulAdd(V4, term, dx, acc_ptr.*);
        }
    }
    const lo: [4]f32 = acc_lo;
    const hi: [4]f32 = acc_hi;
    return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
}

/// 8-row unrolled SIMD GEMV dot product (`[8]f32`): shares ONE activation vector across 8 weight
/// rows in registers simultaneously (ideal for `M=1` autoregressive decoding & the 51,865-row vocab head!).
pub fn vecDot8(
    qtype: QuantType,
    ws: [8][]const u8,
    x: []const f32,
    x_q8: ?[]const u8,
) [8]f32 {
    @setEvalBranchQuota(10_000);
    const k = x.len;
    const V4 = @Vector(4, f32);
    switch (qtype) {
        .q8_0 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                var acc_lo: V4 = @splat(0.0);
                var acc_hi: V4 = @splat(0.0);
                for (0..nb) |b| {
                    const off = b * 34;
                    const xb = xq[off..][0..34];
                    const dx: V4 = @splat(readF16(xb[0..2]));
                    const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0 = loadI8x16(xp[0..16]);
                    const x1 = loadI8x16(xp[16..32]);

                    inline for (.{ 0, 4 }, .{ &acc_lo, &acc_hi }) |base, acc_ptr| {
                        const wb0 = ws[base + 0][off..][0..34];
                        const wb1 = ws[base + 1][off..][0..34];
                        const wb2 = ws[base + 2][off..][0..34];
                        const wb3 = ws[base + 3][off..][0..34];
                        const dw: V4 = .{ readF16(wb0[0..2]), readF16(wb1[0..2]), readF16(wb2[0..2]), readF16(wb3[0..2]) };
                        const p0: *const [32]i8 = @ptrCast(wb0[2..34]);
                        const p1: *const [32]i8 = @ptrCast(wb1[2..34]);
                        const p2: *const [32]i8 = @ptrCast(wb2[2..34]);
                        const p3: *const [32]i8 = @ptrCast(wb3[2..34]);
                        const isums = dot32I8x4(
                            loadI8x16(p0[0..16]),
                            loadI8x16(p0[16..32]),
                            loadI8x16(p1[0..16]),
                            loadI8x16(p1[16..32]),
                            loadI8x16(p2[0..16]),
                            loadI8x16(p2[16..32]),
                            loadI8x16(p3[0..16]),
                            loadI8x16(p3[16..32]),
                            x0,
                            x1,
                        );
                        acc_ptr.* = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw * dx, acc_ptr.*);
                    }
                }
                const lo: [4]f32 = acc_lo;
                const hi: [4]f32 = acc_hi;
                return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
            }
        },
        .q4_0 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                var acc_lo: V4 = @splat(0.0);
                var acc_hi: V4 = @splat(0.0);
                for (0..nb) |b| {
                    const xb = xq[b * 34 ..][0..34];
                    const dx: V4 = @splat(readF16(xb[0..2]));
                    const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0 = loadI8x16(xp[0..16]);
                    const x1 = loadI8x16(xp[16..32]);
                    const woff = b * 18;
                    inline for (.{ 0, 4 }, .{ &acc_lo, &acc_hi }) |base, acc_ptr| {
                        const wb0 = ws[base + 0][woff..][0..18];
                        const wb1 = ws[base + 1][woff..][0..18];
                        const wb2 = ws[base + 2][woff..][0..18];
                        const wb3 = ws[base + 3][woff..][0..18];
                        const dw: V4 = .{ readF16(wb0[0..2]), readF16(wb1[0..2]), readF16(wb2[0..2]), readF16(wb3[0..2]) };
                        const q0 = unpackQ4_0(wb0[2..18]);
                        const q1 = unpackQ4_0(wb1[2..18]);
                        const q2 = unpackQ4_0(wb2[2..18]);
                        const q3 = unpackQ4_0(wb3[2..18]);
                        const isums = dot32I8x4(q0.lo, q0.hi, q1.lo, q1.hi, q2.lo, q2.hi, q3.lo, q3.hi, x0, x1);
                        acc_ptr.* = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw * dx, acc_ptr.*);
                    }
                }
                const lo: [4]f32 = acc_lo;
                const hi: [4]f32 = acc_hi;
                return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
            }
        },
        .q4_1 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                const mask: @Vector(16, u8) = @splat(0x0F);
                var acc_lo: V4 = @splat(0.0);
                var acc_hi: V4 = @splat(0.0);
                for (0..nb) |b| {
                    const xb = xq[b * 34 ..][0..34];
                    const dx: V4 = @splat(readF16(xb[0..2]));
                    const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0 = loadI8x16(xp[0..16]);
                    const x1 = loadI8x16(xp[16..32]);
                    const xsum_v: V4 = @splat(@floatFromInt(sum32I8(x0, x1)));
                    const woff = b * 20;
                    inline for (.{ 0, 4 }, .{ &acc_lo, &acc_hi }) |base, acc_ptr| {
                        var dw_arr: [4]f32 = undefined;
                        var mw_arr: [4]f32 = undefined;
                        var wl: [4]@Vector(16, i8) = undefined;
                        var wh: [4]@Vector(16, i8) = undefined;
                        inline for (0..4) |wi| {
                            const wb = ws[base + wi][woff..][0..20];
                            dw_arr[wi] = readF16(wb[0..2]);
                            mw_arr[wi] = readF16(wb[2..4]);
                            const raw: @Vector(16, u8) = wb[4..20].*;
                            wl[wi] = @bitCast(raw & mask);
                            wh[wi] = @bitCast(raw >> @splat(4));
                        }
                        const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], x0, x1);
                        const term = @mulAdd(V4, @as(V4, @floatFromInt(isums)), @as(V4, dw_arr), xsum_v * @as(V4, mw_arr));
                        acc_ptr.* = @mulAdd(V4, term, dx, acc_ptr.*);
                    }
                }
                const lo: [4]f32 = acc_lo;
                const hi: [4]f32 = acc_hi;
                return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
            }
        },
        .q5_0 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                const mask: @Vector(16, u8) = @splat(0x0F);
                const sixteen: @Vector(16, i8) = @splat(16);
                var acc_lo: V4 = @splat(0.0);
                var acc_hi: V4 = @splat(0.0);
                for (0..nb) |b| {
                    const xb = xq[b * 34 ..][0..34];
                    const dx: V4 = @splat(readF16(xb[0..2]));
                    const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0 = loadI8x16(xp[0..16]);
                    const x1 = loadI8x16(xp[16..32]);
                    const woff = b * 22;
                    inline for (.{ 0, 4 }, .{ &acc_lo, &acc_hi }) |base, acc_ptr| {
                        var dw_arr: [4]f32 = undefined;
                        var wl: [4]@Vector(16, i8) = undefined;
                        var wh: [4]@Vector(16, i8) = undefined;
                        inline for (0..4) |wi| {
                            const wb = ws[base + wi][woff..][0..22];
                            dw_arr[wi] = readF16(wb[0..2]);
                            const qh = std.mem.readInt(u32, wb[2..6], .little);
                            const raw: @Vector(16, u8) = wb[6..22].*;
                            const hi = unpackQ5HiBits(qh);
                            wl[wi] = (@as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0) - sixteen;
                            wh[wi] = (@as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1) - sixteen;
                        }
                        const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], x0, x1);
                        acc_ptr.* = @mulAdd(V4, @as(V4, @floatFromInt(isums)), @as(V4, dw_arr) * dx, acc_ptr.*);
                    }
                }
                const lo: [4]f32 = acc_lo;
                const hi: [4]f32 = acc_hi;
                return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
            }
        },
        .q5_1 => {
            if (x_q8) |xq| {
                const nb = k / 32;
                const mask: @Vector(16, u8) = @splat(0x0F);
                var acc_lo: V4 = @splat(0.0);
                var acc_hi: V4 = @splat(0.0);
                for (0..nb) |b| {
                    const xb = xq[b * 34 ..][0..34];
                    const dx: V4 = @splat(readF16(xb[0..2]));
                    const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                    const x0 = loadI8x16(xp[0..16]);
                    const x1 = loadI8x16(xp[16..32]);
                    const xsum_v: V4 = @splat(@floatFromInt(sum32I8(x0, x1)));
                    const woff = b * 24;
                    inline for (.{ 0, 4 }, .{ &acc_lo, &acc_hi }) |base, acc_ptr| {
                        var dw_arr: [4]f32 = undefined;
                        var mw_arr: [4]f32 = undefined;
                        var wl: [4]@Vector(16, i8) = undefined;
                        var wh: [4]@Vector(16, i8) = undefined;
                        inline for (0..4) |wi| {
                            const wb = ws[base + wi][woff..][0..24];
                            dw_arr[wi] = readF16(wb[0..2]);
                            mw_arr[wi] = readF16(wb[2..4]);
                            const qh = std.mem.readInt(u32, wb[4..8], .little);
                            const raw: @Vector(16, u8) = wb[8..24].*;
                            const hi = unpackQ5HiBits(qh);
                            wl[wi] = @as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0;
                            wh[wi] = @as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1;
                        }
                        const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], x0, x1);
                        const term = @mulAdd(V4, @as(V4, @floatFromInt(isums)), @as(V4, dw_arr), xsum_v * @as(V4, mw_arr));
                        acc_ptr.* = @mulAdd(V4, term, dx, acc_ptr.*);
                    }
                }
                const lo: [4]f32 = acc_lo;
                const hi: [4]f32 = acc_hi;
                return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
            }
        },
        .f16 => {
            var hs: [8][]align(1) const f16 = undefined;
            inline for (0..8) |wi| hs[wi] = std.mem.bytesAsSlice(f16, ws[wi][0 .. k * 2]);
            var vs: [8]Vec = @splat(@as(Vec, @splat(0.0)));
            var i: usize = 0;
            while (i + VecLen <= k) : (i += VecLen) {
                const xv: Vec = x[i..][0..VecLen].*;
                inline for (0..8) |wi| {
                    vs[wi] = @mulAdd(Vec, @as(Vec, @floatCast(@as(@Vector(VecLen, f16), hs[wi][i..][0..VecLen].*))), xv, vs[wi]);
                }
            }
            var out: [8]f32 = undefined;
            inline for (0..8) |wi| out[wi] = @reduce(.Add, vs[wi]);
            while (i < k) : (i += 1) {
                const xv = x[i];
                inline for (0..8) |wi| out[wi] += @as(f32, @floatCast(hs[wi][i])) * xv;
            }
            return out;
        },
        .bf16 => {
            var us: [8][]align(1) const u16 = undefined;
            inline for (0..8) |wi| us[wi] = std.mem.bytesAsSlice(u16, ws[wi][0 .. k * 2]);
            const sh: @Vector(VecLen, u5) = @splat(16);
            var vs: [8]Vec = @splat(@as(Vec, @splat(0.0)));
            var i: usize = 0;
            while (i + VecLen <= k) : (i += VecLen) {
                const xv: Vec = x[i..][0..VecLen].*;
                inline for (0..8) |wi| {
                    const fw: Vec = @bitCast(@as(@Vector(VecLen, u32), @as(@Vector(VecLen, u16), us[wi][i..][0..VecLen].*)) << sh);
                    vs[wi] = @mulAdd(Vec, fw, xv, vs[wi]);
                }
            }
            var out: [8]f32 = undefined;
            inline for (0..8) |wi| out[wi] = @reduce(.Add, vs[wi]);
            while (i < k) : (i += 1) {
                const xv = x[i];
                inline for (0..8) |wi| out[wi] += readBF16(ws[wi][i * 2 ..][0..2]) * xv;
            }
            return out;
        },
        else => {},
    }
    const lo = vecDot4(qtype, ws[0], ws[1], ws[2], ws[3], x, x_q8);
    const hi = vecDot4(qtype, ws[4], ws[5], ws[6], ws[7], x, x_q8);
    return .{ lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] };
}

/// Cache-optimal **4×4 Quantized GEMM microkernel** (ARM64 `SDOT` accelerated!): loads 4 weight
/// rows ONCE into 128-bit NEON registers and multiplies against 4 activation rows simultaneously
/// (`out[m_idx][n_idx]`), cutting BOTH weight AND activation memory bandwidth by 4x on Whisper's encoder!
pub fn matMul4x4(
    qtype: QuantType,
    w0: []const u8,
    w1: []const u8,
    w2: []const u8,
    w3: []const u8,
    x0: []const f32,
    x1: []const f32,
    x2: []const f32,
    x3: []const f32,
    xq0: ?[]const u8,
    xq1: ?[]const u8,
    xq2: ?[]const u8,
    xq3: ?[]const u8,
) [4][4]f32 {
    @setEvalBranchQuota(10_000);
    const k = x0.len;
    const V4 = @Vector(4, f32);
    switch (qtype) {
        .q8_0 => {
            if (xq0 != null and xq1 != null and xq2 != null and xq3 != null) {
                const xqs = [4][]const u8{ xq0.?, xq1.?, xq2.?, xq3.? };
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                const nb = k / 32;
                var acc: [4]V4 = @splat(@splat(0.0));
                for (0..nb) |b| {
                    const off = b * 34;
                    var dx: [4]V4 = undefined;
                    var xv0: [4]@Vector(16, i8) = undefined;
                    var xv1: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |mi| {
                        const xb = xqs[mi][off..][0..34];
                        dx[mi] = @splat(readF16(xb[0..2]));
                        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                        xv0[mi] = loadI8x16(xp[0..16]);
                        xv1[mi] = loadI8x16(xp[16..32]);
                    }
                    var dw_arr: [4]f32 = undefined;
                    var wl: [4]@Vector(16, i8) = undefined;
                    var wh: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |ni| {
                        const wb = ws[ni][off..][0..34];
                        dw_arr[ni] = readF16(wb[0..2]);
                        const wp: *const [32]i8 = @ptrCast(wb[2..34]);
                        wl[ni] = loadI8x16(wp[0..16]);
                        wh[ni] = loadI8x16(wp[16..32]);
                    }
                    const dw_v: V4 = dw_arr;
                    inline for (0..4) |mi| {
                        const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], xv0[mi], xv1[mi]);
                        acc[mi] = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw_v * dx[mi], acc[mi]);
                    }
                }
                return .{ acc[0], acc[1], acc[2], acc[3] };
            }
        },
        .f16 => {
            const hs = [4][]align(1) const f16{
                std.mem.bytesAsSlice(f16, w0[0 .. k * 2]),
                std.mem.bytesAsSlice(f16, w1[0 .. k * 2]),
                std.mem.bytesAsSlice(f16, w2[0 .. k * 2]),
                std.mem.bytesAsSlice(f16, w3[0 .. k * 2]),
            };
            const xs = [4][]const f32{ x0, x1, x2, x3 };
            var v: [4][4]Vec = @splat(@splat(@as(Vec, @splat(0.0))));
            var i: usize = 0;
            while (i + VecLen <= k) : (i += VecLen) {
                var xv: [4]Vec = undefined;
                inline for (0..4) |mi| xv[mi] = xs[mi][i..][0..VecLen].*;
                inline for (0..4) |ni| {
                    const wv: Vec = @floatCast(@as(@Vector(VecLen, f16), hs[ni][i..][0..VecLen].*));
                    inline for (0..4) |mi| {
                        v[mi][ni] = @mulAdd(Vec, wv, xv[mi], v[mi][ni]);
                    }
                }
            }
            var out: [4][4]f32 = undefined;
            inline for (0..4) |mi| {
                inline for (0..4) |ni| out[mi][ni] = @reduce(.Add, v[mi][ni]);
            }
            while (i < k) : (i += 1) {
                inline for (0..4) |ni| {
                    const wf: f32 = @floatCast(hs[ni][i]);
                    inline for (0..4) |mi| out[mi][ni] += wf * xs[mi][i];
                }
            }
            return out;
        },
        .bf16 => {
            const us = [4][]align(1) const u16{
                std.mem.bytesAsSlice(u16, w0[0 .. k * 2]),
                std.mem.bytesAsSlice(u16, w1[0 .. k * 2]),
                std.mem.bytesAsSlice(u16, w2[0 .. k * 2]),
                std.mem.bytesAsSlice(u16, w3[0 .. k * 2]),
            };
            const xs = [4][]const f32{ x0, x1, x2, x3 };
            const sh: @Vector(VecLen, u5) = @splat(16);
            var v: [4][4]Vec = @splat(@splat(@as(Vec, @splat(0.0))));
            var i: usize = 0;
            while (i + VecLen <= k) : (i += VecLen) {
                var xv: [4]Vec = undefined;
                inline for (0..4) |mi| xv[mi] = xs[mi][i..][0..VecLen].*;
                inline for (0..4) |ni| {
                    const wv: Vec = @bitCast(@as(@Vector(VecLen, u32), @as(@Vector(VecLen, u16), us[ni][i..][0..VecLen].*)) << sh);
                    inline for (0..4) |mi| {
                        v[mi][ni] = @mulAdd(Vec, wv, xv[mi], v[mi][ni]);
                    }
                }
            }
            var out: [4][4]f32 = undefined;
            inline for (0..4) |mi| {
                inline for (0..4) |ni| out[mi][ni] = @reduce(.Add, v[mi][ni]);
            }
            const ws = [4][]const u8{ w0, w1, w2, w3 };
            while (i < k) : (i += 1) {
                inline for (0..4) |ni| {
                    const wf = readBF16(ws[ni][i * 2 ..][0..2]);
                    inline for (0..4) |mi| out[mi][ni] += wf * xs[mi][i];
                }
            }
            return out;
        },
        .q4_k => {
            if (xq0 != null and xq1 != null and xq2 != null and xq3 != null) {
                const xqs = [4][]const u8{ xq0.?, xq1.?, xq2.?, xq3.? };
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                const mask: @Vector(16, u8) = @splat(0x0F);
                const nb = k / 256;
                var acc: [4]V4 = @splat(@splat(0.0));
                for (0..nb) |b| {
                    var ds: [4]f32 = undefined;
                    var dmins: [4]f32 = undefined;
                    inline for (0..4) |ni| {
                        const blk = ws[ni][b * 144 ..][0..144];
                        ds[ni] = readF16(blk[0..2]);
                        dmins[ni] = readF16(blk[2..4]);
                    }
                    var is: usize = 0;
                    var q_off: usize = 0;
                    var xb_idx: usize = b * 8;
                    for (0..4) |_| {
                        var d1_arr: [4]f32 = undefined;
                        var m1_arr: [4]f32 = undefined;
                        var d2_arr: [4]f32 = undefined;
                        var m2_arr: [4]f32 = undefined;
                        var w_lo0: [4]@Vector(16, i8) = undefined;
                        var w_lo1: [4]@Vector(16, i8) = undefined;
                        var w_hi0: [4]@Vector(16, i8) = undefined;
                        var w_hi1: [4]@Vector(16, i8) = undefined;
                        inline for (0..4) |ni| {
                            const blk = ws[ni][b * 144 ..][0..144];
                            const scales = blk[4..16];
                            const sm0 = getScaleMinK4(is, scales);
                            const sm1 = getScaleMinK4(is + 1, scales);
                            d1_arr[ni] = ds[ni] * @as(f32, @floatFromInt(sm0.sc));
                            m1_arr[ni] = dmins[ni] * @as(f32, @floatFromInt(sm0.m));
                            d2_arr[ni] = ds[ni] * @as(f32, @floatFromInt(sm1.sc));
                            m2_arr[ni] = dmins[ni] * @as(f32, @floatFromInt(sm1.m));
                            const qs = blk[16..144];
                            const r0: @Vector(16, u8) = qs[q_off..][0..16].*;
                            const r1: @Vector(16, u8) = qs[q_off + 16 ..][0..16].*;
                            w_lo0[ni] = @bitCast(r0 & mask);
                            w_lo1[ni] = @bitCast(r1 & mask);
                            w_hi0[ni] = @bitCast(r0 >> @splat(4));
                            w_hi1[ni] = @bitCast(r1 >> @splat(4));
                        }
                        const d1_v: V4 = d1_arr;
                        const m1_v: V4 = m1_arr;
                        const d2_v: V4 = d2_arr;
                        const m2_v: V4 = m2_arr;
                        inline for (0..4) |mi| {
                            const xb0 = xqs[mi][xb_idx * 34 ..][0..34];
                            const dx0: V4 = @splat(readF16(xb0[0..2]));
                            const xq0_p: *const [32]i8 = @ptrCast(xb0[2..34]);
                            const x0_lo = loadI8x16(xq0_p[0..16]);
                            const x0_hi = loadI8x16(xq0_p[16..32]);
                            const xsum0: V4 = @splat(-@as(f32, @floatFromInt(sum32I8(x0_lo, x0_hi))));

                            const xb1 = xqs[mi][(xb_idx + 1) * 34 ..][0..34];
                            const dx1: V4 = @splat(readF16(xb1[0..2]));
                            const xq1_p: *const [32]i8 = @ptrCast(xb1[2..34]);
                            const x1_lo = loadI8x16(xq1_p[0..16]);
                            const x1_hi = loadI8x16(xq1_p[16..32]);
                            const xsum1: V4 = @splat(-@as(f32, @floatFromInt(sum32I8(x1_lo, x1_hi))));

                            const isums0 = dot32I8x4(w_lo0[0], w_lo1[0], w_lo0[1], w_lo1[1], w_lo0[2], w_lo1[2], w_lo0[3], w_lo1[3], x0_lo, x0_hi);
                            const isums1 = dot32I8x4(w_hi0[0], w_hi1[0], w_hi0[1], w_hi1[1], w_hi0[2], w_hi1[2], w_hi0[3], w_hi1[3], x1_lo, x1_hi);
                            const t0 = @mulAdd(V4, @as(V4, @floatFromInt(isums0)), d1_v, xsum0 * m1_v);
                            const t1 = @mulAdd(V4, @as(V4, @floatFromInt(isums1)), d2_v, xsum1 * m2_v);
                            acc[mi] = @mulAdd(V4, t0, dx0, acc[mi]);
                            acc[mi] = @mulAdd(V4, t1, dx1, acc[mi]);
                        }
                        is += 2;
                        q_off += 32;
                        xb_idx += 2;
                    }
                }
                return .{ acc[0], acc[1], acc[2], acc[3] };
            }
        },
        .q5_k => {
            if (xq0 != null and xq1 != null and xq2 != null and xq3 != null) {
                const xqs = [4][]const u8{ xq0.?, xq1.?, xq2.?, xq3.? };
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                const mask: @Vector(16, u8) = @splat(0x0F);
                const zero_u8: @Vector(16, u8) = @splat(0);
                const zero_i8: @Vector(16, i8) = @splat(0);
                const bit16: @Vector(16, i8) = @splat(16);
                const nb = k / 256;
                var acc: [4]V4 = @splat(@splat(0.0));
                for (0..nb) |b| {
                    var ds: [4]f32 = undefined;
                    var dmins: [4]f32 = undefined;
                    var qh0s: [4]@Vector(16, u8) = undefined;
                    var qh1s: [4]@Vector(16, u8) = undefined;
                    inline for (0..4) |ni| {
                        const blk = ws[ni][b * 176 ..][0..176];
                        ds[ni] = readF16(blk[0..2]);
                        dmins[ni] = readF16(blk[2..4]);
                        qh0s[ni] = blk[16..32].*;
                        qh1s[ni] = blk[32..48].*;
                    }
                    var is: usize = 0;
                    var q_off: usize = 0;
                    var xb_idx: usize = b * 8;
                    var m1_bit: u8 = 1;
                    var m2_bit: u8 = 2;
                    for (0..4) |_| {
                        const m1v: @Vector(16, u8) = @splat(m1_bit);
                        const m2v: @Vector(16, u8) = @splat(m2_bit);
                        var d1_arr: [4]f32 = undefined;
                        var m1_arr: [4]f32 = undefined;
                        var d2_arr: [4]f32 = undefined;
                        var m2_arr: [4]f32 = undefined;
                        var w_lo0: [4]@Vector(16, i8) = undefined;
                        var w_lo1: [4]@Vector(16, i8) = undefined;
                        var w_hi0: [4]@Vector(16, i8) = undefined;
                        var w_hi1: [4]@Vector(16, i8) = undefined;
                        inline for (0..4) |ni| {
                            const blk = ws[ni][b * 176 ..][0..176];
                            const scales = blk[4..16];
                            const sm0 = getScaleMinK4(is, scales);
                            const sm1 = getScaleMinK4(is + 1, scales);
                            d1_arr[ni] = ds[ni] * @as(f32, @floatFromInt(sm0.sc));
                            m1_arr[ni] = dmins[ni] * @as(f32, @floatFromInt(sm0.m));
                            d2_arr[ni] = ds[ni] * @as(f32, @floatFromInt(sm1.sc));
                            m2_arr[ni] = dmins[ni] * @as(f32, @floatFromInt(sm1.m));
                            const qs = blk[48..176];
                            const r0: @Vector(16, u8) = qs[q_off..][0..16].*;
                            const r1: @Vector(16, u8) = qs[q_off + 16 ..][0..16].*;
                            w_lo0[ni] = @as(@Vector(16, i8), @bitCast(r0 & mask)) + @select(i8, (qh0s[ni] & m1v) != zero_u8, bit16, zero_i8);
                            w_lo1[ni] = @as(@Vector(16, i8), @bitCast(r1 & mask)) + @select(i8, (qh1s[ni] & m1v) != zero_u8, bit16, zero_i8);
                            w_hi0[ni] = @as(@Vector(16, i8), @bitCast(r0 >> @splat(4))) + @select(i8, (qh0s[ni] & m2v) != zero_u8, bit16, zero_i8);
                            w_hi1[ni] = @as(@Vector(16, i8), @bitCast(r1 >> @splat(4))) + @select(i8, (qh1s[ni] & m2v) != zero_u8, bit16, zero_i8);
                        }
                        const d1_v: V4 = d1_arr;
                        const m1_v: V4 = m1_arr;
                        const d2_v: V4 = d2_arr;
                        const m2_v: V4 = m2_arr;
                        inline for (0..4) |mi| {
                            const xb0 = xqs[mi][xb_idx * 34 ..][0..34];
                            const dx0: V4 = @splat(readF16(xb0[0..2]));
                            const xq0_p: *const [32]i8 = @ptrCast(xb0[2..34]);
                            const x0_lo = loadI8x16(xq0_p[0..16]);
                            const x0_hi = loadI8x16(xq0_p[16..32]);
                            const xsum0: V4 = @splat(-@as(f32, @floatFromInt(sum32I8(x0_lo, x0_hi))));

                            const xb1 = xqs[mi][(xb_idx + 1) * 34 ..][0..34];
                            const dx1: V4 = @splat(readF16(xb1[0..2]));
                            const xq1_p: *const [32]i8 = @ptrCast(xb1[2..34]);
                            const x1_lo = loadI8x16(xq1_p[0..16]);
                            const x1_hi = loadI8x16(xq1_p[16..32]);
                            const xsum1: V4 = @splat(-@as(f32, @floatFromInt(sum32I8(x1_lo, x1_hi))));

                            const isums0 = dot32I8x4(w_lo0[0], w_lo1[0], w_lo0[1], w_lo1[1], w_lo0[2], w_lo1[2], w_lo0[3], w_lo1[3], x0_lo, x0_hi);
                            const isums1 = dot32I8x4(w_hi0[0], w_hi1[0], w_hi0[1], w_hi1[1], w_hi0[2], w_hi1[2], w_hi0[3], w_hi1[3], x1_lo, x1_hi);
                            const t0 = @mulAdd(V4, @as(V4, @floatFromInt(isums0)), d1_v, xsum0 * m1_v);
                            const t1 = @mulAdd(V4, @as(V4, @floatFromInt(isums1)), d2_v, xsum1 * m2_v);
                            acc[mi] = @mulAdd(V4, t0, dx0, acc[mi]);
                            acc[mi] = @mulAdd(V4, t1, dx1, acc[mi]);
                        }
                        is += 2;
                        q_off += 32;
                        xb_idx += 2;
                        m1_bit <<= 2;
                        m2_bit <<= 2;
                    }
                }
                return .{ acc[0], acc[1], acc[2], acc[3] };
            }
        },
        .q6_k => {
            if (xq0 != null and xq1 != null and xq2 != null and xq3 != null) {
                const xqs = [4][]const u8{ xq0.?, xq1.?, xq2.?, xq3.? };
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                const mask4: @Vector(16, u8) = @splat(0x0F);
                const mask2: @Vector(16, u8) = @splat(0x03);
                const thirty2: @Vector(16, i8) = @splat(32);
                const nb = k / 256;
                var acc: [4]V4 = @splat(@splat(0.0));
                for (0..nb) |b| {
                    var ds: [4]f32 = undefined;
                    inline for (0..4) |ni| ds[ni] = readF16(ws[ni][b * 210 + 208 ..][0..2]);
                    const d_v: V4 = ds;
                    var ql_off: usize = 0;
                    var qh_off: usize = 0;
                    var sc_off: usize = 0;
                    var xb_base: usize = b * 8;
                    for (0..2) |_| {
                        var qa_rows: [4][4]@Vector(16, i8) = undefined;
                        var qb_rows: [4][4]@Vector(16, i8) = undefined;
                        inline for (0..4) |ni| {
                            const blk = ws[ni][b * 210 ..][0..210];
                            const ql = blk[0..128];
                            const qh = blk[128..192];
                            const ql0a: @Vector(16, u8) = ql[ql_off..][0..16].*;
                            const ql0b: @Vector(16, u8) = ql[ql_off + 16 ..][0..16].*;
                            const ql1a: @Vector(16, u8) = ql[ql_off + 32 ..][0..16].*;
                            const ql1b: @Vector(16, u8) = ql[ql_off + 48 ..][0..16].*;
                            const qha: @Vector(16, u8) = qh[qh_off..][0..16].*;
                            const qhb: @Vector(16, u8) = qh[qh_off + 16 ..][0..16].*;
                            qa_rows[ni] = .{
                                @as(@Vector(16, i8), @bitCast((ql0a & mask4) | ((qha & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql1a & mask4) | (((qha >> @splat(2)) & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql0a >> @splat(4)) | (((qha >> @splat(4)) & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql1a >> @splat(4)) | (((qha >> @splat(6)) & mask2) << @splat(4)))) - thirty2,
                            };
                            qb_rows[ni] = .{
                                @as(@Vector(16, i8), @bitCast((ql0b & mask4) | ((qhb & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql1b & mask4) | (((qhb >> @splat(2)) & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql0b >> @splat(4)) | (((qhb >> @splat(4)) & mask2) << @splat(4)))) - thirty2,
                                @as(@Vector(16, i8), @bitCast((ql1b >> @splat(4)) | (((qhb >> @splat(6)) & mask2) << @splat(4)))) - thirty2,
                            };
                        }
                        var half_sums: [4]V4 = @splat(@splat(0.0));
                        inline for (0..4) |g| {
                            var sa_arr: [4]f32 = undefined;
                            var sb_arr: [4]f32 = undefined;
                            inline for (0..4) |ni| {
                                const sc = ws[ni][b * 210 + 192 ..][0..16];
                                sa_arr[ni] = @floatFromInt(@as(i8, @bitCast(sc[sc_off + g * 2])));
                                sb_arr[ni] = @floatFromInt(@as(i8, @bitCast(sc[sc_off + g * 2 + 1])));
                            }
                            const sa_v: V4 = sa_arr;
                            const sb_v: V4 = sb_arr;
                            inline for (0..4) |mi| {
                                const xb = xqs[mi][(xb_base + g) * 34 ..][0..34];
                                const dx_v: V4 = @splat(readF16(xb[0..2]));
                                const xq_ptr: *const [32]i8 = @ptrCast(xb[2..34]);
                                const x_lo = loadI8x16(xq_ptr[0..16]);
                                const x_hi = loadI8x16(xq_ptr[16..32]);
                                var da_arr: [4]f32 = undefined;
                                var db_arr: [4]f32 = undefined;
                                inline for (0..4) |ni| {
                                    da_arr[ni] = @floatFromInt(dot16I8(qa_rows[ni][g], x_lo));
                                    db_arr[ni] = @floatFromInt(dot16I8(qb_rows[ni][g], x_hi));
                                }
                                const term = @mulAdd(V4, sa_v, @as(V4, da_arr), sb_v * @as(V4, db_arr));
                                half_sums[mi] = @mulAdd(V4, dx_v, term, half_sums[mi]);
                            }
                        }
                        inline for (0..4) |mi| acc[mi] = @mulAdd(V4, d_v, half_sums[mi], acc[mi]);
                        ql_off += 64;
                        qh_off += 32;
                        sc_off += 8;
                        xb_base += 4;
                    }
                }
                return .{ acc[0], acc[1], acc[2], acc[3] };
            }
        },
        .q5_1 => {
            if (xq0 != null and xq1 != null and xq2 != null and xq3 != null) {
                const xqs = [4][]const u8{ xq0.?, xq1.?, xq2.?, xq3.? };
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                const mask: @Vector(16, u8) = @splat(0x0F);
                const nb = k / 32;
                var acc: [4]V4 = @splat(@splat(0.0));
                for (0..nb) |b| {
                    const xoff = b * 34;
                    const woff = b * 24;
                    var dx: [4]V4 = undefined;
                    var xsum: [4]V4 = undefined;
                    var xv0: [4]@Vector(16, i8) = undefined;
                    var xv1: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |mi| {
                        const xb = xqs[mi][xoff..][0..34];
                        dx[mi] = @splat(readF16(xb[0..2]));
                        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                        xv0[mi] = loadI8x16(xp[0..16]);
                        xv1[mi] = loadI8x16(xp[16..32]);
                        xsum[mi] = @splat(@floatFromInt(sum32I8(xv0[mi], xv1[mi])));
                    }
                    var dw_arr: [4]f32 = undefined;
                    var mw_arr: [4]f32 = undefined;
                    var wl: [4]@Vector(16, i8) = undefined;
                    var wh: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |ni| {
                        const wb = ws[ni][woff..][0..24];
                        dw_arr[ni] = readF16(wb[0..2]);
                        mw_arr[ni] = readF16(wb[2..4]);
                        const qh = std.mem.readInt(u32, wb[4..8], .little);
                        const raw: @Vector(16, u8) = wb[8..24].*;
                        const hi = unpackQ5HiBits(qh);
                        wl[ni] = @as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0;
                        wh[ni] = @as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1;
                    }
                    const dw_v: V4 = dw_arr;
                    const mw_v: V4 = mw_arr;
                    inline for (0..4) |mi| {
                        const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], xv0[mi], xv1[mi]);
                        const term = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw_v, xsum[mi] * mw_v);
                        acc[mi] = @mulAdd(V4, term, dx[mi], acc[mi]);
                    }
                }
                return .{ acc[0], acc[1], acc[2], acc[3] };
            }
        },
        .q5_0 => {
            if (xq0 != null and xq1 != null and xq2 != null and xq3 != null) {
                const xqs = [4][]const u8{ xq0.?, xq1.?, xq2.?, xq3.? };
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                const mask: @Vector(16, u8) = @splat(0x0F);
                const sixteen: @Vector(16, i8) = @splat(16);
                const nb = k / 32;
                var acc: [4]V4 = @splat(@splat(0.0));
                for (0..nb) |b| {
                    const xoff = b * 34;
                    const woff = b * 22;
                    var dx: [4]V4 = undefined;
                    var xv0: [4]@Vector(16, i8) = undefined;
                    var xv1: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |mi| {
                        const xb = xqs[mi][xoff..][0..34];
                        dx[mi] = @splat(readF16(xb[0..2]));
                        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                        xv0[mi] = loadI8x16(xp[0..16]);
                        xv1[mi] = loadI8x16(xp[16..32]);
                    }
                    var dw_arr: [4]f32 = undefined;
                    var wl: [4]@Vector(16, i8) = undefined;
                    var wh: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |ni| {
                        const wb = ws[ni][woff..][0..22];
                        dw_arr[ni] = readF16(wb[0..2]);
                        const qh = std.mem.readInt(u32, wb[2..6], .little);
                        const raw: @Vector(16, u8) = wb[6..22].*;
                        const hi = unpackQ5HiBits(qh);
                        wl[ni] = (@as(@Vector(16, i8), @bitCast(raw & mask)) | hi.h0) - sixteen;
                        wh[ni] = (@as(@Vector(16, i8), @bitCast(raw >> @splat(4))) | hi.h1) - sixteen;
                    }
                    const dw_v: V4 = dw_arr;
                    inline for (0..4) |mi| {
                        const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], xv0[mi], xv1[mi]);
                        acc[mi] = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw_v * dx[mi], acc[mi]);
                    }
                }
                return .{ acc[0], acc[1], acc[2], acc[3] };
            }
        },
        .q4_1 => {
            if (xq0 != null and xq1 != null and xq2 != null and xq3 != null) {
                const xqs = [4][]const u8{ xq0.?, xq1.?, xq2.?, xq3.? };
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                const mask: @Vector(16, u8) = @splat(0x0F);
                const nb = k / 32;
                var acc: [4]V4 = @splat(@splat(0.0));
                for (0..nb) |b| {
                    const xoff = b * 34;
                    const woff = b * 20;
                    var dx: [4]V4 = undefined;
                    var xsum: [4]V4 = undefined;
                    var xv0: [4]@Vector(16, i8) = undefined;
                    var xv1: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |mi| {
                        const xb = xqs[mi][xoff..][0..34];
                        dx[mi] = @splat(readF16(xb[0..2]));
                        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                        xv0[mi] = loadI8x16(xp[0..16]);
                        xv1[mi] = loadI8x16(xp[16..32]);
                        xsum[mi] = @splat(@floatFromInt(sum32I8(xv0[mi], xv1[mi])));
                    }
                    var dw_arr: [4]f32 = undefined;
                    var mw_arr: [4]f32 = undefined;
                    var wl: [4]@Vector(16, i8) = undefined;
                    var wh: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |ni| {
                        const wb = ws[ni][woff..][0..20];
                        dw_arr[ni] = readF16(wb[0..2]);
                        mw_arr[ni] = readF16(wb[2..4]);
                        const raw: @Vector(16, u8) = wb[4..20].*;
                        wl[ni] = @bitCast(raw & mask);
                        wh[ni] = @bitCast(raw >> @splat(4));
                    }
                    const dw_v: V4 = dw_arr;
                    const mw_v: V4 = mw_arr;
                    inline for (0..4) |mi| {
                        const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], xv0[mi], xv1[mi]);
                        const term = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw_v, xsum[mi] * mw_v);
                        acc[mi] = @mulAdd(V4, term, dx[mi], acc[mi]);
                    }
                }
                return .{ acc[0], acc[1], acc[2], acc[3] };
            }
        },
        .q4_0 => {
            if (xq0 != null and xq1 != null and xq2 != null and xq3 != null) {
                const xqs = [4][]const u8{ xq0.?, xq1.?, xq2.?, xq3.? };
                const ws = [4][]const u8{ w0, w1, w2, w3 };
                const nb = k / 32;
                var acc: [4]V4 = @splat(@splat(0.0));
                for (0..nb) |b| {
                    const xoff = b * 34;
                    const woff = b * 18;
                    var dx: [4]V4 = undefined;
                    var xv0: [4]@Vector(16, i8) = undefined;
                    var xv1: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |mi| {
                        const xb = xqs[mi][xoff..][0..34];
                        dx[mi] = @splat(readF16(xb[0..2]));
                        const xp: *const [32]i8 = @ptrCast(xb[2..34]);
                        xv0[mi] = loadI8x16(xp[0..16]);
                        xv1[mi] = loadI8x16(xp[16..32]);
                    }
                    var dw_arr: [4]f32 = undefined;
                    var wl: [4]@Vector(16, i8) = undefined;
                    var wh: [4]@Vector(16, i8) = undefined;
                    inline for (0..4) |ni| {
                        const wb = ws[ni][woff..][0..18];
                        dw_arr[ni] = readF16(wb[0..2]);
                        const u = unpackQ4_0(wb[2..18]);
                        wl[ni] = u.lo;
                        wh[ni] = u.hi;
                    }
                    const dw_v: V4 = dw_arr;
                    inline for (0..4) |mi| {
                        const isums = dot32I8x4(wl[0], wh[0], wl[1], wh[1], wl[2], wh[2], wl[3], wh[3], xv0[mi], xv1[mi]);
                        acc[mi] = @mulAdd(V4, @as(V4, @floatFromInt(isums)), dw_v * dx[mi], acc[mi]);
                    }
                }
                return .{ acc[0], acc[1], acc[2], acc[3] };
            }
        },
        else => {},
    }
    return .{
        vecDot4(qtype, w0, w1, w2, w3, x0, xq0),
        vecDot4(qtype, w0, w1, w2, w3, x1, xq1),
        vecDot4(qtype, w0, w1, w2, w3, x2, xq2),
        vecDot4(qtype, w0, w1, w2, w3, x3, xq3),
    };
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

    // Q5_0 (both f32 and integer Q5_0xQ8_0)
    var w_q5: [(k / 32) * 22]u8 = undefined;
    quantizeRowQ5_0(&w_f32, &w_q5);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q5_0, &w_q5, &x_f32, null), 0.75);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q5_0, &w_q5, &x_f32, &x_q8), 0.85);

    // Q4_0 (both f32 and integer Q4_0xQ8_0)
    var w_q4: [(k / 32) * 18]u8 = undefined;
    quantizeRowQ4_0(&w_f32, &w_q4);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q4_0, &w_q4, &x_f32, null), 1.5);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q4_0, &w_q4, &x_f32, &x_q8), 1.5);

    // 4x4 cache-tiled microkernel & 8-row vecDot8 match vecDot for Q8_0, Q5_0, Q4_0, and F16
    const m_q8 = matMul4x4(.q8_0, &w_q8, &w_q8, &w_q8, &w_q8, &x_f32, &x_f32, &x_f32, &x_f32, &x_q8, &x_q8, &x_q8, &x_q8);
    const m_q5 = matMul4x4(.q5_0, &w_q5, &w_q5, &w_q5, &w_q5, &x_f32, &x_f32, &x_f32, &x_f32, &x_q8, &x_q8, &x_q8, &x_q8);
    const m_q4 = matMul4x4(.q4_0, &w_q4, &w_q4, &w_q4, &w_q4, &x_f32, &x_f32, &x_f32, &x_f32, &x_q8, &x_q8, &x_q8, &x_q8);
    const m_f16 = matMul4x4(.f16, &w_f16, &w_f16, &w_f16, &w_f16, &x_f32, &x_f32, &x_f32, &x_f32, null, null, null, null);
    for (0..4) |r| {
        for (0..4) |c| {
            try std.testing.expectApproxEqAbs(ref_dot, m_q8[r][c], 0.35);
            try std.testing.expectApproxEqAbs(ref_dot, m_q5[r][c], 0.85);
            try std.testing.expectApproxEqAbs(ref_dot, m_q4[r][c], 1.5);
            try std.testing.expectApproxEqAbs(ref_dot, m_f16[r][c], 0.05);
        }
    }
    const v8_q8 = vecDot8(.q8_0, .{ &w_q8, &w_q8, &w_q8, &w_q8, &w_q8, &w_q8, &w_q8, &w_q8 }, &x_f32, &x_q8);
    const v8_q5 = vecDot8(.q5_0, .{ &w_q5, &w_q5, &w_q5, &w_q5, &w_q5, &w_q5, &w_q5, &w_q5 }, &x_f32, &x_q8);
    const v8_q4 = vecDot8(.q4_0, .{ &w_q4, &w_q4, &w_q4, &w_q4, &w_q4, &w_q4, &w_q4, &w_q4 }, &x_f32, &x_q8);
    for (0..8) |i| {
        try std.testing.expectApproxEqAbs(ref_dot, v8_q8[i], 0.35);
        try std.testing.expectApproxEqAbs(ref_dot, v8_q5[i], 0.85);
        try std.testing.expectApproxEqAbs(ref_dot, v8_q4[i], 1.5);
    }

    // Verify hardware integer Q4_K / Q5_K / Q6_K x Q8_0 dot products match float dequant reference!
    var q4k_blk: [144]u8 = undefined;
    var q5k_blk: [176]u8 = undefined;
    var q6k_blk: [210]u8 = undefined;
    for (&q4k_blk) |*b| b.* = rng.int(u8);
    for (&q5k_blk) |*b| b.* = rng.int(u8);
    for (&q6k_blk) |*b| b.* = rng.int(u8);
    writeF16(q4k_blk[0..2], 0.02);
    writeF16(q4k_blk[2..4], 0.01);
    writeF16(q5k_blk[0..2], 0.02);
    writeF16(q5k_blk[2..4], 0.01);
    writeF16(q6k_blk[208..210], 0.005);

    const q4k_ref = vecDot(.q4_k, &q4k_blk, &x_f32, null);
    const q5k_ref = vecDot(.q5_k, &q5k_blk, &x_f32, null);
    const q6k_ref = vecDot(.q6_k, &q6k_blk, &x_f32, null);
    try std.testing.expectApproxEqAbs(q4k_ref, vecDot(.q4_k, &q4k_blk, &x_f32, &x_q8), 0.35);
    try std.testing.expectApproxEqAbs(q5k_ref, vecDot(.q5_k, &q5k_blk, &x_f32, &x_q8), 0.35);
    try std.testing.expectApproxEqAbs(q6k_ref, vecDot(.q6_k, &q6k_blk, &x_f32, &x_q8), 0.5);

    // Verify 4-row vecDot4 K-quant SDOT/AVX2 kernels match single-row Q4_K / Q5_K / Q6_K exactly!
    const v4_q4k = vecDot4(.q4_k, &q4k_blk, &q4k_blk, &q4k_blk, &q4k_blk, &x_f32, &x_q8);
    const v4_q5k = vecDot4(.q5_k, &q5k_blk, &q5k_blk, &q5k_blk, &q5k_blk, &x_f32, &x_q8);
    const v4_q6k = vecDot4(.q6_k, &q6k_blk, &q6k_blk, &q6k_blk, &q6k_blk, &x_f32, &x_q8);
    for (0..4) |r| {
        try std.testing.expectApproxEqAbs(vecDot(.q4_k, &q4k_blk, &x_f32, &x_q8), v4_q4k[r], 1e-4);
        try std.testing.expectApproxEqAbs(vecDot(.q5_k, &q5k_blk, &x_f32, &x_q8), v4_q5k[r], 1e-4);
        try std.testing.expectApproxEqAbs(vecDot(.q6_k, &q6k_blk, &x_f32, &x_q8), v4_q6k[r], 1e-4);
    }

    // Exercise SIMD dequantizeQ2K & dequantizeQ3K
    var q2k_blk: [84]u8 = undefined;
    var q3k_blk: [110]u8 = undefined;
    for (&q2k_blk) |*b| b.* = rng.int(u8);
    for (&q3k_blk) |*b| b.* = rng.int(u8);
    writeF16(q2k_blk[80..82], 0.02);
    writeF16(q2k_blk[82..84], 0.01);
    writeF16(q3k_blk[108..110], 0.01);
    var dq_tmp: [256]f32 = undefined;
    dequantizeRow(.q2_k, &q2k_blk, &dq_tmp);
    for (dq_tmp) |v| try std.testing.expect(std.math.isFinite(v));
    dequantizeRow(.q3_k, &q3k_blk, &dq_tmp);
    for (dq_tmp) |v| try std.testing.expect(std.math.isFinite(v));

    // Verify stride-direct prefetched 8-row Q4_0 & Q5_0 GEMV kernels match vecDot8!
    var w8_q4: [8 * ((k / 32) * 18)]u8 = undefined;
    var w8_q5: [8 * ((k / 32) * 22)]u8 = undefined;
    const rb_q4 = (k / 32) * 18;
    const rb_q5 = (k / 32) * 22;
    for (0..8) |r| {
        @memcpy(w8_q4[r * rb_q4 .. (r + 1) * rb_q4], &w_q4);
        @memcpy(w8_q5[r * rb_q5 .. (r + 1) * rb_q5], &w_q5);
    }
    const s8_q4 = vecDot8Q4_0Stride(&w8_q4, rb_q4, &x_q8, k, false);
    const s8_q5 = vecDot8Q5_0Stride(&w8_q5, rb_q5, &x_q8, k, false);
    const ref8_q4 = vecDot8(.q4_0, .{ &w_q4, &w_q4, &w_q4, &w_q4, &w_q4, &w_q4, &w_q4, &w_q4 }, &x_f32, &x_q8);
    const ref8_q5 = vecDot8(.q5_0, .{ &w_q5, &w_q5, &w_q5, &w_q5, &w_q5, &w_q5, &w_q5, &w_q5 }, &x_f32, &x_q8);
    for (0..8) |r| {
        try std.testing.expectApproxEqAbs(ref8_q4[r], s8_q4[r], 1e-5);
        try std.testing.expectApproxEqAbs(ref8_q5[r], s8_q5[r], 1e-5);
    }
    // Q5_1 & Q4_1 asymmetric SIMD quantizers + dot/matMul4x4/stride GEMV verification!
    var w_q5_1: [(k / 32) * 24]u8 = undefined;
    var w_q4_1: [(k / 32) * 20]u8 = undefined;
    quantizeRowQ5_1(&w_f32, &w_q5_1);
    quantizeRowQ4_1(&w_f32, &w_q4_1);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q5_1, &w_q5_1, &x_f32, null), 0.75);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q5_1, &w_q5_1, &x_f32, &x_q8), 0.85);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q4_1, &w_q4_1, &x_f32, null), 1.4);
    try std.testing.expectApproxEqAbs(ref_dot, vecDot(.q4_1, &w_q4_1, &x_f32, &x_q8), 1.5);
    const m_q5_1 = matMul4x4(.q5_1, &w_q5_1, &w_q5_1, &w_q5_1, &w_q5_1, &x_f32, &x_f32, &x_f32, &x_f32, &x_q8, &x_q8, &x_q8, &x_q8);
    const m_q4_1 = matMul4x4(.q4_1, &w_q4_1, &w_q4_1, &w_q4_1, &w_q4_1, &x_f32, &x_f32, &x_f32, &x_f32, &x_q8, &x_q8, &x_q8, &x_q8);
    for (0..4) |r| {
        for (0..4) |c| {
            try std.testing.expectApproxEqAbs(ref_dot, m_q5_1[r][c], 0.85);
            try std.testing.expectApproxEqAbs(ref_dot, m_q4_1[r][c], 1.5);
        }
    }
    var w8_q5_1: [8 * ((k / 32) * 24)]u8 = undefined;
    const rb_q5_1 = (k / 32) * 24;
    for (0..8) |r| @memcpy(w8_q5_1[r * rb_q5_1 .. (r + 1) * rb_q5_1], &w_q5_1);
    const s8_q5_1 = vecDot8Q5_1Stride(&w8_q5_1, rb_q5_1, &x_q8, k, false);
    const v8_q5_1 = vecDot8(.q5_1, .{ &w_q5_1, &w_q5_1, &w_q5_1, &w_q5_1, &w_q5_1, &w_q5_1, &w_q5_1, &w_q5_1 }, &x_f32, &x_q8);
    for (0..8) |r| try std.testing.expectApproxEqAbs(v8_q5_1[r], s8_q5_1[r], 1e-5);

    // Verify Q4_1 stride-direct 8-row GEMV + BF16 / Q4_K / Q5_K / Q6_K matMul4x4!
    var w8_q4_1: [8 * ((k / 32) * 20)]u8 = undefined;
    const rb_q4_1 = (k / 32) * 20;
    for (0..8) |r| @memcpy(w8_q4_1[r * rb_q4_1 .. (r + 1) * rb_q4_1], &w_q4_1);
    const s8_q4_1 = vecDot8Q4_1Stride(&w8_q4_1, rb_q4_1, &x_q8, k, false);
    const v8_q4_1 = vecDot8(.q4_1, .{ &w_q4_1, &w_q4_1, &w_q4_1, &w_q4_1, &w_q4_1, &w_q4_1, &w_q4_1, &w_q4_1 }, &x_f32, &x_q8);
    for (0..8) |r| try std.testing.expectApproxEqAbs(v8_q4_1[r], s8_q4_1[r], 1e-5);

    var w_bf16: [k * 2]u8 = undefined;
    quantizeRowBF16(&w_f32, &w_bf16);
    const m_bf16 = matMul4x4(.bf16, &w_bf16, &w_bf16, &w_bf16, &w_bf16, &x_f32, &x_f32, &x_f32, &x_f32, null, null, null, null);
    for (0..4) |r| for (0..4) |c| try std.testing.expectApproxEqAbs(ref_dot, m_bf16[r][c], 0.15);

    var w8_f16: [8 * k * 2]u8 = undefined;
    var w8_bf16: [8 * k * 2]u8 = undefined;
    for (0..8) |r| {
        @memcpy(w8_f16[r * k * 2 .. (r + 1) * k * 2], &w_f16);
        @memcpy(w8_bf16[r * k * 2 .. (r + 1) * k * 2], &w_bf16);
    }
    const s8_f16 = vecDot8F16Stride(&w8_f16, k * 2, &x_f32, false);
    const s8_bf16 = vecDot8BF16Stride(&w8_bf16, k * 2, &x_f32, false);
    for (0..8) |r| {
        try std.testing.expectApproxEqAbs(ref_dot, s8_f16[r], 0.05);
        try std.testing.expectApproxEqAbs(ref_dot, s8_bf16[r], 0.15);
    }

    const ref_q4k = vecDot(.q4_k, &q4k_blk, &x_f32, &x_q8);
    const m_q4k = matMul4x4(.q4_k, &q4k_blk, &q4k_blk, &q4k_blk, &q4k_blk, &x_f32, &x_f32, &x_f32, &x_f32, &x_q8, &x_q8, &x_q8, &x_q8);
    for (0..4) |r| for (0..4) |c| try std.testing.expectApproxEqAbs(ref_q4k, m_q4k[r][c], 1e-4);

    const ref_q5k = vecDot(.q5_k, &q5k_blk, &x_f32, &x_q8);
    const m_q5k = matMul4x4(.q5_k, &q5k_blk, &q5k_blk, &q5k_blk, &q5k_blk, &x_f32, &x_f32, &x_f32, &x_f32, &x_q8, &x_q8, &x_q8, &x_q8);
    for (0..4) |r| for (0..4) |c| try std.testing.expectApproxEqAbs(ref_q5k, m_q5k[r][c], 1e-4);

    const ref_q6k = vecDot(.q6_k, &q6k_blk, &x_f32, &x_q8);
    const m_q6k = matMul4x4(.q6_k, &q6k_blk, &q6k_blk, &q6k_blk, &q6k_blk, &x_f32, &x_f32, &x_f32, &x_f32, &x_q8, &x_q8, &x_q8, &x_q8);
    for (0..4) |r| for (0..4) |c| try std.testing.expectApproxEqAbs(ref_q6k, m_q6k[r][c], 1e-4);
}

test "packed low K dots agree with dense signed multi-block reference" {
    var prng = std.Random.DefaultPrng.init(123);
    const random = prng.random();
    var x: [768]f32 = undefined;
    for (&x) |*v| v.* = random.float(f32) - 0.5;
    inline for (.{ QuantType.q2_k, QuantType.q3_k }) |kind| {
        const stride = comptime kind.blockBytes();
        var bytes: [3 * stride]u8 = undefined;
        random.bytes(&bytes);
        for (0..3) |b| {
            const block = bytes[b * stride ..];
            if (kind == .q2_k) {
                writeF16(block[80..82], 0.02);
                writeF16(block[82..84], 0.01);
            } else writeF16(block[108..110], -0.02);
        }
        var dense: [768]f32 = undefined;
        dequantizeRow(kind, &bytes, &dense);
        var expected: f64 = 0;
        for (x, dense) |v, w| expected += @as(f64, v) * w;
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(expected)), vecDot(kind, &bytes, &x, null), 0.0001);
    }
}
