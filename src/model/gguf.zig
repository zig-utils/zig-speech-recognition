//! Full GGUF v2/v3 (`GGUF` magic) container parser & writer for Whisper ASR models.
//! Parses aligned metadata KV pairs, tensor infos, and quantized payloads (F32, F16, Q8_0,
//! Q4_0, Q5_0, and K-quants Q2_K..Q6_K) cleanly into `WhisperModel`.
const std = @import("std");
const quant = @import("../tensor/quant.zig");
const tensor_mod = @import("../tensor/Tensor.zig");
const wm_mod = @import("WhisperModel.zig");
const tok_mod = @import("tokenizer.zig");
const ggml = @import("ggml.zig");

pub const GGUF_MAGIC = "GGUF".*;

pub fn isGguf(bytes: []const u8) bool {
    return bytes.len >= 4 and std.mem.eql(u8, bytes[0..4], &GGUF_MAGIC);
}

const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    fn readU8(self: *Reader) !u8 {
        if (self.pos + 1 > self.data.len) return error.InvalidModel;
        const v = self.data[self.pos];
        self.pos += 1;
        return v;
    }

    fn readU16(self: *Reader) !u16 {
        if (self.pos + 2 > self.data.len) return error.InvalidModel;
        const v = std.mem.readInt(u16, self.data[self.pos..][0..2], .little);
        self.pos += 2;
        return v;
    }

    fn readU32(self: *Reader) !u32 {
        if (self.pos + 4 > self.data.len) return error.InvalidModel;
        const v = std.mem.readInt(u32, self.data[self.pos..][0..4], .little);
        self.pos += 4;
        return v;
    }

    fn readU64(self: *Reader) !u64 {
        if (self.pos + 8 > self.data.len) return error.InvalidModel;
        const v = std.mem.readInt(u64, self.data[self.pos..][0..8], .little);
        self.pos += 8;
        return v;
    }

    fn readStr(self: *Reader) ![]const u8 {
        const len_u64 = try self.readU64();
        if (len_u64 > 16 * 1024 * 1024) return error.InvalidModel;
        const len: usize = @intCast(len_u64);
        if (len > self.data.len - self.pos) return error.InvalidModel;
        const s = self.data[self.pos .. self.pos + len];
        self.pos += len;
        return s;
    }

    fn skipValue(self: *Reader, vtype: u32) !void {
        switch (vtype) {
            0, 1, 7 => _ = try self.readU8(), // u8, i8, bool
            2, 3 => _ = try self.readU16(), // u16, i16
            4, 5, 6 => _ = try self.readU32(), // u32, i32, f32
            8 => _ = try self.readStr(), // string
            9 => { // array
                const elem_type = try self.readU32();
                const count = try self.readU64();
                if (count > 1_000_000) return error.InvalidModel;
                for (0..@intCast(count)) |_| try self.skipValue(elem_type);
            },
            10, 11, 12 => _ = try self.readU64(), // u64, i64, f64
            else => return error.InvalidModel,
        }
    }

    fn readIntValue(self: *Reader, vtype: u32) !u32 {
        return switch (vtype) {
            4, 5 => try self.readU32(),
            10, 11 => @intCast(try self.readU64()),
            2, 3 => try self.readU16(),
            0, 1 => try self.readU8(),
            else => return error.InvalidModel,
        };
    }
};

const TensorDesc = struct {
    name: []const u8,
    n_dims: usize,
    ne: [4]usize,
    qtype: quant.QuantType,
    offset: usize,
};

pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !wm_mod.WhisperModel {
    return loadFromBytesInternal(allocator, bytes, false);
}

/// Zero-copy GGUF loader: borrows aligned 2D quantized weights directly from `bytes` (e.g. mmap)
/// and packs all vocabulary strings into a single contiguous slab (1 malloc/free instead of 51k!).
pub fn loadFromBytesBorrowed(allocator: std.mem.Allocator, bytes: []const u8) !wm_mod.WhisperModel {
    return loadFromBytesInternal(allocator, bytes, true);
}

fn loadFromBytesInternal(allocator: std.mem.Allocator, bytes: []const u8, borrow_weights: bool) !wm_mod.WhisperModel {
    if (!isGguf(bytes) or bytes.len < 24 or bytes.len > ggml.max_model_bytes) return error.InvalidModel;
    var r = Reader{ .data = bytes, .pos = 4 };

    const version = try r.readU32();
    if (version < 2 or version > 3) return error.UnsupportedFormat;
    const tensor_count_u64 = try r.readU64();
    const kv_count_u64 = try r.readU64();
    if (tensor_count_u64 > 10_000 or kv_count_u64 > 10_000) return error.InvalidModel;

    var hp = wm_mod.HParams{};
    var alignment: usize = 32;
    var raw_tokens: ?[][]u8 = null;
    var token_slab: ?[]u8 = null;
    errdefer {
        if (token_slab) |slab| allocator.free(slab);
        if (raw_tokens) |toks| {
            if (token_slab == null) for (toks) |t| allocator.free(t);
            allocator.free(toks);
        }
    }

    for (0..@intCast(kv_count_u64)) |_| {
        const key = try r.readStr();
        const vtype = try r.readU32();

        if (std.mem.eql(u8, key, "general.alignment")) {
            alignment = @max(1, @as(usize, try r.readIntValue(vtype)));
        } else if (std.mem.eql(u8, key, "whisper.audio_ctx")) {
            hp.n_audio_ctx = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.audio_state")) {
            hp.n_audio_state = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.audio_head")) {
            hp.n_audio_head = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.audio_layer")) {
            hp.n_audio_layer = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.text_ctx")) {
            hp.n_text_ctx = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.text_state")) {
            hp.n_text_state = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.text_head")) {
            hp.n_text_head = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.text_layer")) {
            hp.n_text_layer = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.n_mels")) {
            hp.n_mels = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.n_vocab")) {
            hp.n_vocab = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
            const elem_type = try r.readU32();
            const count = try r.readU64();
            if (elem_type != 8 or count > 200_000) return error.InvalidModel;
            const n_tok: usize = @intCast(count);
            // Pre-scan total token bytes to allocate ONE contiguous slab!
            var scan_r = r;
            var total_bytes: usize = 0;
            for (0..n_tok) |_| {
                const s = try scan_r.readStr();
                total_bytes += s.len;
            }
            const slab = try allocator.alloc(u8, @max(total_bytes, 1));
            errdefer allocator.free(slab);
            const toks = try allocator.alloc([]u8, n_tok);
            errdefer allocator.free(toks);
            var spos: usize = 0;
            for (0..n_tok) |i| {
                const s = try r.readStr();
                const dst = slab[spos .. spos + s.len];
                @memcpy(dst, s);
                toks[i] = dst;
                spos += s.len;
            }
            token_slab = slab;
            raw_tokens = toks;
            hp.n_vocab = @intCast(count);
        } else {
            try r.skipValue(vtype);
        }
    }

    const n_tensors: usize = @intCast(tensor_count_u64);
    const descs = try allocator.alloc(TensorDesc, n_tensors);
    defer allocator.free(descs);
    for (0..n_tensors) |i| {
        const name = try r.readStr();
        const ndims_u32 = try r.readU32();
        if (ndims_u32 == 0 or ndims_u32 > 4) return error.InvalidModel;
        var ne: [4]usize = .{ 1, 1, 1, 1 };
        for (0..ndims_u32) |d| {
            const dim_u64 = try r.readU64();
            if (dim_u64 == 0 or dim_u64 > 1_000_000) return error.InvalidModel;
            ne[d] = @intCast(dim_u64);
        }
        const qtype = try quant.QuantType.fromGgmlType(try r.readU32());
        const off = try r.readU64();
        descs[i] = .{
            .name = name,
            .n_dims = ndims_u32,
            .ne = ne,
            .qtype = qtype,
            .offset = @intCast(off),
        };
    }

    // Align to data section start
    const rem = r.pos % alignment;
    const data_base = if (rem == 0) r.pos else r.pos + (alignment - rem);
    if (data_base > bytes.len) return error.InvalidModel;

    const tokenizer = if (raw_tokens) |toks| blk: {
        const slab = token_slab;
        raw_tokens = null;
        token_slab = null;
        break :blk try tok_mod.Tokenizer.initFromSlab(allocator, toks, slab, hp.n_vocab);
    } else try tok_mod.Tokenizer.initSynthetic(allocator, hp.n_vocab);
    errdefer {
        var tk = tokenizer;
        tk.deinit(allocator);
    }

    const e_layers = try allocator.alloc(wm_mod.EncoderLayer, hp.n_audio_layer);
    for (e_layers) |*l| l.* = .{};
    const d_layers = try allocator.alloc(wm_mod.DecoderLayer, hp.n_text_layer);
    for (d_layers) |*l| l.* = .{};

    var model = wm_mod.WhisperModel{
        .hparams = hp,
        .tokenizer = tokenizer,
        .e_layers = e_layers,
        .d_layers = d_layers,
        .alignment_heads = try wm_mod.defaultAlignmentHeads(allocator, hp),
    };
    errdefer model.deinit(allocator);

    for (descs) |d| {
        const cols: usize = if (d.n_dims == 3) d.ne[0] * d.ne[1] else d.ne[0];
        const rows: usize = if (d.n_dims == 3) d.ne[2] else if (d.n_dims == 2) d.ne[1] else 1;
        const nelements = d.ne[0] * d.ne[1] * d.ne[2] * d.ne[3];
        const byte_len: usize = if (d.n_dims == 1) d.qtype.rowBytes(d.ne[0]) else rows * d.qtype.rowBytes(cols);
        const start = std.math.add(usize, data_base, d.offset) catch return error.InvalidModel;
        const end = std.math.add(usize, start, byte_len) catch return error.InvalidModel;
        if (end > bytes.len) return error.InvalidModel;
        try assignGgufTensor(allocator, &model, d.name, d.qtype, rows, cols, nelements, bytes[start..end], borrow_weights);
    }

    return model;
}

fn assignGgufTensor(
    allocator: std.mem.Allocator,
    m: *wm_mod.WhisperModel,
    name: []const u8,
    qtype: quant.QuantType,
    rows: usize,
    cols: usize,
    nelements: usize,
    payload: []const u8,
    borrow_weights: bool,
) !void {
    const norm_name = if (std.mem.startsWith(u8, name, "model.")) name["model.".len..] else name;
    try ggml.assignTensorEx(allocator, m, norm_name, qtype, rows, cols, nelements, payload, borrow_weights);
}

test "GGUF header magic detection and corrupt rejection" {
    try std.testing.expect(isGguf("GGUF\x03\x00\x00\x00"));
    try std.testing.expect(!isGguf("ggml"));
    try std.testing.expectError(error.InvalidModel, loadFromBytes(std.testing.allocator, "GGUF\x03\x00\x00\x00"));
}
