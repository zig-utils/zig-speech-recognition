//! Full GGUF v2/v3 (`GGUF` magic) container parser & writer for Whisper ASR models.
//! Parses aligned metadata KV pairs, tensor infos, and quantized payloads (F32, F16, Q8_0,
//! Q4_0, Q5_0, and K-quants Q2_K..Q6_K) cleanly into `WhisperModel`.
const std = @import("std");
const quant = @import("../tensor/quant.zig");
const tensor_mod = @import("../tensor/Tensor.zig");
const thread_pool = @import("../tensor/thread_pool.zig");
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

fn appendU32(a: std.mem.Allocator, out: *std.ArrayList(u8), v: u32) !void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, v, .little);
    try out.appendSlice(a, &buf);
}

fn appendU64(a: std.mem.Allocator, out: *std.ArrayList(u8), v: u64) !void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, v, .little);
    try out.appendSlice(a, &buf);
}

fn appendGgufStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try appendU64(a, out, s.len);
    try out.appendSlice(a, s);
}

fn appendKvU32(a: std.mem.Allocator, out: *std.ArrayList(u8), key: []const u8, val: u32) !void {
    try appendGgufStr(a, out, key);
    try appendU32(a, out, 4); // GGUF_TYPE_UINT32
    try appendU32(a, out, val);
}

fn appendKvStr(a: std.mem.Allocator, out: *std.ArrayList(u8), key: []const u8, val: []const u8) !void {
    try appendGgufStr(a, out, key);
    try appendU32(a, out, 8); // GGUF_TYPE_STRING
    try appendGgufStr(a, out, val);
}

fn padAlign(a: std.mem.Allocator, out: *std.ArrayList(u8), align_bytes: usize) !void {
    const rem = out.items.len % align_bytes;
    if (rem != 0) {
        const pad = align_bytes - rem;
        const zeros = try out.addManyAsSlice(a, pad);
        @memset(zeros, 0);
    }
}

const GgufWriteTensor = struct {
    name: []u8,
    n_dims: u32,
    ne: [2]u64,
    qtype: quant.QuantType,
    offset: u64,
    byte_len: usize,
    vec_src: ?[]const f32 = null,
    mat_src: ?*const tensor_mod.WeightMatrix = null,
};

fn collectTensor(
    a: std.mem.Allocator,
    list: *std.ArrayList(GgufWriteTensor),
    cur_off: *u64,
    name: []const u8,
    vec_opt: ?[]const f32,
    mat_opt: ?*const tensor_mod.WeightMatrix,
    dims2d: ?[2]usize,
    target_q: quant.QuantType,
) !void {
    if (mat_opt) |w| {
        if (w.bytes.len == 0) return;
        const use_q: quant.QuantType = if (target_q.blockElements() > 1 and (w.cols % target_q.blockElements() != 0)) .f16 else target_q;
        switch (use_q) {
            .f32, .f16, .bf16, .q8_0, .q5_1, .q5_0, .q4_1, .q4_0 => {},
            else => return error.UnsupportedQuantType,
        }
        const byte_len = w.rows * use_q.rowBytes(w.cols);
        try list.append(a, .{
            .name = try a.dupe(u8, name),
            .n_dims = 2,
            .ne = .{ @intCast(w.cols), @intCast(w.rows) },
            .qtype = use_q,
            .offset = cur_off.*,
            .byte_len = byte_len,
            .mat_src = w,
        });
        cur_off.* = (cur_off.* + byte_len + 31) & ~@as(u64, 31);
        return;
    }
    if (vec_opt) |v| {
        if (v.len == 0) return;
        const byte_len = v.len * 4;
        const n_dims: u32 = if (dims2d != null) 2 else 1;
        const ne: [2]u64 = if (dims2d) |d2| .{ @intCast(d2[1]), @intCast(d2[0]) } else .{ @intCast(v.len), 1 };
        try list.append(a, .{
            .name = try a.dupe(u8, name),
            .n_dims = n_dims,
            .ne = ne,
            .qtype = .f32,
            .offset = cur_off.*,
            .byte_len = byte_len,
            .vec_src = v,
        });
        cur_off.* = (cur_off.* + byte_len + 31) & ~@as(u64, 31);
    }
}

/// Serialize a `WhisperModel` into a 32-byte-aligned GGUF v3 (`.gguf`) container with optional
/// parallel SIMD quantization (`f32`, `f16`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`).
pub fn saveToBytes(allocator: std.mem.Allocator, m: *const wm_mod.WhisperModel, target_q: quant.QuantType) ![]u8 {
    var tensors: std.ArrayList(GgufWriteTensor) = .empty;
    defer {
        for (tensors.items) |t| allocator.free(t.name);
        tensors.deinit(allocator);
    }

    const h = m.hparams;
    var cur_off: u64 = 0;

    try collectTensor(allocator, &tensors, &cur_off, "encoder.conv1.weight", null, &m.e_conv1_w, null, .f16);
    try collectTensor(allocator, &tensors, &cur_off, "encoder.conv1.bias", m.e_conv1_b, null, null, .f32);
    try collectTensor(allocator, &tensors, &cur_off, "encoder.conv2.weight", null, &m.e_conv2_w, null, .f16);
    try collectTensor(allocator, &tensors, &cur_off, "encoder.conv2.bias", m.e_conv2_b, null, null, .f32);
    try collectTensor(allocator, &tensors, &cur_off, "encoder.positional_embedding", m.e_pe, null, .{ h.n_audio_ctx, h.n_audio_state }, .f32);
    try collectTensor(allocator, &tensors, &cur_off, "encoder.ln_post.weight", m.e_ln_post_w, null, null, .f32);
    try collectTensor(allocator, &tensors, &cur_off, "encoder.ln_post.bias", m.e_ln_post_b, null, null, .f32);

    try collectTensor(allocator, &tensors, &cur_off, "decoder.positional_embedding", m.d_pe, null, .{ h.n_text_ctx, h.n_text_state }, .f32);
    try collectTensor(allocator, &tensors, &cur_off, "decoder.token_embedding.weight", null, &m.d_te, null, target_q);
    try collectTensor(allocator, &tensors, &cur_off, "decoder.ln.weight", m.d_ln_w, null, null, .f32);
    try collectTensor(allocator, &tensors, &cur_off, "decoder.ln.bias", m.d_ln_b, null, null, .f32);

    var nbuf: [96]u8 = undefined;
    for (m.e_layers, 0..) |*l, i| {
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn_ln.weight", .{i}) catch unreachable, l.attn_ln_w, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn_ln.bias", .{i}) catch unreachable, l.attn_ln_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.query.weight", .{i}) catch unreachable, null, &l.attn_q_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.query.bias", .{i}) catch unreachable, l.attn_q_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.key.weight", .{i}) catch unreachable, null, &l.attn_k_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.value.weight", .{i}) catch unreachable, null, &l.attn_v_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.value.bias", .{i}) catch unreachable, l.attn_v_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.out.weight", .{i}) catch unreachable, null, &l.attn_out_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.out.bias", .{i}) catch unreachable, l.attn_out_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp_ln.weight", .{i}) catch unreachable, l.mlp_ln_w, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp_ln.bias", .{i}) catch unreachable, l.mlp_ln_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp.0.weight", .{i}) catch unreachable, null, &l.mlp_0_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp.0.bias", .{i}) catch unreachable, l.mlp_0_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp.2.weight", .{i}) catch unreachable, null, &l.mlp_2_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp.2.bias", .{i}) catch unreachable, l.mlp_2_b, null, null, .f32);
    }

    for (m.d_layers, 0..) |*l, i| {
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn_ln.weight", .{i}) catch unreachable, l.attn_ln_w, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn_ln.bias", .{i}) catch unreachable, l.attn_ln_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.query.weight", .{i}) catch unreachable, null, &l.attn_q_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.query.bias", .{i}) catch unreachable, l.attn_q_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.key.weight", .{i}) catch unreachable, null, &l.attn_k_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.value.weight", .{i}) catch unreachable, null, &l.attn_v_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.value.bias", .{i}) catch unreachable, l.attn_v_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.out.weight", .{i}) catch unreachable, null, &l.attn_out_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.out.bias", .{i}) catch unreachable, l.attn_out_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn_ln.weight", .{i}) catch unreachable, l.cross_ln_w, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn_ln.bias", .{i}) catch unreachable, l.cross_ln_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.query.weight", .{i}) catch unreachable, null, &l.cross_q_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.query.bias", .{i}) catch unreachable, l.cross_q_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.key.weight", .{i}) catch unreachable, null, &l.cross_k_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.value.weight", .{i}) catch unreachable, null, &l.cross_v_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.value.bias", .{i}) catch unreachable, l.cross_v_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.out.weight", .{i}) catch unreachable, null, &l.cross_out_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.out.bias", .{i}) catch unreachable, l.cross_out_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp_ln.weight", .{i}) catch unreachable, l.mlp_ln_w, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp_ln.bias", .{i}) catch unreachable, l.mlp_ln_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp.0.weight", .{i}) catch unreachable, null, &l.mlp_0_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp.0.bias", .{i}) catch unreachable, l.mlp_0_b, null, null, .f32);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp.2.weight", .{i}) catch unreachable, null, &l.mlp_2_w, null, target_q);
        try collectTensor(allocator, &tensors, &cur_off, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp.2.bias", .{i}) catch unreachable, l.mlp_2_b, null, null, .f32);
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    out.ensureTotalCapacity(allocator, @as(usize, @intCast(cur_off)) + 2 * 1024 * 1024) catch {};

    // GGUF v3 header
    try out.appendSlice(allocator, &GGUF_MAGIC);
    try appendU32(allocator, &out, 3); // version 3
    try appendU64(allocator, &out, tensors.items.len);
    const kv_count: u64 = 13;
    try appendU64(allocator, &out, kv_count);

    // Metadata KV pairs
    try appendKvStr(allocator, &out, "general.architecture", "whisper");
    try appendKvU32(allocator, &out, "general.alignment", 32);
    try appendKvU32(allocator, &out, "whisper.audio_ctx", h.n_audio_ctx);
    try appendKvU32(allocator, &out, "whisper.audio_state", h.n_audio_state);
    try appendKvU32(allocator, &out, "whisper.audio_head", h.n_audio_head);
    try appendKvU32(allocator, &out, "whisper.audio_layer", h.n_audio_layer);
    try appendKvU32(allocator, &out, "whisper.text_ctx", h.n_text_ctx);
    try appendKvU32(allocator, &out, "whisper.text_state", h.n_text_state);
    try appendKvU32(allocator, &out, "whisper.text_head", h.n_text_head);
    try appendKvU32(allocator, &out, "whisper.text_layer", h.n_text_layer);
    try appendKvU32(allocator, &out, "whisper.n_mels", h.n_mels);
    try appendKvU32(allocator, &out, "whisper.n_vocab", h.n_vocab);
    // tokenizer.ggml.tokens array
    try appendGgufStr(allocator, &out, "tokenizer.ggml.tokens");
    try appendU32(allocator, &out, 9); // GGUF_TYPE_ARRAY
    try appendU32(allocator, &out, 8); // element type STRING
    try appendU64(allocator, &out, m.tokenizer.tokens.len);
    for (m.tokenizer.tokens) |tok| try appendGgufStr(allocator, &out, tok);

    // Tensor info table
    for (tensors.items) |t| {
        try appendGgufStr(allocator, &out, t.name);
        try appendU32(allocator, &out, t.n_dims);
        for (0..t.n_dims) |d| try appendU64(allocator, &out, t.ne[d]);
        try appendU32(allocator, &out, @backingInt(t.qtype));
        try appendU64(allocator, &out, t.offset);
    }

    // Align to 32-byte data section boundary
    try padAlign(allocator, &out, 32);
    const data_base = out.items.len;

    // Write 32-byte aligned payloads (parallel SIMD quantization for 2D matrices!)
    const total_data: usize = @intCast(cur_off);
    const data_slice = try out.addManyAsSlice(allocator, total_data);
    @memset(data_slice, 0);

    for (tensors.items) |t| {
        const dst = out.items[data_base + @as(usize, @intCast(t.offset)) ..][0..t.byte_len];
        if (t.vec_src) |v| {
            @memcpy(dst, std.mem.sliceAsBytes(v));
        } else if (t.mat_src) |w| {
            if (t.qtype == w.qtype) {
                @memcpy(dst, w.bytes);
            } else {
                const rb = t.qtype.rowBytes(w.cols);
                if (w.cols <= 8192 and w.rows >= 64) {
                    const QCtx = struct { w: *const tensor_mod.WeightMatrix, use_q: quant.QuantType, rb: usize, dst: []u8 };
                    var qctx = QCtx{ .w = w, .use_q = t.qtype, .rb = rb, .dst = dst };
                    thread_pool.parallelFor(w.rows, 32, @min(thread_pool.MaxWorkers, 4), @ptrCast(&qctx), struct {
                        fn run(raw: *anyopaque, r: usize) void {
                            const c: *const QCtx = @ptrCast(@alignCast(raw));
                            var row_buf: [8192]f32 = undefined;
                            const row_f32 = row_buf[0..c.w.cols];
                            const row_dst = c.dst[r * c.rb .. (r + 1) * c.rb];
                            quant.dequantizeRow(c.w.qtype, c.w.rowSlice(r), row_f32);
                            switch (c.use_q) {
                                .f32 => @memcpy(row_dst, std.mem.sliceAsBytes(row_f32)),
                                .f16 => quant.quantizeRowF16(row_f32, row_dst),
                                .bf16 => quant.quantizeRowBF16(row_f32, row_dst),
                                .q8_0 => quant.quantizeRowQ8_0(row_f32, row_dst),
                                .q5_1 => quant.quantizeRowQ5_1(row_f32, row_dst),
                                .q5_0 => quant.quantizeRowQ5_0(row_f32, row_dst),
                                .q4_1 => quant.quantizeRowQ4_1(row_f32, row_dst),
                                .q4_0 => quant.quantizeRowQ4_0(row_f32, row_dst),
                                else => unreachable,
                            }
                        }
                    }.run);
                } else {
                    const row_f32 = try allocator.alloc(f32, w.cols);
                    defer allocator.free(row_f32);
                    for (0..w.rows) |r| {
                        const row_dst = dst[r * rb .. (r + 1) * rb];
                        quant.dequantizeRow(w.qtype, w.rowSlice(r), row_f32);
                        switch (t.qtype) {
                            .f32 => @memcpy(row_dst, std.mem.sliceAsBytes(row_f32)),
                            .f16 => quant.quantizeRowF16(row_f32, row_dst),
                            .bf16 => quant.quantizeRowBF16(row_f32, row_dst),
                            .q8_0 => quant.quantizeRowQ8_0(row_f32, row_dst),
                            .q5_1 => quant.quantizeRowQ5_1(row_f32, row_dst),
                            .q5_0 => quant.quantizeRowQ5_0(row_f32, row_dst),
                            .q4_1 => quant.quantizeRowQ4_1(row_f32, row_dst),
                            .q4_0 => quant.quantizeRowQ4_0(row_f32, row_dst),
                            else => unreachable,
                        }
                    }
                }
            }
        }
    }

    return out.toOwnedSlice(allocator);
}

test "GGUF header magic detection, corrupt rejection, and GGUF v3 Q5_1 round-trip" {
    const a = std.testing.allocator;
    try std.testing.expect(isGguf("GGUF\x03\x00\x00\x00"));
    try std.testing.expect(!isGguf("ggml"));
    try std.testing.expectError(error.InvalidModel, loadFromBytes(a, "GGUF\x03\x00\x00\x00"));

    var synth = try wm_mod.initSynthetic(a, .{
        .n_vocab = 128,
        .n_audio_ctx = 16,
        .n_audio_state = 32,
        .n_audio_head = 2,
        .n_audio_layer = 1,
        .n_text_ctx = 16,
        .n_text_state = 32,
        .n_text_head = 2,
        .n_text_layer = 1,
        .n_mels = 80,
    });
    defer synth.deinit(a);

    const blob = try saveToBytes(a, &synth, .q5_1);
    var reloaded = try loadFromBytesBorrowed(a, blob);
    reloaded.backing = .{ .heap = blob };
    defer reloaded.deinit(a);
    try std.testing.expectEqual(@as(u32, 128), reloaded.hparams.n_vocab);
    try std.testing.expectEqual(@as(u32, 32), reloaded.hparams.n_audio_state);
    try std.testing.expectEqual(quant.QuantType.q5_1, reloaded.d_te.qtype);
    try std.testing.expect(!reloaded.d_te.owned);

    // Also verify GGUF v3 BF16 round-trip
    const bf_blob = try saveToBytes(a, &synth, .bf16);
    var bf_reloaded = try loadFromBytesBorrowed(a, bf_blob);
    bf_reloaded.backing = .{ .heap = bf_blob };
    defer bf_reloaded.deinit(a);
    try std.testing.expectEqual(quant.QuantType.bf16, bf_reloaded.d_te.qtype);
}
