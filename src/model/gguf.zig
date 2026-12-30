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
    start: usize = 0,
    end: usize = 0,
};

pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !wm_mod.WhisperModel {
    return loadWithOptions(allocator, bytes, .{});
}

/// Zero-copy GGUF loader: borrows aligned 2D quantized weights directly from `bytes` (e.g. mmap)
/// and immutable vocabulary strings. Keep the backing bytes alive for the full model lifetime.
pub fn loadFromBytesBorrowed(allocator: std.mem.Allocator, bytes: []const u8) !wm_mod.WhisperModel {
    return loadWithOptions(allocator, bytes, .{ .borrow_weights = true });
}

pub const Diagnostics = struct {
    descriptor: ?usize = null,
    expected_bytes: usize = 0,
    available_bytes: usize = 0,
    declared_alignment: ?u32 = null,
    token_copy_bytes: usize = 0,
};
pub const LoadOptions = struct {
    borrow_weights: bool = false,
    strict_alignment: bool = false,
    diagnostics: ?*Diagnostics = null,
};

const Range = struct {
    first: usize,
    limit: usize,
    index: usize,
    fn less(_: void, x: Range, y: Range) bool {
        return x.first < y.first or (x.first == y.first and x.index < y.index);
    }
};
fn validateRanges(ranges: []Range, info: *Diagnostics) !void {
    std.mem.sort(Range, ranges, {}, Range.less);
    var end: usize = 0;
    for (ranges) |r| {
        // This loader assigns independent Whisper parameters. Shared slices
        // have no alias metadata and are not a supported representation.
        if (r.first < end) {
            info.descriptor = r.index;
            info.expected_bytes = r.limit - r.first;
            info.available_bytes = 0;
            return error.OverlappingTensors;
        }
        end = r.limit;
    }
}
pub fn loadWithOptions(allocator: std.mem.Allocator, bytes: []const u8, opts: LoadOptions) !wm_mod.WhisperModel {
    var fallback: Diagnostics = .{};
    const info = opts.diagnostics orelse &fallback;
    info.* = .{};
    const borrow_weights = opts.borrow_weights;
    if (!isGguf(bytes) or bytes.len < 24 or bytes.len > ggml.max_model_bytes) return error.InvalidModel;
    var r = Reader{ .data = bytes, .pos = 4 };

    const version = try r.readU32();
    if (version < 2 or version > 3) return error.UnsupportedFormat;
    const tensor_count_u64 = try r.readU64();
    const kv_count_u64 = try r.readU64();
    if (tensor_count_u64 > 10_000 or kv_count_u64 > 10_000) return error.InvalidModel;

    var hp = wm_mod.HParams{};
    var alignment: usize = 32;
    // Preserve the source filter bank. Recomputing the Slaney coefficients
    // can change a close token decision even with identical Q8 matrices.
    var filters: []f32 = &.{};
    errdefer allocator.free(filters);
    var raw_tokens: ?[][]const u8 = null;
    var declared_vocab: ?u32 = null;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(allocator);
    var token_slab: ?[]u8 = null;
    errdefer {
        if (token_slab) |slab| allocator.free(slab);
        if (raw_tokens) |toks| {
            // Token bytes are either in the slab above or borrowed.
            allocator.free(toks);
        }
    }

    for (0..@intCast(kv_count_u64)) |_| {
        const key = try r.readStr();
        const vtype = try r.readU32();

        if (std.mem.eql(u8, key, "general.alignment") or std.mem.eql(u8, key, "tokenizer.ggml.tokens") or std.mem.startsWith(u8, key, "whisper.")) {
            if ((try seen.getOrPut(allocator, key)).found_existing) return error.DuplicateMetadata;
        }
        if (std.mem.eql(u8, key, "general.alignment")) {
            const declared = try r.readIntValue(vtype);
            info.declared_alignment = declared;
            if (opts.strict_alignment and (declared == 0 or !std.math.isPowerOfTwo(declared))) return error.InvalidAlignment;
            alignment = @max(1, declared);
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
            declared_vocab = try r.readIntValue(vtype);
        } else if (std.mem.eql(u8, key, "whisper.mel_filters")) {
            if (filters.len != 0 or vtype != 9 or try r.readU32() != 6) return error.InvalidMelFilters;
            const len = try r.readU64();
            if (len == 0 or len > 256 * @import("../audio/mel.zig").N_FREQ_BINS) return error.InvalidMelFilters;
            filters = try allocator.alloc(f32, @intCast(len));
            for (filters) |*coeff| {
                coeff.* = @bitCast(try r.readU32());
                if (!std.math.isFinite(coeff.*)) return error.InvalidMelFilters;
            }
        } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
            const elem_type = try r.readU32();
            const count = try r.readU64();
            if (raw_tokens != null or elem_type != 8 or count > 200_000) return error.InvalidModel;
            const n_tok: usize = @intCast(count);
            const toks = try allocator.alloc([]const u8, n_tok);
            errdefer allocator.free(toks);
            for (toks) |*piece| piece.* = try r.readStr();
            raw_tokens = toks;
            hp.n_vocab = @intCast(count);
        } else {
            try r.skipValue(vtype);
        }
    }

    if (declared_vocab) |count| if (count != hp.n_vocab) return error.VocabularySizeMismatch;
    const n_tensors: usize = @intCast(tensor_count_u64);
    const descs = try allocator.alloc(TensorDesc, n_tensors);
    defer allocator.free(descs);
    for (0..n_tensors) |i| {
        const name = try r.readStr();
        const ndims_u32 = try r.readU32();
        if (ndims_u32 == 0 or ndims_u32 > 3) return error.InvalidModel;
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

    const ranges = try allocator.alloc(Range, descs.len);
    defer allocator.free(ranges);
    for (descs, 0..) |*d, index| {
        info.descriptor = index;
        info.expected_bytes = 0;
        info.available_bytes = 0;
        if (opts.strict_alignment and d.offset % alignment != 0) return error.InvalidAlignment;
        const cols = if (d.n_dims == 3) d.ne[0] * d.ne[1] else d.ne[0];
        const rows = if (d.n_dims == 3) d.ne[2] else d.ne[1];
        const size = try std.math.mul(usize, rows, d.qtype.rowBytes(cols));
        info.expected_bytes = size;
        d.start = std.math.add(usize, data_base, d.offset) catch return error.InvalidModel;
        info.available_bytes = bytes.len -| d.start;
        if (size > info.available_bytes) return error.InvalidModel;
        d.end = d.start + size;
        ranges[index] = .{ .first = d.start, .limit = d.end, .index = index };
    }
    info.descriptor = null;
    info.expected_bytes = 0;
    info.available_bytes = 0;
    try validateRanges(ranges, info);
    var model = blk: {
        const toks = raw_tokens orelse return error.MissingVocabulary;
        if (!borrow_weights) {
            var total: usize = 0;
            for (toks) |piece| total += piece.len;
            const slab = try allocator.alloc(u8, @max(total, 1));
            info.token_copy_bytes = total;
            var start: usize = 0;
            for (toks) |*piece| {
                const dst = slab[start..][0..piece.len];
                @memcpy(dst, piece.*);
                piece.* = dst;
                start += dst.len;
            }
            token_slab = slab;
        }
        var tokenizer = try tok_mod.Tokenizer.initFromSlab(allocator, toks, token_slab, hp.n_vocab);
        tokenizer.borrowed_tokens = borrow_weights;
        raw_tokens = null;
        token_slab = null;
        errdefer tokenizer.deinit(allocator);
        const result = try wm_mod.WhisperModel.initEmpty(allocator, hp, tokenizer, filters);
        filters = &.{};
        break :blk result;
    };
    errdefer model.deinit(allocator);

    for (descs) |d| {
        const cols: usize = if (d.n_dims == 3) d.ne[0] * d.ne[1] else d.ne[0];
        const rows: usize = if (d.n_dims == 3) d.ne[2] else if (d.n_dims == 2) d.ne[1] else 1;
        const nelements = d.ne[0] * d.ne[1] * d.ne[2] * d.ne[3];
        try assignGgufTensor(allocator, &model, d.name, d.qtype, rows, cols, nelements, bytes[d.start..d.end], borrow_weights);
    }

    try model.validate();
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
    var buf = std.Io.Writer.Allocating.init(allocator);
    defer buf.deinit();
    try saveToWriter(allocator, m, target_q, &buf.writer);
    return buf.toOwnedSlice();
}

pub fn saveToWriter(allocator: std.mem.Allocator, m: *const wm_mod.WhisperModel, target_q: quant.QuantType, writer: *std.Io.Writer) !void {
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
    defer out.deinit(allocator);
    // GGUF v3 header
    try out.appendSlice(allocator, &GGUF_MAGIC);
    try appendU32(allocator, &out, 3); // version 3
    try appendU64(allocator, &out, tensors.items.len);
    const kv_count: u64 = if (m.mel_filters.len == 0) 13 else 14;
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
    if (m.mel_filters.len != 0) {
        try appendGgufStr(allocator, &out, "whisper.mel_filters");
        try appendU32(allocator, &out, 9);
        try appendU32(allocator, &out, 6); // FLOAT32
        try appendU64(allocator, &out, m.mel_filters.len);
        for (m.mel_filters) |coeff| try appendU32(allocator, &out, @bitCast(coeff));
    }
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
    try writer.writeAll(out.items);
    const zeros: [32]u8 = @splat(0);
    for (tensors.items) |t| {
        if (t.vec_src) |v| {
            try writer.writeAll(std.mem.sliceAsBytes(v));
        } else if (t.mat_src) |w| {
            try ggml.writeMatrix(allocator, writer, w, t.qtype);
        }
        try writer.writeAll(zeros[0 .. (32 - t.byte_len % 32) % 32]);
    }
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

    synth.mel_filters[0] = 0.000125;
    const blob = try saveToBytes(a, &synth, .q5_1);
    var reloaded = try loadFromBytesBorrowed(a, blob);
    reloaded.backing = .{ .heap = blob };
    defer reloaded.deinit(a);
    try std.testing.expectEqual(@as(u32, 128), reloaded.hparams.n_vocab);
    try std.testing.expectEqual(@as(u32, 32), reloaded.hparams.n_audio_state);
    try std.testing.expectEqual(quant.QuantType.q5_1, reloaded.d_te.qtype);
    try std.testing.expect(!reloaded.d_te.owned);
    try std.testing.expectEqualSlices(f32, synth.mel_filters, reloaded.mel_filters);
    for (synth.tokenizer.tokens, reloaded.tokenizer.tokens) |left, right| try std.testing.expectEqualSlices(u8, left, right);

    try std.testing.expect(reloaded.tokenizer.borrowed_tokens);
    try std.testing.expect(reloaded.tokenizer.token_slab == null);
    for (reloaded.tokenizer.tokens) |piece| if (piece.len != 0) {
        try std.testing.expect(@intFromPtr(piece.ptr) >= @intFromPtr(blob.ptr) and @intFromPtr(piece.ptr) + piece.len <= @intFromPtr(blob.ptr) + blob.len);
    };
    var copied = try loadFromBytes(a, blob);
    defer copied.deinit(a);
    var payload: usize = 0;
    for (reloaded.tokenizer.tokens, copied.tokenizer.tokens) |borrowed, owned| {
        payload += borrowed.len;
        try std.testing.expectEqualStrings(borrowed, owned);
    }
    try std.testing.expectEqual(@max(payload, 1), copied.tokenizer.token_slab.?.len);
    const invalid = try a.dupe(u8, blob);
    defer a.free(invalid);
    const offset = std.mem.indexOf(u8, invalid, "whisper.n_vocab").? + "whisper.n_vocab".len + 4;
    std.mem.writeInt(u32, invalid[offset..][0..4], 129, .little);
    var diagnostic: Diagnostics = .{};
    const inspected = LoadOptions{ .diagnostics = &diagnostic, .strict_alignment = true };
    try std.testing.expectError(error.VocabularySizeMismatch, loadWithOptions(a, invalid, inspected));
    try std.testing.expectEqual(0, diagnostic.token_copy_bytes);
    // Move the declaration after the token array without changing the payload offset.
    const start = offset - "whisper.n_vocab".len - 12;
    const record_size = offset + 4 - start;
    var token_end = std.mem.indexOf(u8, blob, "tokenizer.ggml.tokens").? + "tokenizer.ggml.tokens".len + 16;
    for (reloaded.tokenizer.tokens) |token| token_end += 8 + token.len;
    @memcpy(invalid[start .. token_end - record_size], blob[offset + 4 .. token_end]);
    @memcpy(invalid[token_end - record_size .. token_end], blob[start .. offset + 4]);
    std.mem.writeInt(u32, invalid[token_end - 4 ..][0..4], 129, .little);
    try std.testing.expectError(error.VocabularySizeMismatch, loadWithOptions(a, invalid, inspected));
    try std.testing.expectEqual(0, diagnostic.token_copy_bytes);
    @memcpy(invalid, blob);
    const field = std.mem.indexOf(u8, invalid, "general.alignment").? + "general.alignment".len + 4;
    @memcpy(invalid[field - 4 - "general.alignment".len .. field - 4], "ignored.alignment");
    var omitted = try loadWithOptions(a, invalid, inspected);
    omitted.deinit(a);
    @memcpy(invalid, blob);
    std.mem.writeInt(u32, invalid[field..][0..4], 0, .little);
    try std.testing.expectError(error.InvalidAlignment, loadWithOptions(a, invalid, inspected));
    try std.testing.expectError(error.InvalidModel, loadWithOptions(a, blob[0 .. blob.len - 1], inspected));
    try std.testing.expect(diagnostic.descriptor != null and diagnostic.expected_bytes > diagnostic.available_bytes);
    @memcpy(invalid, blob);
    const duplicate = std.mem.indexOf(u8, invalid, "whisper.audio_layer").?;
    @memcpy(invalid[duplicate..][0.."whisper.audio_state".len], "whisper.audio_state");
    try std.testing.expectError(error.DuplicateMetadata, loadFromBytesBorrowed(a, invalid));
    // Also verify GGUF v3 BF16 round-trip
    const bf_blob = try saveToBytes(a, &synth, .bf16);
    var bf_reloaded = try loadFromBytesBorrowed(a, bf_blob);
    bf_reloaded.backing = .{ .heap = bf_blob };
    defer bf_reloaded.deinit(a);
    try std.testing.expectEqual(quant.QuantType.bf16, bf_reloaded.d_te.qtype);
}

test "tensor intervals reject exact and partial aliases but allow adjacency" {
    var info: Diagnostics = .{};
    var spans = [_]Range{ .{ .first = 12, .limit = 24, .index = 0 }, .{ .first = 0, .limit = 12, .index = 1 } };
    try validateRanges(&spans, &info);
    spans[1].first = 11;
    try std.testing.expectError(error.OverlappingTensors, validateRanges(&spans, &info));
    spans[1] = spans[0];
    try std.testing.expectError(error.OverlappingTensors, validateRanges(&spans, &info));
}
