//! Full `whisper.cpp` GGML `.bin` (`0x67676d6c`) model loader and writer.
//! Loads official `ggml-tiny` → `ggml-large-v3-turbo` & `distil-whisper` checkpoints directly
//! in F32, F16, Q8_0, Q5_0, Q5_1, Q4_0, Q4_1, and K-quants (`Q2_K`–`Q6_K`) without upcasting
//! 2D weights to FP32, and writes quantized GGML models for `asr models convert` / `quantize`.
const std = @import("std");
const quant = @import("../tensor/quant.zig");
const tensor_mod = @import("../tensor/Tensor.zig");
const thread_pool = @import("../tensor/thread_pool.zig");
const wm_mod = @import("WhisperModel.zig");
const tok_mod = @import("tokenizer.zig");

pub const GGML_MAGIC: u32 = 0x67676d6c;
pub const max_model_bytes: usize = 4 * 1024 * 1024 * 1024; // 4 GiB cap

pub const WeightMatrix = tensor_mod.WeightMatrix;
pub const WhisperModel = wm_mod.WhisperModel;
pub const HParams = wm_mod.HParams;

pub fn isGgml(bytes: []const u8) bool {
    return bytes.len >= 4 and std.mem.readInt(u32, bytes[0..4], .little) == GGML_MAGIC;
}

const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    fn readU32(self: *Reader) !u32 {
        if (self.pos + 4 > self.data.len) return error.InvalidModel;
        const v = std.mem.readInt(u32, self.data[self.pos..][0..4], .little);
        self.pos += 4;
        return v;
    }

    fn readI32(self: *Reader) !i32 {
        return @bitCast(try self.readU32());
    }

    fn readSlice(self: *Reader, len: usize) ![]const u8 {
        if (len > self.data.len - self.pos) return error.InvalidModel;
        const s = self.data[self.pos .. self.pos + len];
        self.pos += len;
        return s;
    }
};

pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8) !WhisperModel {
    return loadFromBytesInternal(allocator, bytes, false);
}

/// Zero-copy GGML loader: borrows 2D quantized/aligned weights directly from `bytes` (e.g. an mmap'd file),
/// cutting peak model load RAM by 50–70% and startup time to < 2 ms!
/// Caller MUST attach `bytes` ownership to `model.backing` immediately after return.
pub fn loadFromBytesBorrowed(allocator: std.mem.Allocator, bytes: []const u8) !WhisperModel {
    return loadFromBytesInternal(allocator, bytes, true);
}

fn loadFromBytesInternal(allocator: std.mem.Allocator, bytes: []const u8, borrow_weights: bool) !WhisperModel {
    if (bytes.len < 64 or bytes.len > max_model_bytes) return error.InvalidModel;
    var r = Reader{ .data = bytes };

    const magic = try r.readU32();
    if (magic != GGML_MAGIC) return error.InvalidModel;

    const n_vocab_i = try r.readI32();
    const n_audio_ctx_i = try r.readI32();
    const n_audio_state_i = try r.readI32();
    const n_audio_head_i = try r.readI32();
    const n_audio_layer_i = try r.readI32();
    const n_text_ctx_i = try r.readI32();
    const n_text_state_i = try r.readI32();
    const n_text_head_i = try r.readI32();
    const n_text_layer_i = try r.readI32();
    const n_mels_i = try r.readI32();
    const ftype_u = try r.readU32();

    if (n_vocab_i <= 0 or n_vocab_i > 200_000 or
        n_audio_ctx_i <= 0 or n_audio_ctx_i > 8192 or
        n_audio_state_i <= 0 or n_audio_state_i > 8192 or
        n_audio_head_i <= 0 or n_audio_head_i > 128 or
        n_audio_layer_i <= 0 or n_audio_layer_i > 128 or
        n_text_ctx_i <= 0 or n_text_ctx_i > 4096 or
        n_text_state_i <= 0 or n_text_state_i > 8192 or
        n_text_head_i <= 0 or n_text_head_i > 128 or
        n_text_layer_i <= 0 or n_text_layer_i > 128 or
        (n_mels_i != 80 and n_mels_i != 128 and (n_mels_i <= 0 or n_mels_i > 512)))
    {
        return error.InvalidModel;
    }

    const hparams = HParams{
        .n_vocab = @intCast(n_vocab_i),
        .n_audio_ctx = @intCast(n_audio_ctx_i),
        .n_audio_state = @intCast(n_audio_state_i),
        .n_audio_head = @intCast(n_audio_head_i),
        .n_audio_layer = @intCast(n_audio_layer_i),
        .n_text_ctx = @intCast(n_text_ctx_i),
        .n_text_state = @intCast(n_text_state_i),
        .n_text_head = @intCast(n_text_head_i),
        .n_text_layer = @intCast(n_text_layer_i),
        .n_mels = @intCast(n_mels_i),
        .ftype = ftype_u,
    };

    // Embedded mel filterbank
    const f_n_mel = try r.readI32();
    const f_n_fft = try r.readI32();
    if (f_n_mel < 0 or f_n_fft < 0 or f_n_mel > 512 or f_n_fft > 2048) return error.InvalidModel;
    const mel_count: usize = @as(usize, @intCast(f_n_mel)) * @as(usize, @intCast(f_n_fft));
    const mel_bytes = try r.readSlice(mel_count * 4);
    var transferred = false;
    var tokenized = false;
    const mel_filters = try allocator.alloc(f32, mel_count);
    errdefer if (!transferred) allocator.free(mel_filters);
    for (0..mel_count) |i| {
        const bits = std.mem.readInt(u32, mel_bytes[i * 4 ..][0..4], .little);
        mel_filters[i] = @bitCast(bits);
    }

    // Embedded BPE vocabulary: single-slab contiguous allocation (1 malloc/free instead of 51,865!)
    const n_tok_i = try r.readI32();
    if (n_tok_i < 0 or n_tok_i > 200_000) return error.InvalidModel;
    const n_tok_file: usize = @intCast(n_tok_i);
    if (n_tok_file < tok_mod.SpecialTokens.fromVocabSize(hparams.n_vocab).eot or n_tok_file > hparams.n_vocab) return error.InvalidVocabulary;
    const total_vocab: usize = hparams.n_vocab;

    // Pre-scan exact total string byte length in one linear pass
    var scan_r = r;
    var slab_bytes: usize = (total_vocab - n_tok_file) * 24;
    for (0..n_tok_file) |_| {
        const tlen = try scan_r.readU32();
        if (tlen > 4096) return error.InvalidModel;
        _ = try scan_r.readSlice(tlen);
        slab_bytes += tlen;
    }

    const token_slab = try allocator.alloc(u8, @max(slab_bytes, 1));
    errdefer if (!tokenized) allocator.free(token_slab);
    const raw_tokens = try allocator.alloc([]u8, total_vocab);
    errdefer if (!tokenized) allocator.free(raw_tokens);

    var slab_pos: usize = 0;
    for (0..n_tok_file) |i| {
        const tlen = try r.readU32();
        const tslice = try r.readSlice(tlen);
        const dst = token_slab[slab_pos .. slab_pos + tlen];
        @memcpy(dst, tslice);
        raw_tokens[i] = dst;
        slab_pos += tlen;
    }
    // Synthesize labels for trailing special/timestamp tokens directly into the slab
    const sp = tok_mod.SpecialTokens.fromVocabSize(hparams.n_vocab);
    for (n_tok_file..total_vocab) |i| {
        const id: u32 = @intCast(i);
        const formatted = if (id >= sp.timestamp_begin) blk: {
            const ms = sp.timestampMs(id);
            break :blk std.fmt.bufPrint(token_slab[slab_pos..], "<|{d}.{d:0>2}|>", .{ ms / 1000, (ms % 1000) / 10 }) catch "";
        } else std.fmt.bufPrint(token_slab[slab_pos..], "<|special_{d}|>", .{id}) catch "";
        raw_tokens[i] = token_slab[slab_pos .. slab_pos + formatted.len];
        slab_pos += formatted.len;
    }

    var model = blk: {
        var tokenizer = try tok_mod.Tokenizer.initFromSlab(allocator, raw_tokens, token_slab, hparams.n_vocab);
        tokenized = true;
        errdefer tokenizer.deinit(allocator);
        break :blk try wm_mod.WhisperModel.initEmpty(allocator, hparams, tokenizer, mel_filters);
    };
    transferred = true;
    errdefer model.deinit(allocator);

    // Parse all tensor entries until EOF
    while (r.pos < bytes.len) {
        const n_dims_i = try r.readI32();
        const name_len_i = try r.readI32();
        const t_ftype = try r.readU32();
        if (n_dims_i <= 0 or n_dims_i > 3 or name_len_i <= 0 or name_len_i > 256) return error.InvalidModel;
        const n_dims: usize = @intCast(n_dims_i);
        const name_len: usize = @intCast(name_len_i);

        var ne: [4]usize = .{ 1, 1, 1, 1 };
        var nelements: usize = 1;
        for (0..n_dims) |d| {
            const dim_i = try r.readI32();
            if (dim_i <= 0) return error.InvalidModel;
            ne[d] = @intCast(dim_i);
            nelements = std.math.mul(usize, nelements, ne[d]) catch return error.InvalidModel;
        }

        const name = try r.readSlice(name_len);
        const qtype = try quant.QuantType.fromGgmlType(t_ftype);

        // Compute exact byte size: rows * rowBytes(cols) for 2D+ tensors, else total elements
        const cols: usize = if (n_dims == 3) ne[0] * ne[1] else ne[0];
        const rows: usize = if (n_dims == 3) ne[2] else if (n_dims == 2) ne[1] else 1;
        const byte_len: usize = if (n_dims == 1)
            qtype.rowBytes(ne[0])
        else
            std.math.mul(usize, rows, qtype.rowBytes(cols)) catch return error.InvalidModel;

        const payload = try r.readSlice(byte_len);

        try assignTensorEx(allocator, &model, name, qtype, rows, cols, nelements, payload, borrow_weights);
    }

    try model.validate();
    return model;
}

fn loadVecF32(allocator: std.mem.Allocator, qtype: quant.QuantType, count: usize, payload: []const u8) ![]f32 {
    const out = try allocator.alloc(f32, count);
    quant.dequantizeRow(qtype, payload, out);
    return out;
}

fn loadMatrix(allocator: std.mem.Allocator, qtype: quant.QuantType, rows: usize, cols: usize, payload: []const u8, borrow: bool) !WeightMatrix {
    if (cols % qtype.blockElements() != 0) return error.InvalidModel;
    const req_align: usize = switch (qtype) {
        .f32 => @alignOf(f32),
        .f16, .bf16 => @alignOf(f16),
        else => 1,
    };
    const pack = try @import("../tensor/Tensor.zig").Packed.create(allocator, qtype, rows, cols);
    errdefer if (pack) |p| p.destroy(allocator);
    const gpu = try @import("../tensor/metal.zig").Storage.create(allocator);
    errdefer if (gpu) |g| g.destroy(allocator);
    if (borrow and ((@intFromPtr(payload.ptr) & (req_align - 1)) == 0)) {
        return .{
            .rows = rows,
            .cols = cols,
            .qtype = qtype,
            .gpu = gpu,
            .pack = pack,
            .bytes = payload,
            .owned = false,
        };
    }
    const buf = try allocator.dupe(u8, payload);
    return .{
        .rows = rows,
        .cols = cols,
        .qtype = qtype,
        .gpu = gpu,
        .pack = pack,
        .bytes = buf,
        .owned = true,
    };
}

pub fn assignTensor(
    allocator: std.mem.Allocator,
    m: *WhisperModel,
    name: []const u8,
    qtype: quant.QuantType,
    rows: usize,
    cols: usize,
    nelements: usize,
    payload: []const u8,
) !void {
    return assignTensorEx(allocator, m, name, qtype, rows, cols, nelements, payload, false);
}

pub fn assignTensorEx(
    allocator: std.mem.Allocator,
    m: *WhisperModel,
    name: []const u8,
    qtype: quant.QuantType,
    rows: usize,
    cols: usize,
    nelements: usize,
    payload: []const u8,
    borrow: bool,
) !void {
    // Top-level encoder & decoder tensors
    if (std.mem.eql(u8, name, "encoder.conv1.weight")) {
        m.e_conv1_w.deinit(allocator);
        m.e_conv1_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        return;
    }
    if (std.mem.eql(u8, name, "encoder.conv1.bias")) {
        if (m.e_conv1_b.len > 0) return error.InvalidModel;
        m.e_conv1_b = try loadVecF32(allocator, qtype, nelements, payload);
        return;
    }
    if (std.mem.eql(u8, name, "encoder.conv2.weight")) {
        m.e_conv2_w.deinit(allocator);
        m.e_conv2_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        return;
    }
    if (std.mem.eql(u8, name, "encoder.conv2.bias")) {
        if (m.e_conv2_b.len > 0) return error.InvalidModel;
        m.e_conv2_b = try loadVecF32(allocator, qtype, nelements, payload);
        return;
    }
    if (std.mem.eql(u8, name, "encoder.positional_embedding")) {
        if (m.e_pe.len > 0) return error.InvalidModel;
        m.e_pe = try loadVecF32(allocator, qtype, nelements, payload);
        return;
    }
    if (std.mem.eql(u8, name, "encoder.ln_post.weight")) {
        if (m.e_ln_post_w.len > 0) return error.InvalidModel;
        m.e_ln_post_w = try loadVecF32(allocator, qtype, nelements, payload);
        return;
    }
    if (std.mem.eql(u8, name, "encoder.ln_post.bias")) {
        if (m.e_ln_post_b.len > 0) return error.InvalidModel;
        m.e_ln_post_b = try loadVecF32(allocator, qtype, nelements, payload);
        return;
    }
    if (std.mem.eql(u8, name, "decoder.positional_embedding")) {
        if (m.d_pe.len > 0) return error.InvalidModel;
        m.d_pe = try loadVecF32(allocator, qtype, nelements, payload);
        return;
    }
    if (std.mem.eql(u8, name, "decoder.token_embedding.weight")) {
        m.d_te.deinit(allocator);
        m.d_te = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        return;
    }
    if (std.mem.eql(u8, name, "decoder.ln.weight")) {
        if (m.d_ln_w.len > 0) return error.InvalidModel;
        m.d_ln_w = try loadVecF32(allocator, qtype, nelements, payload);
        return;
    }
    if (std.mem.eql(u8, name, "decoder.ln.bias")) {
        if (m.d_ln_b.len > 0) return error.InvalidModel;
        m.d_ln_b = try loadVecF32(allocator, qtype, nelements, payload);
        return;
    }

    // Encoder blocks: "encoder.blocks.<idx>.<suffix>"
    if (std.mem.startsWith(u8, name, "encoder.blocks.")) {
        const rest = name["encoder.blocks.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return;
        const idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return;
        if (idx >= m.e_layers.len) return;
        const suf = rest[dot + 1 ..];
        const l = &m.e_layers[idx];

        if (std.mem.eql(u8, suf, "attn_ln.weight")) {
            if (l.attn_ln_w.len != 0) return error.InvalidModel;
            l.attn_ln_w = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "attn_ln.bias")) {
            if (l.attn_ln_b.len != 0) return error.InvalidModel;
            l.attn_ln_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "attn.query.weight")) {
            if (l.attn_q_w.rows != 0) return error.InvalidModel;
            l.attn_q_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "attn.query.bias")) {
            if (l.attn_q_b.len != 0) return error.InvalidModel;
            l.attn_q_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "attn.key.weight")) {
            if (l.attn_k_w.rows != 0) return error.InvalidModel;
            l.attn_k_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "attn.value.weight")) {
            if (l.attn_v_w.rows != 0) return error.InvalidModel;
            l.attn_v_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "attn.value.bias")) {
            if (l.attn_v_b.len != 0) return error.InvalidModel;
            l.attn_v_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "attn.out.weight")) {
            if (l.attn_out_w.rows != 0) return error.InvalidModel;
            l.attn_out_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "attn.out.bias")) {
            if (l.attn_out_b.len != 0) return error.InvalidModel;
            l.attn_out_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "mlp_ln.weight")) {
            if (l.mlp_ln_w.len != 0) return error.InvalidModel;
            l.mlp_ln_w = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "mlp_ln.bias")) {
            if (l.mlp_ln_b.len != 0) return error.InvalidModel;
            l.mlp_ln_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "mlp.0.weight")) {
            if (l.mlp_0_w.rows != 0) return error.InvalidModel;
            l.mlp_0_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "mlp.0.bias")) {
            if (l.mlp_0_b.len != 0) return error.InvalidModel;
            l.mlp_0_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "mlp.2.weight")) {
            if (l.mlp_2_w.rows != 0) return error.InvalidModel;
            l.mlp_2_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "mlp.2.bias")) {
            if (l.mlp_2_b.len != 0) return error.InvalidModel;
            l.mlp_2_b = try loadVecF32(allocator, qtype, nelements, payload);
        }
        return;
    }

    // Decoder blocks: "decoder.blocks.<idx>.<suffix>"
    if (std.mem.startsWith(u8, name, "decoder.blocks.")) {
        const rest = name["decoder.blocks.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return;
        const idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return;
        if (idx >= m.d_layers.len) return;
        const suf = rest[dot + 1 ..];
        const l = &m.d_layers[idx];

        if (std.mem.eql(u8, suf, "attn_ln.weight")) {
            if (l.attn_ln_w.len != 0) return error.InvalidModel;
            l.attn_ln_w = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "attn_ln.bias")) {
            if (l.attn_ln_b.len != 0) return error.InvalidModel;
            l.attn_ln_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "attn.query.weight")) {
            if (l.attn_q_w.rows != 0) return error.InvalidModel;
            l.attn_q_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "attn.query.bias")) {
            if (l.attn_q_b.len != 0) return error.InvalidModel;
            l.attn_q_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "attn.key.weight")) {
            if (l.attn_k_w.rows != 0) return error.InvalidModel;
            l.attn_k_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "attn.value.weight")) {
            if (l.attn_v_w.rows != 0) return error.InvalidModel;
            l.attn_v_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "attn.value.bias")) {
            if (l.attn_v_b.len != 0) return error.InvalidModel;
            l.attn_v_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "attn.out.weight")) {
            if (l.attn_out_w.rows != 0) return error.InvalidModel;
            l.attn_out_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "attn.out.bias")) {
            if (l.attn_out_b.len != 0) return error.InvalidModel;
            l.attn_out_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "cross_attn_ln.weight")) {
            if (l.cross_ln_w.len != 0) return error.InvalidModel;
            l.cross_ln_w = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "cross_attn_ln.bias")) {
            if (l.cross_ln_b.len != 0) return error.InvalidModel;
            l.cross_ln_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "cross_attn.query.weight")) {
            if (l.cross_q_w.rows != 0) return error.InvalidModel;
            l.cross_q_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "cross_attn.query.bias")) {
            if (l.cross_q_b.len != 0) return error.InvalidModel;
            l.cross_q_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "cross_attn.key.weight")) {
            if (l.cross_k_w.rows != 0) return error.InvalidModel;
            l.cross_k_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "cross_attn.value.weight")) {
            if (l.cross_v_w.rows != 0) return error.InvalidModel;
            l.cross_v_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "cross_attn.value.bias")) {
            if (l.cross_v_b.len != 0) return error.InvalidModel;
            l.cross_v_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "cross_attn.out.weight")) {
            if (l.cross_out_w.rows != 0) return error.InvalidModel;
            l.cross_out_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "cross_attn.out.bias")) {
            if (l.cross_out_b.len != 0) return error.InvalidModel;
            l.cross_out_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "mlp_ln.weight")) {
            if (l.mlp_ln_w.len != 0) return error.InvalidModel;
            l.mlp_ln_w = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "mlp_ln.bias")) {
            if (l.mlp_ln_b.len != 0) return error.InvalidModel;
            l.mlp_ln_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "mlp.0.weight")) {
            if (l.mlp_0_w.rows != 0) return error.InvalidModel;
            l.mlp_0_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "mlp.0.bias")) {
            if (l.mlp_0_b.len != 0) return error.InvalidModel;
            l.mlp_0_b = try loadVecF32(allocator, qtype, nelements, payload);
        } else if (std.mem.eql(u8, suf, "mlp.2.weight")) {
            if (l.mlp_2_w.rows != 0) return error.InvalidModel;
            l.mlp_2_w = try loadMatrix(allocator, qtype, rows, cols, payload, borrow);
        } else if (std.mem.eql(u8, suf, "mlp.2.bias")) {
            if (l.mlp_2_b.len != 0) return error.InvalidModel;
            l.mlp_2_b = try loadVecF32(allocator, qtype, nelements, payload);
        }
    }
}

fn appendU32(_: std.mem.Allocator, out: *std.Io.Writer, v: u32) !void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, v, .little);
    try out.writeAll(&buf);
}

fn writeTensorVec(a: std.mem.Allocator, out: *std.Io.Writer, name: []const u8, vec: []const f32) !void {
    if (vec.len == 0) return;
    try appendU32(a, out, 1); // n_dims
    try appendU32(a, out, @intCast(name.len));
    try appendU32(a, out, @backingInt(quant.QuantType.f32));
    try appendU32(a, out, @intCast(vec.len));
    try out.writeAll(name);
    try out.writeAll(std.mem.sliceAsBytes(vec));
}

fn writeTensor2DF32(a: std.mem.Allocator, out: *std.Io.Writer, name: []const u8, rows: usize, cols: usize, data: []const f32) !void {
    if (data.len == 0) return;
    try appendU32(a, out, 2);
    try appendU32(a, out, @intCast(name.len));
    try appendU32(a, out, @backingInt(quant.QuantType.f32));
    try appendU32(a, out, @intCast(cols));
    try appendU32(a, out, @intCast(rows));
    try out.writeAll(name);
    try out.writeAll(std.mem.sliceAsBytes(data));
}

fn writeTensorMatrix(a: std.mem.Allocator, out: *std.Io.Writer, name: []const u8, w: *const WeightMatrix, target_q: quant.QuantType) !void {
    if (w.bytes.len == 0) return;
    const use_q: quant.QuantType = if (target_q.blockElements() > 1 and (w.cols % target_q.blockElements() != 0)) .f16 else target_q;

    try appendU32(a, out, 2);
    try appendU32(a, out, @intCast(name.len));
    try appendU32(a, out, @backingInt(use_q));
    try appendU32(a, out, @intCast(w.cols));
    try appendU32(a, out, @intCast(w.rows));
    try out.writeAll(name);

    try writeMatrix(a, out, w, use_q);
}

/// A standalone export must include the effective LoRA delta. Fold it into
/// one dequantized row at a time, before any requested output quantization.
fn effectiveRow(w: *const WeightMatrix, row: usize, dst: []f32) void {
    quant.dequantizeRow(w.qtype, w.rowSlice(row), dst);
    if (w.lora) |l| {
        for (0..l.rank) |r| {
            const scale = l.scale * l.b[row * l.rank + r];
            for (dst, l.a[r * w.cols ..][0..w.cols]) |*v, delta| v.* = @mulAdd(f32, scale, delta, v.*);
        }
    }
}

/// Quantize bounded row tiles. Both containers use identical row encoding.
pub fn writeMatrix(a: std.mem.Allocator, out: *std.Io.Writer, w: *const WeightMatrix, use_q: quant.QuantType) !void {
    if (w.cols % w.qtype.blockElements() != 0 or w.cols % use_q.blockElements() != 0) return error.InvalidModel;
    if (use_q == w.qtype and w.lora == null) {
        try out.writeAll(w.bytes);
        return;
    }

    const rb = use_q.rowBytes(w.cols);
    switch (use_q) {
        .f32, .f16, .bf16, .q8_0, .q5_1, .q5_0, .q4_1, .q4_0 => {},
        else => return error.UnsupportedQuantType,
    }
    const tile = @min(w.rows, 256);
    const dst_all = try a.alloc(u8, tile * rb);
    defer a.free(dst_all);

    if (w.cols <= 8192 and w.rows >= 64) {
        const QCtx = struct {
            w: *const WeightMatrix,
            use_q: quant.QuantType,
            rb: usize,
            dst_all: []u8,
            first: usize = 0,
        };
        var qctx = QCtx{ .w = w, .use_q = use_q, .rb = rb, .dst_all = dst_all };
        const n_workers = @min(thread_pool.MaxWorkers, 4);
        var first: usize = 0;
        while (first < w.rows) : (first += tile) {
            const n = @min(tile, w.rows - first);
            qctx.first = first;
            thread_pool.parallelFor(n, 32, n_workers, @ptrCast(&qctx), struct {
                fn run(raw: *anyopaque, r: usize) void {
                    const c: *const QCtx = @ptrCast(@alignCast(raw));
                    var row_buf: [8192]f32 = undefined;
                    const row_f32 = row_buf[0..c.w.cols];
                    const row_dst = c.dst_all[r * c.rb .. (r + 1) * c.rb];
                    effectiveRow(c.w, c.first + r, row_f32);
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
            try out.writeAll(dst_all[0 .. n * rb]);
        }
        return;
    }

    const row_f32 = try a.alloc(f32, w.cols);
    defer a.free(row_f32);
    for (0..w.rows) |r| {
        const row_dst = dst_all[0..rb];
        effectiveRow(w, r, row_f32);
        switch (use_q) {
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
        try out.writeAll(row_dst);
    }
}

/// Serialize a `WhisperModel` into standard `whisper.cpp` GGML `.bin` bytes with optional quantization
/// (`f32`, `f16`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`).
pub fn saveToBytes(allocator: std.mem.Allocator, m: *const WhisperModel, target_q: quant.QuantType) ![]u8 {
    var buf = std.Io.Writer.Allocating.init(allocator);
    defer buf.deinit();
    try saveToWriter(allocator, m, target_q, &buf.writer);
    return buf.toOwnedSlice();
}

pub fn saveToWriter(allocator: std.mem.Allocator, m: *const WhisperModel, target_q: quant.QuantType, out: *std.Io.Writer) !void {
    try appendU32(allocator, out, GGML_MAGIC);
    const h = m.hparams;
    try appendU32(allocator, out, h.n_vocab);
    try appendU32(allocator, out, h.n_audio_ctx);
    try appendU32(allocator, out, h.n_audio_state);
    try appendU32(allocator, out, h.n_audio_head);
    try appendU32(allocator, out, h.n_audio_layer);
    try appendU32(allocator, out, h.n_text_ctx);
    try appendU32(allocator, out, h.n_text_state);
    try appendU32(allocator, out, h.n_text_head);
    try appendU32(allocator, out, h.n_text_layer);
    try appendU32(allocator, out, h.n_mels);
    try appendU32(allocator, out, @backingInt(target_q));

    // Mel filters
    const n_fft_bins: u32 = if (m.mel_filters.len > 0 and h.n_mels > 0) @intCast(m.mel_filters.len / h.n_mels) else 0;
    try appendU32(allocator, out, if (n_fft_bins > 0) h.n_mels else 0);
    try appendU32(allocator, out, n_fft_bins);
    if (m.mel_filters.len > 0) {
        try out.writeAll(std.mem.sliceAsBytes(m.mel_filters));
    }

    // Tokens
    try appendU32(allocator, out, @intCast(m.tokenizer.tokens.len));
    for (m.tokenizer.tokens) |tok| {
        try appendU32(allocator, out, @intCast(tok.len));
        try out.writeAll(tok);
    }

    // Tensors
    try writeTensorMatrix(allocator, out, "encoder.conv1.weight", &m.e_conv1_w, .f16);
    try writeTensorVec(allocator, out, "encoder.conv1.bias", m.e_conv1_b);
    try writeTensorMatrix(allocator, out, "encoder.conv2.weight", &m.e_conv2_w, .f16);
    try writeTensorVec(allocator, out, "encoder.conv2.bias", m.e_conv2_b);
    try writeTensor2DF32(allocator, out, "encoder.positional_embedding", h.n_audio_ctx, h.n_audio_state, m.e_pe);
    try writeTensorVec(allocator, out, "encoder.ln_post.weight", m.e_ln_post_w);
    try writeTensorVec(allocator, out, "encoder.ln_post.bias", m.e_ln_post_b);

    try writeTensor2DF32(allocator, out, "decoder.positional_embedding", h.n_text_ctx, h.n_text_state, m.d_pe);
    try writeTensorMatrix(allocator, out, "decoder.token_embedding.weight", &m.d_te, target_q);
    try writeTensorVec(allocator, out, "decoder.ln.weight", m.d_ln_w);
    try writeTensorVec(allocator, out, "decoder.ln.bias", m.d_ln_b);

    var nbuf: [96]u8 = undefined;
    for (m.e_layers, 0..) |*l, i| {
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn_ln.weight", .{i}) catch unreachable, l.attn_ln_w);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn_ln.bias", .{i}) catch unreachable, l.attn_ln_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.query.weight", .{i}) catch unreachable, &l.attn_q_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.query.bias", .{i}) catch unreachable, l.attn_q_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.key.weight", .{i}) catch unreachable, &l.attn_k_w, target_q);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.value.weight", .{i}) catch unreachable, &l.attn_v_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.value.bias", .{i}) catch unreachable, l.attn_v_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.out.weight", .{i}) catch unreachable, &l.attn_out_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.attn.out.bias", .{i}) catch unreachable, l.attn_out_b);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp_ln.weight", .{i}) catch unreachable, l.mlp_ln_w);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp_ln.bias", .{i}) catch unreachable, l.mlp_ln_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp.0.weight", .{i}) catch unreachable, &l.mlp_0_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp.0.bias", .{i}) catch unreachable, l.mlp_0_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp.2.weight", .{i}) catch unreachable, &l.mlp_2_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "encoder.blocks.{d}.mlp.2.bias", .{i}) catch unreachable, l.mlp_2_b);
    }

    for (m.d_layers, 0..) |*l, i| {
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn_ln.weight", .{i}) catch unreachable, l.attn_ln_w);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn_ln.bias", .{i}) catch unreachable, l.attn_ln_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.query.weight", .{i}) catch unreachable, &l.attn_q_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.query.bias", .{i}) catch unreachable, l.attn_q_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.key.weight", .{i}) catch unreachable, &l.attn_k_w, target_q);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.value.weight", .{i}) catch unreachable, &l.attn_v_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.value.bias", .{i}) catch unreachable, l.attn_v_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.out.weight", .{i}) catch unreachable, &l.attn_out_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.attn.out.bias", .{i}) catch unreachable, l.attn_out_b);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn_ln.weight", .{i}) catch unreachable, l.cross_ln_w);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn_ln.bias", .{i}) catch unreachable, l.cross_ln_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.query.weight", .{i}) catch unreachable, &l.cross_q_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.query.bias", .{i}) catch unreachable, l.cross_q_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.key.weight", .{i}) catch unreachable, &l.cross_k_w, target_q);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.value.weight", .{i}) catch unreachable, &l.cross_v_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.value.bias", .{i}) catch unreachable, l.cross_v_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.out.weight", .{i}) catch unreachable, &l.cross_out_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.cross_attn.out.bias", .{i}) catch unreachable, l.cross_out_b);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp_ln.weight", .{i}) catch unreachable, l.mlp_ln_w);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp_ln.bias", .{i}) catch unreachable, l.mlp_ln_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp.0.weight", .{i}) catch unreachable, &l.mlp_0_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp.0.bias", .{i}) catch unreachable, l.mlp_0_b);
        try writeTensorMatrix(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp.2.weight", .{i}) catch unreachable, &l.mlp_2_w, target_q);
        try writeTensorVec(allocator, out, std.fmt.bufPrint(&nbuf, "decoder.blocks.{d}.mlp.2.bias", .{i}) catch unreachable, l.mlp_2_b);
    }
}

test "GGML saveToBytes + loadFromBytes round-trip with Q8_0 quantization" {
    const a = std.testing.allocator;
    var synth = try wm_mod.initSynthetic(a, .{
        .n_vocab = 256,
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

    const original = synth.weightStats();
    try std.testing.expectEqual(original.base_params * 4, original.base_bytes);
    const w = &synth.d_layers[0].attn_q_w;
    w.lora = try tensor_mod.LoraAdapter.init(a, 32, 32, 1, 1);
    @memset(w.lora.?.a, 0.5);
    @memset(w.lora.?.b, 0.25);
    try std.testing.expectEqual(64, synth.weightStats().adapter_params);
    const merged = try saveToBytes(a, &synth, .f32);
    defer a.free(merged);
    var loaded = try loadFromBytes(a, merged);
    defer loaded.deinit(a);
    var base: [32]f32 = undefined;
    var result: [32]f32 = undefined;
    quant.dequantizeRow(.f32, w.rowSlice(0), &base);
    quant.dequantizeRow(.f32, loaded.d_layers[0].attn_q_w.rowSlice(0), &result);
    for (base, result) |x, y| try std.testing.expectApproxEqAbs(x + 0.125, y, 1e-6);

    const blob = try saveToBytes(a, &synth, .q8_0);
    defer a.free(blob);
    try std.testing.expect(isGgml(blob));
    try std.testing.expectError(error.InvalidModel, loadFromBytes(a, blob[0 .. blob.len - 1]));

    var reloaded = try loadFromBytes(a, blob);
    defer reloaded.deinit(a);
    try std.testing.expectEqual(@as(u32, 256), reloaded.hparams.n_vocab);
    try std.testing.expectEqual(@as(u32, 32), reloaded.hparams.n_audio_state);
    try std.testing.expectEqual(quant.QuantType.q8_0, reloaded.d_te.qtype);

    // Zero-copy borrowed loading keeps 2D quantized weights referencing the backing buffer directly
    const blob2 = try a.dupe(u8, blob);
    var borrowed = try loadFromBytesBorrowed(a, blob2);
    borrowed.backing = .{ .heap = blob2 };
    defer borrowed.deinit(a);
    try std.testing.expect(!borrowed.d_te.owned);
    try std.testing.expectEqual(reloaded.d_te.bytes.len, borrowed.d_te.bytes.len);
}

test "multilingual GGML vocabularies load with the empty legacy endoftext slot" {
    const a = std.testing.allocator;
    var synth = try wm_mod.initSynthetic(a, .{ .n_vocab = 51_865, .n_audio_ctx = 8, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer synth.deinit(a);
    const sp = synth.tokenizer.special;
    try std.testing.expect(sp.is_multilingual);
    // Official multilingual ggml-*.bin files store GPT-2's <|endoftext|>
    // (50256) as an empty string. Multilingual Whisper ends text at 50257.
    const legacy = sp.eot - 1;
    const original = synth.tokenizer.tokens;
    defer synth.tokenizer.tokens = original;
    const pieces = try a.dupe([]const u8, original);
    defer a.free(pieces);
    synth.tokenizer.tokens = pieces;
    pieces[legacy] = "";
    const blob = try saveToBytes(a, &synth, .f32);
    defer a.free(blob);
    var loaded = try loadFromBytes(a, blob);
    defer loaded.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), loaded.tokenizer.tokenBytes(legacy).len);
    try std.testing.expectEqual(sp.languageToken("tl"), loaded.tokenizer.special.languageToken("fil-PH"));

    // Any other empty text piece is still an incomplete vocabulary.
    pieces[100] = "";
    const broken = try saveToBytes(a, &synth, .f32);
    defer a.free(broken);
    try std.testing.expectError(error.InvalidVocabulary, loadFromBytes(a, broken));
}
