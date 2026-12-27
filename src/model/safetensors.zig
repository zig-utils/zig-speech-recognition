//! HuggingFace `.safetensors` reader & writer (F32, F16, BF16) supporting:
//! - Single-file and sharded HuggingFace Whisper checkpoints (`openai/whisper-*`, `distil-whisper/*`)
//! - Silero VAD v5 `.safetensors` weights
//! - LoRA adapter `.safetensors` checkpoints (`--lora` load & `asr train` export)
const std = @import("std");
const quant = @import("../tensor/quant.zig");
const tensor_mod = @import("../tensor/Tensor.zig");
const wm_mod = @import("WhisperModel.zig");
const tok_mod = @import("tokenizer.zig");
const ggml = @import("ggml.zig");

pub const max_header_bytes: usize = 32 * 1024 * 1024;
pub const max_file_bytes: usize = 4 * 1024 * 1024 * 1024;

pub const TensorEntry = struct {
    name: []const u8,
    dtype: quant.QuantType,
    shape: []usize,
    data_start: usize,
    data_end: usize,
};

pub const ParsedSafetensors = struct {
    data_base: usize,
    entries: std.StringHashMap(TensorEntry),
    metadata: std.StringHashMap([]const u8),
    doc: std.json.Parsed(std.json.Value),

    pub fn deinit(self: *ParsedSafetensors, allocator: std.mem.Allocator) void {
        var it = self.entries.valueIterator();
        while (it.next()) |e| allocator.free(e.shape);
        self.entries.deinit();
        self.metadata.deinit();
        self.doc.deinit();
    }
};

pub fn isSafetensors(bytes: []const u8) bool {
    if (bytes.len < 10) return false;
    const hdr_len = std.mem.readInt(u64, bytes[0..8], .little);
    return hdr_len >= 2 and hdr_len <= max_header_bytes and 8 + hdr_len <= bytes.len and bytes[8] == '{';
}

pub fn parseDtype(s: []const u8) !quant.QuantType {
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    return error.UnsupportedDtype;
}

pub fn parseHeader(allocator: std.mem.Allocator, bytes: []const u8) !ParsedSafetensors {
    if (!isSafetensors(bytes) or bytes.len > max_file_bytes) return error.InvalidModel;
    const hdr_len: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
    const json_slice = bytes[8 .. 8 + hdr_len];
    const data_base = 8 + hdr_len;
    const payload_len = bytes.len - data_base;

    const doc = std.json.parseFromSlice(std.json.Value, allocator, json_slice, .{}) catch return error.InvalidModel;
    errdefer doc.deinit();
    if (doc.value != .object) return error.InvalidModel;

    var entries = std.StringHashMap(TensorEntry).init(allocator);
    errdefer {
        var vit = entries.valueIterator();
        while (vit.next()) |e| allocator.free(e.shape);
        entries.deinit();
    }
    var metadata = std.StringHashMap([]const u8).init(allocator);
    errdefer metadata.deinit();

    var it = doc.value.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) {
            if (kv.value_ptr.* == .object) {
                var mit = kv.value_ptr.object.iterator();
                while (mit.next()) |mkv| {
                    if (mkv.value_ptr.* == .string) {
                        try metadata.put(mkv.key_ptr.*, mkv.value_ptr.string);
                    }
                }
            }
            continue;
        }
        if (kv.value_ptr.* != .object) return error.InvalidModel;
        const obj = kv.value_ptr.object;
        const dtype_v = obj.get("dtype") orelse return error.InvalidModel;
        const shape_v = obj.get("shape") orelse return error.InvalidModel;
        const off_v = obj.get("data_offsets") orelse return error.InvalidModel;
        if (dtype_v != .string or shape_v != .array or off_v != .array or off_v.array.items.len != 2) return error.InvalidModel;
        if (off_v.array.items[0] != .integer or off_v.array.items[1] != .integer) return error.InvalidModel;
        const s_i = off_v.array.items[0].integer;
        const e_i = off_v.array.items[1].integer;
        if (s_i < 0 or e_i < s_i) return error.InvalidModel;
        const s_off: usize = @intCast(s_i);
        const e_off: usize = @intCast(e_i);
        if (e_off > payload_len) return error.InvalidModel;

        const qtype = try parseDtype(dtype_v.string);
        const shape = try allocator.alloc(usize, shape_v.array.items.len);
        errdefer allocator.free(shape);
        var byte_count: usize = if (qtype == .f32) 4 else 2;
        for (shape_v.array.items, 0..) |dim, di| {
            if (dim != .integer or dim.integer < 0) return error.InvalidModel;
            if (dim.integer > std.math.maxInt(u32)) return error.InvalidModel;
            shape[di] = @intCast(dim.integer);
            byte_count = std.math.mul(usize, byte_count, shape[di]) catch return error.InvalidModel;
        }

        if (byte_count != e_off - s_off) return error.InvalidModel;
        try entries.put(kv.key_ptr.*, .{
            .name = kv.key_ptr.*,
            .dtype = qtype,
            .shape = shape,
            .data_start = data_base + s_off,
            .data_end = data_base + e_off,
        });
    }

    return .{
        .data_base = data_base,
        .entries = entries,
        .metadata = metadata,
        .doc = doc,
    };
}

/// Map a HuggingFace Whisper tensor name (`model.encoder.layers.0.self_attn.q_proj.weight`)
/// to our canonical GGML/Whisper name (`encoder.blocks.0.attn.query.weight`).
pub fn mapHfWhisperName(buf: []u8, hf_name: []const u8) ?[]const u8 {
    const name = if (std.mem.startsWith(u8, hf_name, "model.")) hf_name["model.".len..] else hf_name;

    if (std.mem.eql(u8, name, "encoder.conv1.weight")) return "encoder.conv1.weight";
    if (std.mem.eql(u8, name, "encoder.conv1.bias")) return "encoder.conv1.bias";
    if (std.mem.eql(u8, name, "encoder.conv2.weight")) return "encoder.conv2.weight";
    if (std.mem.eql(u8, name, "encoder.conv2.bias")) return "encoder.conv2.bias";
    if (std.mem.eql(u8, name, "encoder.embed_positions.weight")) return "encoder.positional_embedding";
    if (std.mem.eql(u8, name, "encoder.layer_norm.weight")) return "encoder.ln_post.weight";
    if (std.mem.eql(u8, name, "encoder.layer_norm.bias")) return "encoder.ln_post.bias";
    if (std.mem.eql(u8, name, "decoder.embed_tokens.weight")) return "decoder.token_embedding.weight";
    if (std.mem.eql(u8, name, "decoder.embed_positions.weight")) return "decoder.positional_embedding";
    if (std.mem.eql(u8, name, "decoder.layer_norm.weight")) return "decoder.ln.weight";
    if (std.mem.eql(u8, name, "decoder.layer_norm.bias")) return "decoder.ln.bias";

    if (std.mem.startsWith(u8, name, "encoder.layers.")) {
        const rest = name["encoder.layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const idx = rest[0..dot];
        const suf = rest[dot + 1 ..];
        const mapped: []const u8 =
            if (std.mem.eql(u8, suf, "self_attn_layer_norm.weight")) "attn_ln.weight" else if (std.mem.eql(u8, suf, "self_attn_layer_norm.bias")) "attn_ln.bias" else if (std.mem.eql(u8, suf, "self_attn.q_proj.weight")) "attn.query.weight" else if (std.mem.eql(u8, suf, "self_attn.q_proj.bias")) "attn.query.bias" else if (std.mem.eql(u8, suf, "self_attn.k_proj.weight")) "attn.key.weight" else if (std.mem.eql(u8, suf, "self_attn.v_proj.weight")) "attn.value.weight" else if (std.mem.eql(u8, suf, "self_attn.v_proj.bias")) "attn.value.bias" else if (std.mem.eql(u8, suf, "self_attn.out_proj.weight")) "attn.out.weight" else if (std.mem.eql(u8, suf, "self_attn.out_proj.bias")) "attn.out.bias" else if (std.mem.eql(u8, suf, "final_layer_norm.weight")) "mlp_ln.weight" else if (std.mem.eql(u8, suf, "final_layer_norm.bias")) "mlp_ln.bias" else if (std.mem.eql(u8, suf, "fc1.weight")) "mlp.0.weight" else if (std.mem.eql(u8, suf, "fc1.bias")) "mlp.0.bias" else if (std.mem.eql(u8, suf, "fc2.weight")) "mlp.2.weight" else if (std.mem.eql(u8, suf, "fc2.bias")) "mlp.2.bias" else return null;
        return std.fmt.bufPrint(buf, "encoder.blocks.{s}.{s}", .{ idx, mapped }) catch null;
    }

    if (std.mem.startsWith(u8, name, "decoder.layers.")) {
        const rest = name["decoder.layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const idx = rest[0..dot];
        const suf = rest[dot + 1 ..];
        const mapped: []const u8 =
            if (std.mem.eql(u8, suf, "self_attn_layer_norm.weight")) "attn_ln.weight" else if (std.mem.eql(u8, suf, "self_attn_layer_norm.bias")) "attn_ln.bias" else if (std.mem.eql(u8, suf, "self_attn.q_proj.weight")) "attn.query.weight" else if (std.mem.eql(u8, suf, "self_attn.q_proj.bias")) "attn.query.bias" else if (std.mem.eql(u8, suf, "self_attn.k_proj.weight")) "attn.key.weight" else if (std.mem.eql(u8, suf, "self_attn.v_proj.weight")) "attn.value.weight" else if (std.mem.eql(u8, suf, "self_attn.v_proj.bias")) "attn.value.bias" else if (std.mem.eql(u8, suf, "self_attn.out_proj.weight")) "attn.out.weight" else if (std.mem.eql(u8, suf, "self_attn.out_proj.bias")) "attn.out.bias" else if (std.mem.eql(u8, suf, "encoder_attn_layer_norm.weight")) "cross_attn_ln.weight" else if (std.mem.eql(u8, suf, "encoder_attn_layer_norm.bias")) "cross_attn_ln.bias" else if (std.mem.eql(u8, suf, "encoder_attn.q_proj.weight")) "cross_attn.query.weight" else if (std.mem.eql(u8, suf, "encoder_attn.q_proj.bias")) "cross_attn.query.bias" else if (std.mem.eql(u8, suf, "encoder_attn.k_proj.weight")) "cross_attn.key.weight" else if (std.mem.eql(u8, suf, "encoder_attn.v_proj.weight")) "cross_attn.value.weight" else if (std.mem.eql(u8, suf, "encoder_attn.v_proj.bias")) "cross_attn.value.bias" else if (std.mem.eql(u8, suf, "encoder_attn.out_proj.weight")) "cross_attn.out.weight" else if (std.mem.eql(u8, suf, "encoder_attn.out_proj.bias")) "cross_attn.out.bias" else if (std.mem.eql(u8, suf, "final_layer_norm.weight")) "mlp_ln.weight" else if (std.mem.eql(u8, suf, "final_layer_norm.bias")) "mlp_ln.bias" else if (std.mem.eql(u8, suf, "fc1.weight")) "mlp.0.weight" else if (std.mem.eql(u8, suf, "fc1.bias")) "mlp.0.bias" else if (std.mem.eql(u8, suf, "fc2.weight")) "mlp.2.weight" else if (std.mem.eql(u8, suf, "fc2.bias")) "mlp.2.bias" else return null;
        return std.fmt.bufPrint(buf, "decoder.blocks.{s}.{s}", .{ idx, mapped }) catch null;
    }

    // Already in canonical Whisper/GGML name format
    return name;
}

/// Infer Whisper HParams directly from HuggingFace tensor shapes when no external `config.json` is supplied.
fn inferHParams(parsed: *const ParsedSafetensors) !wm_mod.HParams {
    var hp = wm_mod.HParams{};
    var max_enc: usize = 0;
    var max_dec: usize = 0;
    var found_enc = false;
    var found_dec = false;

    var it = parsed.entries.valueIterator();
    while (it.next()) |e| {
        const name = if (std.mem.startsWith(u8, e.name, "model.")) e.name["model.".len..] else e.name;
        if (std.mem.eql(u8, name, "encoder.conv1.weight") and e.shape.len == 3) {
            hp.n_audio_state = @intCast(e.shape[0]);
            hp.n_mels = @intCast(e.shape[1]);
        } else if (std.mem.eql(u8, name, "encoder.embed_positions.weight") and e.shape.len == 2) {
            hp.n_audio_ctx = @intCast(e.shape[0]);
            hp.n_audio_state = @intCast(e.shape[1]);
        } else if (std.mem.eql(u8, name, "decoder.embed_tokens.weight") and e.shape.len == 2) {
            hp.n_vocab = @intCast(e.shape[0]);
            hp.n_text_state = @intCast(e.shape[1]);
        } else if (std.mem.eql(u8, name, "decoder.embed_positions.weight") and e.shape.len == 2) {
            hp.n_text_ctx = @intCast(e.shape[0]);
            hp.n_text_state = @intCast(e.shape[1]);
        } else if (std.mem.startsWith(u8, name, "encoder.layers.") or std.mem.startsWith(u8, name, "encoder.blocks.")) {
            const pref: usize = if (std.mem.startsWith(u8, name, "encoder.layers.")) 15 else 15;
            const rest = name[pref..];
            if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
                if (std.fmt.parseInt(usize, rest[0..dot], 10)) |idx| {
                    found_enc = true;
                    if (idx > max_enc) max_enc = idx;
                } else |_| {}
            }
        } else if (std.mem.startsWith(u8, name, "decoder.layers.") or std.mem.startsWith(u8, name, "decoder.blocks.")) {
            const pref: usize = 15;
            const rest = name[pref..];
            if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
                if (std.fmt.parseInt(usize, rest[0..dot], 10)) |idx| {
                    found_dec = true;
                    if (idx > max_dec) max_dec = idx;
                } else |_| {}
            }
        }
    }
    if (max_enc >= 128 or max_dec >= 128 or hp.n_vocab > 200000) return error.InvalidModel;
    if (found_enc) hp.n_audio_layer = @intCast(max_enc + 1);
    if (found_dec) hp.n_text_layer = @intCast(max_dec + 1);
    // Standard Whisper head_dim = 64
    hp.n_audio_head = @max(1, hp.n_audio_state / 64);
    hp.n_text_head = @max(1, hp.n_text_state / 64);
    return hp;
}

/// Load a Whisper model from a single `.safetensors` buffer (copies weight slices; caller may free `bytes`).
pub fn loadWhisperFromBytes(allocator: std.mem.Allocator, bytes: []const u8, vocab_json: ?[]const u8) !wm_mod.WhisperModel {
    return loadWhisperFromBytesInternal(allocator, bytes, vocab_json, false);
}

/// Zero-copy Safetensors loader borrowing weight slices directly from `bytes` (which must outlive
/// the returned `WhisperModel`, e.g., attached via `model.backing = .{ .mmap = ... }`).
pub fn loadWhisperFromBytesBorrowed(allocator: std.mem.Allocator, bytes: []const u8, vocab_json: ?[]const u8) !wm_mod.WhisperModel {
    return loadWhisperFromBytesInternal(allocator, bytes, vocab_json, true);
}

fn loadWhisperFromBytesInternal(allocator: std.mem.Allocator, bytes: []const u8, vocab_json: ?[]const u8, borrow: bool) !wm_mod.WhisperModel {
    var parsed = try parseHeader(allocator, bytes);
    defer parsed.deinit(allocator);

    const hp = try inferHParams(&parsed);
    var model = blk: {
        var tokenizer = try loadVocabJson(allocator, vocab_json orelse return error.MissingVocabulary, hp.n_vocab);
        errdefer tokenizer.deinit(allocator);
        for (tokenizer.tokens[0..tokenizer.special.eot]) |piece| if (piece.len == 0) return error.InvalidVocabulary;
        break :blk try wm_mod.WhisperModel.initEmpty(allocator, hp, tokenizer, &.{});
    };
    errdefer model.deinit(allocator);

    var name_buf: [128]u8 = undefined;
    var it = parsed.entries.valueIterator();
    while (it.next()) |e| {
        const canonical = mapHfWhisperName(&name_buf, e.name) orelse continue;
        const payload = bytes[e.data_start..e.data_end];
        var rows: usize = 1;
        var cols: usize = 1;
        var nelements: usize = 1;
        if (e.shape.len == 0 or e.shape.len > 3) return error.InvalidModel;
        for (e.shape) |d| nelements = std.math.mul(usize, nelements, d) catch return error.InvalidModel;
        if (e.shape.len == 1) {
            cols = e.shape[0];
        } else if (e.shape.len == 2) {
            rows = e.shape[0];
            cols = e.shape[1];
        } else if (e.shape.len == 3) {
            rows = e.shape[0];
            cols = e.shape[1] * e.shape[2];
        }
        try ggml.assignTensorEx(allocator, &model, canonical, e.dtype, rows, cols, nelements, payload, borrow);
    }
    try model.validate();
    return model;
}

/// Parse HuggingFace `vocab.json` (map of GPT-2 unicode token string -> integer id) into a
/// single-slab `Tokenizer` (1 contiguous allocation instead of 51,865 individual mallocs/frees!).
pub fn loadVocabJson(allocator: std.mem.Allocator, json_bytes: []const u8, n_vocab: u32) !tok_mod.Tokenizer {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return error.InvalidModel;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidModel;

    const total: usize = @max(@as(usize, n_vocab), parsed.value.object.count());
    const Span = struct { off: usize = 0, len: usize = 0, set: bool = false };
    const spans = try allocator.alloc(Span, total);
    defer allocator.free(spans);
    @memset(spans, .{});

    var slab_buf: std.ArrayList(u8) = .empty;
    errdefer slab_buf.deinit(allocator);
    try slab_buf.ensureTotalCapacity(allocator, total * 8);

    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .integer) continue;
        const id_i = kv.value_ptr.integer;
        if (id_i < 0 or id_i >= @as(i64, @intCast(total))) continue;
        const id: usize = @intCast(id_i);
        const decoded = try tok_mod.decodeGpt2BpeToken(allocator, kv.key_ptr.*);
        defer allocator.free(decoded);
        const off = slab_buf.items.len;
        try slab_buf.appendSlice(allocator, decoded);
        spans[id] = .{ .off = off, .len = decoded.len, .set = true };
    }

    const sp = tok_mod.SpecialTokens.fromVocabSize(n_vocab);
    var ts_tmp: [24]u8 = undefined;
    for (spans, 0..) |*slot, i| {
        if (!slot.set) {
            const id: u32 = @intCast(i);
            if (id >= sp.timestamp_begin) {
                const ms = sp.timestampMs(id);
                const s = std.fmt.bufPrint(&ts_tmp, "<|{d}.{d:0>2}|>", .{ ms / 1000, (ms % 1000) / 10 }) catch "";
                const off = slab_buf.items.len;
                try slab_buf.appendSlice(allocator, s);
                slot.* = .{ .off = off, .len = s.len, .set = true };
            }
        }
    }

    const token_slab = try slab_buf.toOwnedSlice(allocator);
    errdefer allocator.free(token_slab);
    const raw = try allocator.alloc([]u8, total);
    errdefer allocator.free(raw);
    for (spans, 0..) |s, i| {
        raw[i] = if (s.len > 0) token_slab[s.off .. s.off + s.len] else token_slab[0..0];
    }
    return tok_mod.Tokenizer.initFromSlab(allocator, raw, token_slab, n_vocab);
}

pub const WriterTensor = struct {
    name: []const u8,
    dtype: []const u8, // "F32" or "F16"
    shape: []const usize,
    bytes: []const u8,
};

/// Serialize arbitrary tensors + metadata into standard HuggingFace `.safetensors` bytes
/// (used for `asr models convert` and `asr train` LoRA adapter export).
pub fn writeSafetensors(
    allocator: std.mem.Allocator,
    tensors: []const WriterTensor,
    meta_kv: []const struct { k: []const u8, v: []const u8 },
) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);
    try hdr.append(allocator, '{');

    var first = true;
    if (meta_kv.len > 0) {
        try hdr.appendSlice(allocator, "\"__metadata__\":{");
        for (meta_kv, 0..) |kv, i| {
            if (i > 0) try hdr.append(allocator, ',');
            try appendJsonStr(allocator, &hdr, kv.k);
            try hdr.append(allocator, ':');
            try appendJsonStr(allocator, &hdr, kv.v);
        }
        try hdr.append(allocator, '}');
        first = false;
    }

    var offset: usize = 0;
    for (tensors) |t| {
        if (!first) try hdr.append(allocator, ',');
        first = false;
        try appendJsonStr(allocator, &hdr, t.name);
        try hdr.appendSlice(allocator, ":{\"dtype\":");
        try appendJsonStr(allocator, &hdr, t.dtype);
        try hdr.appendSlice(allocator, ",\"shape\":[");
        for (t.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(allocator, ',');
            try hdr.print(allocator, "{d}", .{d});
        }
        const end = offset + t.bytes.len;
        try hdr.print(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
        offset = end;
    }
    try hdr.append(allocator, '}');

    // Pad header JSON with spaces to 8-byte alignment
    while (hdr.items.len % 8 != 0) try hdr.append(allocator, ' ');

    const total = 8 + hdr.items.len + offset;
    const out = try allocator.alloc(u8, total);
    std.mem.writeInt(u64, out[0..8], @intCast(hdr.items.len), .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var pos = 8 + hdr.items.len;
    for (tensors) |t| {
        @memcpy(out[pos .. pos + t.bytes.len], t.bytes);
        pos += t.bytes.len;
    }
    return out;
}

fn appendJsonStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.ensureUnusedCapacity(a, s.len + 2);
    out.appendAssumeCapacity('"');
    var span_start: usize = 0;
    for (s, 0..) |c, i| {
        const esc: []const u8 = switch (c) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            else => continue,
        };
        if (i > span_start) try out.appendSlice(a, s[span_start..i]);
        try out.appendSlice(a, esc);
        span_start = i + 1;
    }
    if (span_start < s.len) try out.appendSlice(a, s[span_start..]);
    try out.append(a, '"');
}

/// Attach a LoRA adapter `.safetensors` checkpoint onto a loaded `WhisperModel` (`--lora`).
/// Expects tensor pairs `<target>.lora_a` `[rank, in]` and `<target>.lora_b` `[out, rank]`.
pub fn loadLoraAdapter(allocator: std.mem.Allocator, model: *wm_mod.WhisperModel, bytes: []const u8) !usize {
    var parsed = try parseHeader(allocator, bytes);
    defer parsed.deinit(allocator);

    if (parsed.metadata.get("format")) |fmt| {
        if (!std.mem.eql(u8, fmt, "zsr-lora-v1")) return error.UnsupportedAdapterFormat;
    }
    const alpha = try std.fmt.parseFloat(f32, parsed.metadata.get("lora_alpha") orelse return error.MissingLoraAlpha);
    const Pending = struct { target: *tensor_mod.WeightMatrix, adapter: tensor_mod.LoraAdapter };
    var pending: std.ArrayList(Pending) = .empty;
    defer pending.deinit(allocator);
    errdefer for (pending.items) |entry| entry.adapter.deinit(allocator);
    var it = parsed.entries.valueIterator();
    while (it.next()) |e| {
        if (!std.mem.endsWith(u8, e.name, ".lora_a")) continue;
        const prefix = e.name[0 .. e.name.len - ".lora_a".len];
        var b_name_buf: [160]u8 = undefined;
        const b_name = std.fmt.bufPrint(&b_name_buf, "{s}.lora_b", .{prefix}) catch return error.InvalidAdapterName;
        const eb = parsed.entries.get(b_name) orelse return error.MissingAdapterPair;
        if (e.shape.len != 2 or eb.shape.len != 2) return error.AdapterShapeMismatch;
        const rank = e.shape[0];
        try tensor_mod.LoraAdapter.validate(rank, alpha);
        const in_f = e.shape[1];
        const out_f = eb.shape[0];
        if (eb.shape[1] != rank) return error.AdapterShapeMismatch;

        const target_w = findTargetWeight(model, prefix) orelse return error.UnsupportedAdapterTarget;
        if (target_w.rows != out_f or target_w.cols != in_f) return error.AdapterShapeMismatch;

        const a_buf = try allocator.alloc(f32, rank * in_f);
        errdefer allocator.free(a_buf);
        quant.dequantizeRow(e.dtype, bytes[e.data_start..e.data_end], a_buf);

        const b_buf = try allocator.alloc(f32, out_f * rank);
        errdefer allocator.free(b_buf);
        quant.dequantizeRow(eb.dtype, bytes[eb.data_start..eb.data_end], b_buf);

        for (pending.items) |prior| if (prior.target == target_w) return error.DuplicateAdapter;
        try pending.append(allocator, .{ .target = target_w, .adapter = .{ .rank = rank, .scale = alpha / @as(f32, @floatFromInt(rank)), .a = a_buf, .b = b_buf } });
    }
    if (pending.items.len == 0) return error.NoMatchingAdapters;
    if (pending.items.len * 2 != parsed.entries.count()) return error.IncompleteAdapterSet;
    for (pending.items) |entry| {
        if (entry.target.lora) |*old| old.deinit(allocator);
        entry.target.lora = entry.adapter;
    }
    return pending.items.len;
}

fn findTargetWeight(m: *wm_mod.WhisperModel, prefix: []const u8) ?*tensor_mod.WeightMatrix {
    if (std.mem.startsWith(u8, prefix, "decoder.blocks.")) {
        const rest = prefix["decoder.blocks.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        if (idx >= m.d_layers.len) return null;
        const suf = rest[dot + 1 ..];
        const l = &m.d_layers[idx];
        if (std.mem.eql(u8, suf, "attn.query")) return &l.attn_q_w;
        if (std.mem.eql(u8, suf, "attn.value")) return &l.attn_v_w;
        if (std.mem.eql(u8, suf, "attn.out")) return &l.attn_out_w;
        if (std.mem.eql(u8, suf, "cross_attn.query")) return &l.cross_q_w;
        if (std.mem.eql(u8, suf, "cross_attn.value")) return &l.cross_v_w;
        if (std.mem.eql(u8, suf, "cross_attn.out")) return &l.cross_out_w;
    } else if (std.mem.startsWith(u8, prefix, "encoder.blocks.")) {
        const rest = prefix["encoder.blocks.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        const idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
        if (idx >= m.e_layers.len) return null;
        const suf = rest[dot + 1 ..];
        const l = &m.e_layers[idx];
        if (std.mem.eql(u8, suf, "attn.query")) return &l.attn_q_w;
        if (std.mem.eql(u8, suf, "attn.value")) return &l.attn_v_w;
        if (std.mem.eql(u8, suf, "attn.out")) return &l.attn_out_w;
    }
    return null;
}

test "safetensors write + parse + HF name mapping" {
    const a = std.testing.allocator;
    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings(
        "decoder.blocks.3.cross_attn.query.weight",
        mapHfWhisperName(&buf, "model.decoder.layers.3.encoder_attn.q_proj.weight").?,
    );

    const vals = [_]f32{ 1.0, -2.5, 3.25, 4.0 };
    const shape = [_]usize{ 2, 2 };
    const blob = try writeSafetensors(a, &.{.{
        .name = "test.w",
        .dtype = "F32",
        .shape = &shape,
        .bytes = std.mem.sliceAsBytes(&vals),
    }}, &.{.{ .k = "format", .v = "zsr" }});
    defer a.free(blob);

    try std.testing.expect(isSafetensors(blob));
    var parsed = try parseHeader(a, blob);
    defer parsed.deinit(a);
    try std.testing.expectEqualStrings("zsr", parsed.metadata.get("format").?);
    const e = parsed.entries.get("test.w").?;
    try std.testing.expectEqual(@as(usize, 2), e.shape[0]);
    try std.testing.expectEqual(@as(usize, 2), e.shape[1]);

    // Verify single-slab loadVocabJson
    var tok = try loadVocabJson(a, "{\"hello\":0,\"\\u0120world\":1}", 64);
    defer tok.deinit(a);
    try std.testing.expect(tok.token_slab != null);
    const dec = try tok.decode(a, &.{ 0, 1 });
    defer a.free(dec);
    try std.testing.expectEqualStrings("hello world", dec);
}

pub fn readVocabulary(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const vp = try std.fs.path.join(a, &.{ std.fs.path.dirname(path) orelse ".", "vocab.json" });
    defer a.free(vp);
    return std.Io.Dir.cwd().readFileAlloc(io, vp, a, .limited(32 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => error.MissingVocabulary,
        else => err,
    };
}

test "Safetensors model loads require actual vocabulary and matching byte counts" {
    const a = std.testing.allocator;
    const blob = try writeSafetensors(a, &.{}, &.{});
    defer a.free(blob);
    try std.testing.expectError(error.MissingVocabulary, loadWhisperFromBytes(a, blob, null));
    const bad = try writeSafetensors(a, &.{.{ .name = "weight", .dtype = "F32", .shape = &.{2}, .bytes = &.{ 0, 0, 0, 0 } }}, &.{});
    defer a.free(bad);
    try std.testing.expectError(error.InvalidModel, parseHeader(a, bad));
}
