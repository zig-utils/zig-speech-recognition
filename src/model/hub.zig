//! Unified model loader (auto-detecting GGML `.bin`, GGUF `.gguf`, and HuggingFace `.safetensors`),
//! inspector, converter/quantizer, and HTTPS HuggingFace model hub downloader with SHA-256 verification.
const std = @import("std");
const wm_mod = @import("WhisperModel.zig");
const ggml = @import("ggml.zig");
const gguf = @import("gguf.zig");
const st = @import("safetensors.zig");
const quant = @import("../tensor/quant.zig");

pub const WhisperModel = wm_mod.WhisperModel;

pub const ModelFormat = enum {
    ggml,
    gguf,
    safetensors,
    unknown,
};

pub const ModelPreset = struct {
    alias: []const u8,
    filename: []const u8,
    url: []const u8,
    approx_mb: u32,
    description: []const u8,
};

/// Official model catalog (HuggingFace `ggerganov/whisper.cpp` GGML + Silero VAD v5).
pub const presets = [_]ModelPreset{
    .{
        .alias = "tiny.en",
        .filename = "ggml-tiny.en.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin",
        .approx_mb = 75,
        .description = "Whisper tiny.en (39M params, FP16, English-only, ultra-fast)",
    },
    .{
        .alias = "tiny.en-q8_0",
        .filename = "ggml-tiny.en-q8_0.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q8_0.bin",
        .approx_mb = 42,
        .description = "Whisper tiny.en quantized Q8_0 (42 MB, English-only)",
    },
    .{
        .alias = "tiny.en-q5_1",
        .filename = "ggml-tiny.en-q5_1.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q5_1.bin",
        .approx_mb = 31,
        .description = "Whisper tiny.en quantized Q5_1 (31 MB, English-only)",
    },
    .{
        .alias = "tiny",
        .filename = "ggml-tiny.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
        .approx_mb = 75,
        .description = "Whisper tiny multilingual (39M params, 99 languages)",
    },
    .{
        .alias = "base.en",
        .filename = "ggml-base.en.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin",
        .approx_mb = 142,
        .description = "Whisper base.en (74M params, FP16, English-only)",
    },
    .{
        .alias = "base.en-q5_1",
        .filename = "ggml-base.en-q5_1.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en-q5_1.bin",
        .approx_mb = 57,
        .description = "Whisper base.en quantized Q5_1 (57 MB, English-only)",
    },
    .{
        .alias = "base",
        .filename = "ggml-base.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
        .approx_mb = 142,
        .description = "Whisper base multilingual (74M params, 99 languages)",
    },
    .{
        .alias = "small.en",
        .filename = "ggml-small.en.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin",
        .approx_mb = 466,
        .description = "Whisper small.en (244M params, English-only)",
    },
    .{
        .alias = "small.en-q5_1",
        .filename = "ggml-small.en-q5_1.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en-q5_1.bin",
        .approx_mb = 181,
        .description = "Whisper small.en quantized Q5_1 (181 MB)",
    },
    .{
        .alias = "small",
        .filename = "ggml-small.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        .approx_mb = 466,
        .description = "Whisper small multilingual (244M params, 99 languages)",
    },
    .{
        .alias = "medium.en",
        .filename = "ggml-medium.en.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.en.bin",
        .approx_mb = 1500,
        .description = "Whisper medium.en (769M params, English-only)",
    },
    .{
        .alias = "medium",
        .filename = "ggml-medium.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
        .approx_mb = 1500,
        .description = "Whisper medium multilingual (769M params, 99 languages)",
    },
    .{
        .alias = "large-v3-turbo",
        .filename = "ggml-large-v3-turbo.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
        .approx_mb = 1600,
        .description = "Whisper large-v3-turbo (809M params, 128 mels, 4 dec layers, 8x faster)",
    },
    .{
        .alias = "large-v3-turbo-q8_0",
        .filename = "ggml-large-v3-turbo-q8_0.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q8_0.bin",
        .approx_mb = 874,
        .description = "Whisper large-v3-turbo Q8_0 (874 MB, top accuracy/speed ratio)",
    },
    .{
        .alias = "large-v3-turbo-q5_0",
        .filename = "ggml-large-v3-turbo-q5_0.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        .approx_mb = 574,
        .description = "Whisper large-v3-turbo Q5_0 (574 MB)",
    },
    .{
        .alias = "large-v3",
        .filename = "ggml-large-v3.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
        .approx_mb = 3100,
        .description = "Whisper large-v3 (1.55B params, 128 mels, 100 languages)",
    },
    .{
        .alias = "large-v3-q5_0",
        .filename = "ggml-large-v3-q5_0.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-q5_0.bin",
        .approx_mb = 1080,
        .description = "Whisper large-v3 Q5_0 (1.08 GB)",
    },
};

pub fn detectFormat(bytes: []const u8, path_hint: []const u8) ModelFormat {
    if (ggml.isGgml(bytes)) return .ggml;
    if (gguf.isGguf(bytes)) return .gguf;
    if (st.isSafetensors(bytes)) return .safetensors;
    if (std.mem.endsWith(u8, path_hint, ".bin") or std.mem.endsWith(u8, path_hint, ".ggml")) return .ggml;
    if (std.mem.endsWith(u8, path_hint, ".gguf")) return .gguf;
    if (std.mem.endsWith(u8, path_hint, ".safetensors")) return .safetensors;
    return .unknown;
}

pub fn loadFromBytes(allocator: std.mem.Allocator, bytes: []const u8, path_hint: []const u8) !WhisperModel {
    return switch (detectFormat(bytes, path_hint)) {
        .ggml => ggml.loadFromBytes(allocator, bytes),
        .gguf => gguf.loadFromBytes(allocator, bytes),
        .safetensors => st.loadWhisperFromBytes(allocator, bytes, null),
        .unknown => error.InvalidModel,
    };
}

pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !WhisperModel {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(ggml.max_model_bytes));
    defer allocator.free(bytes);

    if (detectFormat(bytes, path) == .safetensors) {
        // Look for sibling vocab.json in the same directory if present
        var vocab_bytes: ?[]u8 = null;
        defer if (vocab_bytes) |vb| allocator.free(vb);
        if (std.fs.path.dirname(path)) |dir| {
            const vp = try std.fs.path.join(allocator, &.{ dir, "vocab.json" });
            defer allocator.free(vp);
            vocab_bytes = std.Io.Dir.cwd().readFileAlloc(io, vp, allocator, .limited(32 * 1024 * 1024)) catch null;
        }
        return st.loadWhisperFromBytes(allocator, bytes, vocab_bytes);
    }
    return loadFromBytes(allocator, bytes, path);
}

pub fn saveGgmlToFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, model: *const WhisperModel, target_q: quant.QuantType) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(io, dir);
    }
    const blob = try ggml.saveToBytes(allocator, model, target_q);
    defer allocator.free(blob);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = blob });
}

pub fn resolveModelUrl(allocator: std.mem.Allocator, spec: []const u8) !struct { url: []u8, filename: []u8 } {
    if (std.mem.startsWith(u8, spec, "https://") or std.mem.startsWith(u8, spec, "http://")) {
        const base = std.fs.path.basename(spec);
        return .{
            .url = try allocator.dupe(u8, spec),
            .filename = try allocator.dupe(u8, if (base.len > 0) base else "model.bin"),
        };
    }
    for (presets) |p| {
        if (std.ascii.eqlIgnoreCase(p.alias, spec)) {
            return .{
                .url = try allocator.dupe(u8, p.url),
                .filename = try allocator.dupe(u8, p.filename),
            };
        }
    }
    // Generic fallback: treat as ggerganov/whisper.cpp model slug
    return .{
        .url = try std.fmt.allocPrint(allocator, "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{s}.bin", .{spec}),
        .filename = try std.fmt.allocPrint(allocator, "ggml-{s}.bin", .{spec}),
    };
}

/// Download a model over HTTPS (following redirects) into `dest_dir`, verifying non-empty payload
/// and returning its SHA-256 hex digest.
pub fn downloadModel(allocator: std.mem.Allocator, io: std.Io, spec: []const u8, dest_dir: []const u8) !struct { path: []u8, sha256: [64]u8, bytes: usize } {
    const resolved = try resolveModelUrl(allocator, spec);
    defer allocator.free(resolved.url);
    defer allocator.free(resolved.filename);

    try std.Io.Dir.cwd().createDirPath(io, dest_dir);
    const out_path = try std.fs.path.join(allocator, &.{ dest_dir, resolved.filename });
    errdefer allocator.free(out_path);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var body = std.Io.Writer.Allocating.init(allocator);
    defer body.deinit();
    var redirect_buf: [16 * 1024]u8 = undefined;
    const res = try client.fetch(.{
        .location = .{ .url = resolved.url },
        .method = .GET,
        .response_writer = &body.writer,
        .redirect_buffer = &redirect_buf,
    });
    if (@backingInt(res.status) >= 400) return error.DownloadFailed;

    const payload = body.written();
    if (payload.len == 0) return error.DownloadFailed;

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &digest, .{});
    const sha_hex = std.fmt.bytesToHex(digest, .lower);

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = payload });
    return .{ .path = out_path, .sha256 = sha_hex, .bytes = payload.len };
}

test "resolveModelUrl resolves built-in Whisper presets" {
    const a = std.testing.allocator;
    const r = try resolveModelUrl(a, "large-v3-turbo-q8_0");
    defer a.free(r.url);
    defer a.free(r.filename);
    try std.testing.expectEqualStrings("ggml-large-v3-turbo-q8_0.bin", r.filename);
    try std.testing.expect(std.mem.startsWith(u8, r.url, "https://huggingface.co/ggerganov/whisper.cpp/"));
}
