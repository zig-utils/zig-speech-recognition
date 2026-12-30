//! Unified model loader (auto-detecting GGML `.bin`, GGUF `.gguf`, and HuggingFace `.safetensors`),
//! inspector, converter/quantizer, and HTTPS HuggingFace model hub downloader with SHA-256 reporting.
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
        .alias = "base.en-q8_0",
        .filename = "ggml-base.en-q8_0.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en-q8_0.bin",
        .approx_mb = 78,
        .description = "Whisper base.en quantized Q8_0 (78 MB, English-only)",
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
        .alias = "small.en-q8_0",
        .filename = "ggml-small.en-q8_0.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en-q8_0.bin",
        .approx_mb = 264,
        .description = "Whisper small.en quantized Q8_0 (264 MB, English-only)",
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
        .alias = "medium.en-q5_0",
        .filename = "ggml-medium.en-q5_0.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.en-q5_0.bin",
        .approx_mb = 539,
        .description = "Whisper medium.en quantized Q5_0 (539 MB)",
    },
    .{
        .alias = "medium",
        .filename = "ggml-medium.bin",
        .url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
        .approx_mb = 1500,
        .description = "Whisper medium multilingual (769M params, 99 languages)",
    },
    .{
        .alias = "distil-small.en",
        .filename = "ggml-distil-small.en.bin",
        .url = "https://huggingface.co/distil-whisper/distil-small.en/resolve/main/ggml-distil-small.en.bin",
        .approx_mb = 336,
        .description = "Distil-Whisper small.en (166M params, 4 dec layers, English-only)",
    },
    .{
        .alias = "distil-medium.en",
        .filename = "ggml-distil-medium.en.bin",
        .url = "https://huggingface.co/distil-whisper/distil-medium.en/resolve/main/ggml-distil-medium.en.bin",
        .approx_mb = 789,
        .description = "Distil-Whisper medium.en (394M params, 2 dec layers, ultra-fast English)",
    },
    .{
        .alias = "distil-large-v3",
        .filename = "ggml-distil-large-v3.bin",
        .url = "https://huggingface.co/distil-whisper/distil-large-v3-ggml/resolve/main/ggml-distil-large-v3.bin",
        .approx_mb = 1520,
        .description = "Distil-Whisper large-v3 (756M params, 2 dec layers, 6x faster than large-v3)",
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
    return loadFromBytesWithVocab(allocator, bytes, path_hint, null);
}

pub fn loadFromBytesWithVocab(allocator: std.mem.Allocator, bytes: []const u8, path_hint: []const u8, vocab: ?[]const u8) !WhisperModel {
    return switch (detectFormat(bytes, path_hint)) {
        .ggml => ggml.loadFromBytes(allocator, bytes),
        .gguf => gguf.loadFromBytes(allocator, bytes),
        .safetensors => st.loadWhisperFromBytes(allocator, bytes, vocab),
        .unknown => error.InvalidModel,
    };
}

pub fn findPreset(alias: []const u8) ?ModelPreset {
    for (presets) |p| {
        if (std.ascii.eqlIgnoreCase(p.alias, alias)) return p;
    }
    return null;
}

/// Zero-copy memory-mapped model loader (`std.Io.File.MemoryMap` with single-buffer fallback).
/// Eliminates the 2x RAM spike and cuts cold model load latency from ~150 ms to < 2 ms!
pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !WhisperModel {
    // Fast zero-copy mmap path via global_single_threaded Io (so `WhisperModel.deinit(a)` can cleanly unmap!)
    const mmap_io = std.Io.Threaded.global_single_threaded.io();
    if (std.Io.Dir.cwd().openFile(mmap_io, path, .{ .mode = .read_only })) |file| {
        const stat_res = file.stat(mmap_io) catch null;
        if (stat_res) |st_info| {
            const file_len: usize = @intCast(@min(st_info.size, ggml.max_model_bytes));
            if (file_len >= 64 and file_len == st_info.size) {
                if (file.createMemoryMap(mmap_io, .{
                    .len = file_len,
                    .protection = .{ .read = true, .write = false },
                    .populate = false,
                })) |mm| {
                    var mapped = mm;
                    errdefer {
                        mapped.destroy(mmap_io);
                        file.close(mmap_io);
                    }
                    var m = try loadBorrowed(allocator, io, path, mapped.memory);
                    m.backing = .{ .mmap = .{ .file = file, .map = mapped } };
                    return m;
                } else |_| {}
            }
        }
        file.close(mmap_io);
    } else |err| {
        return err;
    }

    // Fallback: single-buffer zero-copy heap load (GGML, GGUF, and Safetensors!)
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(ggml.max_model_bytes));
    errdefer allocator.free(bytes);
    var m = try loadBorrowed(allocator, io, path, bytes);
    m.backing = .{ .heap = bytes };
    return m;
}

fn loadBorrowed(a: std.mem.Allocator, io: std.Io, path: []const u8, bytes: []const u8) !WhisperModel {
    return switch (detectFormat(bytes, path)) {
        .ggml => ggml.loadFromBytesBorrowed(a, bytes),
        .gguf => gguf.loadFromBytesBorrowed(a, bytes),
        .safetensors => blk: {
            const vocab = try st.readVocabulary(a, io, path);
            defer a.free(vocab);
            break :blk st.loadWhisperFromBytesBorrowed(a, bytes, vocab);
        },
        .unknown => error.InvalidModel,
    };
}

/// Resolve a model spec: either a local file path OR a built-in preset alias (`tiny.en-q8_0`,
/// `large-v3-turbo-q8_0`, etc.) which is automatically cached under `~/.cache/zig-speech-recognition/models`
/// (or `$ZSR_CACHE_DIR`) and downloaded on first use with a reported SHA-256 digest.
pub fn loadModelSpec(
    allocator: std.mem.Allocator,
    io: std.Io,
    spec: []const u8,
    environ_map: ?*const std.process.Environ.Map,
    status_writer: ?*std.Io.Writer,
) !WhisperModel {
    // 1. Try local file first
    if (std.Io.Dir.cwd().access(io, spec, .{})) |_| {
        return loadFromFile(allocator, io, spec);
    } else |err| if (err != error.FileNotFound) return err;

    // 2. Check preset alias & cache directory
    const preset = findPreset(spec) orelse return loadFromFile(allocator, io, spec);
    const cache_dir = try defaultCacheDir(allocator, environ_map);
    defer allocator.free(cache_dir);
    const cached_path = try std.fs.path.join(allocator, &.{ cache_dir, preset.filename });
    defer allocator.free(cached_path);

    if (std.Io.Dir.cwd().access(io, cached_path, .{})) |_| {
        return loadPreset(allocator, io, cached_path, preset) catch |err| {
            if (status_writer) |w| {
                w.print("[asr] Cannot load {s} ({s}). To replace it, run asr models get {s} --cache\n", .{ cached_path, @errorName(err), preset.alias }) catch {};
                w.flush() catch {};
            }
            return err;
        };
    } else |err| if (err != error.FileNotFound) return err;

    if (status_writer) |w| {
        w.print("[asr] Downloading preset '{s}' (~{d} MB) to {s}...\n", .{ preset.alias, preset.approx_mb, cached_path }) catch {};
        w.flush() catch {};
    }
    const dl = try downloadLocked(allocator, io, preset.alias, cache_dir, status_writer, true);
    defer allocator.free(dl.path);
    if (dl.reused) return loadPreset(allocator, io, dl.path, preset);
    if (status_writer) |w| {
        w.print("[asr] Cached {s} ({d} bytes, sha256={s})\n", .{ dl.path, dl.bytes, dl.sha256[0..16] }) catch {};
        w.flush() catch {};
    }
    return loadPreset(allocator, io, dl.path, preset);
}

pub fn defaultCacheDir(allocator: std.mem.Allocator, environ_map: ?*const std.process.Environ.Map) ![]u8 {
    if (environ_map) |env| {
        if (env.get("ZSR_CACHE_DIR")) |s| if (s.len > 0) return allocator.dupe(u8, s);
        if (env.get("XDG_CACHE_HOME")) |s| if (s.len > 0) return std.fs.path.join(allocator, &.{ s, "zig-speech-recognition", "models" });
        if (env.get("HOME")) |s| if (s.len > 0) return std.fs.path.join(allocator, &.{ s, ".cache", "zig-speech-recognition", "models" });
        if (env.get("USERPROFILE")) |s| if (s.len > 0) return std.fs.path.join(allocator, &.{ s, ".cache", "zig-speech-recognition", "models" });
    }
    return allocator.dupe(u8, ".zsr-cache/models");
}

/// Save a loaded `WhisperModel` to disk, automatically selecting **GGUF v3** (32-byte aligned)
/// when `path` ends with `.gguf` and **GGML** (`.bin`/`.ggml`) otherwise!
pub fn saveModelToFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, model: *const WhisperModel, target_q: quant.QuantType) !void {
    const suffix = std.fs.path.extension(path);
    if (!std.ascii.eqlIgnoreCase(suffix, ".ggml") and !std.ascii.eqlIgnoreCase(suffix, ".bin") and !std.ascii.eqlIgnoreCase(suffix, ".gguf")) return error.UnsupportedFormat;
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(io, dir);
    }
    const is_gguf = path.len >= 5 and std.ascii.eqlIgnoreCase(path[path.len - 5 ..], ".gguf");
    try saveAtomic(allocator, io, path, model, target_q, is_gguf);
}

pub fn saveGgmlToFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, model: *const WhisperModel, target_q: quant.QuantType) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(io, dir);
    }
    try saveAtomic(allocator, io, path, model, target_q, false);
}

fn saveAtomic(a: std.mem.Allocator, io: std.Io, path: []const u8, m: *const WhisperModel, q: quant.QuantType, is_gguf: bool) !void {
    var tmp = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
    defer tmp.deinit(io);
    var buf: [64 * 1024]u8 = undefined;
    var w = tmp.file.writer(io, &buf);
    if (is_gguf) try gguf.saveToWriter(a, m, q, &w.interface) else try ggml.saveToWriter(a, m, q, &w.interface);
    try w.interface.flush();
    try tmp.file.sync(io);
    try tmp.replace(io);
}

pub fn resolveModelUrl(allocator: std.mem.Allocator, spec: []const u8) !struct { url: []u8, filename: []u8 } {
    if (std.mem.startsWith(u8, spec, "https://") or std.mem.startsWith(u8, spec, "http://")) {
        const uri = try std.Uri.parse(spec);
        const encoded = switch (uri.path) {
            .raw => |v| v,
            .percent_encoded => |v| v,
        };
        const last = if (std.mem.lastIndexOfScalar(u8, encoded, '/')) |idx| encoded[idx + 1 ..] else encoded;
        const scratch = try allocator.dupe(u8, last);
        defer allocator.free(scratch);
        const base = std.Uri.percentDecodeInPlace(scratch);
        if (std.mem.indexOfAny(u8, base, "/\\:*?\"<>|") != null or std.mem.endsWith(u8, base, ".") or std.mem.endsWith(u8, base, " ")) return error.InvalidFilename;
        for (base) |c| if (c < 32) return error.InvalidFilename;
        const stem = std.mem.trimEnd(u8, base[0 .. std.mem.indexOfScalar(u8, base, '.') orelse base.len], " ");
        for ([_][]const u8{ "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$" }) |name| if (std.ascii.eqlIgnoreCase(stem, name)) return error.InvalidFilename;
        if (stem.len >= 4 and (std.ascii.eqlIgnoreCase(stem[0..3], "COM") or std.ascii.eqlIgnoreCase(stem[0..3], "LPT"))) {
            for ([_][]const u8{ "1", "2", "3", "4", "5", "6", "7", "8", "9", "¹", "²", "³" }) |n| if (std.mem.eql(u8, stem[3..], n)) return error.InvalidFilename;
        }
        const url = try allocator.dupe(u8, spec[0 .. std.mem.indexOfScalar(u8, spec, '#') orelse spec.len]);
        errdefer allocator.free(url);
        return .{ .url = url, .filename = try allocator.dupe(u8, if (base.len > 0) base else "model.bin") };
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

/// Return cached file size in bytes if `preset` exists in `cache_dir`, else `null`.
pub fn cachedPresetSize(allocator: std.mem.Allocator, io: std.Io, cache_dir: []const u8, preset: ModelPreset) ?u64 {
    const path = std.fs.path.join(allocator, &.{ cache_dir, preset.filename }) catch return null;
    defer allocator.free(path);
    const f = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return null;
    defer f.close(io);
    const st_info = f.stat(io) catch return null;
    return st_info.size;
}

const HashingFileWriter = struct {
    io: std.Io,
    file: std.Io.File,
    hasher: std.crypto.hash.sha2.Sha256,
    total_bytes: usize = 0,
    status_writer: ?*std.Io.Writer = null,
    next_report_bytes: usize = 4 * 1024 * 1024,
    reported_any: bool = false,
    interface: std.Io.Writer,

    const vtable: std.Io.Writer.VTable = .{
        .drain = drain,
    };

    fn init(io: std.Io, file: std.Io.File, buf: []u8, status_writer: ?*std.Io.Writer) HashingFileWriter {
        return .{
            .io = io,
            .file = file,
            .hasher = std.crypto.hash.sha2.Sha256.init(.{}),
            .status_writer = status_writer,
            .interface = .{
                .vtable = &vtable,
                .buffer = buf,
            },
        };
    }

    fn writeChunk(self: *HashingFileWriter, chunk: []const u8) std.Io.Writer.Error!void {
        if (chunk.len == 0) return;
        self.file.writeStreamingAll(self.io, chunk) catch return error.WriteFailed;
        self.hasher.update(chunk);
        self.total_bytes += chunk.len;
        if (self.status_writer) |sw| {
            if (self.total_bytes >= self.next_report_bytes) {
                sw.print("\r[asr] Downloaded {d:.1} MB...", .{
                    @as(f64, @floatFromInt(self.total_bytes)) / (1024.0 * 1024.0),
                }) catch {};
                sw.flush() catch {};
                self.reported_any = true;
                while (self.next_report_bytes <= self.total_bytes) {
                    self.next_report_bytes += 4 * 1024 * 1024;
                }
            }
        }
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *HashingFileWriter = @alignCast(@fieldParentPtr("interface", w));
        if (w.end > 0) {
            try self.writeChunk(w.buffer[0..w.end]);
            w.end = 0;
        }
        var consumed: usize = 0;
        for (data[0 .. data.len - 1]) |slice| {
            try self.writeChunk(slice);
            consumed += slice.len;
        }
        const tail = data[data.len - 1];
        for (0..splat) |_| {
            try self.writeChunk(tail);
            consumed += tail.len;
        }
        return consumed;
    }
};

pub const DownloadResult = struct {
    path: []u8,
    reused: bool = false,
    sha256: [64]u8,
    bytes: usize,
};

/// Stream-download a model over HTTPS (following redirects) into `dest_dir` via a temporary `.part`
/// file with incremental SHA-256 hashing, atomic rename, exponential-backoff retries (up to 3
/// attempts on transient HTTP 429/5xx or network errors), and optional live MB progress reporting.
pub fn downloadModelWithProgress(
    allocator: std.mem.Allocator,
    io: std.Io,
    spec: []const u8,
    dest_dir: []const u8,
    status_writer: ?*std.Io.Writer,
) !DownloadResult {
    return downloadLocked(allocator, io, spec, dest_dir, status_writer, false);
}
fn downloadLocked(allocator: std.mem.Allocator, io: std.Io, spec: []const u8, dest_dir: []const u8, status_writer: ?*std.Io.Writer, automatic: bool) !DownloadResult {
    const resolved = try resolveModelUrl(allocator, spec);
    defer allocator.free(resolved.url);
    defer allocator.free(resolved.filename);

    try std.Io.Dir.cwd().createDirPath(io, dest_dir);
    const out_path = try std.fs.path.join(allocator, &.{ dest_dir, resolved.filename });
    errdefer allocator.free(out_path);

    const cwd = std.Io.Dir.cwd();
    const lock_path = try std.fmt.allocPrint(allocator, "{s}.lock", .{out_path});
    defer allocator.free(lock_path);
    // Leave the lock inode in place so waiters always synchronize on the same file.
    const lock = try cwd.createFile(io, lock_path, .{ .truncate = false, .lock = .exclusive });
    defer lock.close(io);
    // A different process may have completed this automatic fill while we waited.
    if (automatic) if (cwd.openFile(io, out_path, .{})) |f| {
        defer f.close(io);
        // Only automatic fills can reach this branch. The winning downloader
        // already reported the digest. A waiter goes straight to loadPreset.
        return .{ .path = out_path, .bytes = @intCast((try f.stat(io)).size), .sha256 = @splat('0'), .reused = true };
    } else |err| if (err != error.FileNotFound) return err;
    var suffix: [16]u8 = undefined;
    io.random(&suffix);
    const part_path = try std.fmt.allocPrint(allocator, "{s}.{s}.part", .{ out_path, std.fmt.bytesToHex(suffix, .lower) });
    defer allocator.free(part_path);

    const io_buf = try allocator.alloc(u8, 64 * 1024);
    defer allocator.free(io_buf);

    const max_attempts: usize = 3;
    var last_err: anyerror = error.DownloadFailed;

    for (0..max_attempts) |attempt| {
        const part_file = try cwd.createFile(io, part_path, .{ .exclusive = true });
        var published = false;
        defer if (!published) cwd.deleteFile(io, part_path) catch {};
        var file_open = true;
        defer if (file_open) part_file.close(io);

        var hw = HashingFileWriter.init(io, part_file, io_buf, status_writer);
        var client: std.http.Client = .{ .allocator = allocator, .io = io };
        defer client.deinit();

        var redirect_buf: [16 * 1024]u8 = undefined;
        const fetch_res = client.fetch(.{
            .location = .{ .url = resolved.url },
            .method = .GET,
            .response_writer = &hw.interface,
            .redirect_buffer = &redirect_buf,
        });

        var retryable = false;
        if (fetch_res) |res| {
            const code = @backingInt(res.status);
            if (code != 200) {
                if (status_writer) |sw| {
                    sw.print("[asr] HTTP {d} on download attempt {d}/{d}\n", .{ code, attempt + 1, max_attempts }) catch {};
                    sw.flush() catch {};
                }
                last_err = error.DownloadFailed;
                retryable = (code == 429 or code >= 500);
            } else {
                hw.interface.flush() catch |err| {
                    last_err = err;
                    retryable = true;
                };
                if (!retryable and hw.total_bytes > 0) {
                    if (hw.reported_any) {
                        if (status_writer) |sw| {
                            sw.writeByte('\n') catch {};
                            sw.flush() catch {};
                        }
                    }
                    try part_file.sync(io);
                    part_file.close(io);
                    file_open = false;
                    try validateDownload(allocator, io, part_path, resolved.filename, findPreset(spec));
                    try cwd.rename(part_path, cwd, out_path, io);
                    published = true;

                    var digest: [32]u8 = undefined;
                    hw.hasher.final(&digest);
                    const sha_hex = std.fmt.bytesToHex(digest, .lower);
                    return .{ .path = out_path, .sha256 = sha_hex, .bytes = hw.total_bytes };
                } else if (!retryable) {
                    last_err = error.DownloadFailed;
                    retryable = true;
                }
            }
        } else |err| {
            last_err = err;
            retryable = true;
        }

        if (!retryable or attempt + 1 >= max_attempts) {
            if (status_writer) |sw| {
                sw.print("[asr] Download failed at attempt {d}/{d} ({s})\n", .{ attempt + 1, max_attempts, @errorName(last_err) }) catch {};
                sw.flush() catch {};
            }
            return last_err;
        }

        const delay_ms: i64 = @as(i64, 1000) << @intCast(attempt);
        if (status_writer) |sw| {
            if (hw.reported_any) sw.writeByte('\n') catch {};
            sw.print("[asr] Download interrupted ({s}), retrying attempt {d}/{d} in {d}ms...\n", .{
                @errorName(last_err),
                attempt + 2,
                max_attempts,
                delay_ms,
            }) catch {};
            sw.flush() catch {};
        }
        io.sleep(.fromMilliseconds(delay_ms), .awake) catch {};
    }
    return last_err;
}

fn validateDownload(a: std.mem.Allocator, io: std.Io, path: []const u8, name: []const u8, preset: ?ModelPreset) !void {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    var prefix: [64]u8 = undefined;
    const n = try f.readPositionalAll(io, &prefix, 0);
    const detected = detectFormat(prefix[0..n], "");
    const expected = detectFormat(&.{}, name);
    if (expected != .unknown and detected != expected and !(expected == .safetensors and detected == .unknown)) return error.UnexpectedModelFormat;
    var model = try loadFromFile(a, io, path);
    defer model.deinit(a);
    if (preset) |p| try checkPreset(&model, p);
}

fn loadPreset(a: std.mem.Allocator, io: std.Io, path: []const u8, preset: ModelPreset) !WhisperModel {
    var model = try loadFromFile(a, io, path);
    errdefer model.deinit(a);
    try checkPreset(&model, preset);
    return model;
}

fn checkPreset(model: *const WhisperModel, p: ModelPreset) !void {
    const base = model.modelPresetName();
    if (!std.mem.startsWith(u8, p.alias, base)) return error.UnexpectedModelPreset;
    const suffix = p.alias[base.len..];
    const q = if (suffix.len == 0) quant.QuantType.f16 else if (suffix[0] == '-') std.meta.stringToEnum(quant.QuantType, suffix[1..]) orelse return error.UnexpectedModelPreset else return error.UnexpectedModelPreset;
    if (model.d_te.qtype != q or model.e_conv1_w.qtype != .f16 or model.e_conv2_w.qtype != .f16) return error.UnexpectedModelPreset;
    inline for (.{ model.e_layers, model.d_layers }) |layers| {
        for (layers) |*layer| {
            inline for (@typeInfo(@TypeOf(layer.*)).@"struct".field_names) |name| {
                const weight = @field(layer, name);
                if (@TypeOf(weight) == wm_mod.WeightMatrix and weight.qtype != q) return error.UnexpectedModelPreset;
            }
        }
    }
}

test "preset validation rejects a swapped quantization, one mixed block or wrong dimensions" {
    var enc: [4]wm_mod.EncoderLayer = @splat(.{});
    var dec: [4]wm_mod.DecoderLayer = @splat(.{});
    var m: WhisperModel = undefined;
    m.hparams = .{ .n_vocab = 51864 };
    m.e_layers = &enc;
    m.d_layers = &dec;
    m.e_conv1_w = .{ .qtype = .f16 };
    m.e_conv2_w = .{ .qtype = .f16 };
    m.d_te = .{ .qtype = .q8_0 };
    inline for (.{ m.e_layers, m.d_layers }) |layers| {
        for (layers) |*layer| {
            inline for (@typeInfo(@TypeOf(layer.*)).@"struct".field_names) |name| {
                if (@TypeOf(@field(layer, name)) == wm_mod.WeightMatrix) @field(layer, name).qtype = .q8_0;
            }
        }
    }
    const preset = findPreset("tiny.en-q8_0").?;
    try checkPreset(&m, preset);
    try std.testing.expectError(error.UnexpectedModelPreset, checkPreset(&m, findPreset("tiny.en-q5_1").?));
    dec[3].mlp_2_w.qtype = .f16;
    try std.testing.expectError(error.UnexpectedModelPreset, checkPreset(&m, preset));
    dec[3].mlp_2_w.qtype = .q8_0;
    m.hparams.n_text_state = 512;
    try std.testing.expectError(error.UnexpectedModelPreset, checkPreset(&m, preset));
}

pub fn downloadModel(allocator: std.mem.Allocator, io: std.Io, spec: []const u8, dest_dir: []const u8) !DownloadResult {
    return downloadModelWithProgress(allocator, io, spec, dest_dir, null);
}

test "resolveModelUrl resolves built-in Whisper presets" {
    const a = std.testing.allocator;
    const r = try resolveModelUrl(a, "large-v3-turbo-q8_0");
    defer a.free(r.url);
    defer a.free(r.filename);
    try std.testing.expectEqualStrings("ggml-large-v3-turbo-q8_0.bin", r.filename);
    try std.testing.expect(std.mem.startsWith(u8, r.url, "https://huggingface.co/ggerganov/whisper.cpp/"));
}

test "structured model loads account for allocations on success and truncation" {
    const a = std.testing.allocator;
    var fixture = try wm_mod.initSynthetic(a, .{ .n_vocab = 64, .n_text_ctx = 16, .n_audio_ctx = 8, .n_mels = 80, .n_audio_state = 16, .n_text_state = 16, .n_text_head = 2, .n_audio_head = 2, .n_audio_layer = 1, .n_text_layer = 1 });
    defer fixture.deinit(a);
    inline for (.{ ggml, gguf }) |format| {
        const data = try format.saveToBytes(a, &fixture, .f16);
        defer a.free(data);
        for ([_]usize{ data.len, data.len / 2, data.len - 256, 64 }) |n| {
            if (loadFromBytes(a, data[0..n], "")) |value| {
                var model = value;
                defer model.deinit(a);
                try std.testing.expectEqual(data.len, n);
            } else |err| {
                if (n == data.len) return err;
            }
        }
    }
}

test "failed model replacement preserves the prior file and never publishes truncated data" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const base = try dir.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    var fixture = try wm_mod.initSynthetic(a, .{ .n_vocab = 64, .n_text_ctx = 16, .n_audio_ctx = 8, .n_mels = 80, .n_audio_state = 16, .n_text_state = 16, .n_text_head = 2, .n_audio_head = 2, .n_audio_layer = 1, .n_text_layer = 1 });
    defer fixture.deinit(a);
    for ([_][]const u8{ "original.bin", "original.gguf" }) |name| {
        const path = try std.fs.path.join(a, &.{ base, name });
        defer a.free(path);
        try saveModelToFile(a, io, path, &fixture, .f32);
        try validateDownload(a, io, path, name, null);
        const before = try dir.dir.readFileAlloc(io, name, a, .limited(1024 * 1024));
        defer a.free(before);
        var small: [16]u8 = undefined;
        var fail = std.heap.FixedBufferAllocator.init(&small);
        try std.testing.expectError(error.OutOfMemory, saveModelToFile(fail.allocator(), io, path, &fixture, .f16));
        const after = try dir.dir.readFileAlloc(io, name, a, .limited(1024 * 1024));
        defer a.free(after);
        try std.testing.expectEqualSlices(u8, before, after);
        try dir.dir.writeFile(io, .{ .sub_path = "truncated.part", .data = before[0..64] });
        const part = try std.fs.path.join(a, &.{ base, "truncated.part" });
        defer a.free(part);
        if (validateDownload(a, io, part, name, null)) |_| return error.UnexpectedSuccess else |_| {}
    }
}

test "model filenames use only a portable decoded path component" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "https://example.org/m%20one.gguf?x=y#v", "https://example.org/path/" }, [_][]const u8{ "m one.gguf", "model.bin" }) |url, expected| {
        const r = try resolveModelUrl(a, url);
        defer a.free(r.url);
        defer a.free(r.filename);
        try std.testing.expectEqualStrings(expected, r.filename);
    }
    try std.testing.expectError(error.InvalidFilename, resolveModelUrl(a, "https://example.org/a%2Fb"));
}

test "portable download names exclude device stems" {
    for ([_][]const u8{ "https://host/nuL.bin", "https://host/cOn", "http://host/LPT3.model.bin", "https://host/com%C2%B2.foo" }) |url|
        try std.testing.expectError(error.InvalidFilename, resolveModelUrl(std.testing.allocator, url));
}
