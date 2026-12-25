//! Deterministic fuzzer covering untrusted audio ingest, GGML/GGUF/Safetensors model parsers,
//! multipart/form-data parsing, and Whisper text normalization without panics or leaks.
const std = @import("std");
const speech = @import("speech");
const mime = @import("mime");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const iterations: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 10_000;
    const seed: u64 = if (args.len > 2) try std.fmt.parseInt(u64, args[2], 10) else 0x5eed_5eed;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var buf: [4096]u8 = undefined;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    for (0..iterations) |iter| {
        _ = arena_state.reset(.retain_capacity);
        const a = arena_state.allocator();
        const len = rng.uintLessThan(usize, buf.len);
        const slice = buf[0..len];
        rng.bytes(slice);

        switch (iter % 6) {
            0 => {
                // Audio container/codec fuzzer (WAV/FLAC/MP3/OGG/Opus/M4A/WebM)
                if (speech.audio.ingest.loadMono16kFromBytes(a, slice, .{})) |m| {
                    m.deinit(a);
                } else |_| {}
            },
            1 => {
                // GGML binary loader fuzzer
                if (len >= 4) std.mem.writeInt(u32, slice[0..4], 0x6767_6d6c, .little);
                if (speech.model.ggml.loadFromBytes(a, slice)) |*m| {
                    var mm = m.*;
                    mm.deinit(a);
                } else |_| {}
            },
            2 => {
                // GGUF binary loader fuzzer
                if (len >= 4) @memcpy(slice[0..4], "GGUF");
                if (speech.model.gguf.loadFromBytes(a, slice)) |*m| {
                    var mm = m.*;
                    mm.deinit(a);
                } else |_| {}
            },
            3 => {
                // Safetensors header & whisper loader fuzzer
                if (speech.model.safetensors.parseHeader(a, slice)) |*p| {
                    var pp = p.*;
                    pp.deinit(a);
                } else |_| {}
            },
            4 => {
                // Multipart/form-data parser fuzzer
                if (mime.multipart.parseFormData(a, "multipart/form-data; boundary=zsr", slice, .{
                    .max_parts = 16,
                    .max_field_bytes = 8192,
                    .max_total_bytes = 16384,
                })) |*fd| {
                    var f = fd.*;
                    f.deinit(a);
                } else |_| {}
            },
            5 => {
                // Whisper text normalizer + WER evaluator fuzzer
                const mid = len / 2;
                if (speech.eval.evaluate(a, slice[0..mid], slice[mid..])) |_| {} else |_| {}
            },
            else => unreachable,
        }
    }
}
