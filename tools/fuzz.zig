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

    // Keep valid metadata and tensor directories in the corpus. Truncation
    // exercises ownership transfer while payload mutations reach teardown.
    var fixture = try speech.model.WhisperModel.initSynthetic(gpa, .{ .n_vocab = 64, .n_text_ctx = 16, .n_audio_ctx = 8, .n_mels = 80, .n_audio_state = 16, .n_text_state = 16, .n_text_head = 2, .n_audio_head = 2, .n_audio_layer = 1, .n_text_layer = 1 });
    defer fixture.deinit(gpa);
    const ggml = try speech.model.ggml.saveToBytes(gpa, &fixture, .f16);
    defer gpa.free(ggml);
    const gguf = try speech.model.gguf.saveToBytes(gpa, &fixture, .f16);
    defer gpa.free(gguf);
    fixture.d_layers[0].cross_out_w.lora = try speech.tensor.Tensor.LoraAdapter.init(gpa, 16, 16, 2, 4);
    const adapter = try speech.train.Trainer.saveLoraSafetensors(gpa, &fixture, 4);
    defer gpa.free(adapter);
    var models: usize = 0;
    var adapters: usize = 0;
    var headers: usize = 0;
    var buf: [4096]u8 = undefined;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    for (0..iterations) |iter| {
        _ = arena_state.reset(.retain_capacity);
        const a = arena_state.allocator();
        const len = rng.uintLessThan(usize, buf.len);
        const slice = buf[0..len];
        rng.bytes(slice);

        switch (iter % 9) {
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
                    headers += 1;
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
            6, 7, 8 => {
                const source = switch (iter % 9) {
                    6 => ggml,
                    7 => gguf,
                    else => adapter,
                };
                const blob = try a.dupe(u8, source);
                const variant = (iter / 9) % 3;
                if (variant == 1) blob[blob.len - 1 - rng.uintLessThan(usize, 32)] ^= 1;
                const input = if (variant == 2) blob[0..rng.uintLessThan(usize, blob.len)] else blob;
                if (iter % 9 == 8) {
                    if (speech.model.safetensors.parseHeader(a, input)) |parsed| {
                        var header = parsed;
                        header.deinit(a);
                        headers += 1;
                    } else |err| {
                        if (variant == 0) return err;
                    }
                    if (speech.model.safetensors.loadLoraAdapter(gpa, &fixture, input)) |_| {
                        adapters += 1;
                    } else |err| {
                        if (variant == 0) return err;
                    }
                } else {
                    if (speech.model.hub.loadFromBytes(a, input, "")) |value| {
                        var model = value;
                        model.deinit(a);
                        models += 1;
                    } else |err| {
                        if (variant == 0) return err;
                    }
                }
            },
            else => unreachable,
        }
    }
    std.debug.print("seed={d} iterations={d} constructed_and_freed={d} headers={d} attached={d}\n", .{ seed, iterations, models, headers, adapters });
}
