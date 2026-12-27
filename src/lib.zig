//! `zig-speech-recognition` (`speech` module):
//! Pure-Zig speech recognition (ASR) engine, real-time LocalAgreement-2 streaming,
//! exact cross-attention DTW word timestamps, dual VAD (adaptive + Silero v5),
//! lossless speculative decoding, acoustic speaker diarization, `zig-regex` PII redaction,
//! native LoRA fine-tuning, and rich subtitle/OpenAI exporters.
const std = @import("std");
const build_options = @import("build_options");

pub const version = std.SemanticVersion.parse(build_options.version) catch unreachable;
pub const use_accelerate: bool = build_options.use_accelerate;
pub const use_metal: bool = build_options.use_metal;

pub const cpu = @import("cpu.zig");
pub const unicode = @import("unicode.zig");
pub const eval = @import("eval.zig");

pub const audio = struct {
    pub const ingest = @import("audio/ingest.zig");
    pub const windows = @import("audio/windows.zig");
    pub const mel = @import("audio/mel.zig");
    pub const vad = @import("audio/vad.zig");
    pub const silero_vad = @import("audio/silero_vad.zig");
};

pub const tensor = struct {
    pub const thread_pool = @import("tensor/thread_pool.zig");
    pub const quant = @import("tensor/quant.zig");
    pub const Tensor = @import("tensor/Tensor.zig");
    pub const kv_cache = @import("tensor/kv_cache.zig");
    pub const metal = @import("tensor/metal.zig");
    pub const gemm = @import("tensor/gemm.zig");
    pub const ops = @import("tensor/ops.zig");
};

pub const model = struct {
    pub const tokenizer = @import("model/tokenizer.zig");
    pub const WhisperModel = @import("model/WhisperModel.zig");
    pub const ggml = @import("model/ggml.zig");
    pub const gguf = @import("model/gguf.zig");
    pub const safetensors = @import("model/safetensors.zig");
    pub const MoonshineModel = @import("model/MoonshineModel.zig");
    pub const Engine = @import("model/Engine.zig");
    pub const hub = @import("model/hub.zig");
};

pub const decode = struct {
    pub const hotwords = @import("decode/hotwords.zig");
    pub const align_mod = @import("decode/align.zig");
    pub const diarize = @import("decode/diarize.zig");
    pub const redact = @import("decode/redact.zig");
    pub const decoder = @import("decode/decoder.zig");
    pub const stream = @import("decode/stream.zig");
    pub const Transcriber = @import("decode/Transcriber.zig");
};

pub const train = struct {
    pub const Trainer = @import("train/Trainer.zig");
};

pub const formats = @import("export/formats.zig");

// Top-level convenience aliases
pub const WhisperModel = model.WhisperModel.WhisperModel;
pub const TranscribeOptions = decode.Transcriber.TranscribeOptions;
pub const Transcript = decode.Transcriber.Transcript;
pub const Segment = decode.Transcriber.Segment;
pub const StreamSession = decode.stream.StreamSession;
pub const StreamOptions = decode.stream.StreamOptions;
pub const StreamUpdate = decode.stream.StreamUpdate;
pub const OutputFormat = formats.OutputFormat;

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(audio);
    std.testing.refAllDecls(tensor);
    std.testing.refAllDecls(model);
    std.testing.refAllDecls(decode);
    std.testing.refAllDecls(train);
}
