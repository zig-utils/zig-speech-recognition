---
name: speech-development
description: Develop zig-speech-recognition — the pure-Zig Whisper/Moonshine ASR engine, Silero VAD v5, streaming LocalAgreement-2 decoder, speaker diarization, PII redaction, OpenAI-compatible HTTP/SSE server, LoRA trainer, and SIMD/Accelerate/Metal tensor kernels. Use when editing src/audio/, src/model/, src/tensor/, src/decode/, src/train/, src/server.zig, or optimizing GEMM/GEMV/quantization.
---

# zig-speech-recognition (`asr`) development

`zig-speech-recognition` is a pure-Zig automatic speech recognition engine
(Zig `0.17.1`, zero Python/PyTorch/ONNX/FFmpeg runtime dependencies) consuming
`zig-audio`, `zig-mime`, and `zig-regex` via Pantry registry tarballs.

## 1. Architecture map

- Audio front-end & VAD: [`src/audio/`](../../../src/audio/) (`ingest.zig`, `mel.zig`, `vad.zig`, `silero_vad.zig` — comptime `hann_256` & 4-gate SIMD LSTM GEMV)
- Models & weight loaders: [`src/model/`](../../../src/model/) (`Engine.zig`, `WhisperModel.zig`, `MoonshineModel.zig`, `ggml.zig`, `gguf.zig`, `safetensors.zig`, `tokenizer.zig`, `hub.zig`)
- Tensor & hardware kernels: [`src/tensor/`](../../../src/tensor/) (`Tensor.zig`, `gemm.zig`, `ops.zig`, `quant.zig`, `kv_cache.zig`, `metal.zig`, `thread_pool.zig`), [`src/cpu.zig`](../../../src/cpu.zig)
- Decoding, streaming & features: [`src/decode/`](../../../src/decode/) (`Transcriber.zig`, `decoder.zig`, `align.zig`, `stream.zig`, `diarize.zig`, `hotwords.zig`, `redact.zig`), [`src/server.zig`](../../../src/server.zig), [`src/export/formats.zig`](../../../src/export/formats.zig)
- LoRA fine-tuning & eval: [`src/train/Trainer.zig`](../../../src/train/Trainer.zig), [`src/eval.zig`](../../../src/eval.zig)

## 2. Performance & zero-dependency invariants

- **Reuse scratch workspaces:** Follow the `EncodeWorkspace`, single-slab
  `loadVocabJson`, zero-copy mmap loader, and single-use beam KV move patterns
  to avoid hot-path allocations.
- **Hardware backends stay opt-in and portable:** Native macOS builds support
  `-Daccelerate=true` (Apple Accelerate AMX BLAS) and `-Dmetal=true` (Apple
  Metal GPU compute shaders). Default builds must compile cleanly on all
  platforms via pure-Zig SIMD (`AVX2/FMA`, `NEON/DotProd`).
- **Pantry tarball deps only:** Never switch `zig-audio`, `zig-mime`, or
  `zig-regex` in `build.zig.zon` to relative path dependencies.

## 3. Core commands

```bash
zig build -Doptimize=fast
zig build -Doptimize=fast -Daccelerate=true -Dmetal=true
zig build test --summary all
zig build test -Dtest-filter=<substr>
zig build test -Doptimize=safe
bun scripts/check-pin.ts
```
