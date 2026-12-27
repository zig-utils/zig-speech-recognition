# zig-speech-recognition

High-performance, pure-Zig automatic speech recognition (ASR) engine, real-time streaming decoder, OpenAI-compatible HTTP/SSE server, LoRA fine-tuner, C99 ABI (`libzig-speech-recognition`), Bun FFI binding, and standalone `asr` CLI — built to compete with and outperform OpenAI Whisper, `whisper.cpp`, and `faster-whisper`.

Built with Zig `0.17.1` and zero Python, PyTorch, ONNX, or `ffmpeg` runtime dependencies.

## Highlights

- **Universal Native Audio Ingestion (via `zig-audio`)**: Decodes WAV/RF64, FLAC, MP3, OGG/Vorbis, OGG/Opus, MP4/M4A (AAC-LC & ALAC), WebM/Matroska, AIFF, and raw PCM directly in pure Zig with anti-aliased windowed-sinc resampling to 16 kHz and an exact 400-point mixed-radix SIMD FFT (`RealFft400`) matching OpenAI Whisper's STFT.
- **Full Model & Quantization Support**: Directly loads official `whisper.cpp` GGML `.bin`, GGUF v2/v3 `.gguf`, and HuggingFace `.safetensors` weights (`tiny.en` through `large-v3` and `large-v3-turbo`, 80 or 128 Mel bins) in `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0/1`, `Q5_0/1`, and K-quants (`Q2_K`–`Q6_K`), plus experimental Moonshine variable-length waveform models.
- **Faster Than Standard Whisper**:
  - **Dynamic `audio_ctx`**: Trims wasted 30-second silence padding on short clips for up to 5–9x faster encoding.
  - **Fused SIMD & Integer Quantized GEMM/GEMV**: AVX2/FMA, NEON/DotProd, plus opt-in Apple Accelerate AMX (`-Daccelerate=true`) and native Apple Metal GPU compute shaders (`-Dmetal=true`).
  - **Flash-Style Online-Softmax Tiled Attention** with O(1) KV-cached decoding.
  - **Lossless Speculative Decoding**: Pair any target Whisper model with a tiny draft model (`--draft-model`) for exact distribution-preserving 2–3x decoding speedups.
- **Higher Quality & Enterprise Features**:
  - **Dual VAD**: Zero-weight adaptive spectral VAD + native pure-Zig **Silero VAD v5** (`.safetensors`).
  - **Exact Cross-Attention DTW Word Timestamps** (`--word-timestamps`).
  - **BPE Prefix-Trie Hotword Boosting** (`--hotword`) without retraining.
  - **Acoustic Speaker Diarization** (`--diarize`) with speaker-tagged JSON/SRT/VTT output.
  - **Enterprise PII Redaction** (`--redact email,phone,ssn,card,ip`) powered by `zig-regex`.
  - **Real-Time LocalAgreement-2 Streaming** (`asr stream` and `zsr_stream_*_v1`).
  - **Native LoRA Fine-Tuning** (`asr train`) exporting native `zsr-lora-v1` `.safetensors` adapters loadable via `--lora`.
  - **OpenAI-Compatible HTTP/1.1 + Live SSE Server** (`asr serve`) powered by `zig-http` and `zig-mime`.
  - **8 Output Formats**: `txt`, `json`, `verbose_json`, `srt`, `vtt`, `tsv`, `lrc`, and `ass` karaoke.

## Quick Start

```bash
# Build native CLI (add -Daccelerate=true and/or -Dmetal=true on Apple Silicon)
zig build -Doptimize=fast

# Download an official Whisper model
./zig-out/bin/asr models get tiny.en-q8_0 -o models

# Transcribe any audio file (WAV, FLAC, MP3, OGG, Opus, M4A, WebM)
./zig-out/bin/asr transcribe sample.m4a -m models/ggml-tiny.en-q8_0.bin --word-timestamps --format verbose_json

# Start the OpenAI-compatible HTTP + live SSE server
./zig-out/bin/asr serve -m models/ggml-tiny.en-q8_0.bin --port 8080

# Stream live raw 16 kHz s16le PCM over stdin
cat audio.s16le | ./zig-out/bin/asr stream -m models/ggml-tiny.en-q8_0.bin
```

## Bun / TypeScript FFI

```ts
import { SpeechModel } from 'zig-speech-recognition'

using model = SpeechModel.loadFile('models/ggml-tiny.en-q8_0.bin')
const result = model.transcribeFile('meeting.mp3', {
  wordTimestamps: true,
  diarize: true,
  redact: ['email', 'phone'],
})
console.log(result.text, result.rtf)
```

## C99 ABI

Link against `libzig-speech-recognition` and include [`include/zig_speech_recognition.h`](include/zig_speech_recognition.h). All symbols are versioned (`zsr_*_v1`) with thread-local `zsr_last_error_v1()` diagnostics.

## Development & Verification

```bash
zig build test --summary all
zig build fuzz -Dfuzz-iterations=20000
zig build lib -Doptimize=fast
bun test ts
zig build bench -- zig-out/bench.json
bun scripts/check-pin.ts
```

## License

MIT


### Adapter format

Training targets the final decoder cross-attention output projection. Native Safetensors checkpoints store the format name zsr-lora-v1 and a positive lora_alpha in metadata. Each target has paired F32 matrices named decoder.blocks.N.cross_attn.out.lora_a (rank × input) and decoder.blocks.N.cross_attn.out.lora_b (output × rank). Ranks 1 through 64 are supported. Loading rejects unmatched or incompatible pairs before replacing any adapter. PEFT naming and configuration files are outside this schema.
