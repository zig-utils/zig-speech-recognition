# zig-speech-recognition

A pure Zig speech recognition engine with streaming decoding, an OpenAI-compatible HTTP/SSE server, LoRA training, a C99 ABI, Bun bindings and a standalone `asr` CLI.

Built with Zig `0.17.1` and zero Python, PyTorch, ONNX, or `ffmpeg` runtime dependencies.

## Highlights

- **Universal Native Audio Ingestion (via `zig-audio`)**: Decodes WAV/RF64, FLAC, MP3, OGG/Vorbis, OGG/Opus, MP4/M4A (AAC-LC & ALAC), WebM/Matroska, AIFF, and raw PCM directly in pure Zig with anti-aliased windowed-sinc resampling to 16 kHz and an exact 400-point mixed-radix SIMD FFT (`RealFft400`) matching OpenAI Whisper's STFT.
- **Full Model & Quantization Support**: Directly loads official `whisper.cpp` GGML `.bin`, GGUF v2/v3 `.gguf`, and HuggingFace `.safetensors` weights (`tiny.en` through `large-v3` and `large-v3-turbo`, 80 or 128 Mel bins) in `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0/1`, `Q5_0/1`, and K-quants (`Q2_K`–`Q6_K`), plus experimental Moonshine variable-length waveform models.
- **Inference options**
  - **Dynamic `audio_ctx`**: Trims wasted 30-second silence padding on short clips to reduce encoder work.
  - **Fused SIMD & Integer Quantized GEMM/GEMV**: AVX2/FMA, NEON/DotProd, plus opt-in Apple Accelerate AMX (`-Daccelerate=true`) and native Apple Metal GPU compute shaders (`-Dmetal=true`).
  - **Flash-Style Online-Softmax Tiled Attention** with KV-cached decoding.
  - **Speculative decoding** uses `--draft-model` with a compatible token vocabulary for greedy decoding. Measure latency with your chosen model pair, audio lengths, CPU and thread count.
- **Recognition features**
  - **Dual VAD**: Zero-weight adaptive spectral VAD + native pure-Zig **Silero VAD v5** (`.safetensors`).
  - **Exact Cross-Attention DTW Word Timestamps** (`--word-timestamps`).
  - **BPE Prefix Index Hotword Boosting** (`--hotword`) without retraining.
  - **Acoustic Speaker Diarization** (`--diarize`) with speaker-tagged JSON/SRT/VTT output.
  - **Pattern-based PII redaction** (`--redact email,phone,ssn,card,ip`) powered by `zig-regex`.
  - **Real-Time LocalAgreement-2 Streaming** (`asr stream` and `zsr_stream_*_v1`).
  - **Native LoRA Fine-Tuning** (`asr train`) exporting native `zsr-lora-v1` `.safetensors` adapters loadable via `--lora`.
  - **OpenAI-Compatible HTTP/1.1 + Live SSE Server** (`asr serve`) powered by `zig-http` and `zig-mime`.
  - **Output formats** <!-- formats --> `txt`, `json`, `verbose_json`, `jsonl`, `md`, `html`, `srt`, `vtt`, `tsv`, `csv`, `lrc`, `ass` <!-- /formats -->

## Audio memory use

Inference decodes audio in blocks, downmixes it and keeps one sinc resampler
active across packet boundaries. The 16 kHz waveform stays in rolling buffers
whose size is independent of recording length. Whisper uses up to 30 seconds
per model window plus bounded speech detection and boundary lookahead.
Moonshine keeps up to 10 seconds plus 895 samples for its convolutional input.
DC removal, high-pass filtering and Silero VAD carry state across packets.
Optional level normalization measures one second at a time. Speaker labels
are matched to running centroids. Boundaries, text and speaker assignments
can differ from a whole-recording analysis.

Use `asr transcribe --live -m MODEL recording.flac` to release each segment
after printing it. Use `asr transcribe --live -m MODEL -` for piped audio.
The first segment can appear while the producer is still writing. For low-latency raw PCM, use `asr stream`. In Zig, call
`speech.decode.Transcriber.transcribe` with a borrowed `speech.audio.ingest.Source`,
or use `speech.decode.Transcriber.Session.init`, `push` preconditioned mono
blocks, `finish` once and `deinit`. Set `segment_cb` and `callback_only = true`
to receive borrowed segments and retain only summary metadata, including
`segment_count`. Copy any segment data you need after the callback.

Complete transcript APIs and the default final SSE event retain text and
segment metadata proportional to output size. The `loadMono16k*` helpers
return an owned waveform. Raw PCM and encoded HTTP uploads stream directly
into the decoder. Multipart requests use buffered parsing. The default
limits are 128 MiB per body, 256 MiB of shared request buffers and four
hours of decoded audio per request.

### Compressed files and stdin

Files and stdin use a 32 KiB reader plus codec scratch. There is no total
encoded byte limit for piped inference. WAV/RF64, AIFF/AIFC, MP3, FLAC,
ADTS AAC, Ogg Vorbis, Ogg Opus, WebM with laced or unlaced Opus blocks, fast-start MP4
and forward-ordered fragmented MP4 decode in order without temporary files.
Regular MP4 files, including files redirected to stdin, can seek directly to
a trailing index.

**Only non-seekable MP4/M4A with media before the index uses temporary disk
space.** The reader saves the encoded media payloads that precede the movie
index. Decoding starts when the index arrives, which can be near EOF. Plan for
free disk space up to the size of that media. The CLI uses `TMPDIR` when set,
otherwise `/tmp` on POSIX or `TEMP` on Windows. Linux uses anonymous
files where supported. Windows uses delete-on-close. Other POSIX systems
and filesystems use a private file unlinked before any media is written.
Cooperative cancellation is blocked during creation and unlink. A hard
kill between those calls or repeated unlink failure can leave an empty file.

The decoder closes the handle on success, errors and cancellation. Zig callers
can set `temp_dir` and a byte budget (`storage_limit`) on a pipe or borrowed
reader source. Cancellation flags are checked
between reads and packets. Use cancellable I/O to interrupt a blocked read.

The [pinned zig-audio reader](https://github.com/zig-utils/zig-audio/tree/565aacee8c891a2e7ced77a07c2b75013dfdc600)
pages seekable MP4 sample tables from the source. Each Ogg packet, MP4
access unit, retained forward-only movie index and fragment index has a
16 MiB limit. Each WebM track entry and Opus block is limited to 1 MiB. These bounds
apply to individual records. A truncated final packet can cause an error
after earlier segments have already been delivered.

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
zig build
zig build test --summary all
zig build fuzz -Dfuzz-iterations=20000
zig build lib -Doptimize=fast
bun test ts
bun tests/integration.ts
bun scripts/formats.ts --check
zig build bench -- zig-out/bench.json
bun scripts/check-pin.ts
```

## Models and streaming

Whisper Safetensors files need a sibling `vocab.json`. For in-memory loads, pass the vocabulary bytes to `SpeechModel.loadBytes(bytes, hint, vocabJson)` or `zsr_model_load_bytes_with_vocab_v1`. The hub checks model structure and preset identity before publishing downloads. It reports the SHA-256 digest for independent comparison.

`asr stream --json` emits tentative revisions and confirmed additions, followed by one final event at clean EOF. Use a consistent rate and channel count until you flush a PCM stream. An incomplete final PCM frame is an error.

The first accepted speech window sets the recording language. A silent
recording reports `und`. Word probabilities reflect recognition confidence.
An `approximate` word time indicates estimated alignment or insufficient
room at a timestamp cut. C callers can query `zsr_word_approximate_v1`.

Use `--track-id` to select an MP4 track ID or a Matroska track number.
The default is the first supported audio track. WAV input shares a single
resampler across data chunks. WAV lists (`wavl`) are rejected. Zig callers
can choose `.mean`, `.{ .channel = 0 }` or the default `.dialogue` mix.
Dialogue mixing protects stereo speech against phase cancellation and uses
the extensible WAV speaker mask to favor front center and exclude LFE.

At zero temperature, `--beam-size` selects greedy or beam search. Positive
temperatures use `--best-of` independent samples, including during fallback.
Use `--seed` to reproduce sampling across windows. A beam width above one
requires a zero-temperature pass. Patience applies only to beam search.

With redaction enabled, callbacks hold back text that can still form a
sensitive identifier. Live sessions suppress tentative text. An unresolved
private suffix exceeding 16 KiB stops delivery with an error. Review
transcripts before sharing sensitive recordings.

Use `?stream=true&delta_only=true` for raw HTTP audio, or set both multipart
fields to `true`, to receive transcript deltas followed by a summary with
`duration_ms` and `segment_count`. Concatenate each `transcript.text.delta`
exactly as received. Omit `delta_only` for a complete `transcript.text.done`
event. An interrupted inference can emit `transcript.text.error` while the
connection is writable. A full inference queue returns HTTP 503.

### Bun and C input

`model.transcribeReader(readInto, options, onSegment)` fills a borrowed
Uint8Array synchronously. Return a byte count, return zero at EOF, or throw
to abort. The optional segment callback receives one settled segment at a
time. Returning false cancels delivery. With a callback, the final transcript
contains summary metadata and empty text and segments. The C equivalent is
`zsr_transcribe_reader_v1`. Reader callbacks must return for cancellation
to take effect. The extended C options support native-only and JSON-only
results, a sampling seed and a track ID.

For nonblocking inference, use a `SpeechWorker`. Each worker owns a model
and accepts one operation at a time. Await every push before sending more
audio. Closing waits for pending work and releases the stream and model.

```ts
import { SpeechWorker } from 'zig-speech-recognition'

await using worker = await SpeechWorker.loadFile('model.bin')
const transcript = await worker.transcribeFile('speech.flac')
console.log(transcript.text)
```

### Streaming measurements

`zig build bench -- zig-out/bench.json` also writes
`zig-out/bench.json.stream.json`. It feeds a deterministic synthetic
recognizer 20 ms blocks with one 10 ms producer stall. The report separates
audio consumed before the first hypothesis and first confirmation from
wall time, push latency, revision count, allocation traffic and peak bytes
retained between pushes. Use real recordings to evaluate recognition quality.

## Philippine languages

Filipino and Tagalog (`fil`, `tl`, `fil-PH`), Cebuano (`ceb`, `bisaya`), Philippine English (`en-PH`) and Taglish or Bislish code switching (`taglish`, `bislish`, `tl,en`) work on every interface. Whisper has no Cebuano token, so Cebuano decodes with the Tagalog token and a Cebuano prompt and reports `ceb`. `asr eval -l fil` and `-l ceb` score with Filipino and Cebuano normalization. See [docs/philippine-languages.md](docs/philippine-languages.md) for language selection, scoring rules, hotwords, streaming, the benchmark script and LoRA adaptation. A Cebuano adapter for `small`, trained on FLEURS, ships in [adapters/](adapters/README.md) and cuts Cebuano WER from 50% to 38%.

## Training and evaluation

Training manifests have tab-separated audio path, transcript and optional language columns. The third column overrides `--language`, which defaults to English. Each recording and reference must fit the model contexts. In evaluation manifests a trailing tab with no reference marks a silence example.

### Adapter format

Training targets the final decoder cross-attention output projection. Native Safetensors checkpoints store the format name zsr-lora-v1 and a positive lora_alpha in metadata. Each target has paired F32 matrices named decoder.blocks.N.cross_attn.out.lora_a (rank × input) and decoder.blocks.N.cross_attn.out.lora_b (output × rank). Ranks 1 through 64 are supported. Loading rejects unmatched or incompatible pairs before replacing any adapter. PEFT naming and configuration files are outside this schema.

## License

MIT
