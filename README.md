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
  - **Output formats** <!-- formats --> `txt`, `json`, `verbose_json`, `jsonl`, `md`, `html`, `srt`, `vtt`, `tsv`, `tsv_speakers`, `csv`, `lrc`, `ass` <!-- /formats -->

## Audio memory use

Inference decodes audio in blocks, downmixes it and keeps one sinc resampler
active across packet boundaries. The 16 kHz waveform stays in rolling buffers
whose size is independent of recording length. Whisper uses up to 30 seconds
per model window plus bounded speech detection and boundary lookahead.
Moonshine keeps up to 10 seconds plus 895 samples for its convolutional input.
DC removal, high-pass filtering and Silero VAD carry state across packets.
Optional level normalization measures one second at a time and ramps gain
changes over the first 20 ms of each block, or less for a short tail.
Start with the default detector for very quiet speech. It can recognize
voiced patterns below its usual loudness threshold and adjust gain after
detection. For a comparison, `--normalize` or `normalize: true` applies
up to 10× gain before detection. On [80 recordings attenuated by 58 dB](docs/recognition.md#very-quiet-speech-and-noise),
the default made 281 word errors and normalization made 378.

Speaker labels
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

## Output, evaluation and training options

Use `--table-display-bounds` for CSV and TSV continuation metadata.
`--explicit-tsv-units` adds millisecond column names to either TSV format.
`--markdown-hours` keeps hour labels for long recordings. Segment and word
times are separate. `--without-timestamps` suppresses decoder timing tokens.
`--word-timestamps` still aligns words independently.

Use `--stats --json` for structured run and per-file diagnostics on stderr.
JSONL envelopes identify failed and skipped inputs by zero-based index.
When `--output` rolls back, error and summary events go to stderr. Track
IDs range from 1 to 4294967295. Use a bigint for a JavaScript seed.

`asr eval --profile technical` preserves case, punctuation and symbols.
`spoken` enables contextual readings and month-first dates. `spoken_dmy`
uses day-first dates. `standard` retains the default policy.
`asr train --resume CHECKPOINT --strict-resume` requires every stored
configuration field. With legacy checkpoints, ordinary resume reports
the unverified settings in JSON.

## Development & Verification

For a local macOS comparison of CLI, WAV and PCM recognition, build both
artifacts with `zig build install lib -Doptimize=fast`, then run
`bun tests/recognition-parity.ts MODEL` with the English Tiny Q8 model.
The [comparison guide](review/recognition/parity/README.md) explains the
voice fixtures, optional WAV inputs and differences between builds.

The [human speech evaluation](docs/recognition.md) measures how pauses,
timestamp recovery and low-confidence retries affect word errors across
individual recordings and speakers. The [command checks](review/recognition/openings/README.md)
cover genuine repetitions, changes of word, short commands and search limits.
They score both text and timed words. The [similar-word comparison](docs/recognition.md#similar-words-in-repeated-commands)
tracks substitutions such as “stock” for “stop” and checks file and live output.

The [Round 13 implementation](docs/round13-implementation.md) covers all
[261 findings](review/round13/index.html), including matched speech trials,
unresolved recognition errors and FreeBSD guest verification.
The [Round 12 implementation](docs/round12-implementation.md) covers the
preceding 232 findings, including measurements and unresolved model errors.
The [Round 10 changes](docs/round10-implementation.md) cover stream replay,
privacy settings, measurement, training and the current speech limitations.
The [Round 9 implementation notes](docs/round9-implementation.md) map all
189 findings to code and verification, including the remaining model errors.

```bash
zig build
zig build test --summary all
zig build test-unit -Dtest-filter="connected peaks"
zig build test-c
zig build fuzz -Dfuzz-iterations=20000
zig build lib -Doptimize=fast
bun test ./ts
bun tests/integration.ts
bun scripts/formats.ts --check
zig build bench -- zig-out/bench.json
bun scripts/check-pin.ts --compiler
```

## Models and streaming

Install an offline preset with `asr models get tiny.en-q8_0 --cache`.
Then run `asr transcribe -m tiny.en-q8_0 recording.wav` with the same
`ZSR_CACHE_DIR` or default cache. A local file with the same name takes
precedence. Repeat the install command to replace a damaged preset.
Without `--cache`, downloads still go to `.zsr-models` or `--output`.
`models clean --json` distinguishes removed, busy and failed files.
Use `asr models clean --dry-run --preset tiny.en-q8_0` to count eligible
files and bytes. Omit the preset to preview all presets. Preview takes no
locks, so a matching file can become busy before removal. The model list
reports cache presence. Run `models verify` for a structural check and
supply an expected digest to check identity.

Whisper Safetensors files need a sibling `vocab.json`. For in-memory loads, pass the vocabulary bytes to `SpeechModel.loadBytes(bytes, hint, vocabJson)` or `zsr_model_load_bytes_with_vocab_v1`. The hub checks model structure and preset identity before publishing downloads. It reports the SHA-256 digest for independent comparison.

Moonshine supports English greedy transcription with segment times. Supply
the checkpoint with its tokenizer and configuration. Both
`asr models info` and `asr models verify` accept a checkpoint or its directory.
Whisper-only search, adapters, word alignment, diarization and VAD controls
are rejected. Check `confidence_available` before interpreting a segment
score. Silent recordings report `und` with zero language probability.

`asr stream --json` consumes signed 16-bit little-endian mono PCM, at 16 kHz
unless `--rate` is supplied. Append `confirmed` verbatim. Replace the displayed
hypothesis with `tentative` only when `tentative_changed` is true. A clean
EOF produces exactly one final event. Partial PCM frames fail at EOF.
Each update includes the input clock in `cursor_ms` and the last publication
boundary in `span_start_ms`. These clocks measure consumption, not word
alignment. `reason` reports agreement, silence, an adaptive pause, a window
limit or flush. `first_confirmation_ms` stays null until text is published.
A failed decode needs a fresh session. Keep the confirmed prefix and replay
from a known acoustic boundary with sufficient context.

| PCM input | Sample rate in Hz | Interleaved channels |
| --- | --- | --- |
| CLI `stream` | 1 through 4294967295 | 1 |
| Bun and native PCM | 1 through 4294967295 | 1 through 255 |
| HTTP raw uploads | 8000 through 384000 | 1 through 32 |

The local interfaces use unsigned 32-bit rates and 8-bit channel counts.
HTTP bounds the resampling and mixing workload. These are input limits.
For speech, prefer 16 kHz mono. Library steps start at 1 ms. A 1, 9 or
10 ms step consumes 16, 144 or 160 mono samples at 16 kHz. Activity
detection keeps partial frames across steps and evaluates 10 ms frames.
A decode also requires activity and enough buffered audio.
Positive `--silence-commit-ms` values below 125 use 125 ms to avoid cutting
brief pauses. Zero disables silence commits. In Zig, `pushPcmEvents` exposes
intermediate updates during a large push. Reset after an event receiver fails
before submitting any further audio. The CLI accepts `-` for stdin and
`--step-ms` from 1 to 24000 within the model context. Very small steps
can substantially increase repeated decoding. `--silence-rms-threshold`
sets the normalized RMS cutoff. A `buffering` update precedes a comparison.
In Bun, a flush closes the current generation. The next cursor starts at
zero with a new generation, as it does after a reset. Read `stream.diagnostics`
for pending stage, buffered counts, mask flags and requested and applied
silence durations. The native equivalent is `zsr_stream_diagnostics_v1`. On English-only
models the default endpoint also checks for natural pauses after sustained
speech. Multilingual models default to fixed endpointing in `asr stream`,
because readers of Filipino and Cebuano pause inside sentences. A custom
silence interval selects fixed endpointing even when set to 1200. Select
`--endpoint adaptive` or `--endpoint fixed` to override the policy.
Bun accepts the same `endpoint` values. The simple C constructor defaults
to adaptive and the extended constructor defaults to fixed. Set the policy
before pushing audio using `zsr_stream_adaptive_endpoint_v1`.

Offline transcription locks language after accepting text. Live recognition
can reassess language until `--lock-language` is enabled. A candidate list
such as `tl,en` settles on the first live window with speech. Detection seeks
speech in the first two minutes and takes up to one model window from the
onset. Detection JSON includes `scanned_ms` and a `reason` of `speech`,
`silence` or `scan_limit`. HTTP clients can read `X-Scan-Ms` and
`X-Scan-Reason`. Zig callers can set `PreprocessOptions.detection_scan`
or enable `strict_wave`. The CLI exposes this as `--strict-wave` on
transcribe, translate, detect and corpus evaluation. It checks WAV byte rates,
RF64 sizes and sample counts, speaker masks, format extensions, fact and
LIST data and printable ASCII chunk identifiers. For bounded files use
`--strict-wave --stats` to inspect finite container and data lengths,
sample count verification and trailing payload. Zig exposes the same checks
through `PreprocessOptions.wave_report`. An unknown trailing payload means
the source could not be checked without reading past the container.
HTTP container uploads accept `strict_wave=true`.
Streaming accepts raw mono s16le. It rejects a WAV signature unless
`--force-raw` is set. Bun detection returns `scannedMs` and `reason`.
The C equivalent is `zsr_detect_language_scan_v1`.
When grouping captions, a single timed entry containing several words stays
together even if this exceeds the cue limit. A zero-duration entry shares
a neighboring cue. Incomplete alignments fall back to segment text.
Zig renderers expose `cue_stats` and `strict_cues`. A positive C cue limit
requires complete, divisible word timing. The native errors are
`MissingWordTimings` and `IndivisibleWordTiming`. For SRT, WebVTT and HTML,
use `ZSR_NO_WRAP` in C or width zero in the CLI, HTTP, Zig and Bun to
disable wrapping. Native C width zero retains its 42-cell default.
Zig callers may set `Redactor.preserve_quantities` to retain numbers in
explicit total or quantity phrases ending in units. The default favors
masking phone-like numbers.

Word probabilities describe recognition confidence. An `approximate`
time is an estimate. C callers can query `zsr_word_approximate_v1`.

For FLAC in Matroska, extract the native stream before recognition with
`ffmpeg -i recording.mka -map 0:a:0 -c:a copy recording.flac`. This preserves
the encoded audio without a lossy conversion.

Use `--track-id` for an MP4 track ID or Matroska track number. The default is
the first supported track. An explicit ID on a single-stream source fails.
Zig callers can choose `.mean`, `.{ .channel = 0 }` or the default `.dialogue`
mix. Dialogue mixing protects ordinary stereo against phase cancellation.

| Input | Dialogue mix and layout limits |
| --- | --- |
| WAV/RF64 | G.711 A-law and µ-law are decoded to linear PCM before mixing. Extensible speaker masks apply even with two channels. Center is favored and LFE excluded. Data chunks share one resampler. `wavl` is unsupported. |
| Native FLAC | Standard 3 and 5–8 channel order supplies center and LFE roles where present. ID3-prefixed streams are recognized. |
| AAC-LC / WebM Opus | Use mono or stereo. Unsupported layouts such as 5.1 return `UnsupportedCodecOrLayout`. The MP4 decoder may also give this error for an invalid header. |
| ALAC and other decoded PCM without speaker roles | Multichannel data uses a channel mean. Choose a channel explicitly for isolated speech. |
| Chained Ogg Opus | A layout change between links returns `StreamFormatChanged`. Decode links separately. |

At zero temperature, `--beam-size` selects greedy or beam search.
With default search settings, regular short repetitions followed by a longer
phrase may use a joint search of up to three beams. Verbose timings include
`joint_searches` and the peak `joint_beam_size`. To cap this at one, pass
`--beam-size 1`, HTTP `beam_size=1`, Bun `beamSize: 1`, Zig
`recovery_beam = 1` or the C presence flag `ZSR_STRICT_GREEDY`.
This cap applies to beam width. Temperature fallback is a separate setting.
Hotword lists accept nonempty phrases separated by commas, semicolons or
line breaks. Supply individual phrases in the Bun array. For a voice control
with known actions, try `--hotword "play,pause,stop,resume"` and check
unrelated words as well. A hint can change a prediction without making it
correct. See the [command comparison](docs/recognition.md#command-vocabulary).

For a [list of names](docs/recognition.md#focused-spelling-checks) such as
`--hotword "Laurence,Karin,Geoffrey"`, automatic English-only Whisper
decoding can check the spelling against an unboosted reading. This applies
to lists of 2–32 words, each 4–32 ASCII letters with an initial capital
and lowercase remainder. It can add up to two searches per window. If a
list changes unrelated words, the decoder can retry with one close name.
An incorrect list can also change a correctly recognized name. The
`timings.windows.spelling_checks` and `spelling_revisions` counters report
these attempts and changes. Each accepted change carries a disagreement
warning. An explicit beam size uses ordinary prefix boosting. A boost of
zero validates the list and disables its effect on recognition.

Positive temperatures use `--best-of` independent samples, including during fallback.
Use `--seed` to reproduce sampling. A beam width above one requires a
zero-temperature pass. Patience applies only to beam search. The repetition
penalty range is 1–10. Suspect short windows may use a slower full-context
retry. Verbose JSON includes retry counts by reason, the expanded search
settings, and inclusive retry times in `timings`. Expanded inference shares
the ordinary encode and decode totals. Count it only once. A retained weak
result increments `low_confidence_windows`. Unresolved quality failures
can return `LowQualityTranscript`.

Verbose JSON and JSONL segments carry `warning_flags` and `candidate_margin`.
The margin is the absolute difference between two mean decoder log scores
on the same encoder output. It is null when there is no usable second vote.
It is not a probability. Flags can be combined.

| Bit | Meaning |
| ---: | --- |
| 1 | Weak acoustic evidence |
| 2 | Searches disagreed |
| 4 | Repetition or rhythm mismatch |
| 8 | The beam cap blocked a repeat check |
| 16 | Other quality concern |
| 32 | A retry was needed for a shorter Moonshine window, an empty command or an unconfirmed repeated opening |
| 64 | An isolated word differed from the last word of a supplied prompt |
| 128 | Two word positions have low combined confidence in this caption |

For English-only Whisper with at least 1,000 audio context positions, bit 128
uses decoder probabilities from unedited captions with at least three word
positions outside the short-command path. It compares the geometric mean
of the two lowest word probabilities with a cutoff of 0.40. When the
decoder [extends a caption after checking a continued ending](docs/recognition.md#confidence-after-extending-a-caption),
the cutoff for that caption is 0.65 through eight words and 0.50 for
longer captions. A score below the cutoff sets the warning. This check
uses the existing decoder scores and works without word timestamps. Each affected window counts once in
`low_confidence_windows`. When this is the only warning, only the affected
captions contribute to `warned_ms`. Review [measured misses and false alarms](docs/recognition.md#reviewing-uncertain-wording)
before using warnings to prioritize transcripts.

The [Round 13 results](docs/round13-implementation.md) compare warnings and
recognition on short commands with the [previous measurements](docs/round12-implementation.md).
For short speech recovered by the energy detector, automatic search can retry
an empty result once on the original audio with two beams. A recovery beam
limit of one disables that retry. Moonshine checks a possible extra copy
against an independent decode. It accepts one fewer copy only when the
acoustic count agrees and the opening word and entire suffix match.

The [sentence-ending checks](review/recognition/sentences/README.md) cover
closing timestamps inside spoken words. For English-only Whisper models,
`timings.windows.ending_checks` counts second readings without timestamps.
`confirmed_endings` counts caption extensions when both readings agree
on the word count and the final three words. Automatic search and explicit
beams of at least two can run these checks. An explicit `--beam-size 1`
disables them.

Automatic English-only Whisper decoding can also [check for speech crossing
a caption boundary](docs/recognition.md#speech-crossing-a-caption-boundary).
`timings.windows.boundary_checks` counts extra searches using the existing
audio encoding. `continued_endings` counts extensions through the end of
a spoken word. `resumed_phrases` counts longer readings that include a
phrase already underway at the cut. These readings carry a disagreement
warning. An explicit beam size or a recovery beam limit below three
disables both checks.

Automatic English-only Whisper decoding can also [recheck uncertain
sentences](review/recognition/selection/README.md). A timed three-beam
reading must improve the average score of the text tokens and agree
with the words of a second three-beam reading without timestamps. The
two searches share the original encoded audio. `timings.windows.lexical_checks`
counts extra searches and `lexical_revisions` counts accepted changes.
Revisions carry a disagreement warning. An explicit beam size disables
this check, as does a recovery beam limit below three.

If the average score is high but [one word is uncertain](docs/recognition.md#one-uncertain-word),
the same two searches can correct one letter or join two fragments
at the end of a sentence. Both must agree on the words and preserve
quantities written with digits. Active vocabulary hints disable this check.

If a short sentence remains uncertain, automatic decoding on small
English-only Whisper models can [try the full audio context](docs/recognition.md#full-context-for-uncertain-sentences).
It encodes the same audio with more padding. Timed and untimed searches
must agree on the words before the decoder can replace the sentence.
`timings.windows.context_checks` counts extra encodings and
`context_revisions` counts accepted changes, which carry a warning.
This step requires dynamic context, no prompt or active vocabulary hints,
and the same automatic beam settings as the sentence check.

An early timestamp can hide two words inside one. After confirming
the ending, the decoder can [recheck a weak interior word](review/recognition/splits/README.md).
It keeps the surrounding words and requires both full-context searches
to agree. The same context counters and disagreement warning apply.

The decoder also checks [repeated clauses and compressed word times](docs/recognition.md#repeated-clauses-and-compressed-word-times).
When a second copy has implausibly short word times, both full-context
readings must match the entire first clause before the decoder can accept
one copy. A short final word alignment can trigger a similar review of the
end time. These reviews use the same context counters and warning flags.
A sustained final “s” or “z” sound can also trigger a boundary check with
two readings on the existing audio encoding.

For [fading endings and short replies](docs/recognition.md#fading-endings-and-short-replies),
the decoder can extend a caption when two searches agree on the ending.
An extra final word requires agreement with a third, timed reading at
full context. Two distinct hissing sounds followed by vowels can also
trigger a full-context check of an uncertain two-word reply. These
checks use the existing boundary and context counters. A replacement
transcript carries a disagreement warning.

The [quiet audio checks](docs/recognition.md#quiet-audio-around-sentences)
keep a faint, unvoiced opening with the sentence when a turn boundary
would isolate it. An ending confirmed at the last sample can now close
the window directly. For two matching three-word captions, the decoder
checks the original word times and requires two full-context readings
before returning a single copy.

When [a quiet word precedes a much louder sentence](docs/recognition.md#quiet-speech-before-a-louder-sentence),
the default English-only decoder can raise the level of the opening
alone. It checks for sustained voicing, a pause and a strong new onset.
It keeps existing turn boundaries and leaves the following audio unchanged.

An [empty first reading with a prompt](docs/recognition.md#an-empty-first-reading-with-a-prompt)
can trigger two or three extra searches in automatic English-only Whisper
decoding. The timed reading keeps the prompt. A search without the prompt
or timestamps checks its words. If they differ by a single letter in a
weak word, a third, timed reading must confirm the entire unprompted
sentence. The decoder protects spellings in the prompt. An explicit beam
size or active vocabulary hints disable this recovery.

After a quality failure or an empty prompted reading,
`timings.windows.quality_checks` counts extra searches on the same encoded
audio. `confirmed_recoveries` counts accepted results from these checks.
They retain a low-confidence warning. `timings.quality_retries` counts
fresh full-context passes triggered by quality failures.

Whisper can reject short digital loops repeated for at least one second,
including chords that survive the input filter. The offline detector counts
these samples in `timings.windows.stationary_samples`. Disabling VAD bypasses
this check. Live Whisper checks its active buffer for the same pattern.

For [quiet speech](docs/recognition.md#quiet-speech-and-gain-changes), the
English-only Whisper decoder can amplify a detected region or live buffer
before recognition. It keeps the original samples for voice detection.
Offline, `--no-vad` and diarization bypass this adjustment. This is separate
from `--normalize`, which runs before detection. `timings.windows.quiet_regions`
counts amplified regions and `level_scratch_bytes` reports the retained
capacity of their separate buffer.

During offline English-only Whisper transcription, the default energy
detector can [retain weak parts of a turn](docs/recognition.md#recovering-faint-parts-of-a-turn)
when nearby speech clears the ordinary threshold. For weaker input, the
detector checks for a varying envelope and a repeating waveform consistent
with voiced speech. This can miss whispered or very short replies. Regions
classified as too quiet to decode count toward `silent_samples`.
`timings.windows.faint_frames`
counts the recovered 10 ms hops within `active_frames`. To keep a strict
minimum RMS, set `--vad-threshold 0.0001` or send `vad_threshold=0.0001`
over HTTP. Zig callers can set `TranscribeOptions.preserve_faint = false`.
Silero, diarization and custom energy detector settings skip this recovery.

`timings.windows` counts warning events separately from decoder windows.
Overlapping warnings and gaps up to 250 ms form one event. Use segment
start and end times for emitted text. `active_frames` counts detected frames
once each, with 10 ms hops for the energy detector and 32 ms for Silero.
`activity_without_text` signals a possible omission and can also occur on
noise. `recovered_short` records an attempt to decode an isolated, modulated
short attack at EOF. `copied_bytes` counts retained PCM shifted during
buffer compaction and excludes allocator moves. `relocated_pcm_bytes` estimates
the live bytes moved on address changes. `peak_pcm_bytes` measures capacity.
`score_copy_bytes` and `flag_copy_bytes` count metadata shifts. `warned_ms`
excludes gaps and overlap. `candidates` keeps up to eight search summaries
without transcript text, with overflow counted in `omitted_candidates`.
`decoded_samples` includes repeated encoder inputs at 16 kHz. For Moonshine,
`retry_count` includes recovery probes and smaller windows. `recoveries` counts
successful opening repairs. The `short_samples`, `silent_samples`,
`stationary_samples`, `transient_samples` and `empty_samples` counters sum
discarded input by reason. `discarded_windows` counts all reported discard
events. `discards` contains the first eight, each with `start_sample`,
`samples` and `reason` on the 16 kHz input clock. `omitted_discards` reports
truncation and `last_discard` preserves the final range. Unsupported counters remain zero.

Zig callers can set `TranscribeOptions.allow_expansion = false` to disable
full-window recovery after a quality failure. This can lose words.

`--no-vad` disables the VAD scheduler and pause checks for isolated short
answers. Duration limits, trimming trailing silence, acoustic turn splits
and decoder recovery still apply. Explicit VAD parameters require VAD.
In ordinary Whisper transcription, a short breath between longer phrases
preserves context when the sound level stays comparable. Diarization keeps
the more sensitive pause detector. A closing timestamp inside the final
syllable can extend to its release. Sustained speech or a new onset still
gets another decode. With default search, a short burst of unusually dense
text that fails quality checks can trigger a full-context retry.

With the default search and fallback enabled, a regular four-word run
followed by connected speech can trigger a width-four beam candidate.
It must preserve the run and fit the following phrase into its available time.

For batch output, `--threads` is the total thread budget and `--jobs` is
the maximum number of files in flight. The CLI conservatively rejects
case-folded or canonically equivalent output stems on every filesystem.
For multiple local files with `--output-dir`, workers continue after a
file fails, including at `--jobs 1`. The command exits unsuccessfully if
any file failed. Sequential stdout and stdin processing stop at the first
failure. Use `--stats` to see the effective job and thread counts.
`--speakers 0` selects automatic diarization. Pauses between short answers
can split recognition windows in this mode. Speaker labels can also split
a segment at word boundaries. Missing speaker evidence leaves the label blank.

Use `tsv_speakers` for start, end, speaker and text columns. Plain `tsv`
retains its three columns. CSV leaves missing confidence empty. SRT, VTT
and the HTML viewer support custom caption widths and words per cue.
Zero width selects the default 42 cells in the CLI, HTTP and C interfaces.
ASS uses karaoke times and rejects custom width and word limits. ASS and
LRC coalesce events that share a centisecond. LRC prefixes bracket-leading
speech with a word joiner to separate it from timing tags. A literal leading
joiner is doubled. After removing the generated timestamp and speaker label,
use `formats.unescapeLyric` on the segment to reverse this escape. Coalescing
and line flattening are still lossy. SRT uses entity
escapes for literal angle brackets and ampersands. Use an entity-aware reader.
Speaker labels stay intact even at narrower widths. Punctuation does not
consume a word slot. Incomplete word lists fall back to segment text.
Supply `--diarize` for labels in `tsv_speakers`. Both TSV schemas use
`text/tab-separated-values`. Verbose JSON and JSONL include nullable
`confidence_logprob`. When `confidence_available` is false, ignore legacy
numeric scores, including the placeholder `avg_logprob`. The same convention
applies to Bun events and C JSON. Plain text has no timing or speaker fields.

With `--live`, `jsonl` emits one record per settled segment. Live `json` and
`verbose_json` use the same line framing and finish each input with a
`type=done` object containing `input`, `segment_count` and `duration_ms`,
even on silence. Text mode prints timestamped lines. Choose one of `--live`, `--output` and
`--output-dir`. Use `--output-dir` for structured multi-file results.
Inputs, model files and their sidecars must be distinct from destinations.
Files are replaced atomically after successful rendering.

### Redaction and uploads

Use `--redact all` or combine `email,phone,ssn,card,ip,url,dob`. Repeated
categories are combined. Empty elements and unknown categories fail.
Add `--redact-spoken-digits` for English digit names after an identifier
cue or `--redact-card-codes` to cover a CVV or CVC after a card. Both flags
require applicable categories. Use `--redact-partial-ssn` with `ssn`,
`--redact-internal-mailboxes` with `email`, `--redact-birth-cues-only` with
`dob` and `--redact-preserve-quantities` with `phone`. The last two narrow
masking and can expose more text. For offline segment text, `--group-redactions`
prints a single marker for a match spanning several segments. Each
affected timed word remains protected.
These patterns can miss recognition errors and mask ordinary speech.
Phone matching covers common North American formats, international numbers
with a plus sign and selected local forms. Spoken English “at” and “dot”
require a domain. A bare nine-digit number immediately following “account ”
is excluded from the SSN rule. Live redaction suppresses tentative text.
A private suffix over 16 KiB or 256 pending segments stops delivery with
`RedactionLimitExceeded` (HTTP 422 or C recognition failure). Review the result before sharing sensitive recordings.

Transcription, translation and language detection accept a multipart `file`
or direct audio. Send `application/octet-stream` for container detection,
`audio/pcm` for little-endian signed 16-bit samples or `audio/L16` for
big-endian samples. Both raw formats default to 16 kHz mono. Set `rate`
(or `sample_rate`) and `channels` in media parameters or the query.
Send exactly one multipart `file` and put raw PCM parameters on its media
type. Encoded media types are hints. The decoder identifies the actual
container from the bytes, including when a recognized encoded media type
differs from the payload. Raw PCM and L16 use the declared sample format.
Unknown fields and conflicting scalar settings across query, form and
media parameters fail. `redact[]` and `redact` both collect categories.
Requesting word or speaker metadata promotes compact JSON to verbose JSON.
Detection accepts model and audio settings only, with JSON output.
Use `track_id` for track selection and `seed` for sampling. A supplied
`model` must match the served model ID. Raw input rejects track selection.
Write HTTP integers in decimal digits without signs or separators.
A supplied `format=s16le` belongs with `audio/pcm` and `format=s16be` with
`audio/L16`. Once an SSE response begins, a truncated frame produces one
`transcript.text.error` event. Before streaming begins it returns HTTP 400.

| CLI option | HTTP transcription field | Accepted values |
| --- | --- | --- |
| `--beam-size` | `beam_size` | 1–8 |
| `--best-of` | `best_of` | 1–32 within the decoder schedule |
| `--patience` | `patience` | 1–10, exactly 1 with a single beam |
| `--temperature` | `temperature` | 0–2, zero with beam search |
| `--repetition-penalty` | `repetition_penalty` | 1–10 |
| `--hotword-boost` | `hotword_boost` | 0–100 with a hotword |
| `--vad-threshold` | `vad_threshold` | 0–1 minimum RMS for energy VAD |
| `--no-speech-threshold` | `no_speech_threshold` | 0–1 |
| `--logprob-threshold` | `logprob_threshold` | Nonpositive |
| `--compression-ratio-threshold` | `compression_ratio_threshold` | Positive normal float32 |

These controls apply to Whisper. The public service uses the loaded model.
Local model paths, adapters and draft models are CLI settings.
Verbose diarization reports `speaker_stats` with requested count, usable
windows, clusters, assigned identities and summed unlabeled segment time.
A recording may yield a single identity even when more were requested.
Silent or ambiguous speech need not be assigned a label.
`ambiguous_windows` counts uncertain speaker assignments, including labels
reused only after comparing the features shared by short replies and longer
turns. Different voices can still share a label. See the
[speaker matching results](docs/recognition.md#speaker-matching-across-short-and-long-turns).

```bash
curl -N -H 'Content-Type: audio/L16; rate=48000; channels=2' \
  --data-binary @speech.s16be \
  'http://127.0.0.1:8080/v1/audio/transcriptions?stream=true&delta_only=true&redact=email'
```

SSE requires JSON transcription or translation.

| Requested annotations | `delta_only` | Each delta | Successful final event |
| --- | --- | --- | --- |
| None | false | Text | Full transcript and segments |
| Words or speakers | false | Text | Full transcript with available annotations |
| None | true | Text | Duration and segment count |
| Words or speakers | true | Text and optional annotated segment | Duration and segment count |

Append `transcript.text.delta`
verbatim. With `delta_only=true`, deltas can carry a `segment` with requested
speaker or word details. The final summary contains `duration_ms` and
`segment_count`. Omit `delta_only` to get the full `transcript.text.done`.
In full mode, deltas contain text and requested word timings arrive in the
final event. In delta-only mode, read timings from annotated deltas as they
arrive. Empty or unavailable word lists can be absent.
A terminal `transcript.text.error` can report a failed upload or decode
after streaming starts. A client may close its sending half after the body.
Check `X-Request-Id` for correlation. A full queue returns HTTP 503.
The metrics endpoint returns `Vary: Accept`. Explicit `format=json` or
`format=prom` (aliases `text` and `prometheus`) overrides Accept. Conflicting
formats return 400. Without a format, the server negotiates JSON or UTF-8
Prometheus text version 0.0.4 and returns 406 if neither is acceptable.

`/metrics` exposes pending requests, inference waiters, rejected requests
and separate distributions for dispatch and admission to compute. The
latter counts every admission, including reacquisition after an SSE write.
`queue_ms` includes `dispatch_ms` and `reacquire_ms`. Socket waits during
recognition count toward `publish_ms`. Buffered multipart requests can reuse HTTP/1.1 connections.
`responses_buffered` counts replies returned to the HTTP worker. Streamed
uploads and SSE use a bounded writer and close the connection. `responses_sent`
counts completed writes, `responses_failed` counts preparation failures and
`responses_interrupted` counts writes interrupted after delivery starts.
Detection has its own `detections_buffered`, `detections_sent` and
`detections_failed` delivery counters. `detection_rejected` and
`detection_errors` count rejected requests and server errors respectively.
`peak_kernel_workers` counts the most workers observed doing kernel work
at once. On POSIX systems, SIGINT and SIGTERM request graceful shutdown. `completion_errors` counts local errors
encoding final events. `compute_slots` and `peak_compute` describe the
slot limit and observed peak. Use `?format=prom` for Prometheus.

### Bun and C input

`model.transcribeReader(readInto, options, onSegment)` fills a borrowed
Uint8Array synchronously. Return a byte count, return zero at EOF, or throw
to abort. The optional segment callback receives one settled segment at a
time. Returning false cancels delivery. With a callback, the final transcript
contains summary metadata and empty text and segments. The C equivalent is
`zsr_transcribe_reader_v1`. Reader callbacks must return for cancellation
to take effect. The extended C options support native-only and JSON-only
results, a sampling seed and a track ID. Use `zsr_present_options_v1`
to distinguish explicit zero from an omitted boost, VAD pad or silence
duration. Callback cancellation returns `ZSR_CANCELLED`. The C result
`segment_count` is the retained array length. Use
`zsr_result_delivered_count_v1` for the delivered count, also reported
as `segment_count` in JSON. A Bun segment callback must be synchronous.
Thrown values propagate to the caller.

Use a supported language name or code, optionally followed for codes by
hyphen- or underscore-separated alphanumeric subtags of 2 to 8 characters.
For example, `en-US` and `zh_Hant_TW` select their primary languages.
This subset excludes single-character extensions. Omit the hint for
automatic detection. Empty language strings are invalid.
A Bun stream with a partial interleaved frame reports `TruncatedPcmFrame`
on flush. Push the missing samples in the same format and flush again,
or reset the session. A midstream format change reports `StreamFormatChanged`.

JavaScript options are checked before processing. Use the documented camel-case
keys, omit unused fields and supply a concrete value for each option. Use
`strictLanguage: true` for exact recognition codes. Regional qualifiers
otherwise resolve to the supported base language. Audio stream creation
rejects offline-only settings such as `groupRedactions`.

Use `stream.diagnostics` for the effective endpoint, silence interval and
an advisory flag for intervals over one day. Zero disables silence endpoints.
`inputFormat` uses Hz/channels. `pendingStage` distinguishes an incomplete
interleaved frame, initial resampling and pending recognition. Empty pushes
preserve these fields. A reset clears the input format. The raw streaming
CLI reports per-update `decoded_samples`, `encoder_frames`, `cache_hits`,
`deferred_samples` and `eligible_fragments` with `--json`.

For nonblocking inference, use a `SpeechWorker`. Each worker owns a model
and accepts one operation at a time. Await every push before sending more
audio. Flush or reset before replacing a buffered stream. Set `transfer: true`
only when giving up an entire input buffer. A transferred buffer detaches
from the sender, including every alias. A full-range subarray is transferable
and detaches the original too. Partial views and requests containing
nonblank prompts or nonempty hotword lists are copied. A prompt trimmed to an
empty string and an empty list still permit transfer. `requireTransfer: true`
conflicts with `transfer: false`. For other transfers, ownership changes
at dispatch, even if decoding later fails. Omit transfer to retain a
retryable copy. Use `await worker.preflight(options)`, `model.preflight(options)`
or `zsr_validate_options_v1` to validate session options and tokenize
prompts before sending audio. This check does not read media or check
track availability. Worker methods include model inspection, language
detection and adapter attachment. Use `changesOnly` and `lockLanguage`
to select the live policies. Closing waits for pending work and releases the stream and model.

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
retained between pushes. Flush latency and time to final confirmation
include end-of-stream work. Run `bun scripts/contention.ts MODEL WAV 5 4`
to compare one, two and four HTTP clients with a four-thread budget.
For a known fixture, set `ASR_EXPECT_SPEECH=1` or `ASR_EXPECT_SILENCE=1`.
`ASR_EXPECT_DURATION` and `ASR_DURATION_TOLERANCE` are seconds. The report
separates first delta and maximum delta gap from request duration and
identifies scheduling profiles skipped under `ASR_MAX_THREADS`.

For offline quality measurements, run `bun scripts/corpus.ts MANIFEST MODEL`.
Use a versioned TSV with a path relative to the manifest, reference and
language code. The report includes edit counts, empty hypotheses, failures
and latency per language. Add a baseline JSON as the third argument to
fail on changed corpus or model contents, language coverage, errors,
false speech or per-clip regressions. Binary and runner identities are
recorded alongside the scoring configuration. Measure a fresh baseline
after changing scoring rules. Version 6 measures automatic recognition by
default. Set `ASR_PROMPT_LANGUAGE=1` to give the decoder the reference language.
`und` retains neutral scoring and no language hint. The optional fourth TSV
field is a JSON list of ordered, nonoverlapping speaker intervals in seconds,
for example `[[0,2,"A"],[2,4,"B"],[4,6,"A"]]`. Set `ASR_SPEAKERS` to enable
this field. `referenceTurns` measures word centers, missed transitions and
spurious transitions. `errors` measures cluster purity, while
`assignmentErrors` also penalizes splitting one reference speaker across
identities. `uncovered` counts intervals with no timed word.
`turnEnds` is a pause-based coverage proxy. Regenerate older baselines
to include per-clip totals, effective scoring flags and model sidecars.

Use `ASR_REPEATS=3` on both runs and `ASR_P95_BUDGET=1.2` on the comparison
to gate p95 latency at 120% on the same runner. Each language needs 20
timed samples for this gate. Shorter runs report the sample count, minimum,
median, maximum and an undersampling warning. `ASR_RUNNER` adds a machine
label. Set `ASR_COMPARE_CONTEXT=1` for a paired full-context run with
per-clip wins, ties, losses and time differences. The two modes alternate
order. Set `ASR_CONTEXT_ADVISORY=1` to report control regressions without
failing the primary measurement. `ASR_SPEAKERS=0` requests
automatic labeling or use a positive speaker count. The report counts
unlabelled words in the last half second before gaps of at least half
a second and at EOF. This measures coverage only.

For the manual quality workflow, set `ASR_CORPUS_VERSION` and provide the
run ID that produced `asr-corpus-<version>` in the same repository. Include
`manifest.tsv`, `model.bin` and the referenced audio at the artifact root.
Choose `measure` to create a baseline. The default `check` mode requires
`baseline.json` in the artifact. Only use recordings cleared for that
environment.

## Philippine languages

Filipino and Tagalog (`fil`, `tl`, `fil-PH`), Cebuano (`ceb`, `bisaya`), Philippine English (`en-PH`) and Taglish or Bislish code switching (`taglish`, `bislish`, `tl,en`) work on every interface. Whisper has no Cebuano token, so Cebuano decodes with the Tagalog token and a Cebuano prompt and reports `ceb`. `asr eval -l fil` and `-l ceb` score with Filipino and Cebuano normalization. See [docs/philippine-languages.md](docs/philippine-languages.md) for language selection, scoring rules, hotwords, streaming, the benchmark script and LoRA adaptation. Cebuano and Filipino adapters for `small`, trained on FLEURS, ship in [adapters/](adapters/README.md): Cebuano WER drops from 50% to 38% and Filipino from 26% to 23%.

## Training and evaluation

Training and evaluation resolve relative audio paths beside the manifest.
Use `--paths-from-cwd` for older working-directory-relative lists.
Training manifests have tab-separated audio path, transcript and optional language columns. The third column overrides `--language`, which defaults to English. Each recording and reference must fit the model contexts. In evaluation manifests a trailing tab with no reference marks a silence example.

Use a positive `--lr` for training. Audio is bounded by the model context
during decoding. Use `--mel-cache-mb` for features shared across both
splits (default 64 MiB) and `--cache-mb` for encoder results (default
128 MiB, active with `--no-spec-augment` across multiple epochs). Set either
budget to zero to disable it. JSON reports budgets and bytes retained,
encoder hits and training source reads including preflight.
`--shuffle-seed 42` gives reproducible epoch order. `--checkpoint run.state`
atomically saves training state after each epoch. Resume an interrupted run
with `--resume run.state` and the same model, data, options and planned
epoch count. Supply `--checkpoint` again to keep saving. Keep these local
snapshots separate from the inference adapter produced by `-o`.
The `ZSRTRAIN5` checkpoint includes a checksum over the header, configuration
and arrays. It identifies mismatches in rank, alpha, learning rate, epochs,
augmentation, shuffle settings, weight decay, Adam coefficients, epsilon and gradient clipping.
Compatible `ZSRTRAIN3` and `ZSRTRAIN4` snapshots can still be read.
Restore validates both loss values and optimizer variances before changing
the model. Audio identity uses decoded PCM, so edits to container metadata
and changes to the feature cache budget leave it intact. Older states require a fresh run. A completed
checkpoint can regenerate an adapter and write a new checkpoint without
extra updates. With SpecAugment, the effective active frame count is part
of resume identity. Earlier checkpoints using a different signature can
require a fresh run. Validation checks the identity of the base weights. The adapter is
always Safetensors regardless of its extension.

Reported training losses are online means. Supply `--validation heldout.tsv`
to reload the serialized adapter and measure final token loss without updates
before replacing the output. A failed validation preserves the previous adapter.
Use `--json` for the epoch, sample counts, losses and publication details.
Training rejects validation recordings shared with training, including
identical copies. It also reports suspected copies after trimming digital
silence before DC filtering. This check does not detect arbitrary edits,
background noise or recompression. Identical training rows remain weighted
repeats. Both splits reject labeled digital silence. Target comparisons
collapse internal whitespace and keep differences in wording and case.
Conflicting targets within a split fail with both line numbers.
Validation loss weights repeated tokens. JSON reports source reads, feature
reuse, duplicate counts and cross-split label conflicts separately. The
resume path and restored snapshot format describe the input state.
`checkpoint_published` and `checkpoint_format` describe the output state.
Use `--allow-validation-overlap` only for an in-sample
score. Inspect `in_sample` and `validation_overlaps` in JSON.
`resume_epoch` is the restored epoch. `processed_this_run` excludes
restored steps and `samples_seen` includes them. A supplied language
default is validated even when every row overrides it.

### Evaluation

Choose a literal `--ref` and `--hyp` pair or `--manifest` with a model.
Recognition options and `--report` apply only to manifests. An initial UTF-8
BOM is accepted. Blank optional language fields use the default. Repeated
clips retain their weighting. The summary counts repeated clips and
references that disagree with the first occurrence. Resolved file identities
also catch aliases. Declared silence is tracked separately from references
that normalize to empty text. Use `--contextual` for contextual quantities,
fractions, clock times, dates, units and identifiers. Repeat `--sound-tag`
to supply a replacement vocabulary for ignored bracketed sounds, e.g.
`--sound-tag music --sound-tag "crowd noise"`. The JSON result includes
the effective list. Use `--strict-manifest` to reject conflicting references.

Corpus reports use configuration version 6. Regenerate older baselines.
Speaker trials require lexical word labels. For old timing-only fixtures,
set `ASR_ALLOW_UNLABELED_WORDS=1` explicitly on both runs. Empty labels
remain invalid. The report separates zero-duration and duplicate entries
from scored words and retains language, recovery and annotation changes.
Repeated trials compare aligned text, segment bounds, timing accuracy flags
and confidence rounded to four decimal places. Word containment allows 2 ms
for rounding. Reference turn coverage and full-context control failures
are reported separately. Advisory controls stay visible when a report is
used as a baseline.

When comparing two strings, an omitted or `auto`
scoring language uses English normalization. A manifest run uses the
recognized language in this case. An optional third column declares the
reference language for scoring without changing recognition. Language
groups report their own primary metric and denominator. Regional tags use
the primary subtag. Specify the language to preserve
non-English spellings and numbers. Inspect `scoring_language` and
`primary_metric` in per-file reports. WER uses whitespace-delimited tokens.
CER is the primary measure for scripts without word spaces. For these
languages it ignores spaces by default. Set `eval.Options.count_cer_spaces`
to override the policy in Zig. Empty reference denominators yield JSON
`null` rates. Inspect insertion counts and false speech separately.
`primary_zero_edits` reports metric equality independently of normalized
text equality. Opt into `--join-initials` and `--ignore-sound-tags` or use
`ASR_JOIN_INITIALS=1` and `ASR_IGNORE_SOUND_TAGS=1` in the corpus runner.
Sound filtering removes recognized bracketed or parenthesized markers such
as `[background noise]` and `(laughter)`. Zig callers can supply `Options.sound_tags`.
Use `--contextual` or `ASR_CONTEXTUAL=1` for English titles, years, digit
groups, simple fractions, quantity units and suffix plus signs. These rules
can change scores for ambiguous phrases. Keep the same flags across runs.

### Release coverage

The release workflow tests installed Bun workers on Linux, macOS and Windows
on x64 and arm64. A FreeBSD x64 guest runs the staged CLI and C lifecycle test
against the packaged shared library. The [local FreeBSD run](review/round13/after/freebsd.txt)
also checked a synthetic half-second silence recording. The release workflow compares standalone members with packaged
binaries and reads published versions back for comparison.

### Adapter format

Training targets the final decoder cross-attention output projection. Native Safetensors checkpoints store the format name zsr-lora-v1 and a positive lora_alpha in metadata. Each target has paired F32 matrices named decoder.blocks.N.cross_attn.out.lora_a (rank × input) and decoder.blocks.N.cross_attn.out.lora_b (output × rank). Ranks 1 through 64 are supported. Loading rejects unmatched or incompatible pairs before replacing any adapter. PEFT naming and configuration files are outside this schema.

## License

MIT
