# Round 8 implementation record

This is the companion to the [163-item review](round8.md). The [ranked findings](../review/round8/findings.csv) and captured outputs remain the original observations. The entries below describe implementation coverage. Some recommendations suggested a particular experiment. Where a simpler implementation removed the original failure, the verification uses observable output and targeted tests.

## Local results

The counts below describe separate checks on macOS arm64 with Zig 0.17.1. Probe counts include expected errors and diagnostic examples. They are independent of the 163 review ranks.

- **Builds and tests.** All 15 Zig build steps succeeded, including the C smoke test. The final incremental run counted 166 passes and three skips, with two other test groups cached. Accelerate and Metal were disabled. All 15 Bun tests, the integration suite, the local distribution checks and all 41 extended speech assertions passed. The Zig formatting, compiler pin, format registry and whitespace checks passed.
- **Recognition.** The eight pauses from 0 to 1200 ms kept “Yes, No, Yes” in all 32 runs across offline, automatic and fixed single-speaker output, and live transcription. All eight automatic runs returned the first speaker after the interruption. On paired debug and optimized PCM runs, both retained “Stop” and “No” alone and after the announcement, plus four waits or nows and one instruction. The two builds differed in rendering “nine” as a digit or a word. The optimized native run retained one counting sequence and one “Turn right” in both text and aligned words.
- **Audio.** Detection classified all 12 silence or single-frequency cases as silence and all 18 speech cases as speech. All 24 speech clips with initial silence, a click or a beep across the two models retained the reference words, ignoring punctuation and case. All 15 ordinary two-to-six “Wait” clips kept the count and the following instruction. Both voices retained two deliberate “Turn left” commands.
- **Training.** The validation checks caught exact copies, leading and trailing zero padding, silent targets and conflicting references. Two epochs with both caches disabled read the source three times. With 1 MiB for mel features and 128 MiB for encoder output the same training example needed one read and produced one encoder hit, with unchanged loss. Resuming the completed checkpoint with the new budgets processed zero additional examples.
- **Interfaces.** All 19 tested format names and aliases gave matching silent-output lengths through the two Bun calls. JSONL, SRT and LRC returned empty strings. The integration run exercised uploads, live completion and the four SSE modes. All 12 loopback contention profiles completed without request failures.
- **Additional probes.** The review scripts exercised 170 text examples, 68 caption cases, 41 corpus scenarios, 40 CLI cases, 107 HTTP cases and 21 media cases in both strict and tolerant modes. The HTML startup measurement used a local DOM stub. Registry checks used local fixtures. These checks do not measure browser rendering or verify a published release.

## Verification

- Run `zig build test -Dstrip=true -j1 --summary all`, `zig build lib -Doptimize=fast -j1`, `zig build -Doptimize=fast -j1`, `bun test ./ts`, `bun tests/integration.ts` and `python3 tests/distribution.py`. Use the pinned toolchain. The explicit Bun directory keeps archived tests inside build output out of the run.
- Follow the [reproduction guide](../review/round8/README.md) for the corpus, scoring, captions, CLI, native and loopback probes. Redirect results under `zig-out` to preserve the original observations. For the strict media pass, add `--strict-wave` to the transcription arguments of a temporary copy of the media probe.
- For macOS speech checks run `ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts "$M"` and `bun tests/rhythm-controls.ts "$M"` with the cached Tiny English Q8 model. The second command reports changes under altered tempo, padding, gain and beam caps separately from the ordinary controls. Compare word counts, the number of following instructions and the exact text.
- Distribution tests use local archives and simulated metadata. The original package probe stages an intentionally incomplete package, so the new root check rejects it before registry validation. The updated distribution tests exercise metadata and retry behavior separately.

## Recognition limits

The optimized [rhythm sweep](../tests/rhythm-controls.ts) matched 26 of 30 normalized transcripts. All 30 contained the phrase “I said go” once. All three explicit beam limits were respected.

| Condition | Exact | Observed errors |
| --- | ---: | --- |
| Ordinary rate, gain and search | 15/15 | None |
| Lower gain or 80 ms padding | 6/6 | None |
| Tempo changed by 10% | 4/6 | Samantha added “along” when slowed down. Karen said “Wait” and the model returned “Wade” when sped up. |
| Beam limited to one | 1/3 | Samantha gained an extra phrase. Karen’s “Wait” became “Wade”. |


Tiny English Q8 heard an isolated synthetic “Noah” in Daniel’s voice as “No.” The same voice retained the name in “Noah is coming tomorrow.” Samantha and Karen retained the isolated name. The decoder uses local acoustic boundaries and search settings, with no spelling rule for a specific name. Moonshine still substituted “it” for “at” in the train sentence. These controls measure the specific interruptions, counts and segment boundaries under review. They cannot establish general recognition accuracy.

## Compatibility notes

- Baseline configuration is now version 5. Re-measure previous corpora. Annotation probabilities are compared after rounding to four decimals and word containment has a 2 ms tolerance.
- New snapshots use ZSRTRAIN4. The reader still accepts compatible ZSRTRAIN3 data. Resume signature changes can require a fresh run for unverified precomputed features.
- An explicit format controls metrics even if Accept disagrees. Live JSON and verbose JSON have terminal records. JSONL stays segment-only. See the [usage and streaming contracts](../README.md).
- The optional quantity exception is conservative and off by default. Padded-copy detection trims digital silence, so it cannot guarantee detection after editing or lossy compression. Indivisible timing entries can exceed the word budget of a cue.

## Changes by original rank

### Redaction

| Ranks | Implementation | Change |
| --- | --- | --- |
| 1, 12, 13, 35 | [redact.zig](../src/decode/redact.zig) | Mask the base phone independently. Carry local context and bounded extensions across publications, including spaced digits and extn. |
| 14, 15 | [redact.zig](../src/decode/redact.zig) | Normalize fullwidth digits and ideographic separators. Recognize individually dictated SSN digits after a cue. |
| 16, 37, 38, 39 | [redact.zig](../src/decode/redact.zig) | Recognize IP address and IPv4 cues. Consume literal and spoken separators independently and require a complete last octet. |
| 17, 18, 19, 40, 41 | [redact.zig](../src/decode/redact.zig) | Keep spoken periods and spelled mailbox parts together, handle fullwidth email syntax and bound matches in surrounding prose. |
| 36 | [redact.zig](../src/decode/redact.zig) | Add opt-in preservation of explicit quantities in units. Conservative masking remains the default. |
| 42, 43 | [redact.zig](../src/decode/redact.zig) | Accept spaced scheme punctuation and ordinal dates with a connecting “of”. |

### Recognition

| Ranks | Implementation | Change |
| --- | --- | --- |
| 2, 3, 21, 22, 44, 45, 46 | [Transcriber.zig](../src/decode/Transcriber.zig) | Use local pauses and the next voiced onset to isolate short turns. Drop inherited prompts and suppress stochastic continuations on short answers. |
| 20, 23 | [Transcriber.zig](../src/decode/Transcriber.zig) | Recheck a repeated list on the same encoded frames. Remove a second copy only when the audio supports one instruction and the aligned copy is unusually short. Check adjacent windows for a compressed suffix or a fading final word with no new onset. |
| 32, 33, 34 | [speech-controls.ts](../tests/speech-controls.ts) | Check isolated and trailing answers separately. Keep child windows deterministic after a failed joint search. |
| 47 | [MoonshineModel.zig](../src/model/MoonshineModel.zig) | Split internal short replies with a model-specific lead-in and retain joint context for a short opening. |
| 48 | [stream.zig](../src/decode/stream.zig) | Align the attack of a short final turn with bounded leading quiet. Check the final consonant at three push sizes. |
| 49, 50, 51, 52 | [Transcriber.zig](../src/decode/Transcriber.zig) | Measure pulse counts and following speech duration. Reconcile excess aligned prefix repeats without shortening complete repeated instructions. |
| 53, 54 | [Transcriber.zig](../src/decode/Transcriber.zig) | Bound joint beam width and expose peak width and search count. Record each pass before decoder scratch is reused. |
| 135, 136 | [speech-controls.ts](../tests/speech-controls.ts) | Retain digits, require the platform number around the interruption and require a real departure and return with two speakers. |
| 137 | [rhythm-controls.ts](../tests/rhythm-controls.ts) | Report beam use, count error, instruction count and exact matches under time, gain and padding changes. |

### Bun and C ABI

| Ranks | Implementation | Change |
| --- | --- | --- |
| 4, 138 | [index.ts](../ts/index.ts) | Handle successful zero-byte exports without constructing a CString and retain ownership cleanup. Document the C release rule. |
| 11 | [capi.zig](../src/capi.zig) | Retain confidence availability separately and verify null scores after reconstruction in every supported result mode. |
| 24, 57, 58, 60, 139 | [index.ts](../ts/index.ts) | Share float32, model, language and input-kind checks before transfer. Retain worker error codes and support one-shot Int16Array input. |
| 55, 56 | [capi.zig](../src/capi.zig) | Validate caption limits before shortcut rendering or returning stored JSON. |
| 59 | [zig_speech_recognition.h](../include/zig_speech_recognition.h) | Expose scan duration and reason via an additive C function and the Bun detection result. |

### Training

| Ranks | Implementation | Change |
| --- | --- | --- |
| 5, 77, 78 | [main.zig](../src/main.zig) | Compare decoded samples before DC filtering for padded copies. Reject silent validation targets and conflicting training labels while counting intentional repeats. |
| 79, 81, 82, 143, 145 | [main.zig](../src/main.zig) | Check seed, bounds, validation overrides and destination viability before feature extraction. Identify empty splits and their paths. |
| 80, 83, 84 | [Trainer.zig](../src/train/Trainer.zig) | Store versioned training settings, bind caller mel data to resume identity and reuse preflight identity for fresh runs. Verify recordings on use. |
| 144, 146 | [main.zig](../src/main.zig) | Configure mel and encoder cache budgets separately. Report bytes, hits, reads and zero-budget operation. |

### Scoring

| Ranks | Implementation | Change |
| --- | --- | --- |
| 6, 7, 61, 62, 63, 64 | [eval.zig](../src/eval.zig) | Retain signs and zero multipliers. Normalize major and minor units, amounts with named currencies and per cent. |
| 65, 66, 67, 68, 69 | [eval.zig](../src/eval.zig) | Check whole quantities before expanding units and consume complete digit groups and years. |
| 70, 71, 72, 73, 74, 75, 76 | [eval.zig](../src/eval.zig) | Handle punctuation, signed fractions, time idioms and title context. Preserve suffix symbols and normalize whitespace inside known tags. |
| 140, 141, 142 | [eval.zig](../src/eval.zig) | Extend article and scale ordinals, selected dotted abbreviations and chained contractions. |

### Command line

| Ranks | Implementation | Change |
| --- | --- | --- |
| 8, 95, 96, 97, 147 | [main.zig](../src/main.zig) | Separate literal and manifest evaluation and reject incompatible or conflicting output choices. |
| 98, 99, 100, 101, 102 | [main.zig](../src/main.zig) | Provide terminal records for live JSON, trim language tags, identify failing paths and detect WAV headers in raw streams. |
| 103, 104, 148, 149 | [main.zig](../src/main.zig) | Count repeated paths and conflicting references, accept a leading BOM, diagnose empty datasets and treat blank language fields as omitted. |

### Corpus checks

| Ranks | Implementation | Change |
| --- | --- | --- |
| 9, 25, 26, 27, 28 | [corpus.ts](../scripts/corpus.ts) | Cross-check assignment, purity, coverage, missed changes and possible transitions. Reject unusable speaker labels. |
| 29, 30, 92, 93 | [corpus.ts](../scripts/corpus.ts) | Use separate primary and control fingerprints including segment bounds, aligned words, approximate flags and rounded confidence. Check word containment. |
| 85, 86, 87, 88, 91 | [corpus.ts](../scripts/corpus.ts) | Version baseline metadata, validate runner and boundary methodology, and retain control policy and prior failure status. |
| 89, 90, 94 | [corpus.ts](../scripts/corpus.ts) | Report timing overlaps, duplicate intervals and expansion availability. Compare per-clip label coverage while allowing for changed word counts. |

### Distribution

| Ranks | Implementation | Change |
| --- | --- | --- |
| 10, 125 | [verify-published.py](../scripts/verify-published.py) | Check all declared roots, critical files, owner readability, execute state and content against the staged package. |
| 126, 127, 161, 162 | [verify-published.py](../scripts/verify-published.py) | Retry pending metadata with a shared registry budget. Check supplied identity and uncompressed regular-file size. |

### Audio and detection

| Ranks | Implementation | Change |
| --- | --- | --- |
| 31, 105 | [MoonshineModel.zig](../src/model/MoonshineModel.zig) | Separate an initial transient from quiet speech after sustained silence while preserving the recording clock. |
| 106, 107 | [ingest.zig](../src/audio/ingest.zig) | Check steady carriers before reporting speech in detection. |
| 108, 109, 110, 111, 150, 151 | [ingest.zig](../src/audio/ingest.zig) | Keep RIFF lengths authoritative. Expose strict RF64 counts and sizes, channel mask checks and empty chunk detection through the CLI. |

### Timed exports

| Ranks | Implementation | Change |
| --- | --- | --- |
| 112, 113, 114, 115, 117, 152 | [formats.zig](../src/export/formats.zig) | Join internal punctuation in numbers, clocks, contractions, mailboxes and compounds. Attach Spanish opening marks to the following cue. |
| 116, 118 | [formats.zig](../src/export/formats.zig) | Absorb isolated zero-length pieces and count visible words without manufacturing timing boundaries for phrases. |
| 119, 153, 154 | [formats.zig](../src/export/formats.zig) | Allow text-only copy, keep all-matching filtered exports identical and index existing text nodes without cloning rows. |

### HTTP service

| Ranks | Implementation | Change |
| --- | --- | --- |
| 120, 121, 122, 155, 156 | [server.zig](../src/server.zig) | Return Vary on metrics, validate version, charset and quality parameters, and prefer a valid explicit format over Accept. |
| 123, 124, 157, 158, 159 | [server.zig](../src/server.zig) | Return 422 for unmappable text. Differentiate error types, reject empty phrases, identify the option and report specific lost annotations. |
| 160 | [integration.ts](../tests/integration.ts) | Document and check the four combinations of compact streaming and requested annotations. |

### Contention benchmark

| Ranks | Implementation | Change |
| --- | --- | --- |
| 128, 129, 130, 131 | [contention.ts](../scripts/contention.ts) | Validate full streams and numeric fields before selecting a reference. Preserve warmup outcomes and distinguish transport and parse failures. |
| 132, 133, 134, 163 | [contention.ts](../scripts/contention.ts) | Keep completed trials on metrics failure, separate matched latency from all timings, cap threads and return nulls for empty distributions. |
