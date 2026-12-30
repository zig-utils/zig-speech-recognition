# Round 7 implementation and verification

The 151 IDs below match the [original review](round7.md) and [findings table](../review/round7/findings.csv). The rows describe the implementation. The verification section distinguishes local results from checks that require other environments.

## What changed for callers

- Rebuild the native library with the Bun package. The binding uses the new `zsr_validate_options_v1` entry point and checks the thread limit.
- Regenerate version 4 corpus baselines. Recognition still defaults to automatic language selection. Ambiguous scoring rules require `--contextual` or `ASR_CONTEXTUAL=1`.
- When SpecAugment is enabled, a checkpoint with a different active frame signature can require fresh training.
- File batches with an output directory now preserve later successful files even after an earlier error. See the [usage notes](../README.md) for reporting, worker ownership, timing and signal behavior.

## Local verification

| Area | Evidence on macOS arm64 with Zig 0.17.1 |
|---|---|
| Native | The stripped debug test graph completed all 15 steps, including the C smoke executable. A full compilation reported 168 tests passing and three skipped. Both debug and optimized CLIs built. |
| Bun | All 13 current FFI tests passed. TypeScript checked the binding, workers, reader overloads, aliases, speech controls and both measurement scripts in strict mode. The integration suite exercised CLI, PCM, multipart, browser export logic, SSE and termination. |
| Speech | [25 passing voice checks](../review/round7-fixed/controls.jsonl) cover three voices with Tiny English Q8. The three additional noise seeds retained the initial word in both paths. The aligned word started 93 ms before the concatenation point in each case, including pre-roll. |
| Paired probes | [42 optimized CLI trials](../review/round7-fixed/audio.jsonl) include a five-level noise sweep, standalone and trailing commands, interruptions, speaker returns, gain changes, clicks, tones, noise and fourfold repetitions. The automatic run detected A–B–C–A. Fixed two-speaker mode stayed within its requested limit. |
| Media and text | Replayed 19 file and pipe comparisons, 50 masking examples, five split publications, 125 scoring comparisons and 48 timed export examples. These are diagnostic cases with both positive and negative examples. |
| Measurements | Exercised 15 controlled corpus scenarios, including corrupt baselines and both trial orders. Twelve profiles on synthetic weights covered 28 timed buffered and streamed requests. All 28 completed successfully. Directory model identity changed with tokenizer and configuration edits and stayed stable after an unrelated file was added. One round per profile checks accounting and provides too few samples for a latency gate. |
| Training | Replayed the six local training observations, including overlap, invalid defaults and writing a second checkpoint on completed resume. |
| Service | Replayed 33 local HTTP observations and checked shutdown on SIGTERM. |
| Performance | The 3,600-row HTML benchmark produced 1,068,152 output bytes and peaked at 1,591,825 live renderer bytes. A deterministic scan test covers 24 seconds at 200 ms intervals. |
| Tooling | Ran 10,000 deterministic fuzz iterations, Zig formatting, catalog and pin checks, archive mutation checks and simulated registry readback. Both workflow files parsed locally. Nine dispatch settings checks exercised valid and invalid combinations. |

The speech evidence uses generated voices and signals. It cannot establish accuracy for other voices, models, music or real meetings. The repository's private corpus, hosted CI jobs and actual publication were outside this local run. FreeBSD remains compile-only in the release workflow. Compiler processes occasionally received SIGKILL during local builds and succeeded on retry.

## Reproduction

Use the pinned compiler and the [review replay instructions](../review/round7/README.md). Keep probe output in a scratch directory to preserve the original evidence. Run the extended voice suite on macOS with Samantha, Karen, Daniel, ffmpeg and the local Q8 model.

```sh
zig build test -j1 -Dstrip=true
zig build lib install -j1 -Dstrip=true
bun test ./ts/index.test.ts
bun tests/integration.ts
ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts "$MODEL"
zig build fuzz -j1 -Dstrip=true -Dfuzz-iterations=10000
zig build bench -j1 -Dstrip=true -- zig-out/bench.json
python3 tests/distribution.py
bun scripts/check-pin.ts --compiler
bun scripts/formats.ts --check
```

## P0

| ID | Finding | Implementation | Related files |
|---:|---|---|---|
| 1 | Protect a literal dash in file-based commands | Resolve a literal dash through the filesystem for manifests, models, training inputs and outputs. Reserve redirected stdin only for audio input commands. | [main.zig](../src/main.zig) |

## P1

| ID | Finding | Implementation | Related files |
|---:|---|---|---|
| 2 | Reject ineffective Moonshine evaluation settings | Use one Moonshine capability check in transcription and evaluation. | [main.zig](../src/main.zig) |
| 3 | Remove a misleading verification success label | Show a failed verification heading when the expected digest differs. | [main.zig](../src/main.zig) |
| 4 | Cover dictated mailbox separators | Track the whole dictated local part across separators and split publications. | [redact.zig](../src/decode/redact.zig) |
| 5 | Keep phone extensions inside the mask | Include extension labels, digits and common punctuation in the phone mask. | [redact.zig](../src/decode/redact.zig) |
| 6 | Use local-number context across punctuation | Retain local-number cues through punctuation and partial callbacks. | [redact.zig](../src/decode/redact.zig) |
| 7 | Normalize international digits before matching | Normalize decimal digits with a map back to original byte offsets. | [redact.zig](../src/decode/redact.zig) |
| 8 | Avoid matching across a sentence break | Stop matches at sentence punctuation that separates unrelated values. | [redact.zig](../src/decode/redact.zig) |
| 9 | Keep RF64 trailing metadata out of speech | Read RF64 data sizes from ds64 and stop at payload boundaries. | [ingest.zig](../src/audio/ingest.zig) |
| 10 | Make the primary trial authoritative for duration | Keep separate primary and control durations and compare after both trials. | [corpus.ts](../scripts/corpus.ts) |
| 11 | Count reference turns even without a recognized word | Count changes from reference intervals even if a turn contains no words. | [corpus.ts](../scripts/corpus.ts) |
| 12 | Reject fully uncovered speaker annotations | Check bounds against the clip with 2 ms tolerance and reject zero coverage. | [corpus.ts](../scripts/corpus.ts) |
| 13 | Reject baseline rows marked failed | Reject a gate baseline containing any failed primary item. | [corpus.ts](../scripts/corpus.ts) |
| 14 | Check baseline flag semantics | Recompute empty and false-speech flags from normalized counts. | [corpus.ts](../scripts/corpus.ts) |
| 15 | Validate speaker error counts against totals | Bound per-clip error counts and reconcile them to the aggregate. | [corpus.ts](../scripts/corpus.ts) |
| 16 | Align corpus silence semantics with evaluation | Apply normalized insertion and reference counts to silence in all evaluators. | [corpus.ts](../scripts/corpus.ts), [main.zig](../src/main.zig) |
| 17 | Fingerprint the complete model input | Hash the resolved checkpoint and consumed tokenizer, vocabulary and configuration sidecars. | [corpus.ts](../scripts/corpus.ts), [MoonshineModel.zig](../src/model/MoonshineModel.zig) |
| 18 | Preserve short commands at a handoff | Split a short command after a connected utterance without borrowing the prior prompt. | [Transcriber.zig](../src/decode/Transcriber.zig), [stream.zig](../src/decode/stream.zig), [speech-controls.ts](../tests/speech-controls.ts) |
| 19 | Reduce invented repeats in short exchanges | Decode isolated short answers with bounded silence and fresh history. | [Transcriber.zig](../src/decode/Transcriber.zig), [decoder.zig](../src/decode/decoder.zig), [speech-controls.ts](../tests/speech-controls.ts) |
| 20 | Recover a brief speaker between longer turns | Retain the short middle speaker in long–short–long recordings. | [Transcriber.zig](../src/decode/Transcriber.zig), [speech-controls.ts](../tests/speech-controls.ts) |
| 21 | Preserve deliberate fourfold repetitions | Try a bounded beam candidate on four regular islands and check its initial run. | [Transcriber.zig](../src/decode/Transcriber.zig), [decoder.zig](../src/decode/decoder.zig), [speech-controls.ts](../tests/speech-controls.ts) |
| 22 | Avoid duplicating the instruction after a repeated word | Check remaining phrase duration and reject a repeated command without a separate pause. | [Transcriber.zig](../src/decode/Transcriber.zig), [decoder.zig](../src/decode/decoder.zig), [speech-controls.ts](../tests/speech-controls.ts) |
| 23 | Apply quality recovery to each live turn | Run the same final quality checks for each split span and an unsplit live window. | [stream.zig](../src/decode/stream.zig) |
| 24 | Preserve the sign of negative currency | Preserve negative signs on either side of currency symbols. | [eval.zig](../src/eval.zig) |
| 25 | Apply scales after spoken decimals | Compose spoken fractional digits before applying checked scale multiplication. | [eval.zig](../src/eval.zig) |
| 26 | Preserve the source wording in timed exports | Use original transcript spans for aligned words and fall back to segment wording. | [formats.zig](../src/export/formats.zig) |
| 27 | Avoid zero-duration subtitle cues | Reject degenerate word spans and give fallback cues positive duration. | [formats.zig](../src/export/formats.zig) |
| 28 | Honor checkpoint output on completed resume | Persist restored state at the requested checkpoint path even if no steps remain. | [Trainer.zig](../src/train/Trainer.zig), [main.zig](../src/main.zig) |
| 29 | Label in-sample validation metrics | Count actual validation overlap and label in-sample results. | [main.zig](../src/main.zig) |
| 30 | Bind effective augmentation length to resume identity | Bind the effective active range to the checkpoint when augmentation uses it. | [Trainer.zig](../src/train/Trainer.zig) |
| 31 | Reject nonfinite training outcomes without checkpoints | Reject nonfinite losses, optimizer state and model updates before publication. | [Trainer.zig](../src/train/Trainer.zig) |
| 32 | Respect explicit PCM encoding declarations | Validate explicit PCM encoding against supported signed 16-bit little-endian input. | [server.zig](../src/server.zig) |
| 33 | Detect duplicate published Zig source entries | Reject duplicate normalized members in either archive order. | [verify-published.py](../scripts/verify-published.py), [distribution.py](../tests/distribution.py) |

## P2

| ID | Finding | Implementation | Related files |
|---:|---|---|---|
| 34 | Validate the expected digest option early | Validate expected digest syntax before reading model weights. | [main.zig](../src/main.zig) |
| 35 | Show undefined rates consistently in human output | Print N/A for undefined human-readable WER and CER. | [main.zig](../src/main.zig) |
| 36 | Make row errors actionable | Carry operation, manifest line and clip into row diagnostics. | [main.zig](../src/main.zig) |
| 37 | Warn about word data discarded by live text | Warn when a live text output discards requested words. | [main.zig](../src/main.zig) |
| 38 | Report the actual batch concurrency limit | Report effective jobs, requested jobs and per-job threads in stats. | [main.zig](../src/main.zig) |
| 39 | Reject contradictory VAD settings | Reject VAD controls alongside disabled VAD. | [main.zig](../src/main.zig), [server.zig](../src/server.zig), [index.ts](../ts/index.ts) |
| 40 | Diagnose an unused hotword boost | Require usable phrases for an explicit hotword boost. | [main.zig](../src/main.zig), [server.zig](../src/server.zig), [index.ts](../ts/index.ts) |
| 41 | Respect local files that share a preset name | Prefer existing local paths over identically named presets. | [main.zig](../src/main.zig), [hub.zig](../src/model/hub.zig) |
| 42 | Preflight the actual LoRA and VAD file paths | Treat LoRA and Silero arguments as file paths in output preflight. | [main.zig](../src/main.zig) |
| 43 | Avoid repeated path lookups in large batches | Resolve reserved model paths and the common output directory once per batch. | [main.zig](../src/main.zig) |
| 44 | Make serial and parallel batch failure policy explicit | Continue file-to-directory batches after a failed file at all job counts. | [main.zig](../src/main.zig) |
| 45 | Separate cache availability from validation in plain output | Distinguish unverified cache presence from model verification. | [main.zig](../src/main.zig), [hub.zig](../src/model/hub.zig) |
| 46 | Preview broad cache cleanup | Offer cleanup preview and a preset filter without creating preview locks. | [main.zig](../src/main.zig) |
| 47 | Specify zero as a speaker-count argument | Interpret an explicit zero speaker count as automatic diarization. | [main.zig](../src/main.zig) |
| 48 | Handle spaced and slash telephone separators | Recognize slash-separated and spaced international phone forms. | [redact.zig](../src/decode/redact.zig) |
| 49 | Preserve introductory labels in CJK text | Preserve introductory CJK text and its fullwidth separator. | [redact.zig](../src/decode/redact.zig) |
| 50 | Separate adjacent structured numbers | Separate adjoining structured identifiers before broad matching. | [redact.zig](../src/decode/redact.zig) |
| 51 | Handle day-first and abbreviated birthdays | Validate day-first, ordinal and abbreviated month dates against the calendar. | [redact.zig](../src/decode/redact.zig) |
| 52 | Support dotted card groups | Recognize grouped card numbers separated by periods. | [redact.zig](../src/decode/redact.zig) |
| 53 | Recognize malformed RF64 separately from open-ended RIFF | Require RF64 size metadata while retaining open-ended RIFF streaming. | [ingest.zig](../src/audio/ingest.zig) |
| 54 | Distinguish extensible G.711 from corrupt PCM | Read extensible A-law and µ-law with their correct byte widths. | [ingest.zig](../src/audio/ingest.zig) |
| 55 | Expose detection scan limits and silence results | Expose the scan clock and speech, silence or scan-limit result. | [ingest.zig](../src/audio/ingest.zig) |
| 56 | Avoid triggering language detection on a noise bed | Track the ambient energy floor and reject high-crossing noise frames. | [ingest.zig](../src/audio/ingest.zig) |
| 57 | Require chronological word timestamps | Validate monotone word centers with ties and identify the first invalid word. | [corpus.ts](../scripts/corpus.ts) |
| 58 | Penalize speaker fragmentation independently of purity | Compute one-to-one speaker assignment errors alongside purity errors. | [corpus.ts](../scripts/corpus.ts) |
| 59 | Check baseline row provenance | Check unique source line numbers and match them to current row identities. | [corpus.ts](../scripts/corpus.ts) |
| 60 | Recompute full-context timing summaries | Recompute control means and elapsed-time differences from trial arrays. | [corpus.ts](../scripts/corpus.ts) |
| 61 | Validate control outcomes against item deltas | Recount full-context wins, ties and losses from clip deltas. | [corpus.ts](../scripts/corpus.ts) |
| 62 | Verify the rows blamed for p95 | Rebuild p95 row attribution from timing samples. | [corpus.ts](../scripts/corpus.ts) |
| 63 | Check annotation stability across repeats | Compare primary speaker labels, word timings and recovery counts across repeats. | [corpus.ts](../scripts/corpus.ts) |
| 64 | Attribute speaker regressions to individual clips | Gate individual recording errors and lost speaker coverage. | [corpus.ts](../scripts/corpus.ts) |
| 65 | Scale interval matching to long recordings | Advance one interval cursor through chronological words. | [corpus.ts](../scripts/corpus.ts) |
| 66 | Unify even-sample median calculations | Average the two middle observations for an even sample count. | [corpus.ts](../scripts/corpus.ts), [contention.ts](../scripts/contention.ts) |
| 67 | Match TSV path whitespace semantics | Trim manifest paths consistently with the CLI. | [corpus.ts](../scripts/corpus.ts), [main.zig](../src/main.zig) |
| 68 | Make configuration comparisons key-order independent | Canonicalize nested object keys before comparing configurations. | [corpus.ts](../scripts/corpus.ts) |
| 69 | Retain failed contention requests in the report | Retain failed requests and mismatches in throughput denominators and error reports. | [contention.ts](../scripts/contention.ts) |
| 70 | Measure oversubscription using active workers | Measure the high-water count of active kernel workers, excluding idle pool members. | [contention.ts](../scripts/contention.ts), [thread_pool.zig](../src/tensor/thread_pool.zig) |
| 71 | Separate initial compute wait from SSE reacquisition | Measure streamed and buffered profiles, isolating initial compute wait from reacquisition. | [contention.ts](../scripts/contention.ts), [server.zig](../src/server.zig) |
| 72 | Handle speaker changes in short recordings | Separate short speaker turns on sustained gaps with sufficient signal on both sides. | [Transcriber.zig](../src/decode/Transcriber.zig), [diarize.zig](../src/decode/diarize.zig), [speech-controls.ts](../tests/speech-controls.ts) |
| 73 | Measure third-speaker recall at interruptions | Measure a third speaker and return to the original speaker separately from fixed-count mode. | [Transcriber.zig](../src/decode/Transcriber.zig), [diarize.zig](../src/decode/diarize.zig), [speech-controls.ts](../tests/speech-controls.ts) |
| 74 | Test turn detection against low background noise | Record per-seed live and offline onset misses and offline timing errors. | [Transcriber.zig](../src/decode/Transcriber.zig), [stream.zig](../src/decode/stream.zig), [speech-controls.ts](../tests/speech-controls.ts) |
| 75 | Keep only relevant context after a split commit | Carry only the final reliable turn as context after a multi-turn commit. | [stream.zig](../src/decode/stream.zig) |
| 76 | Use reconciled words for subsequent prompt history | Invalidate previous-token history after an edit. | [Transcriber.zig](../src/decode/Transcriber.zig) |
| 77 | Refresh confidence metadata after a repeat edit | Recompute compression ratio and mark edited recognition confidence unavailable. | [Transcriber.zig](../src/decode/Transcriber.zig) |
| 78 | Define the scope of no-VAD mode | Document the difference between VAD scheduling and independent acoustic splits. | [Transcriber.zig](../src/decode/Transcriber.zig), [README.md](../README.md) |
| 79 | Avoid rescanning the entire active window for gaps | Resume gap scanning at the last frame, resetting on commits and slides. | [stream.zig](../src/decode/stream.zig) |
| 80 | Retain negative controls in the speech test suite | Exercise triples, fourfold runs, genuine repetitions and commands with count diagnostics. | [speech-controls.ts](../tests/speech-controls.ts) |
| 81 | Distinguish clicks from musical content | Filter sparse impulse trains using sample and frame occupancy in Moonshine. | [MoonshineModel.zig](../src/model/MoonshineModel.zig) |
| 82 | Treat spaced ampersands consistently | Normalize spaced and attached ampersands between English words. | [eval.zig](../src/eval.zig) |
| 83 | Keep meaningful plus symbols | Preserve suffix plus symbols in contextual scoring, including C++. | [eval.zig](../src/eval.zig) |
| 84 | Compare equivalent decimal precision | Trim insignificant decimal zeros without losing fractional precision. | [eval.zig](../src/eval.zig) |
| 85 | Compose ordinal scale words | Compose ordinal scales with a preceding quantity. | [eval.zig](../src/eval.zig) |
| 86 | Canonicalize spoken major and minor units | Combine major and minor spoken currency amounts and simplify zero majors. | [eval.zig](../src/eval.zig) |
| 87 | Normalize currency whitespace and leading zeros | Handle whitespace, signs and zero-padded monetary amounts. | [eval.zig](../src/eval.zig) |
| 88 | Extend the optional acoustic marker vocabulary | Recognize paired bracket and parenthesis sound markers with configurable vocabulary. | [eval.zig](../src/eval.zig) |
| 89 | Accept common initialism punctuation | Join spaced initials and a missing final period when joining is enabled. | [eval.zig](../src/eval.zig) |
| 90 | Apply locale casing after width folding | Fold width before locale-sensitive casing. | [eval.zig](../src/eval.zig) |
| 91 | Normalize numeric and operator punctuation across scripts | Normalize fullwidth operators, decimal punctuation and Arabic percent signs. | [eval.zig](../src/eval.zig) |
| 92 | Expand modal perfect contractions | Expand modal perfect forms during English scoring. | [eval.zig](../src/eval.zig) |
| 93 | Keep opening punctuation with its phrase | Keep opening punctuation with the next lexical word. | [formats.zig](../src/export/formats.zig) |
| 94 | Prevent punctuation-only multilingual cues | Attach nonlexical spans to a neighboring cue across scripts. | [formats.zig](../src/export/formats.zig) |
| 95 | Drop timing artifacts from whitespace words | Exclude whitespace tokens from timing anchors. | [formats.zig](../src/export/formats.zig) |
| 96 | Preserve numeric signs, currency and percentages | Preserve source signs, currencies and percentages in timed wording. | [formats.zig](../src/export/formats.zig) |
| 97 | Use visible width for speaker line breaks | Use visible columns in speaker wrapping calculations. | [formats.zig](../src/export/formats.zig) |
| 98 | Reduce long-form HTML duplication | Reuse subtitle scratch space and derive row search text from visible content. Benchmark a two-hour HTML export. | [formats.zig](../src/export/formats.zig), [main.zig](../bench/main.zig) |
| 99 | Validate render options at the Zig boundary | Reject incompatible caption controls in Zig format dispatch. | [formats.zig](../src/export/formats.zig) |
| 100 | Fail early on zero training epochs | Reject zero epochs before processing recordings. | [main.zig](../src/main.zig), [Trainer.zig](../src/train/Trainer.zig) |
| 101 | Check uncached training recordings between passes | Track recording identity across uncached training passes. | [Trainer.zig](../src/train/Trainer.zig) |
| 102 | Budget the cache index as well as hidden states | Include the optional entry array in the encoder cache budget. | [Trainer.zig](../src/train/Trainer.zig) |
| 103 | Separate lifetime and current-run training counters | Report cumulative samples and current-run updates separately. | [Trainer.zig](../src/train/Trainer.zig) |
| 104 | Validate against the same base weights used for training | Compare base weight identity after loading for validation. | [main.zig](../src/main.zig), [Trainer.zig](../src/train/Trainer.zig) |
| 105 | Report dropped segment timestamps | Warn when plain text drops an explicit segment timing request. | [server.zig](../src/server.zig) |
| 106 | Resolve contradictory annotation switches | Reject explicit negative annotation switches contradicted by other options. | [server.zig](../src/server.zig) |
| 107 | Expose warnings to browser clients | Expose request, warning, scan and timing response headers to browsers. | [server.zig](../src/server.zig) |
| 108 | Distinguish failed detection jobs from delivery failures | Separate rejected and failed detection jobs from failed response delivery. | [server.zig](../src/server.zig) |
| 109 | Honor HTTP quality weights for metrics | Honor media specificity, relative quality and explicit exclusions for metrics. | [server.zig](../src/server.zig) |
| 110 | Retire cancelled compute tickets promptly | Remove cancelled waiters from the compute queue without waiting for their turn. | [server.zig](../src/server.zig) |
| 111 | Report detection serialization failures | Return an explicit failure if serializing language probabilities fails. | [server.zig](../src/server.zig) |
| 112 | Classify redaction capacity failures | Classify redaction capacity errors as HTTP 422 or C recognition failure. | [server.zig](../src/server.zig), [capi.zig](../src/capi.zig) |
| 113 | Exercise graceful CLI server shutdown | Connect POSIX termination signals to graceful server shutdown. | [main.zig](../src/main.zig), [integration.ts](../tests/integration.ts) |
| 114 | Align empty language handling across Bun APIs | Reject empty language hints in synchronous, worker and native options. | [index.ts](../ts/index.ts) |
| 115 | Define buffer ownership after native validation errors | Provide native session preflight and preserve caller buffers during prompt validation. | [index.ts](../ts/index.ts), [capi.zig](../src/capi.zig), [worker.ts](../ts/worker.ts) |
| 116 | Derive the thread ceiling from native capabilities | Generate the thread limit from Zig and check the loaded native capability. | [index.ts](../ts/index.ts), [capi.zig](../src/capi.zig), [formats.ts](../scripts/formats.ts) |
| 117 | Settle requests on unexpected worker exit | Settle both pending work and close on an unexpected worker exit. | [index.ts](../ts/index.ts) |
| 118 | Test the native option layout from Bun | Assert native sizes and offsets and exercise extended Bun options and C layout. | [index.ts](../ts/index.ts), [smoke.c](../tests/c/smoke.c), [index.test.ts](../ts/index.test.ts) |
| 119 | Type conditional segment callbacks accurately | Separate callback and full reader overloads, including conditional callbacks. | [index.ts](../ts/index.ts), [index.test.ts](../ts/index.test.ts) |
| 120 | Make empty PCM pushes neutral across interfaces | Treat empty PCM chunks as neutral for stream format and cursors. | [index.ts](../ts/index.ts), [capi.zig](../src/capi.zig) |
| 121 | Check the published Zig archive inventory | Derive the Zig inventory from declared package roots and enforce one normalized root. | [verify-published.py](../scripts/verify-published.py), [build.zig.zon](../build.zig.zon) |
| 122 | Retry temporarily stale version metadata | Retry delayed version metadata with a bounded backoff. | [verify-published.py](../scripts/verify-published.py) |
| 123 | Resolve incomplete tests in the shipped package | Exclude the repository-only integration runner from the consumer package. | [package.json](../package.json), [integration.ts](../tests/integration.ts) |
| 124 | Exercise the installed CLI command | Run the installed asr command and check its version in consumer smoke tests. | [release.yml](../.github/workflows/release.yml), [package.json](../package.json) |
| 125 | Track the FreeBSD runtime coverage gap | Explicitly identify FreeBSD coverage as cross-build and archive checks only. | [release.yml](../.github/workflows/release.yml) |
| 126 | Run a reproducible speech smoke job | Add a manual macOS job using a digest-pinned model and checked voices. | [ci.yml](../.github/workflows/ci.yml), [speech-controls.ts](../tests/speech-controls.ts) |
| 127 | Validate corpus workflow combinations before building | Validate mode, repeat bounds, speaker count and budget before building. | [ci.yml](../.github/workflows/ci.yml), [corpus.ts](../scripts/corpus.ts) |

## P3

| ID | Finding | Implementation | Related files |
|---:|---|---|---|
| 128 | Keep long help labels readable | Separate long option labels from their help descriptions. | [main.zig](../src/main.zig) |
| 129 | Recognize dictated IPv4 separators | Match dictated IPv4 octets following an IP cue and retain the cue across splits. | [redact.zig](../src/decode/redact.zig) |
| 130 | Detect inconsistent WAV byte rates | Offer strict fixed-width WAV byte-rate checks through owned and streaming inputs. | [ingest.zig](../src/audio/ingest.zig) |
| 131 | Recognize broadcast BW64 containers | Read BW64 with the same size table handling as RF64. | [ingest.zig](../src/audio/ingest.zig) |
| 132 | Delay allocating the full speech window | Grow the detection buffer from a small circular pre-roll only after activation. | [ingest.zig](../src/audio/ingest.zig) |
| 133 | Complete common spelling equivalences | Expand selected English spelling equivalences. | [eval.zig](../src/eval.zig) |
| 134 | Offer title normalization | Recognize Mr and Dr before names in contextual mode, excluding numeric address prefixes. | [eval.zig](../src/eval.zig) |
| 135 | Provide contextual year and digit-string scoring | Compose year pairs, room identifiers and spoken zero digit groups in contextual mode. | [eval.zig](../src/eval.zig) |
| 136 | Support spoken fractions | Compose simple fractions and mixed halves without converting dates. | [eval.zig](../src/eval.zig) |
| 137 | Extend English scale support | Apply checked trillion multiplication and reject overflow. | [eval.zig](../src/eval.zig) |
| 138 | Normalize selected units in quantity context | Normalize kilometre spellings and km after numeric quantities. | [eval.zig](../src/eval.zig) |
| 139 | Expand Unicode transcript search matching | Normalize both query and search text, including sharp S and final sigma. | [formats.zig](../src/export/formats.zig) |
| 140 | Make confidence details accessible without hover | Add keyboard-operable per-segment timing and confidence details. | [formats.zig](../src/export/formats.zig) |
| 141 | Avoid successful empty exports after filtering | Disable actions on an empty filtered view and guard copy and subtitle handlers. | [formats.zig](../src/export/formats.zig) |
| 142 | Offer consistent segment diagnostics in JSONL | Include compression and no-speech diagnostics in shared segment JSON. | [formats.zig](../src/export/formats.zig) |
| 143 | Return the restored epoch from the trainer | Expose the restored epoch independently of final epoch. | [main.zig](../src/main.zig), [Trainer.zig](../src/train/Trainer.zig) |
| 144 | Validate or explain unused training language defaults | Validate a supplied training language even when every row overrides it. | [main.zig](../src/main.zig) |
| 145 | Validate empty hotword lists | Reject empty or delimiter-only phrase lists. | [server.zig](../src/server.zig) |
| 146 | Handle whitespace consistently in language aliases | Trim language aliases consistently before comparing equivalent fields. | [server.zig](../src/server.zig) |
| 147 | Name the operation in inference errors | Identify detection, transcription or translation in inference diagnostics. | [server.zig](../src/server.zig) |
| 148 | Clarify when word timings arrive over SSE | Document and test the timing of full and delta-only annotations. | [server.zig](../src/server.zig), [integration.ts](../tests/integration.ts) |
| 149 | Document the accepted language tag subset | Document supported code, name and subtag syntax. | [index.ts](../ts/index.ts), [tokenizer.zig](../src/model/tokenizer.zig), [README.md](../README.md) |
| 150 | Keep typed format names in sync with the catalog | Generate accepted aliases from the renderer and derive typed input spellings. | [index.ts](../ts/index.ts), [formats.ts](../scripts/formats.ts) |
| 151 | Compare meaningful Zig archive permissions | Compare executable status alongside source bytes and paths. | [verify-published.py](../scripts/verify-published.py), [distribution.py](../tests/distribution.py) |
