# Round 10 implementation and verification

All **220** [review items](round10.md) have implementation entries in the [rank tracker](../review/round10/implementation.csv). Each entry records code, evidence and scope. The last 13 changes cover repeated-turn processing, command uncertainty, clause recovery, Moonshine contractions, speaker attribution, beat counts and list decoding. Implementation status refers to the scoped change. Speech recognition errors remain.

## Completion results

The [completion report](../review/round10/completion/README.md) supersedes the earlier measurements below. It includes the full 154-case sweep, a 243-row calibration run, targeted final checks and the [build record](../review/round10/completion/verification.txt). Run both saved-data checks from the repository root.

```sh
python3 review/round10/check-after.py
python3 review/round10/completion/check.py
```

* All 27 speaker pairs had the expected speaker count. The 18 true changes landed within 10 ms of the synthetic splice.
* Automatic search matched all nine four-to-six beat commands. Greedy decoding missed three. Both original Moonshine contraction fixtures passed after normalization. Other voices still lost longer negatives.
* Four padding lengths gave consistent text and warnings for each of four commands. In a broader 72-case screen the decoder warned on 14 of 17 errors and 31 of 55 correct answers.
* The paired median processing time fell by 39.6% and 37.4% for two short exchanges. Repeated-list expansion count dropped from six to one. Individual word boundaries changed. These are small synthetic trials on one shared machine.

See the [next review](round11.md) for additional cases. The [original probes](../review/round10/README.md) and [first reruns](../review/round10/after/) remain available for comparison.

## Earlier results before the completion pass

The [earlier verification log](../review/round10/after/verification.txt) covers the first implementation pass. The following examples and speaker matrix describe that intermediate build.

### Evidence for the high-priority command changes

* [Negation parity](../review/round10/after/parity.jsonl) compares two written variants that synthesized to the same PCM digest. All 14 observations kept four negations and one closing request. The CLI, file, byte, PCM, default timing, full context and beam-three modes were included. This rerun used debug builds.
* [Focused checks](../review/round10/after/focused.jsonl) retain all four directions in automatic and beam-two recognition. The three-verb transition also survives in file and live decoding. Moonshine still returned “Dond” for “Don’t”. The live negation row here predates the last PCM16 retry change.
* [Final live checks](../review/round10/after/live.jsonl) supersede that earlier live negation row. A private copy now receives DC removal at the input's PCM16 precision. Both default and 5000 ms steps preserved the four negations. This changes the candidate waveform during a retry and leaves the original recording untouched.
* [Short commands](../review/round10/after/commands.jsonl) include Stop, Stock, Right, Ride, Resume and Museum in three search configurations. The test compares unmodified search, beam two and a four-word bias list. Fifteen of 18 outputs matched the target. All three readings of “Ride” became “Right” and two of those substitutions had no warning. Short clips with four implausibly fast copies or repeated markup now receive a second acoustic pass.
* [Four, five and six beats](../review/round10/after/beats.jsonl) produced seven exact phrases out of nine with automatic search and four out of nine under an explicit greedy cap. Both Samantha and Daniel lost the fifth “wait” on automatic search. Five of the seven errors across both settings lacked a confidence warning. All explicit caps held. No missing words were filled in from an expected transcript.

### Speaker counts

The [intermediate speech sweep](../review/round10/after/speech.jsonl) contains the first 86 rows of the 154-row original sweep. It includes all 27 ordered pairs of counting voice and answering voice with four, five or six numbers. Each cell shows correct speaker counts out of three. A correct count can still contain an incorrect boundary or identity. This matrix preceded the final tuning of the allowable request length.

| Counting voice | Samantha answers | Daniel answers | Karen answers |
| --- | ---: | ---: | ---: |
| Samantha | 2 | 3 | 0 |
| Daniel | 1 | 0 | 3 |
| Karen | 0 | 2 | 3 |

The original count was 11 of 27. This run reached 14 of 27, with both false splits and false merges. The full calibration script measures the first transition against the concatenation point. The completion report above includes the subsequent full calibration and paired latency measurements.

## Redaction and display

A pending span now retains context for a related card code, expiry field, date, contact destination or numeric continuation. A cue for a disabled category need not delay unrelated text. Masking runs before grouped display. The first affected segment can carry `display_end_ms`, and later segments can carry `redaction_continuation`. The speaker and word timelines retain their individual bounds. SRT, VTT, ASS and HTML use the display span for a grouped marker. Consumers doing alignment should account for a continuation even when the display text is empty.

| Setting | Applies to | Effect |
| --- | --- | --- |
| `--redact-spoken-digits` | Numeric categories | Includes dictated English digits, repetitions and pauses |
| `--redact-card-codes` | Card | Includes a cued verification code after a card |
| `--redact-partial-ssn` | SSN | Includes explicitly cued last digits |
| `--redact-internal-mailboxes` | Email | Includes cued local domains |
| `--redact-birth-cues-only` | DOB | Requires a birth cue for a date |
| `--redact-preserve-quantities` | Phone | Exempts selected quantities and business identifiers |

The last two options narrow protection. The defaults still favor coverage. A match depends on the transcript and cue vocabulary. Review sensitive output before sharing.

The [incremental text checks](../review/round10/after/privacy.txt) ran 13,016 delivery schedules across 160 phrase and category combinations. None differed from full text. [Grouped output](../review/round10/after/group.txt) preserved the batch marker count in all 160 cases. The [12 timed pairs](../review/round10/after/timed.txt) matched with grouping on and off. Agreement alone cannot establish that every private value was found.

## Recognition and live delivery

The decoder checks repeated prefixes, short closing clauses, abrupt command changes and low confidence. A bounded retry can use full context or another timestamp setting. Explicit beam widths constrain the retry. Moonshine allows a limited repeated opening with acoustic support. Short-window diarization compares pitch and timbre at likely transitions, and reports `ambiguous_windows`. These heuristics can still fail on real commands, homophones and returning speakers. Avoid relying on a low warning count as proof of transcript accuracy.

In stream JSON, `cursor_ms` is the audio position. `first_confirmation_ms` is an audio position too. `first_confirmation_wall_ms` measures elapsed time to first confirmation. `replay_from_ms` conservatively includes retained acoustic and unpublished masking context. On failure, start a new session at the last successfully delivered replay point and reconcile overlapping words. The CLI records a successful delivery after the write and flush. It distinguishes conversion, inference, output and finalization failures. Zig clients needing every endpoint should call `pushPcmEvents`. The snapshot API can combine results within a push.

An explicit silence interval selects fixed endpoints unless overridden by `--endpoint adaptive`. Zero disables both policies. Positive values use a 125 ms floor. The CLI warns about sample rates outside 8–192 kHz. Closed turns can be reused inside an active window when their boundaries, language and context still agree. No fixed speedup is assumed.

## Training and scoring

Training rejects constant or silent labelled recordings after preprocessing and strips invisible-only targets. An isolated impulse produces a warning. `--min-active-frames 5` additionally requires five 10 ms bins with a sample range greater than 0.0002 in each row. The default threshold is zero. This is a signal-activity check and cannot identify speech. Use a fixed language in column three, or omit it to use the run default.

The JSON training report includes split fingerprints, overlap counts, cache usage, optimizer and schedule settings, token counts, example losses and the source of the training loss. A completed checkpoint can supply the training loss while validation is recomputed. Fingerprints are for reproducibility. The [reuse probes](../review/round10/after/train.txt) exercised repeated examples with three mel budgets. With augmentation off, the enabled encoder cache recorded one hit per split even with no mel cache. The disabled cache had zero hits with matching losses.

Contextual evaluation keeps numeric distinctions including fractions, ratios, calendar dates, rates and time fields. The [190 pairs](../review/round10/after/score.txt) contain intended disagreements, including leading zeroes and placement nouns. Supply custom acoustic labels as `--sound-tag music --sound-tag "crowd noise"`. The list replaces the defaults and enables removal of matching bracketed tags, including angle brackets. The JSON reports the effective vocabulary. Use `--strict-manifest` to reject conflicting references. Blank Unicode references and references emptied by acoustic filtering have separate counts.

The corpus runner checks word boundaries, timing and text coverage, speakers, duplicate intervals, token IDs, confidence, language, search metadata, control fingerprints and the p95 reconstructed from raw observations. See the [baseline probes](../review/round10/after/corpus.txt).

## Native, Bun and HTTP interfaces

The [C header](../include/zig_speech_recognition.h) defines `zsr_quality_options_v1`. Zero-initialize the extension, initialize its nested base, set the base size to the extension size and supply the corresponding threshold presence flags for explicit zero. Earlier layouts keep their defaults. Configure a stream before calling `zsr_stream_redaction_flags_v1`. Use a matching native library with the updated Bun package.

Bun accepts `redactSpokenDigits`, `redactCardCodes`, `groupRedactions`, `strictWave`, `noSpeechThreshold`, `compressionRatioThreshold` and `logprobThreshold` on transcription calls. The first two are also raw stream options. Local and worker calls validate booleans, array shape, PCM, option interactions and input kind before transferring audio. ASS rejects custom line width and cue size. See [the runtime probes](../review/round10/after/ffi.jsonl).

CLI and service floating options accept finite base-ten numbers with an optional sign, decimal point and e or E exponent. Underscores, nonfinite values and nonzero inputs that round to zero are rejected. Repeated scalar options must agree after parsing. For HTTP, use one `hotwords` value with phrases separated by commas, semicolons or newlines. A repeated field must agree with the first. `vad_threshold` sets minimum RMS in the range 0 through 1 with VAD enabled.

The [service probes](../review/round10/after/service.jsonl) cover `redact_spoken_digits`, `redact_card_codes`, `group_redactions`, and raw input diagnostics. SSE segment bounds are in seconds. Full completion uses `duration` in seconds. Compact completion uses `duration_ms`, `segment_count`, `segment_time_unit` and speaker statistics when available. For metrics, a query format overrides Accept. Each representation uses its most specific matching range. Higher quality wins across representations, then specificity, then JSON. Quoted parameter delimiters stay inside their values.

## Audio, conversion and packaging

Strict WAV handling reconciles RF64 and sample count fields, checks nested LIST structure, cue references, broadcast metadata and valid-bit padding. [File and pipe examples](../review/round10/after/media.jsonl) compare default and strict behavior. Inspection uses the detected container. Weight bytes measure tensor storage and exclude other process memory.

Both Q8 repacks preserved the reference transcript, segment text and timestamps. The [32 conversion rows](../review/round10/after/convert.jsonl) compare GGML and GGUF at eight storage types on two labelled clips. The writer includes the original mel filter bank in GGUF. Across both clips, 18 of 32 converted transcripts were exact and 26 were identical after normalization relative to the original model. Both containers agreed at each storage type on each clip. The trace compares segment text and times, without token IDs. Matching outputs between containers do not imply a lossy conversion will reproduce all inputs.

The [offline package checks](../review/round10/after/package.txt) compare staged runtime files, required Zig paths, build manifest, package entry points, pin dependencies, release metadata and nonempty binaries with local fixtures. Description prose is allowed to differ. No packages were published.

## Measurement

The [benchmark probes](../review/round10/after/bench.jsonl) cover conflicting scalar options, short inputs and paired wall, compute and duration observations. Undefined ratios are null. Compute times exclude input and output. Recovery counts and interval kernel utilization accompany the timings. Snapshot counters and interval resets are process-wide. The [load checks](../review/round10/after/contention.jsonl) cover queue timing, SSE framing, segment reconciliation and word checks.

The kernel dispatch queue signals the next FIFO waiter. The [standalone comparison](../review/round10/after/pool.txt) exercised 100 acquisitions per caller on a shared machine. At eight callers broadcast caused 4,232 wakeups for 797 handoffs and directed notification caused 798 for 798. Observed p95 fell from 164.5 to 96.1 microseconds at eight callers and rose from 15.5 to 23.4 at two. This microbenchmark does not establish end-to-end transcription latency.
