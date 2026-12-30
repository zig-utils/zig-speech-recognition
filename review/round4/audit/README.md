# Speech recognition review

[Search the 121 findings](index.html) · [Download the CSV](findings.csv) · [Read the experiment notes](experiments.md)

Reviewed [720091a](https://github.com/zig-utils/zig-speech-recognition/tree/720091a2ff3693c3f6ddf400749c90624c4814b2) with the checked-in dependency pins. The ranking covers 16 areas. Each item includes a source location, proposed change and test. No production files changed.

## Where to start

| Order | Work | Evidence and release check |
|---|---|---|
| 1 | Protect the original recording (#1, #26) | A disposable WAV became plain text when the same path was passed to -o. Reject output aliases before opening a writer and preserve prior files through write failures. |
| 2 | Make privacy settings consistent (#2–4, #36) | The same phone number was masked as a form field and exposed with the multipart query. Repeated flags, repeated fields and a NUL in a Bun option also dropped requested categories. Verify every output path with one shared fixture. |
| 3 | Recover plausible speech (#5–11) | A beam of three produced 132 words from an 11-word clip. Three of four selected live clips failed at EOF. Require complete, timed output, including intentionally repeated speech. |
| 4 | Fix transport and audio parity (#12–19) | Compare the same signed samples, channels, tracks and durations through each input type. Verify both completed and interrupted uploads. |
| 5 | Make improvements measurable (#21–22, #87–89, #104–106) | Correct language normalization, include failed clips and measure flush latency. |

**Until the first fixes land**, write output to a separate path. Supply one comma-separated redaction list in the multipart form, or one list in the raw audio query. Check the resulting transcript before sharing. Pattern matching misses several common spoken forms even with all categories enabled.

## Encoder context experiment

Six sentences spoken by three synthetic English voices produced 180 reference words. The same audio was used for each setting with tiny.en Q8_0 and one thread.

| Context | Word edits | Edits per reference word | Median command time |
|---|---:|---:|---:|
| Dynamic, default | 65 | 36.11% | 337 ms |
| Full, --no-dynamic-ctx | 5 | 2.78% | 1,192 ms |

Full context improved this small sample at about 3.5 times the median elapsed time. Repetition caused many of the errors. Try a selective retry on suspect clips and evaluate on independent human recordings before changing the default. [Paired results](compare.log)

## How to read the ranking

Two P0 items concern irreversible loss or unintended disclosure. The 24 P1 items address high-impact failures. The 80 P2 items cover conditional issues and engineering improvements. The 15 P3 items refine usability, reporting and release checks. Within each priority, related work is grouped for implementation.

**61 findings** cite probes run during this review. **16** cite pre-existing local measurements. **4** more are investigative leads from pre-existing measurements with uncertain attribution. **40** come from reading source. These counts describe evidence for the observation, not proof that a suggested remedy will work. The experiments share fixtures and do not constitute 81 separate tests.

## P0 · Critical

### 001 · Prevent a transcript from replacing its source

CLI · [Probe](check.log) · [main.zig#L422](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L422) · [main.zig#L372](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L372)

Using the same disposable WAV as input and output exited 0 and changed its RIFF header to transcript text. Batch stem checks cover only output collisions.

**Change and acceptance test** — Preflight every destination against all inputs, the model and sidecars by file identity. Test identical paths, relative aliases and hard links. Original bytes must survive.

### 002 · Honor redaction on multipart uploads

Privacy · [Probe](api.log) · [server.zig#L376](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L376) · [server.zig#L995](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L995)

A multipart request with redact=phone in the query returned the full synthetic number. Putting it in the form masked it. The server parses the query before choosing the form handler.

**Change and acceptance test** — Resolve privacy options before selecting a decoder. Mask both forms or reject unsupported placement before producing text. Repeat for SSE and translations.

## P1 · High

### 003 · Combine repeated privacy categories consistently

Privacy · [Probe](api.log) · [server.zig#L484](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L484) · [server.zig#L995](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L995) · [main.zig#L29](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L29)

The last raw query value wins, the first matching multipart field wins and the CLI also drops an earlier category. All three returned the phone number in the tested order. See check.log for the CLI.

**Change and acceptance test** — Union all categories or reject duplicates consistently. Reverse the order, include an empty occurrence and check the output against the comma-list control.

### 004 · Reject embedded NULs before packing Bun options

Privacy · [Probe](local-bindings.log) · [ts/index.ts#L315](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L315) · [ts/index.ts#L325](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L325) · [ts/index.ts#L568](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L568)

An email category ending with a NUL silently removed the following phone category in offline mode. A language suffix was also discarded. The stream redaction path already checks for this.

**Change and acceptance test** — Validate each string and list element before allocating the C buffer. Expect a RangeError on every input method and in the worker.

### 005 · Stop publishing exhausted low-quality beam results as ordinary text

Recognition · [Probe](check.log) · [decode/decoder.zig#L601](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/decoder.zig#L601) · [decode/decoder.zig#L101](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/decoder.zig#L101) · [decode/Transcriber.zig#L416](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L416)

Daniel 5 with beam width 3 emitted 132 words for 11 spoken words in 2.44 seconds. Compression ratio was 8.915. Failed quality clears history but does not by itself trigger incomplete-span recovery.

**Change and acceptance test** — Retry an implausible result with a different context or greedy search before publication. Surface unresolved quality failures. Keep genuine repeated speech in the test set.

### 006 · Retry short clips selectively with full encoder context

Recognition · [Probe](compare.log) · [decode/Transcriber.zig#L329](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L329)

On the same 18 synthetic clips, dynamic context produced 65 word edits against 5 for full context. Median command time increased from 337 to 1,192 ms for full context. Results are specific to this sample.

**Change and acceptance test** — Evaluate a second pass triggered by excessive output rate or uncertain cuts. Compare accuracy, retry fraction and p95 time on held-out human recordings before changing defaults.

### 007 · Recover live speech at a clean end of input

Streaming · [Probe](check.log) · [decode/stream.zig#L384](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L384) · [decode/stream.zig#L442](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L442) · [decode/stream.zig#L482](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L482)

Three of four selected synthetic clips exited with RepetitionLoop on flush. Daniel 4 returned just three words before failing. Adding two seconds of silence recovered all eight. Silence also helped Daniel 5 but left duplication on Samantha 5.

**Change and acceptance test** — Try a bounded context expansion before recursive splitting. Require one clean final event, the missing words and an unchanged audio clock with and without padding.

### 008 · Reject implausibly fast repeated timestamp spans

Recognition · [Probe](check.log) · [decode/decoder.zig#L112](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/decoder.zig#L112) · [decode/Transcriber.zig#L407](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L407)

Samantha 5 produced the same 11-word sentence twice. The second copy occupied only 650 ms with a high reported score. The cursor accepts a closing timestamp with minimal room on each side.

**Change and acceptance test** — Cross-check adjacent duplicates against word alignment and acoustic duration before advancing. Test both a single utterance and two real repetitions.

### 009 · Detect long and approximate phrase loops

Recognition · [Probe](check.log) · [decode/decoder.zig#L154](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/decoder.zig#L154) · [decode/decoder.zig#L587](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/decoder.zig#L587)

The exact suffix guard checks at most 12 tokens and typically needs three copies. Samantha 2 without timestamps emitted the entire sentence twice in one segment with a compression ratio of 1.73.

**Change and acceptance test** — Use normalized phrase overlap and voiced duration to trigger rescoring. Include punctuation changes, restarts and intentionally repeated short phrases.

### 010 · Preserve genuine repeats during agreement and window shifts

Streaming · [Lead](../measure.log) · [decode/stream.zig#L269](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L269) · [decode/stream.zig#L496](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L496) · [decode/stream.zig#L598](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L598)

Two copies of the 16-word fixture lost six words with agreement 4. Settings 2, 3 and 8 kept both copies in that run. The trace alone cannot separate recognition from reconciliation.

**Change and acceptance test** — Log raw tokens, alignment cuts and accepted words on the same PCM. Replay the trace with agreement 2 through 8 and require two complete utterances.

### 011 · Protect a quiet second speaker after a loud turn

Recognition · [Lead](../measure.log) · [decode/Transcriber.zig#L1092](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L1092) · [audio/ingest.zig#L1001](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L1001)

At 1% amplitude an isolated utterance remained recognizable. After a full-volume copy and 50 ms gap Whisper repeated the ending and Moonshine missed the second copy. Disabling VAD did not resolve it.

**Change and acceptance test** — Track energy transitions before trimming and compare local gain control with a split decode. Sweep gain, pause length and background noise while checking both turns.

### 012 · Allow clients to finish sending and continue reading

HTTP · [Prior](../httpcases.log) · [server.zig#L63](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L63) · [server.zig#L655](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L655)

A completed PCM upload followed by a write-side close yielded HTTP 500 Cancelled. The corresponding SSE client saw an incomplete response. Ordinary upload returned speech.

**Change and acceptance test** — Distinguish a completed request body from a disconnected receiver. Exercise both JSON and SSE clients that close only their write side and require full results.

### 013 · Verify upload completion before reporting success

HTTP · [Prior](../httpcases.log) · [server.zig#L786](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L786) · [server.zig#L686](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L686)

The WAV probe received a complete HTTP 200 transcript while 512 declared body bytes were still outstanding. The decoder can finish at the audio boundary.

**Change and acceptance test** — Confirm the transport body completed before returning final success. Retain early deltas, test trailing metadata and terminate short bodies with a clear error.

### 014 · Decode L16 with the advertised byte order

HTTP · [Prior](../httpcases.log) · [server.zig#L779](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L779) · [audio/ingest.zig#L216](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L216)

The same fixture returned speech as little-endian PCM and empty text when byte-swapped for audio/L16. Both route through the little-endian reader.

**Change and acceptance test** — Give L16 a big-endian conversion or reject it explicitly. Compare signed boundary samples and the resulting duration and transcript with PCM.

### 015 · Respect PCM rate and channel parameters

HTTP · [Prior](../httpcases.log) · [server.zig#L485](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L485) · [server.zig#L793](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L793)

The rate=8000 media parameter reported 4.969 s while the equivalent query reported 9.939 s. Only query settings reach the PCM reader.

**Change and acceptance test** — Parse rate and channels in the media type, define conflict handling and test 8 kHz mono and 48 kHz stereo with split frames.

### 016 · Route HTTP track selection into ingestion

HTTP · [Prior](../httpcases.log) · [server.zig#L472](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L472) · [server.zig#L810](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L810) · [server.zig#L1006](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L1006)

A track_id of 829 on the two-track fixture succeeded with the default track. Neither form nor raw options carry a track into preprocessing.

**Change and acceptance test** — Expose a validated track field and pass it to both paths. Assert distinct track durations and a 4xx response for a missing track.

### 017 · Keep slow uploads from monopolizing inference workers

HTTP · [Prior](../httpcases.log) · [server.zig#L115](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L115) · [server.zig#L656](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L656) · [server.zig#L686](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L686)

Three paused uploads held all inference workers. A ready short request accumulated about 2,002 ms of queue time until the senders closed.

**Change and acceptance test** — Decouple network readiness from model execution with bounded buffers and fair scheduling. Verify a ready request makes progress before paused senders finish.

### 018 · Respect two-channel WAV speaker masks

Audio · [Prior](../containers.log) · [audio/ingest.zig#L506](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L506) · [audio/ingest.zig#L537](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L537)

The synthetic LFE-only two-channel file produced RMS 0.0816. Three and six channels produced zero. Mask weighting only runs above two channels.

**Change and acceptance test** — Use the declared mask even for two channels and reserve stereo phase protection for left/right pairs. Test center plus LFE and ordinary stereo.

### 019 · Make tagged AAC and FLAC work from memory

Audio · [Prior](../containers.log) · [audio/ingest.zig#L218](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L218) · [audio/ingest.zig#L403](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L403)

A leading empty ID3 tag left file and pipe decoding intact, but byte input returned InvalidAudio for both codecs. This affects in-memory clients and buffered uploads.

**Change and acceptance test** — Use a common metadata and format dispatch path. Compare PCM across file, reader, bytes and multipart for both tagged and untagged inputs.

### 020 · Make confirmed text safe to concatenate across pushes

Streaming · [Probe](local-chunks.log) · [decode/stream.zig#L354](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L354) · [main.zig#L692](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L692) · [ts/index.ts#L252](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L252)

The Bun probe concatenated confirmedText exactly as received and produced Quickbrown and foxjumps. Within a single push the library already inserts separators. CLI plain text output has its own join state.

**Change and acceptance test** — Provide a stateful join helper or a versioned append-ready delta. Verify identical reconstruction for 320 through 79,513 samples per push, punctuation and CJK.

### 021 · Stop applying English substitutions to every language

Evaluation · [Probe](check.log) · [eval.zig#L105](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/eval.zig#L105) · [eval.zig#L126](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/eval.zig#L126) · [eval.zig#L143](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/eval.zig#L143)

With Portuguese selected, um matched silence and had zero reference words. French one matched 1 and German colour matched color. Language selection currently controls accent handling only.

**Change and acceptance test** — Select language-specific normalization rules and a conservative multilingual default. Retain Portuguese um while preserving English filler tests.

### 022 · Keep decimal commas distinct from thousands separators

Evaluation · [Probe](check.log) · [eval.zig#L76](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/eval.zig#L76)

German 1,5 matched 15. Even 1,2,3 matched 123. The normalizer removes any comma between digits.

**Change and acceptance test** — Use locale-aware grouping and decimal rules. Test decimal fractions, list punctuation and correctly grouped thousands in both en and de.

### 023 · Reject asynchronous segment callbacks explicitly

Bun · [Probe](local-bindings.log) · [ts/index.ts#L492](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L492)

A callback returning false cancelled as expected. A callback returning a promise of false delivered five segments and completed because a promise is never strictly false.

**Change and acceptance test** — Reject thenables in synchronous delivery with an actionable error. Test false, promised false, exceptions and a normal void callback.

### 024 · Avoid invented speech near ten-second cuts

Moonshine · [Lead](../measure.log) · [model/MoonshineModel.zig#L480](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/model/MoonshineModel.zig#L480) · [model/MoonshineModel.zig#L586](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/model/MoonshineModel.zig#L586)

In a sweep of leading silence, 4.5 and 5 seconds produced an extra You after the sentence. Adjacent offsets did not. Exact digital silence tests alone miss this.

**Change and acceptance test** — Save the PCM and activity decisions on both sides of each cut. Check residual energy before accepting tiny tails and preserve genuine one-word endings.

### 025 · Reject oversized training clips during decoding

Training · Source · [main.zig#L848](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L848) · [train/Trainer.zig#L488](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L488)

Both validation and training materialize an entire waveform before checking its context length. One accidental long recording can dominate memory before rejection.

**Change and acceptance test** — Read at most the context plus one output sample on each pass. Test the exact limit and one sample over, and measure memory on a long recording.

### 026 · Publish transcripts and adapters atomically

CLI · Source · [main.zig#L372](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L372) · [main.zig#L417](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L417) · [main.zig#L874](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L874)

Direct writes can leave a partial result in place of a previously valid transcript or trained checkpoint if writing fails. Model export already stages replacements.

**Change and acceptance test** — Share the atomic output helper across serial, parallel, Moonshine and training paths. Inject a failed write and check the old file survives.

## P2 · Medium

### 027 · Make short silence commits robust

Streaming · [Prior](../measure.log) · [decode/stream.zig#L228](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L228) · [decode/stream.zig#L239](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L239)

A 50 ms silence-commit threshold triggered RepetitionLoop on a reference clip plus three seconds of silence. Thresholds 150 through 1,500 ms succeeded in that sweep.

**Change and acceptance test** — Defer a bad endpoint until more context arrives or warn on unsupported values. Include plosives and internal pauses in timing tests.

### 028 · Handle phone digits separated by ASR pauses

Privacy · [Probe](text.log) · [decode/redact.zig#L69](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L69) · [decode/redact.zig#L194](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L194)

The phone pattern masked grouped digits but missed 212 555 0 1 2 3. An extension after a matched number remained visible.

**Change and acceptance test** — Normalize separators and recognized extension markers with source offsets. Test one digit per segment and negative controls such as independent counts.

### 029 · Support international phone patterns

Privacy · [Probe](text.log) · [decode/redact.zig#L69](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L69)

The optional country prefix is limited to 1 and a UK test number passed through unchanged.

**Change and acceptance test** — Add regional or explicit international matching with length checks. Test local and plus-prefixed numbers alongside dates and prices.

### 030 · Recognize spoken email separators

Privacy · [Probe](text.log) · [decode/redact.zig#L68](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L68) · [decode/redact.zig#L203](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L203)

Alice at example.com survived the all-category mask in the matcher and the audio fixture. Spaced literal @ and dot punctuation worked.

**Change and acceptance test** — Offer a spoken-address mode with domain evidence. Test at and dot variants across callbacks and retain ordinary phrases such as meet at noon.

### 031 · Mask the whole email local part

Privacy · [Probe](text.log) · [decode/redact.zig#L68](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L68) · [decode/redact.zig#L240](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L240)

An accented local part survived intact. An apostrophe left a visible prefix before the placeholder. The suffix retention alphabet must also cover new forms.

**Change and acceptance test** — Extend both matching and private suffix handling together. Split each sample at valid UTF-8 boundaries and inspect word and text output.

### 032 · Cover SSNs produced without hyphens

Privacy · [Probe](text.log) · [decode/redact.zig#L70](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L70)

Neither compact nine-digit nor space-separated 3-2-4 forms were recognized. Current matching requires both hyphens.

**Change and acceptance test** — Add separator-aware matching and configurable context for bare digits. Distinguish account IDs and test a split after each group.

### 033 · Parse plausible IP addresses

Privacy · [Probe](text.log) · [decode/redact.zig#L72](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L72)

IPv6 and spaced IPv4 remained visible while 999.999.999.999 was masked. Four arbitrary decimal groups are treated as an address.

**Change and acceptance test** — Parse IPv4 octets and IPv6 compression, tolerate ASR spaces and extend suffix retention. Test valid compressed addresses and out-of-range controls.

### 034 · Recognize URL schemes regardless of case

Privacy · [Probe](text.log) · [decode/redact.zig#L73](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L73) · [decode/redact.zig#L224](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L224)

An uppercase HTTPS link passed through unchanged. The equivalent lowercase link was masked.

**Change and acceptance test** — Make both the full matcher and partial-scheme holdback case-insensitive. Verify mixed case and a split inside the scheme.

### 035 · Handle ISO and regional birth dates

Privacy · [Probe](text.log) · [decode/redact.zig#L74](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L74)

The all-category mask detected a US slash date and missed the same type of date in year-first form. It assumes month-first ordering.

**Change and acceptance test** — Add calendar-aware ISO and regional date recognition. Check leap days, impossible dates and ambiguous day/month cases under explicit policies.

### 036 · Catch privacy lists that contain no categories

Privacy · [Probe](local-bindings.log) · [decode/redact.zig#L35](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L35) · [ts/index.ts#L325](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L325)

A whitespace-only entry succeeded. The parser skips blank tokens and can silently turn an explicit request into an empty list.

**Change and acceptance test** — Distinguish omission or an intentional empty array from invalid nonempty input. Reject whitespace and separator-only specifications.

### 037 · Make the private suffix limit diagnosable

Privacy · Source · [decode/redact.zig#L368](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/redact.zig#L368)

Both 256 retained segments and 16 KiB of text can independently stop delivery. Only the byte limit is prominent in the guide.

**Change and acceptance test** — Report which bound fired without logging private text. Test 256 and 257 short segments, plus the byte threshold, and document both.

### 038 · Check requested model identity

HTTP · [Probe](api.log) · [server.zig#L338](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L338) · [server.zig#L346](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L346) · [server.zig#L1012](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L1012)

A lookup for no-such-model succeeded and echoed that ID with the loaded model’s metadata. Multipart transcription also accepted it.

**Change and acceptance test** — Resolve configured aliases in one place. Require 404 for unknown lookup IDs and a clear client error for unsupported upload models.

### 039 · Resolve multipart settings in one place

HTTP · [Probe](api.log) · [server.zig#L376](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L376) · [server.zig#L885](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L885) · [server.zig#L1008](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L1008)

A query requesting French on an English-only model returned 200 with English text. The same language field in the form returned 400. Stream and delta_only use different fallback rules.

**Change and acceptance test** — Normalize both sources into one options object. Test query-only, field-only and conflicting values for language, stream and response format.

### 040 · Validate search options for raw uploads

HTTP · [Prior](../httpcases.log) · [server.zig#L472](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L472) · [server.zig#L939](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L939)

A raw request containing beam_size=0 and a nonnumeric temperature returned normal speech. The form path validates both.

**Change and acceptance test** — Support typed search parameters or explicitly reject them. Match invalid-option responses across body encodings and include seed in reproducibility tests.

### 041 · Dispatch by parsed media type

HTTP · [Probe](api.log) · [server.zig#L772](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L772) · [server.zig#L779](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L779)

A WAV labeled text/plain was transcribed successfully. Substring matching also allows parameters to influence codec selection.

**Change and acceptance test** — Parse the base media type and document explicit sniffing for octet-stream. Check unknown types, mixed case and parameters containing another type.

### 042 · Support direct uploads in language detection

HTTP · [Probe](api.log) · [server.zig#L703](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L703) · [server.zig#L167](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L167)

The same WAV returned 400 as a raw detection request and 200 inside multipart. Detection currently parses a form unconditionally.

**Change and acceptance test** — Share the raw source path and bounded prefix reader. Compare detection probabilities across WAV, PCM and form requests.

### 043 · Reject incompatible response settings

HTTP · [Probe](api.log) · [server.zig#L785](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L785) · [server.zig#L834](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L834) · [server.zig#L881](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L881)

delta_only without streaming returned ordinary JSON. Asking for SRT with streaming returned SSE text events. Both successes conceal the ignored setting.

**Change and acceptance test** — Define and validate a response matrix before inference. Test compact mode without streaming and each requested format with streaming.

### 044 · Carry the request ID into SSE

HTTP · [Probe](api.log) · [server.zig#L647](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L647) · [server.zig#L674](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L674)

JSON responses had X-Request-Id and the event stream had none. The header set on the buffered response did not survive direct streaming.

**Change and acceptance test** — Pass the same headers when beginning SSE. Assert one stable request ID for normal, compact and error responses.

### 045 · Preserve requested metadata in compact streams

HTTP · [Prior](../httpcases.log) · [server.zig#L531](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L531) · [server.zig#L605](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L605)

With diarization and word timestamps enabled, compact deltas included only text and times, and completion only counts and duration. Neither words nor speakers reached the caller.

**Change and acceptance test** — Emit optional segment metadata or reject incompatible options before paying for alignment and clustering. Compare with full verbose output.

### 046 · Distinguish unsupported audio from server faults

HTTP · Source · [server.zig#L690](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L690) · [audio/ingest.zig#L245](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L245)

Reader errors including UnsupportedTimeline, PacketTooLarge and IndexTooLarge survive ingestion but fall through to HTTP 500.

**Change and acceptance test** — Map media errors to appropriate 4xx responses and reserve 5xx for internal failures. Exercise the same class through multipart and raw readers.

### 047 · Preserve the cause of an interrupted SSE response

HTTP · Source · [server.zig#L618](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L618) · [server.zig#L823](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L823)

After headers are sent, the inference error is discarded and the only error event says Transcription interrupted. Clients cannot distinguish bad input from temporary failure.

**Change and acceptance test** — Carry a safe error code into close. Verify truncated PCM and duration limits produce distinct terminal errors without a done event.

### 048 · Make detection cancellable like transcription

HTTP · Source · [server.zig#L649](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L649) · [server.zig#L719](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L719) · [server.zig#L655](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L655)

Detection runs before registration with the cancellation watcher. A worker can continue reading and identifying a language after its client has gone.

**Change and acceptance test** — Register detect jobs and propagate cancellation into prefix reads and model work. Confirm a cancelled job frees its worker.

### 049 · Handle chained Opus links with new layouts

Audio · [Prior](../containers.log) · [audio/ingest.zig#L482](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L482)

A mono link followed by a stereo link returned InvalidAudio across all three entry points. The sink configures a single format for the recording.

**Change and acceptance test** — At an explicit link boundary, finish the old resampler and start the new mix or report an unsupported change. Compare against separately decoded links.

### 050 · Define multichannel compressed audio support

Audio · [Prior](../containers.log) · [audio/ingest.zig#L230](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L230) · [audio/ingest.zig#L403](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L403)

Center-only 5.1 AAC and WebM Opus both returned InvalidAudio. Equivalent WAV and FLAC fixtures succeeded. The failing codec stage remains unconfirmed.

**Change and acceptance test** — Verify channel mappings in the pinned decoders. Implement supported layouts or return a specific unsupported-layout error and document the matrix.

### 051 · Carry compressed channel roles to dialogue mixing

Audio · Source · [audio/ingest.zig#L489](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L489) · [audio/ingest.zig#L514](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L514)

Compressed samples reach mixF32 with a count but no speaker mask. Extensible WAV alone gets explicit center weighting and LFE exclusion in this path.

**Change and acceptance test** — Propagate layouts when known. Use a center speaker with competing music and an isolated LFE tone to check format parity.

### 052 · Preserve the same decoder errors on every source

Audio · Source · [audio/ingest.zig#L245](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L245) · [audio/ingest.zig#L404](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L404)

Byte input flattens many compressed failures into InvalidAudio. Reader input preserves specific cancellation, packet and index errors.

**Change and acceptance test** — Share the error translation table with source-specific exceptions. Feed matching fixtures through file, bytes and callback readers and assert stable categories.

### 053 · Report unknown language for silent Moonshine recordings

Moonshine · [Probe](check.log) · [main.zig#L526](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L526) · [main.zig#L530](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L530)

Four seconds of digital silence produced no segments but reported en with probability 1. The CLI unconditionally fills English for this model.

**Change and acceptance test** — Use accepted speech count to distinguish silence, including live delivery. Expect und and zero confidence with the four-second clock intact.

### 054 · Inspect and verify Moonshine checkpoints

Moonshine · [Probe](api.log) · [main.zig#L238](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L238) · [main.zig#L1147](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L1147) · [main.zig#L1208](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L1208)

A checkpoint that transcribed correctly failed both models info and models verify with MissingVocabulary. Those commands load it as Whisper.

**Change and acceptance test** — Share architecture detection and sidecar validation. Test a valid Moonshine directory, a missing sidecar and a Whisper Safetensors directory.

### 055 · Start captions at speech onset after long leading silence

Moonshine · Source · [model/MoonshineModel.zig#L586](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/model/MoonshineModel.zig#L586) · [model/MoonshineModel.zig#L598](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/model/MoonshineModel.zig#L598)

The decoder shortens trailing silence but assigns segment start to the beginning of the whole window. An utterance near its end can be displayed several seconds early.

**Change and acceptance test** — Track an onset with pre-roll and preserve the recording clock. Compare caption start against measured activity after 0, 3 and 7 seconds of silence.

### 056 · Report meaningful Moonshine timing data

Moonshine · [Probe](check.log) · [main.zig#L522](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L522) · [main.zig#L527](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L527) · [export/formats.zig#L380](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L380)

A speech recording reported 1,024 ms of processing and zero wall, input and inference times. Default segment scores also look like measurements.

**Change and acceptance test** — Populate measured wall and stage values and distinguish unavailable confidence from observed values. Check JSON and HTML against an external timer.

### 057 · Validate the full Moonshine option surface

Moonshine · Source · [main.zig#L480](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L480) · [main.zig#L510](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L510)

Explicit prompt and beam settings are rejected, but Whisper-specific VAD and quality thresholds can be supplied without reaching this decoder.

**Change and acceptance test** — Centralize capabilities by model. Require each supplied option to change configuration or report that it is unsupported, including batching and VAD controls.

### 058 · Keep live output machine-readable when requested

CLI · [Probe](check.log) · [main.zig#L270](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L270) · [main.zig#L168](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L168)

With --live -f json the CLI returned bracketed timestamps and plain text. The callback prints a single fixed format and omits requested speaker labels.

**Change and acceptance test** — Support a segment-oriented JSONL format, retain speaker metadata and reject incompatible document formats up front. Parse each emitted line in integration tests.

### 059 · Reject conflicting destinations

CLI · [Probe](check.log) · [main.zig#L409](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L409) · [main.zig#L418](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L418)

A single input with both --output and --output-dir succeeded without creating the explicitly named file. A file destination also disables --live quietly.

**Change and acceptance test** — Validate the combination once before model loading. Name the conflicting flags and verify that neither destination changes on error.

### 060 · Frame structured multi-file output

CLI · [Probe](check.log) · [main.zig#L424](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L424) · [main.zig#L427](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L427)

Two files with -f json yielded two adjacent JSON objects without source identity. Other document formats are also concatenated with independent timelines.

**Change and acceptance test** — Use a documented array or per-file envelope, or require distinct destinations for standalone documents. Round-trip two files with identical text.

### 061 · Stop silently defaulting invalid integer options

CLI · [Probe](check.log) · [main.zig#L265](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L265) · [main.zig#L274](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L274) · [main.zig#L278](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L278)

Negative speaker counts and negative caption widths both exited successfully. Unsigned parsing failures fall back to auto clustering or a width of 42.

**Change and acceptance test** — Use a shared range parser and name the offending option. Cover negative values, zero according to the option contract and integer overflow.

### 062 · Validate decoder thresholds by meaning

CLI · [Probe](check.log) · [main.zig#L136](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L136) · [decode/decoder.zig#L569](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/decoder.zig#L569)

A no-speech threshold of 2 was accepted, making a probability cutoff unreachable. Several thresholds are only checked for finiteness.

**Change and acceptance test** — Validate probability, log-probability and ratio ranges consistently. If disabling a gate is useful, provide a documented switch and boundary tests.

### 063 · Escape paths in model command JSON

CLI · [Probe](api.log) · [main.zig#L1153](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L1153) · [main.zig#L1107](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L1107) · [main.zig#L1193](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L1193)

models verify --json exited 0 but its output failed JSON parsing for a quoted filename. Get and clean use the same interpolation, which also affects backslashes in Windows paths.

**Change and acceptance test** — Use a JSON serializer across all three commands. Test quotes, backslashes and Unicode and compare the decoded path to the exact original.

### 064 · Diagnose a track selection on single-stream inputs

CLI · [Probe](check.log) · [main.zig#L160](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L160) · [audio/ingest.zig#L385](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L385)

An explicit --track-id 2 on a WAV returned the ordinary transcript. The WAV and AIFF paths never consume the option.

**Change and acceptance test** — Reject an inapplicable explicit ID or provide a documented warning. Check CLI and Bun behavior against an actual MP4 track selection.

### 065 · Protect buffered speech when replacing a worker stream

Bun · [Probe](local-bindings.log) · [ts/worker.ts#L17](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/worker.ts#L17) · [ts/index.ts#L707](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L707)

Opening a second stream after pushing 100 ms released the first session. Flushing the replacement returned a zero cursor with no notice that audio was discarded.

**Change and acceptance test** — Require explicit flush, reset or discard before replacement. Verify rejection leaves the original stream and cursor usable.

### 066 · Validate runtime task names

Bun · [Probe](local-bindings.log) · [ts/index.ts#L302](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L302) · [capi.zig#L401](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L401)

An unsupported task from JavaScript silently selected transcription. The native API would reject an unknown numeric task.

**Change and acceptance test** — Accept only the declared task names when supplied. Add an untyped JavaScript caller and verify parity with the worker.

### 067 · Make repetition-penalty values below one meaningful

Bun · [Probe](local-bindings.log) · [ts/index.ts#L331](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L331) · [decode/decoder.zig#L256](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/decoder.zig#L256) · [server.zig#L927](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L927)

The binding accepts 0.2 and the form accepts 0 through 10. The decoder only applies values above 1.

**Change and acceptance test** — Either implement the lower range or reject unsupported values consistently. Compare logits against hand-calculated positive and negative examples.

### 068 · Distinguish unset options from explicit zero

C ABI · Source · [capi.zig#L407](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L407) · [capi.zig#L409](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L409) · [ts/index.ts#L339](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L339)

The native bridge maps zero hotword boost to 2.5 and omits zero VAD padding and silence settings. A caller cannot reproduce the CLI’s explicit zero through these fields.

**Change and acceptance test** — Add presence flags in a compatible extension. Compare the effective options for omitted, zero and positive values while keeping legacy defaults.

### 069 · Separate user cancellation from I/O failure

C ABI · [Probe](local-bindings.log) · [capi.zig#L161](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L161) · [capi.zig#L760](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L760)

Returning false from a reader segment callback surfaces as status 2, the I/O category. Applications have to inspect error text to tell them apart.

**Change and acceptance test** — Expose a structured cancellation reason while retaining v1 compatibility. Test deliberate cancellation, read failure and decoder failure separately.

### 070 · Keep the delivered segment count in callback summaries

C ABI · [Probe](local-bindings.log) · [capi.zig#L780](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L780) · [capi.zig#L456](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L456) · [export/formats.zig#L380](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L380)

Two segments arrived, but the returned summary contained an empty array and no delivered count. The Zig transcript already tracks the total separately.

**Change and acceptance test** — Add a JSON count and a dedicated C accessor. Preserve the meaning of segment_count as retained array length for existing C callers.

### 071 · Standardize output values after failed calls

C ABI · Source · [capi.zig#L205](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L205) · [capi.zig#L936](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L936) · [capi.zig#L768](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L768)

Reader transcription clears the result pointer before validation. Model and stream creation can leave the caller’s prior output untouched on failure.

**Change and acceptance test** — Adopt one documented out-parameter convention. Initialize nonnull output slots before validation and test with sentinel values in the C smoke suite.

### 072 · Check the actual extended FFI layout

Bun · Source · [ts/index.ts#L276](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L276) · [ts/index.ts#L292](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L292) · [tests/c/smoke.c#L36](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/tests/c/smoke.c#L36)

The layout comment covers 96 bytes while Bun writes 112 and reads native structures at literal offsets. C smoke assertions cover selected base fields.

**Change and acceptance test** — Generate or cross-check offsets for extended options, results and updates on each supported ABI. Pass a high-bit seed and a nondefault track through the binding.

### 073 · Signal actual tentative text changes

Streaming · [Probe](local-bindings.log) · [decode/stream.zig#L295](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L295) · [decode/stream.zig#L356](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L356)

The synthetic changesOnly stream marked both 400 ms and 600 ms as changed although both tentative strings were empty. Each observation unconditionally marks a revision.

**Change and acceptance test** — Compare the visible tentative suffix against the previous delivered suffix. Keep confirmation and final markers independent. Test repeated empty and privacy-suppressed snapshots.

### 074 · Offer intermediate events for large pushes

Streaming · [Probe](local-chunks.log) · [decode/stream.zig#L200](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L200) · [decode/stream.zig#L369](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L369)

For the 500 ms step, 320-sample pushes produced nine logged updates including flush. One large push produced two. Multiple internal decoding steps collapse into one cursor.

**Change and acceptance test** — Offer an optional per-step callback so users can observe revisions at audio-time boundaries regardless of packet size. Keep the aggregate API for convenience.

### 075 · Define a live language policy

Streaming · Source · [decode/stream.zig#L423](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L423) · [decode/Transcriber.zig#L378](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L378)

Offline inference reuses the first accepted language. Live decoding copies the initial options each time and can redetect on each growing window with no language event.

**Change and acceptance test** — Expose an opt-in language lock or explicit change events. Compare a short ambiguous onset followed by clear speech and a bilingual stream.

### 076 · Lock language only after accepted text exists

Recognition · Source · [decode/Transcriber.zig#L427](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L427) · [decode/Transcriber.zig#L448](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L448)

The language decision checks the full decoded text even when only a token prefix is accepted. The actual subsegments are built later and may contain no publishable text.

**Change and acceptance test** — Move the decision to the first nonempty accepted segment. Test a whitespace-only closed prefix followed by an unaccepted text tail.

### 077 · Prefer complete candidates when choosing retries

Recognition · Source · [decode/decoder.zig#L587](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/decoder.zig#L587) · [decode/decoder.zig#L606](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/decoder.zig#L606)

The initial acceptance and fallback ranking inspect quality and repetition but do not explicitly favor a completed candidate over a token-limited one. The caller may need to split again.

**Change and acceptance test** — Introduce a completion-aware comparison with a test for a fluent capped candidate versus a complete one. Keep usable timestamp progress.

### 078 · Detect language on speech rather than the opening clock interval

Recognition · Source · [main.zig#L597](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L597) · [audio/ingest.zig#L127](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/ingest.zig#L127) · [capi.zig#L879](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/capi.zig#L879)

CLI, C and HTTP detection take the first 30 seconds even when it contains only leading silence. Transcription uses a different first-speech policy.

**Change and acceptance test** — Add a bounded voice-seeking prefix strategy and return und when speech evidence is absent. Test long introductions on a multilingual checkpoint.

### 079 · Calibrate speaker fragmentation on single-voice speech

Diarization · [Lead](../allocations.log) · [decode/Transcriber.zig#L653](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L653) · [decode/diarize.zig#L21](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/diarize.zig#L21)

The allocation fixture produced eight segments in diarization mode for one short voice, versus one without it. This measures fragmentation and does not prove eight distinct labels.

**Change and acceptance test** — Inspect labels and unknown intervals. Measure false speaker changes per minute on single voices and missed turns on rapid two-speaker exchanges before smoothing.

### 080 · Recompute scores for speaker-split text

Diarization · Source · [decode/Transcriber.zig#L689](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L689) · [decode/Transcriber.zig#L694](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L694)

Each speaker turn starts as a copy of the parent segment, then receives new text and times. Parent compression and average log probability survive those changes.

**Change and acceptance test** — Calculate local metrics from aligned evidence or explicitly label inherited window statistics. Test two turns with very different word confidences.

### 081 · Make zero-learning-rate training explicit

Training · [Probe](train.log) · [main.zig#L802](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L802) · [train/Trainer.zig#L385](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L385) · [main.zig#L876](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L876)

A one-step run with --lr 0 reported a trained checkpoint. Its entire B matrix was zero, versus 3,072 nonzero entries in the control.

**Change and acceptance test** — Keep zero available for numerical tests but reject it in normal CLI training or label the run evaluation-only. Check that dry runs leave existing adapters intact.

### 082 · Test word-initial tokenization for LoRA targets

Training · Source · [main.zig#L828](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L828) · [main.zig#L832](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L832) · [main.zig#L843](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L843)

Training strips surrounding spaces before encoding. A byte-level vocabulary can distinguish the first word with a leading space from the same letters without it.

**Change and acceptance test** — Compare token IDs with known teacher-forced targets for English and non-space-delimited languages. Change prefix handling only where the comparison shows a mismatch.

### 083 · Avoid repeatedly decoding unchanged training inputs

Training · Source · [main.zig#L848](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L848) · [train/Trainer.zig#L488](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L488) · [train/Trainer.zig#L492](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L492)

Every file is decoded once to validate it and again for uncached steps. Augmented epochs repeat decoding and Mel computation even though masks are applied later.

**Change and acceptance test** — Add a bounded cache of pre-augmentation features or reuse validated features on the first pass. Measure reads and compare losses at a fixed seed.

### 084 · Offer reproducible epoch shuffling

Training · Source · [train/Trainer.zig#L476](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L476) · [train/Trainer.zig#L550](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L550)

Every epoch follows the same manifest order and each example immediately updates the optimizer. Grouped speakers or topics always occupy the same schedule positions.

**Change and acceptance test** — Provide seeded index shuffling while retaining stable cache keys. Verify matching seeds reproduce the same updates and every example is seen once per epoch.

### 085 · Distinguish resumable training state from inference exports

Training · Source · [train/Trainer.zig#L524](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L524) · [train/Trainer.zig#L552](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L552) · [train/Trainer.zig#L599](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L599)

The saved adapter holds matrices and scale, while Adam moments, step number, epoch and augmentation state remain local to training. Long runs cannot resume the same schedule from that file.

**Change and acceptance test** — Offer separate atomic training checkpoints. Compare an interrupted run with a continuous run including learning rate and final weights.

### 086 · Measure the actual saved model after the last update

Training · [Probe](train.log) · [main.zig#L876](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L876) · [train/Trainer.zig#L525](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L525) · [train/Trainer.zig#L552](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/train/Trainer.zig#L552)

The one-step baseline and zero-rate run both reported 1.2593 loss although their saved B matrices differed. Reported loss is collected before each update.

**Change and acceptance test** — Label training loss as online and offer a post-update validation pass on held-out examples. Verify the saved and reloaded adapter has the same validation score.

### 087 · Canonicalize language aliases for scoring

Evaluation · [Probe](check.log) · [eval.zig#L35](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/eval.zig#L35) · [main.zig#L936](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L936)

The pair café and cafe matched with en but differed with english and auto. In corpus mode an explicit auto string also prevents fallback to the detected language.

**Change and acceptance test** — Canonicalize language names, treat auto like an omitted policy and report the resulting code. Compare pair and manifest scoring.

### 088 · Normalize singular currencies

Evaluation · [Probe](check.log) · [eval.zig#L106](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/eval.zig#L106)

I have $1 versus I have one dollar scored a substitution because symbol expansion always uses a plural. Pounds and euros follow the same pattern.

**Change and acceptance test** — Canonicalize units for singular, plural and fractional forms. Include one dollar, two dollars, £1, €1 and noncurrency controls.

### 089 · Define meaningful word scoring for unsegmented scripts

Evaluation · [Probe](check.log) · [eval.zig#L503](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/eval.zig#L503) · [eval.zig#L511](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/eval.zig#L511)

One differing character in a five-character Chinese example produced 100% WER and 20% CER. The full sentence was one whitespace-delimited word.

**Change and acceptance test** — Expose the tokenization policy and prioritize CER for scripts without spaces. Require stable character scores and avoid comparing unlike WER policies.

### 090 · Preserve pauses in karaoke timing

Captions · [Probe](text.log) · [export/formats.zig#L810](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L810)

A 1.65 s segment with word onsets at 400 and 1,400 ms emitted only 15 and 20 centiseconds of consecutive highlights. Neither the initial delay nor the long internal pause survived.

**Change and acceptance test** — Calculate karaoke offsets from absolute word starts and ends. Verify the second highlight begins at 1.40 s and rounding stays within one centisecond.

### 091 · Apply one Unicode spacing rule across renderers

Captions · [Probe](text.log) · [export/formats.zig#L236](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L236) · [export/formats.zig#L811](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L811) · [export/formats.zig#L587](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L587)

Two adjacent Chinese characters gained a space in HTML word spans and ASS. The original segment, SRT and VTT preserved the unspaced text.

**Change and acceptance test** — Use the shared Unicode join helper or original word offsets. Strip markup and compare visible text with the segment for Chinese, punctuation and mixed scripts.

### 092 · Keep short ASS events visible

Captions · [Probe](text.log) · [export/formats.zig#L795](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L795) · [export/formats.zig#L799](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L799)

The interval 1,650 to 1,653 ms was rendered with identical start and end times. Independent truncation can collapse any sub-centisecond event.

**Change and acceptance test** — Quantize boundaries together and merge or extend unrepresentable intervals. Require positive durations and no unintended overlap.

### 093 · Keep multiline lyrics synchronized

Captions · [Probe](text.log) · [export/formats.zig#L749](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L749)

A segment containing a newline became two LRC lines with a timestamp on only the first.

**Change and acceptance test** — Normalize embedded line breaks or repeat the timestamp for each encoded lyric line. Test CRLF, LF and empty lines.

### 094 · Reuse alignment bookkeeping between windows

Performance · [Prior](../allocations.log) · [decode/Transcriber.zig#L774](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L774) · [decode/Transcriber.zig#L846](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L846)

With alignment enabled the warmed fixture used 42 allocator calls and 36,565 requested bytes per turn, versus 8 and 983 for the baseline. These totals also include output words.

**Change and acceptance test** — Profile allocations separately for scratch and owned output. Reuse token maps and interval arrays. Compare exact word times, peak storage and warm allocation counts.

### 095 · Avoid copying tentative text for unchanged pushes

Performance · [Prior](../allocations.log) · [decode/stream.zig#L359](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L359) · [decode/stream.zig#L494](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/stream.zig#L494)

The live fixture used 294 allocations with 320-sample pushes versus 99 with 16,000. Snapshot duplication is one visible candidate. Total requested bytes stayed near 41 MB.

**Change and acceptance test** — Profile an opt-in borrowed or change-only path on 20 ms pushes. Check updates, ownership and allocation counts separately from inference cost.

### 096 · Retain diarization workspaces across turns

Performance · [Prior](../allocations.log) · [decode/diarize.zig#L464](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/diarize.zig#L464) · [decode/diarize.zig#L472](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/diarize.zig#L472) · [decode/diarize.zig#L606](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/diarize.zig#L606)

The second and third diarization turns used 70 allocations each. FFT instances, embeddings and clustering workspaces are created per call even though speaker history persists.

**Change and acceptance test** — Attach reusable scratch to the recording session. Verify no label differences across window sizes and count cold and warm allocations independently.

### 097 · Avoid rescanning a full segment for each speaker turn

Performance · Source · [decode/Transcriber.zig#L637](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L637) · [decode/Transcriber.zig#L683](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/Transcriber.zig#L683)

The turn loop computes the segment majority, then immediately replaces it with a word majority when words exist. Each majority calculation has a nested scan across overlapping cells.

**Change and acceptance test** — Skip the first call when words are present and accumulate per-label durations in one pass. Compare ties, unknown cells and a long rapid-turn fixture.

### 098 · Measure contention between concurrent recognizers

Performance · Source · [tensor/thread_pool.zig#L182](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/tensor/thread_pool.zig#L182) · [main.zig#L312](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L312)

Every multithreaded parallelFor enters a single global dispatch region. Multiple worker sessions can wait for one another even when thread counts appear partitioned.

**Change and acceptance test** — Measure 1, 2 and 4 requests at fixed total cores. Compare per-request serial execution with a shared scheduler using throughput and p95 wait time.

### 099 · Reduce repeated VAD segmentation work on continuous speech

Performance · Source · [audio/windows.zig#L43](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/windows.zig#L43) · [audio/windows.zig#L81](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/windows.zig#L81) · [audio/windows.zig#L87](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/audio/windows.zig#L87)

Scores are incremental, but both region builders still receive the full retained score sequence after each half-second block. Quiet and uninterrupted recordings have very different retained lengths.

**Change and acceptance test** — Track the unfinished region and avoid rebuilding settled spans. Compare exact boundaries, allocations and CPU time for continuous and intermittent speech.

### 100 · Recheck the preset cache after acquiring the download lock

Models · Source · [model/hub.zig#L296](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/model/hub.zig#L296) · [model/hub.zig#L478](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/model/hub.zig#L478)

Two processes can both observe a miss. The exclusive lock serializes downloads, but the second waiter proceeds without checking whether the first already published a valid preset.

**Change and acceptance test** — Recheck under the lock for automatic cache fills. Use a local fixture server to assert one transfer, two successful loads and intentional explicit refresh.

### 101 · Derive URL download filenames from the URL path

Models · Source · [model/hub.zig#L353](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/model/hub.zig#L353)

Filesystem basename is applied to the whole URL, so query parameters or a slash inside a query can change the local filename and extension detection.

**Change and acceptance test** — Parse the URI before deriving a portable filename. Check query, fragment, encoded characters and a URL ending in a slash on Windows and POSIX.

### 102 · Prevent misleading model export extensions

Models · Source · [model/hub.zig#L329](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/model/hub.zig#L329) · [main.zig#L1294](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L1294)

Any output name without a .gguf suffix selects GGML. A destination called model.safetensors would contain a different format from its name.

**Change and acceptance test** — Validate suffixes or accept an explicit output type. Check format magic and reload for every supported extension, including mixed case.

### 103 · Clean abandoned download parts by their actual naming scheme

Models · Source · [model/hub.zig#L482](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/model/hub.zig#L482) · [main.zig#L1101](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L1101)

The downloader stages filename.random.part while cleanup tries filename.part. Interrupted transfers can leave large files behind.

**Change and acceptance test** — Recognize only the expected randomized names and coordinate with the same lock. Test an abandoned file, an active transfer and an unrelated .part.

### 104 · Count revisions that coincide with confirmation

Evaluation · Source · [bench/main.zig#L234](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/bench/main.zig#L234) · [bench/main.zig#L239](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/bench/main.zig#L239)

The benchmark clears the prior tentative text whenever any word confirms. A simultaneous correction of the remaining phrase cannot contribute to the revision count.

**Change and acceptance test** — Subtract only the newly confirmed prefix before comparing suffixes. Feed a scripted trace with one confirmation and one correction in a single update.

### 105 · Include end-of-stream cost in latency reports

Evaluation · Source · [bench/main.zig#L226](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/bench/main.zig#L226) · [bench/main.zig#L246](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/bench/main.zig#L246)

Push samples stop before flush. An expensive final retry or delayed last word is invisible to p95 and maximum push latency.

**Change and acceptance test** — Measure flush time, time to last confirmed word and successful completion separately. Include an utterance ending exactly at EOF and one with trailing silence.

### 106 · Track recognition quality alongside kernel and synthetic benchmarks

Evaluation · Source · [.github/workflows/ci.yml#L104](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/.github/workflows/ci.yml#L104) · [bench/main.zig#L196](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/bench/main.zig#L196)

The synthetic benchmark can validate scheduling without catching the duplicate sentences and live failures in the real-model probes.

**Change and acceptance test** — Run a small versioned, consented speech corpus in a separate job. Track edit counts, empty responses, failures and per-language regressions. Include failed clips in coverage.

## P3 · Lower

### 107 · Emit per-file stats in parallel mode

CLI · [Probe](check.log) · [main.zig#L387](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L387) · [main.zig#L431](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L431)

Two jobs with --stats and an output directory produced no stats. The parallel branch returns before serial reporting.

**Change and acceptance test** — Collect measurements by input index and print them in order after joining. Compare serial and parallel reports, including one failed input.

### 108 · Use one thread-count policy for CLI commands

CLI · [Probe](train.log) · [main.zig#L803](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L803) · [main.zig#L135](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/main.zig#L135)

Training with --threads 0 completed. Recognition explicitly rejects zero. This makes shared job configuration behave differently across commands.

**Change and acceptance test** — Use a shared parser or document zero as automatic consistently. Visit every CLI entry point in table-driven tests.

### 109 · Expose all returned fields in TypeScript

Bun · [Probe](local-bindings.log) · [ts/index.ts#L223](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L223) · [ts/index.ts#L238](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L238) · [ts/index.ts#L473](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L473)

The binding returned top-level words, draft_ms, retry_ms and other_ms. Types omit those fields, and the segment callback type excludes delivered words and scores.

**Change and acceptance test** — Define a separate callback payload type and include optional words and all timing fields. Compile a consumer that reads them under strict checking.

### 110 · Preserve every callback exception

Bun · [Probe](local-bindings.log) · [ts/index.ts#L477](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L477) · [ts/index.ts#L497](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L497)

Throwing undefined from a segment callback surfaced as native Cancelled because undefined also marks the absence of a failure.

**Change and acceptance test** — Use a separate failure flag and rethrow the original value after cleanup. Test undefined, null, a string and an Error from both callbacks.

### 111 · Keep structured error information across the worker boundary

Bun · Source · [ts/index.ts#L690](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L690) · [ts/worker.ts#L40](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/worker.ts#L40)

Worker exceptions are converted to strings and reconstructed as generic Error objects. Callers lose the original type, code and worker stack.

**Change and acceptance test** — Return a serializable error record and restore the type and status on the caller side. Compare invalid arguments and missing files with synchronous calls.

### 112 · Offer opt-in ownership transfer for large input buffers

Bun · Source · [ts/index.ts#L699](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L699) · [ts/index.ts#L690](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L690)

Worker messages pass bytes and PCM through postMessage without a transfer list. A single-operation limit still permits a large copy per upload.

**Change and acceptance test** — Benchmark explicit transfer for exclusively owned buffers. Keep copying as the default and verify subarrays never detach unrelated data.

### 113 · List actual speaker IDs in the HTML filter

Captions · [Probe](text.log) · [export/formats.zig#L202](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L202)

The fixture contains only speaker 34. The dropdown generated 0 through 31 and omitted 34, even though the transcript displayed that speaker.

**Change and acceptance test** — Collect sorted distinct speaker IDs and test sparse labels, IDs above 31 and unknown speakers.

### 114 · Distinguish estimated word times in the viewer

Captions · [Probe](text.log) · [export/formats.zig#L238](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L238)

The fixture’s first word was approximate in JSONL. The HTML tooltip displayed exact-looking times and confidence without the approximation marker.

**Change and acceptance test** — Include an accessible estimated-time label separately from recognition probability. Check the same word in JSONL and the viewer.

### 115 · Account for visible speaker prefixes in line limits

Captions · [Probe](text.log) · [export/formats.zig#L596](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L596) · [export/formats.zig#L608](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L608)

With a four-column limit, SRT emitted the entire speaker label and two wide characters on one line. Wrapping starts with zero occupied columns.

**Change and acceptance test** — Include visible prefix width or isolate a long label on its own line. Test practical widths, long identifiers and wide characters.

### 116 · Keep viewer downloads consistent with native captions

Captions · Source · [export/formats.zig#L208](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L208) · [export/formats.zig#L210](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/export/formats.zig#L210)

The HTML viewer creates SRT from raw text and timestamps. It omits native line wrapping, speaker labels and word-based cue splitting.

**Change and acceptance test** — Reuse the caption generation policy when downloading visible segments. Compare filtered output with a native render of the same subset.

### 117 · Generate non-ASCII casing variants for hotwords

Recognition · Source · [decode/hotwords.zig#L57](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/hotwords.zig#L57) · [decode/hotwords.zig#L68](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/decode/hotwords.zig#L68)

Lowercase and title-case variants use ASCII operations on bytes. Names starting with accented or Greek characters miss their common casing variants.

**Change and acceptance test** — Generate locale-aware variants where supported, retain original spellings and deduplicate encoded sequences. Check accented names and acronyms.

### 118 · Expose pending work and rejected requests

HTTP · Source · [server.zig#L51](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L51) · [server.zig#L235](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L235) · [server.zig#L433](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/src/server.zig#L433)

The metrics counters track running jobs and completed streams. A queue of six and three active workers can still hide rising wait time and rejected requests.

**Change and acceptance test** — Add queue depth, rejections and wait histograms to both metrics formats. Test an idle queue, queued jobs and recovery after a full queue.

### 119 · Verify the compiler that actually runs

Build · Source · [scripts/check-pin.ts#L6](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/scripts/check-pin.ts#L6) · [.github/workflows/release.yml#L35](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/.github/workflows/release.yml#L35)

The pin checker passed while the default executable identified itself as 0.17.0-dev.1441. Release builds invoke zig without an explicit version assertion.

**Change and acceptance test** — Compare zig version with the manifest after toolchain setup in build and release jobs. Keep a metadata-only check for jobs that do not install Zig.

### 120 · Check platform identifiers across distribution paths

Build · Source · [build.zig#L108](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/build.zig#L108) · [.github/workflows/release.yml#L17](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/.github/workflows/release.yml#L17) · [bin/asr.ts#L7](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/bin/asr.ts#L7) · [ts/index.ts#L17](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/ts/index.ts#L17)

The seven targets are repeated in Zig, release YAML and two Bun lookup tables. A drift in any mapping can break only the packaged version.

**Change and acceptance test** — Generate the mappings from one table or compare them in CI. Verify executable and library paths for every slug in the assembled package.

### 121 · Exercise packaged artifacts on their target systems

Build · Source · [.github/workflows/release.yml#L89](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/.github/workflows/release.yml#L89) · [tests/c/smoke.c#L53](https://github.com/zig-utils/zig-speech-recognition/blob/720091a2ff3693c3f6ddf400749c90624c4814b2/tests/c/smoke.c#L53)

The assembled prebuilt binding is tested in the Linux release job. The native CI tests load local outputs, so they do not check every packaged layout.

**Change and acceptance test** — On matching runners, install a staged archive without zig-out, launch the CLI and run the binding smoke test. Verify file lists separately for unavailable hosts.
