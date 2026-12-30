# Speech recognition review · Round 5

[Search and filter](index.html) · [Download the CSV](findings.csv) · [Experiments and reproduction](experiments.md) · [Earlier resolutions](../../docs/round4.md)

**128 ranked improvements** against the local working tree after the earlier 121 changes, based on 720091a. The references point at local files as reviewed. A later edit can move a line. The HTML keeps the reviewed line in the link tooltip.

**Four issues need attention before relying on these paths with valuable data.** Three can replace files. The fourth can return personal information in a successful response. Reproductions used disposable copies, generated voices and dummy contact details.

| Priority | Count | How to use it |
|---|---:|---|
| P0 | 4 | Prevent silent file loss or unmasked output after a privacy request |
| P1 | 32 | Address substantial errors in transcripts, saved state, exported content or API behavior |
| P2 | 83 | Close edge cases, align interfaces and improve performance or validation |
| P3 | 9 | Improve portability, usability and diagnostics |

**Evidence.** 85 entries link to a probe covering the relevant behavior or output. 43 come from source inspection. A probe can establish the symptom without isolating its cause. Several entries propose policy choices or new capabilities. The count includes follow-ups where broader tests exposed gaps in earlier fixes. Earlier IDs identify related work, without claiming that a change introduced the issue.

## Recommended order

1. **Protect stored files.** [Preset alias destinations](#r1), [two spellings of a new file](#r2) and [Unicode batch collisions](#r3) need a shared preflight check before opening any output. Keep the existing atomic writes.
2. **Validate privacy options before recognition.** [Bracketed redaction](#r4) returned the dummy address. Run the [date](#r5), [IP](#r7) and [URL](#r8) cases through both complete text and streamed segments.
3. **Preserve speech under difficult conditions.** [Genuine repetitions](#r10) can trigger quality rejection. [Quiet middle turns](#r13) disappear even when the same speech works in isolation. Keep the earlier runaway-output controls in the same suite.
4. **Protect resumed training.** [Different audio](#r27) and [different weights](#r28) both resumed from the same checkpoint. Enable [final export recovery](#r29) before adding further training features.
5. **Correct client-visible results.** Start with [reader cancellation](#r24), [missing delivered counts](#r71), [speaker attribution](#r36) and [numeric subtitle text](#r35). Then align options across HTTP, CLI, C and Bun.
6. **Make future measurements comparable.** [Regional language tags](#r31) can change the primary metric. [Changed references](#r33) can pass the baseline check. Pin the comparison set before tuning recognition thresholds.

The [Zig build tests](tests.txt) completed with 15 of 15 steps, including cached test runs and a C smoke run. [Bun](bun.txt) passed 9 tests with 85 assertions and the [integration suite](integration.txt) passed. These checks do not cover all the cases below. No implementation changes were made during this pass.

## Coverage by area

| Area | P0 | P1 | P2 | P3 | Total |
|---|---:|---:|---:|---:|---:|
| Audio | 0 | 1 | 1 | 0 | 2 |
| Benchmarks | 0 | 0 | 4 | 0 | 4 |
| Bindings | 0 | 1 | 8 | 0 | 9 |
| C ABI | 0 | 1 | 3 | 0 | 4 |
| CLI | 0 | 0 | 2 | 1 | 3 |
| Captions | 0 | 1 | 4 | 0 | 5 |
| Delivery | 0 | 0 | 3 | 1 | 4 |
| Evaluation | 0 | 2 | 5 | 1 | 8 |
| Exports | 0 | 1 | 2 | 1 | 4 |
| Files | 3 | 0 | 1 | 0 | 4 |
| HTTP | 0 | 2 | 12 | 0 | 14 |
| Models | 0 | 0 | 3 | 1 | 4 |
| Privacy | 1 | 5 | 6 | 0 | 12 |
| Recognition | 0 | 8 | 5 | 0 | 13 |
| Scoring | 0 | 1 | 8 | 1 | 10 |
| Speakers | 0 | 0 | 1 | 0 | 1 |
| Streaming | 0 | 4 | 5 | 0 | 9 |
| Training | 0 | 4 | 5 | 1 | 10 |
| Viewer | 0 | 1 | 5 | 2 | 8 |

## P0 · Critical

<a id="r1"></a>

### 001 · Protect resolved model files during training and evaluation

Files · [cli.txt](cli.txt) · [src/main.zig#L892](../../src/main.zig#L892) · [src/main.zig#L1025](../../src/main.zig#L1025) · [src/model/hub.zig#L293](../../src/model/hub.zig#L293) · [Earlier review 1, 26](../../docs/round4.md)

With a temporary cache and tiny.en-q8_0, eval --report replaced the 43.55 MB base model with 1,713 bytes of JSONL. train -o replaced a fresh copy with a 24,848-byte adapter. Both exited successfully.

**Change and acceptance test** — Resolve all model specs once. Protect resolved weights and sidecars for report, checkpoint and adapter outputs. Assert byte-for-byte preservation for aliases and local paths.

<a id="r2"></a>

### 002 · Reject aliasing output names before files exist

Files · [cli.txt](cli.txt) · [src/main.zig#L904](../../src/main.zig#L904) · [src/main.zig#L993](../../src/main.zig#L993) · [Earlier review 59, 85](../../docs/round4.md)

A fresh checkpoint named state and adapter named ./state passed preflight. The adapter replaced the epoch snapshot and training reported success.

**Change and acceptance test** — Compare resolved parent directory identities and normalized basenames before creating outputs. Repeat with a symlinked parent and absent leaf.

<a id="r3"></a>

### 003 · Detect batch collisions on case-insensitive filesystems

Files · [more.txt](more.txt) · [src/main.zig#L316](../../src/main.zig#L316) · [src/main.zig#L455](../../src/main.zig#L455) · [Earlier review 59](../../docs/round4.md)

Separate input directories containing Ä.wav and ä.wav produced one file on this Mac. Serial output was 1 byte, parallel output was 84 bytes. Both commands exited 0.

**Change and acceptance test** — Use distinct input directories and a shared output directory in the test. Detect case and normalization collisions on the destination volume before starting either worker.

<a id="r4"></a>

### 004 · Fail closed on bracketed HTTP privacy fields

Privacy · [api.txt](api.txt) · [src/server.zig#L492](../../src/server.zig#L492) · [src/server.zig#L813](../../src/server.zig#L813) · [src/server.zig#L950](../../src/server.zig#L950) · [Earlier review 2, 3](../../docs/round4.md)

The common array spelling redact[]=email produced HTTP 200 and exposed the email in the contact fixture. The server already recognizes bracketed timestamp fields.

**Change and acceptance test** — Support or explicitly reject redact[] in query and multipart. Test one value and multiple values alongside ordinary redact.

## P1 · High

<a id="r5"></a>

### 005 · Parse regional dates using field lengths

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L143](../../src/decode/redact.zig#L143) · [Earlier review 35](../../docs/round4.md)

2/29/2000, 5/12/1986 and 31/1/1988 all passed through. A separator in byte four is mistaken for a four-digit year. Mixed separators such as 1995/12-25 are accepted.

**Change and acceptance test** — Inspect the first field length and require matching separators. Cover all four day and month width combinations and leap years.

<a id="r6"></a>

### 006 · Keep IPv4 after a label colon eligible

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L73](../../src/decode/redact.zig#L73) · [src/decode/redact.zig#L189](../../src/decode/redact.zig#L189) · [Earlier review 33](../../docs/round4.md)

IP:192.0.2.1 survived all-category redaction. An IPv6-shaped candidate can consume the start of a valid IPv4 token before validation.

**Change and acceptance test** — Separate candidate enumeration from validation. Test labels with and without spaces and adjacent ports.

<a id="r7"></a>

### 007 · Mask the whole IPv4-mapped IPv6 address

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L73](../../src/decode/redact.zig#L73) · [src/decode/redact.zig#L157](../../src/decode/redact.zig#L157) · [Earlier review 33](../../docs/round4.md)

::ffff:192.0.2.128 became a marker followed by .0.2.128. A scoped IPv6 address also left its interface suffix.

**Change and acceptance test** — Recognize dotted tails and define a scope-ID policy. Test complete and split input with ports, brackets and CIDR.

<a id="r8"></a>

### 008 · Handle balanced parentheses in URL paths

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L74](../../src/decode/redact.zig#L74) · [src/decode/redact.zig#L288](../../src/decode/redact.zig#L288) · [Earlier review 34](../../docs/round4.md)

https://example.org/one(two)/private retained )/private. The pattern stops at any closing parenthesis and can also swallow trailing sentence punctuation.

**Change and acceptance test** — Track balanced delimiters during matching and private suffix detection. Preserve surrounding prose while masking the full path.

<a id="r9"></a>

### 009 · Handle internationalized email domains

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L69](../../src/decode/redact.zig#L69) · [src/decode/redact.zig#L253](../../src/decode/redact.zig#L253) · [Earlier review 31](../../docs/round4.md)

JANE@exämple.org was unchanged and an encoded domain suffix left --p1ai visible.

**Change and acceptance test** — Tokenize complete domain labels including hyphens and Unicode. Use the same rules for incremental publication.

<a id="r10"></a>

### 010 · Avoid rejecting legitimate repeated utterances

Recognition · [extra.txt](extra.txt) · [src/decode/Transcriber.zig#L429](../../src/decode/Transcriber.zig#L429) · [src/decode/decoder.zig#L601](../../src/decode/decoder.zig#L601) · [Earlier review 5, 10](../../docs/round4.md)

Three exact copies returned LowQualityTranscript. Changing only the compression threshold to 10 recovered all 48 reference words.

**Change and acceptance test** — Use independent time windows and acoustic evidence before rejecting a compressible transcript. Require correct multiplicity without relaxing the runaway-beam control.

<a id="r11"></a>

### 011 · Detect missing repetitions without timestamps

Recognition · [extra.txt](extra.txt) · [src/decode/Transcriber.zig#L436](../../src/decode/Transcriber.zig#L436) · [src/decode/decoder.zig#L619](../../src/decode/decoder.zig#L619) · [Earlier review 10](../../docs/round4.md)

The same three-copy recording with --without-timestamps returned success with 40 edits in 48 words. The timestamped path at least signaled failure.

**Change and acceptance test** — Check activity coverage for short hypotheses over long voiced spans. Retry uncovered speech and test both timestamp policies.

<a id="r12"></a>

### 012 · Preserve a long repeated recording across rotations

Streaming · [extra.txt](extra.txt) · [src/decode/stream.zig#L505](../../src/decode/stream.zig#L505) · [src/decode/stream.zig#L548](../../src/decode/stream.zig#L548) · [Earlier review 7, 10](../../docs/round4.md)

The live path succeeded on three and five copies but returned LowQualityTranscript on seven. Moonshine completed all three cases. A 1,500 ms step finished with three edits. Five other steps returned errors and one exceeded the probe timeout.

**Change and acceptance test** — Add a 35-second rollover fixture with identical utterances. Check every confirmed prefix and final event at different cadences.

<a id="r13"></a>

### 013 · Recover a quiet turn between two louder turns

Recognition · [quality.txt](quality.txt) · [src/model/MoonshineModel.zig#L581](../../src/model/MoonshineModel.zig#L581) · [src/decode/Transcriber.zig#L1141](../../src/decode/Transcriber.zig#L1141) · [Earlier review 11](../../docs/round4.md)

Moonshine lost 16 words when the middle utterance was at 1% gain with 0, 80 or 500 ms gaps. The earlier two-turn test did not exercise the return to loud speech.

**Change and acceptance test** — Find both level transitions and isolate the quiet span. Validate with a different middle sentence and both transition directions.

<a id="r14"></a>

### 014 · Keep quiet speech after adaptive gating warms up

Streaming · [quality.txt](quality.txt) · [src/decode/stream.zig#L242](../../src/decode/stream.zig#L242) · [src/decode/stream.zig#L250](../../src/decode/stream.zig#L250) · [Earlier review 11, 27](../../docs/round4.md)

The live loud–quiet–loud fixture lost 16 words without added gaps and had four edits with 80 ms gaps. The isolated 1% clip decoded correctly.

**Change and acceptance test** — Log gate decisions and retained PCM for the same audio. Require speech recovery without a sustained increase in noise-only output.

<a id="r15"></a>

### 015 · Reject non-speech before assigning an English transcript

Recognition · [quality.txt](quality.txt) · [src/model/MoonshineModel.zig#L587](../../src/model/MoonshineModel.zig#L587) · [src/main.zig#L618](../../src/main.zig#L618) · [Earlier review 53](../../docs/round4.md)

Five seconds of a moderate sinusoid and seeded noise each produced “You” on Moonshine. Both Whisper modes returned empty text.

**Change and acceptance test** — Add an independent speech-evidence check and a negative audio suite. Check und, zero probability and no callback on rejected inputs.

<a id="r16"></a>

### 016 · Apply completion ranking to the early success branch

Recognition · Source review · [src/decode/decoder.zig#L620](../../src/decode/decoder.zig#L620) · [src/decode/decoder.zig#L639](../../src/decode/decoder.zig#L639) · [Earlier review 77](../../docs/round4.md)

A candidate that passes scalar quality checks returns immediately even when capped. This bypasses the completion-aware comparator and can discard an earlier completed fallback.

**Change and acceptance test** — Route capped and loop-stopped attempts through the comparator. Test the schedule with a weak complete candidate followed by a fluent capped one.

<a id="r17"></a>

### 017 · Report unresolved low-log-probability results consistently

Recognition · Source review · [src/decode/Transcriber.zig#L429](../../src/decode/Transcriber.zig#L429) · [src/decode/Transcriber.zig#L436](../../src/decode/Transcriber.zig#L436) · [Earlier review 5](../../docs/round4.md)

The exhausted flag depends on the original beam width or compression. A low-probability greedy result can pass even when the decoder marked it failed.

**Change and acceptance test** — Expose a structured quality reason on deliberately retained results. Exercise equal final candidates with different initial search settings.

<a id="r18"></a>

### 018 · Catch collapsed word boundaries before accepting text

Recognition · [quality.txt](quality.txt) · [src/decode/decoder.zig#L152](../../src/decode/decoder.zig#L152) · [src/decode/Transcriber.zig#L429](../../src/decode/Transcriber.zig#L429) · [Earlier review 8](../../docs/round4.md)

Samantha6 yielded “WasitLawDwAtLw App ocean ah” for three spoken copies of “Was it blue?” The word-rate check sees too few whitespace tokens to act.

**Change and acceptance test** — Evaluate token density and unlikely internal case transitions alongside acoustic duration. Rescore the clip and retain controls for acronyms.

<a id="r19"></a>

### 019 · Handle bursts of short repeated commands

Recognition · [quality.txt](quality.txt) · [src/decode/decoder.zig#L164](../../src/decode/decoder.zig#L164) · [Earlier review 9](../../docs/round4.md)

On the Q5 model Samantha3 expanded eight command words to seventeen. The phrase guard only checks equal-length adjacent blocks and skips low overall rates.

**Change and acceptance test** — Check local matched spans around restarts. Compare counts for the Q5 and Q8 versions while retaining intentional stop and go repetitions.

<a id="r20"></a>

### 020 · Recover short intentional loops during split retries

Streaming · [quality.txt](quality.txt) · [src/decode/stream.zig#L475](../../src/decode/stream.zig#L475) · [src/decode/stream.zig#L523](../../src/decode/stream.zig#L523) · [Earlier review 7, 10](../../docs/round4.md)

Karen6 failed live with RepetitionLoop on a 2.7-second spoken question repeated three times. The split path stops when the individual spans get short.

**Change and acceptance test** — Use a separate bounded recovery path for short voiced repeats. Test terminal-event behavior against the same clip offline.

<a id="r21"></a>

### 021 · Reject ambiguous multipart files

HTTP · [api.txt](api.txt) · [src/server.zig#L820](../../src/server.zig#L820) · [Earlier review 39](../../docs/round4.md)

Two file parts, silence first and speech second, returned 200 with an empty transcript. Only one file is selected.

**Change and acceptance test** — Require exactly one audio part or provide a batch endpoint. Test both file orders and duplicate field casing.

<a id="r22"></a>

### 022 · Stop dropping high-cost metadata in compact JSON

HTTP · [api.txt](api.txt) · [src/server.zig#L925](../../src/server.zig#L925) · [src/export/formats.zig#L344](../../src/export/formats.zig#L344) · [Earlier review 43, 45](../../docs/round4.md)

response_format=json with word timestamps and diarization returned text only. The pipeline still requested alignment and clustering.

**Change and acceptance test** — Require verbose_json, enable it automatically with documented precedence, or return requested fields. Verify no discarded compute for text-only responses.

<a id="r23"></a>

### 023 · Clarify ownership of whole-range subarrays

Bindings · [ffi.txt](ffi.txt) · [ts/index.ts#L742](../../ts/index.ts#L742) · [README.md#L239](../../README.md#L239) · [Earlier review 112](../../docs/round4.md)

Passing subarray(0, length) with transfer enabled detached the original typed array. The documentation says subarrays are copied, but the runtime only checks byte coverage.

**Change and acceptance test** — Document whole-buffer aliasing and require exclusive ownership or use a dedicated transferable-buffer API. Check sibling views before and after the call.

<a id="r24"></a>

### 024 · Honor the documented C read cancellation sentinel

C ABI · [reader.txt](reader.txt) · [include/zig_speech_recognition.h#L142](../../include/zig_speech_recognition.h#L142) · [src/capi.zig#L765](../../src/capi.zig#L765) · [src/capi.zig#L809](../../src/capi.zig#L809) · [Earlier review 69](../../docs/round4.md)

Returning UINT32_MAX from the C reader produced ReadFailed (status 2). The header specifies cancellation (status 7). The implementation treats it as a count above capacity.

**Change and acceptance test** — Check the sentinel before the capacity guard. Test it against an oversized count and a false segment callback in C.

<a id="r25"></a>

### 025 · Preserve channel roles on tagged FLAC

Audio · [mix.txt](mix.txt) · [src/audio/ingest.zig#L260](../../src/audio/ingest.zig#L260) · [src/audio/ingest.zig#L271](../../src/audio/ingest.zig#L271) · [src/audio/ingest.zig#L551](../../src/audio/ingest.zig#L551) · [Earlier review 19, 51](../../docs/round4.md)

Adding ten bytes of ID3 to 5.1 FLAC raised LFE-only RMS from 0 to 0.027208 and cut center RMS from 0.065299 to 0.027208. Files, pipes and bytes all changed.

**Change and acceptance test** — Select the mixing matrix after tag removal or get the layout from the decoder. Assert identical samples with and without tags for each isolated channel.

<a id="r26"></a>

### 026 · Bound redundant work at very short steps

Streaming · [more.txt](more.txt) · [src/main.zig#L723](../../src/main.zig#L723) · [src/decode/stream.zig#L196](../../src/decode/stream.zig#L196) · [Earlier review 74](../../docs/round4.md)

A 4.97 s clip at a 50 ms step took 29.99 s with 20 edits, versus 451 ms and zero edits at 1,000 ms. The CLI accepts steps down to 1 ms. Timing is a single run.

**Change and acceptance test** — Measure decode work per audio second at 1, 50, 200 and 1,000 ms. Provide a tested lower limit or incremental scheduling with a work budget.

<a id="r27"></a>

### 027 · Bind resume to the actual training audio

Training · [resume.txt](resume.txt) · [src/main.zig#L977](../../src/main.zig#L977) · [src/train/Trainer.zig#L474](../../src/train/Trainer.zig#L474) · [Earlier review 85](../../docs/round4.md)

Replacing the WAV with silence at the same path after epoch one still completed epochs two through four. Reported token loss changed from 7.6937 to 5.5348.

**Change and acceptance test** — Record content identity for audio and in-memory features including active lengths. Reject changed samples before applying any checkpoint arrays.

<a id="r28"></a>

### 028 · Check base weights on resume

Training · [resume.txt](resume.txt) · [src/main.zig#L977](../../src/main.zig#L977) · [src/train/Trainer.zig#L474](../../src/train/Trainer.zig#L474) · [Earlier review 85](../../docs/round4.md)

Replacing the Q8 base with Q5 at the same pathname passed resume checks and finished with token loss 8.0807. The token IDs and model shape matched.

**Change and acceptance test** — Persist model identity and representation as checkpoint metadata. Test changed weights with identical dimensions and an unchanged model relocated to a new directory.

<a id="r29"></a>

### 029 · Recover the final adapter after an interrupted export

Training · [resume.txt](resume.txt) · [src/train/Trainer.zig#L479](../../src/train/Trainer.zig#L479) · [src/train/Trainer.zig#L627](../../src/train/Trainer.zig#L627) · [src/main.zig#L988](../../src/main.zig#L988) · [Earlier review 85](../../docs/round4.md)

The last checkpoint precedes adapter publication. Resuming a complete one-epoch state returned InvalidEpoch, leaving no export path after a failed final write.

**Change and acceptance test** — Support export from a completed compatible state with no optimizer step. Interrupt between final checkpoint and export and compare the recovered adapter.

<a id="r30"></a>

### 030 · Make checkpoint rejection leave the model unchanged

Training · Source review · [src/train/Trainer.zig#L396](../../src/train/Trainer.zig#L396) · [src/train/Trainer.zig#L477](../../src/train/Trainer.zig#L477) · [src/train/Trainer.zig#L479](../../src/train/Trainer.zig#L479) · [Earlier review 85](../../docs/round4.md)

Restore writes into live LoRA arrays as it parses. A late nonfinite value or invalid epoch can return an error after replacing earlier values.

**Change and acceptance test** — Validate metadata, epoch and all floats first. Seed an existing adapter and compare all bytes after failures at the last float and epoch bound.

<a id="r31"></a>

### 031 · Preserve metric selection for regional language tags

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L31](../../src/eval.zig#L31) · [src/eval.zig#L41](../../src/eval.zig#L41) · [Earlier review 87](../../docs/round4.md)

zh-Hans selected und and WER for a one-character substitution. en-US lost the one-to-1 mapping and pt-BR lost decimal handling.

**Change and acceptance test** — Parse supported language subtags before selecting policy. Check language, primary metric and exact match on all three cases and reject malformed tags.

<a id="r32"></a>

### 032 · Score references in their declared language

Evaluation · [corpus.txt](corpus.txt) · [src/main.zig#L1058](../../src/main.zig#L1058) · [src/main.zig#L1064](../../src/main.zig#L1064) · [scripts/corpus.ts#L21](../../scripts/corpus.ts#L21) · [Earlier review 21, 89](../../docs/round4.md)

The three-column manifest accepted by the corpus script fails CLI evaluation. With two columns and automatic language, the prediction controls normalization of its own reference.

**Change and acceptance test** — Accept a reference language per row and record predicted language separately. Deliberately misclassify a Chinese clip and require the reference to keep CER.

<a id="r33"></a>

### 033 · Detect a changed benchmark even when totals match

Evaluation · [corpus.txt](corpus.txt) · [scripts/corpus.ts#L51](../../scripts/corpus.ts#L51) · [scripts/corpus.ts#L54](../../scripts/corpus.ts#L54) · [Earlier review 106](../../docs/round4.md)

Changing the file and replacing Hello with World passed the baseline check with no regressions. Lengths alone were enough to establish coverage.

**Change and acceptance test** — Record stable item identities, labels, audio revision and scoring configuration. Detect a one-word replacement even with unchanged aggregate counts.

<a id="r34"></a>

### 034 · Prevent blank subtitle lines from ending a cue early

Captions · [text.txt](text.txt) · [src/export/formats.zig#L587](../../src/export/formats.zig#L587) · [src/export/formats.zig#L630](../../src/export/formats.zig#L630)

A double newline in the last segment put 88 and the following text outside cue four. The VTT path already removes empty lines.

**Change and acceptance test** — Normalize CRLF and blank lines inside SRT payloads before wrapping. Reparse the file and verify four cues with complete text.

<a id="r35"></a>

### 035 · Renumber only genuine SRT cue IDs

Viewer · [viewer.txt](viewer.txt) · [src/export/formats.zig#L215](../../src/export/formats.zig#L215) · [Earlier review 116](../../docs/round4.md)

Running the generated download handler on four segments changed a spoken 88 before a clock-like line into 5. The replacement pattern matches transcript text.

**Change and acceptance test** — Store cue metadata separately and assign numbers during serialization. Test filtered downloads with numeric lines followed by time-like text.

<a id="r36"></a>

### 036 · End a Markdown speaker section when labels become unknown

Exports · [text.txt](text.txt) · [src/export/formats.zig#L324](../../src/export/formats.zig#L324) · [src/export/formats.zig#L327](../../src/export/formats.zig#L327)

Two unlabeled segments appear under SPEAKER_102. The exporter changes headings only when the next segment has an explicit speaker.

**Change and acceptance test** — Emit an unknown section when appropriate and reset the previous speaker. Test A, unknown, A and a transcript with no speaker metadata.

## P2 · Medium

<a id="r37"></a>

### 037 · Handle quoted email local parts

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L69](../../src/decode/redact.zig#L69) · [src/decode/redact.zig#L183](../../src/decode/redact.zig#L183) · [Earlier review 31](../../docs/round4.md)

A quoted address containing a space was left intact. The backwards scan stops at the closing quote.

**Change and acceptance test** — Support quoted strings and escaped quotes or withhold the ambiguous token. Split a quoted address across calls.

<a id="r38"></a>

### 038 · Reduce false positives for spoken email

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L69](../../src/decode/redact.zig#L69) · [Earlier review 30](../../docs/round4.md)

“Visit us at example.org” lost both “us” and the domain to an email marker even with no explicit email cue.

**Change and acceptance test** — Provide a strict spoken-address policy or require positive context for ambiguous pronouns. Keep personal addresses in the positive set.

<a id="r39"></a>

### 039 · Treat international trunk prefixes as one number

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L70](../../src/decode/redact.zig#L70) · [Earlier review 29](../../docs/round4.md)

The phone matcher left +44 (0) and (+1) outside their markers.

**Change and acceptance test** — Recognize country and optional trunk groups together. Ensure extension handling still stops before the next phone number.

<a id="r40"></a>

### 040 · Account for dotted national identifiers

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L71](../../src/decode/redact.zig#L71) · [Earlier review 32](../../docs/round4.md)

123.45.6789 stayed visible under all categories. The SSN pattern only accepts a space or hyphen between groups.

**Change and acceptance test** — Support consistent dot punctuation with negative controls for versions and unrelated number sequences.

<a id="r41"></a>

### 041 · Disambiguate adjacent numbers before choosing a category

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L72](../../src/decode/redact.zig#L72) · [src/decode/redact.zig#L195](../../src/decode/redact.zig#L195) · [Earlier review 28, 32](../../docs/round4.md)

Two spaced SSNs and two adjacent phone numbers were each reported as one card. Overlap resolution prefers the longest span.

**Change and acceptance test** — Prefer clear grouped identifiers and keep conservative masking when ambiguous. Check marker types, word times and category order.

<a id="r42"></a>

### 042 · Cover spoken schemes and bare web addresses

Privacy · [text.txt](text.txt) · [src/decode/redact.zig#L74](../../src/decode/redact.zig#L74) · [Earlier review 34](../../docs/round4.md)

www.example.com/privacy and a spaced HTTPS scheme remained visible under all categories.

**Change and acceptance test** — Add a documented web-address mode. Test punctuation, broken separators and false positives from ordinary words.

<a id="r43"></a>

### 043 · Make full-context retries observable

Recognition · Source review · [src/decode/Transcriber.zig#L392](../../src/decode/Transcriber.zig#L392) · [src/decode/Transcriber.zig#L406](../../src/decode/Transcriber.zig#L406) · [src/decode/Transcriber.zig#L416](../../src/decode/Transcriber.zig#L416) · [Earlier review 6](../../docs/round4.md)

The second pass resets prompts, beam, temperature and sampling. retry_ms only counts decoder-internal retries and misses re-encoding and the fresh greedy pass.

**Change and acceptance test** — Record retry cause, actual search settings and incremental encoder and decoder time. Check totals on a forced retry.

<a id="r44"></a>

### 044 · Keep an initial prompt until text is accepted

Recognition · Source review · [src/decode/Transcriber.zig#L457](../../src/decode/Transcriber.zig#L457) · [src/decode/Transcriber.zig#L475](../../src/decode/Transcriber.zig#L475)

first_decode is cleared before checking for blank text. With conditioning disabled an empty first decode can spend the user prompt before speech arrives.

**Change and acceptance test** — Advance the prompt state on the first accepted segment. Compare silence followed by a prompted proper noun with a trimmed control.

<a id="r45"></a>

### 045 · Lock language on endpoint-only confirmations too

Streaming · Source review · [src/decode/stream.zig#L317](../../src/decode/stream.zig#L317) · [src/decode/stream.zig#L539](../../src/decode/stream.zig#L539) · [Earlier review 75](../../docs/round4.md)

The lock is assigned during observe-based agreement. commitTail can publish an entire first utterance without setting it. Split recovery returns before the same assignment.

**Change and acceptance test** — Share a confirmed-publication hook. Test a single-step first turn followed by a second language, with and without locking.

<a id="r46"></a>

### 046 · Recheck the final hypothesis on an exact step boundary

Streaming · Source review · [src/decode/stream.zig#L417](../../src/decode/stream.zig#L417) · [src/decode/stream.zig#L505](../../src/decode/stream.zig#L505) · [Earlier review 7](../../docs/round4.md)

Flush runs recovery only if pendingVoice is set. A just-decoded step can clear that flag and leave its failed-quality hypothesis to be appended unchanged.

**Change and acceptance test** — Track whether the last hypothesis still needs final validation. Compare exact-step input against one extra PCM frame and trailing silence.

<a id="r47"></a>

### 047 · Expose audio-time intermediate events on the CLI

Streaming · [more.txt](more.txt) · [src/main.zig#L762](../../src/main.zig#L762) · [src/main.zig#L769](../../src/main.zig#L769) · [src/decode/stream.zig#L196](../../src/decode/stream.zig#L196) · [Earlier review 74](../../docs/round4.md)

The CLI reads up to 4096 mono frames and returns one revision per read. A 50 ms step can generate several hypotheses before stdout sees one. At 50 ms the first five reported cursors were 256, 512, 768, 1024 and 1280 ms.

**Change and acceptance test** — Connect the per-step receiver to converted PCM. Compare event cursors from a pipe and a file using the same samples.

<a id="r48"></a>

### 048 · Keep a control set where full context loses

Recognition · [quality.txt](quality.txt) · [src/decode/Transcriber.zig#L420](../../src/decode/Transcriber.zig#L420) · [Earlier review 6](../../docs/round4.md)

Full context made five edits on Karen0 against two with dynamic context. On Karen6 the full pass had zero edits against one with dynamic context.

**Change and acceptance test** — Measure per-clip wins, ties and losses and compare both passes against the reference. Use a held-out trigger set and report added latency.

<a id="r49"></a>

### 049 · Handle more than one gain boundary per region

Recognition · [extra.txt](extra.txt) · [src/decode/Transcriber.zig#L298](../../src/decode/Transcriber.zig#L298) · [src/decode/Transcriber.zig#L1143](../../src/decode/Transcriber.zig#L1143) · [Earlier review 11](../../docs/round4.md)

Whisper looks for one gain change before decoding a region. The remaining suffix goes straight into decodeRegion. In the mixed-voice fixture Q8 retained the quiet sentence but added four edits at 1% and 3% gain. The cause still needs isolation.

**Change and acceptance test** — Use an iterative cut list with progress checks. Sweep three different levels and short interjections within one region.

<a id="r50"></a>

### 050 · Make step callback failure semantics explicit

Streaming · Source review · [src/decode/stream.zig#L196](../../src/decode/stream.zig#L196) · [src/decode/stream.zig#L210](../../src/decode/stream.zig#L210) · [Earlier review 74](../../docs/round4.md)

pushPcmEvents mutates session state before calling the receiver. If it throws halfway through, the caller gets no consumed frame count and the session is still usable.

**Change and acceptance test** — Return progress or require reset on receiver failure. Fail the second callback and check that retry cannot duplicate the first step.

<a id="r51"></a>

### 051 · Keep accepted recovery text in future context

Streaming · Source review · [src/decode/stream.zig#L494](../../src/decode/stream.zig#L494) · [src/decode/stream.zig#L539](../../src/decode/stream.zig#L539) · [Earlier review 7](../../docs/round4.md)

The split retry joins strings, clears both token histories and returns. It can commit a good result without preserving a prompt for the next turn.

**Change and acceptance test** — Reconstruct accepted token history after recovery. Compare a continuing proper name across clean and recovered windows.

<a id="r52"></a>

### 052 · Make every advertised model retrievable

HTTP · [api.txt](api.txt) · [src/server.zig#L397](../../src/server.zig#L397) · [src/server.zig#L815](../../src/server.zig#L815) · [Earlier review 38](../../docs/round4.md)

A model named Lab Voice appeared in the listing and worked as a query value. Its encoded GET path returned 404.

**Change and acceptance test** — Decode the model path component once before comparison. Round-trip spaces, Unicode and literal plus signs.

<a id="r53"></a>

### 053 · Flag unknown query and form fields

HTTP · [api.txt](api.txt) · [src/server.zig#L495](../../src/server.zig#L495) · [src/server.zig#L925](../../src/server.zig#L925) · [Earlier review 40](../../docs/round4.md)

A timestamp field without brackets and no_speech_threshold=banana both were accepted without a diagnostic. Clients cannot distinguish ignored controls from supported ones.

**Change and acceptance test** — Validate recognized names per endpoint and return an actionable unsupported-field response. Keep an explicit extension policy.

<a id="r54"></a>

### 054 · Resolve inverse VAD flags together

HTTP · [api.txt](api.txt) · [src/server.zig#L867](../../src/server.zig#L867) · [src/server.zig#L875](../../src/server.zig#L875) · [Earlier review 39](../../docs/round4.md)

no_vad=true and vad_filter=true are both accepted. The negative flag silently wins.

**Change and acceptance test** — Convert both to a single use_vad boolean, reject disagreements and test the four value pairs.

<a id="r55"></a>

### 055 · Compare duplicate options after type conversion

HTTP · [api.txt](api.txt) · [src/server.zig#L503](../../src/server.zig#L503) · [src/server.zig#L525](../../src/server.zig#L525) · [Earlier review 39](../../docs/round4.md)

no_vad=1 and no_vad=true cause ConflictingOptions despite representing the same boolean.

**Change and acceptance test** — Parse booleans and numbers before duplicate comparison. Continue rejecting genuinely different settings.

<a id="r56"></a>

### 056 · Give detection its own option schema

HTTP · [api.txt](api.txt) · [src/server.zig#L963](../../src/server.zig#L963) · [src/server.zig#L827](../../src/server.zig#L827) · [Earlier review 42](../../docs/round4.md)

Detection accepts response_format=srt, word_timestamps=true and language=nonsense but returns language JSON. It rejects malformed values for some other unused fields.

**Change and acceptance test** — Limit detection to supported audio and response controls. Exercise unsupported fields on raw and multipart requests.

<a id="r57"></a>

### 057 · Specify media-type mismatch handling

HTTP · [api.txt](api.txt) · [src/server.zig#L799](../../src/server.zig#L799) · [src/server.zig#L821](../../src/server.zig#L821) · [Earlier review 41](../../docs/round4.md)

Audio declared audio/mpeg but containing a WAV was decoded as WAV. The explicit type currently controls admission more than decoding.

**Change and acceptance test** — Document permissive sniffing or check declared container consistency. Keep octet-stream as the explicit auto-detection route.

<a id="r58"></a>

### 058 · Support raw PCM inside multipart explicitly

HTTP · [api.txt](api.txt) · [src/server.zig#L817](../../src/server.zig#L817) · [src/server.zig#L821](../../src/server.zig#L821) · [Earlier review 15](../../docs/round4.md)

A raw PCM file part with sample_rate was rejected. PCM mode currently depends on the outer request type.

**Change and acceptance test** — Read the file part media parameters for audio/pcm and L16 or return a clear direct-upload diagnostic. Test stereo and non-default rates.

<a id="r59"></a>

### 059 · Avoid treating every chunked upload as a stalled client

HTTP · Source review · [src/server.zig#L129](../../src/server.zig#L129) · [src/server.zig#L460](../../src/server.zig#L460) · [Earlier review 17](../../docs/round4.md)

Admission classifies all chunked requests and incomplete prefixes together. Six large active uploads can therefore reject a ready seventh sender even when no inference permit is in use.

**Change and acceptance test** — Measure recent read progress separately from body completeness. Load-test slow, fast and already-buffered clients together.

<a id="r60"></a>

### 060 · Expose compute queue latency separately from dispatch

HTTP · Source review · [src/server.zig#L141](../../src/server.zig#L141) · [src/server.zig#L307](../../src/server.zig#L307) · [src/server.zig#L739](../../src/server.zig#L739) · [Earlier review 118](../../docs/round4.md)

Wait-time buckets stop when a worker takes the request. Transcript queue_ms also adds permit waits, including reacquisition after output. The two measures represent different waits.

**Change and acceptance test** — Use two named distributions, one per request dispatch and one per compute admission. Confirm counts and sums with four concurrent long jobs.

<a id="r61"></a>

### 061 · Preserve body-reader errors while draining

HTTP · Source review · [src/server.zig#L761](../../src/server.zig#L761) · [src/server.zig#L767](../../src/server.zig#L767) · [src/server.zig#L738](../../src/server.zig#L738) · [Earlier review 13](../../docs/round4.md)

finishUpload turns every discardRemaining failure into TruncatedUpload. The detection path lacks the upload-too-large override that transcription applies.

**Change and acceptance test** — Distinguish size, interruption, deadline and truncation while draining a short decoded prefix. Compare both endpoints.

<a id="r62"></a>

### 062 · Separate recognition success from HTTP delivery success

HTTP · Source review · [src/server.zig#L1010](../../src/server.zig#L1010) · [src/server.zig#L1037](../../src/server.zig#L1037) · [Earlier review 47](../../docs/round4.md)

The transcription counter advances before response serialization, and regular response body write failures are discarded. Only SSE tracks delivery separately.

**Change and acceptance test** — Record successful, failed and interrupted regular delivery independently. Simulate a failed serializer and writer.

<a id="r63"></a>

### 063 · Avoid counting output backpressure as recognition work

HTTP · Source review · [src/server.zig#L554](../../src/server.zig#L554) · [src/server.zig#L591](../../src/server.zig#L591) · [Earlier review 17](../../docs/round4.md)

The callback releases the permit for the socket write but waits for a new one before returning. That wait contributes to publication time and queue_ms.

**Change and acceptance test** — Track socket time and reacquisition independently. Test slow readers and verify stage totals reconcile with wall time.

<a id="r64"></a>

### 064 · Validate requests before detaching data

Bindings · [ffi.txt](ffi.txt) · [ts/index.ts#L743](../../ts/index.ts#L743) · [ts/worker.ts#L16](../../ts/worker.ts#L16) · [Earlier review 112](../../docs/round4.md)

A transcribePcm request with threads=0 detached the input and then raised RangeError in the worker. The caller lost the samples needed to correct and retry.

**Change and acceptance test** — Run cheap option, format and stream-state checks before postMessage. A rejected request should leave the caller buffer intact.

<a id="r65"></a>

### 065 · Handle empty typed arrays before FFI

Bindings · [ffi.txt](ffi.txt) · [ts/index.ts#L554](../../ts/index.ts#L554) · [ts/index.ts#L652](../../ts/index.ts#L652)

Zero-length PCM pushes, encoded buffers, offline PCM and an empty path throw bun:ffi pointer conversion details. No native status reaches the caller.

**Change and acceptance test** — Define no-op semantics for empty stream chunks and stable argument errors for empty inputs. Test direct and worker paths.

<a id="r66"></a>

### 066 · Expose the effective inference thread limit

Bindings · [ffi.txt](ffi.txt) · [ts/index.ts#L354](../../ts/index.ts#L354) · [src/capi.zig#L434](../../src/capi.zig#L434) · [src/tensor/thread_pool.zig#L175](../../src/tensor/thread_pool.zig#L175) · [Earlier review 108](../../docs/round4.md)

Bun accepted 999 threads for both transcription and streaming. Kernels clamp internally while the CLI rejects excess threads.

**Change and acceptance test** — Publish a native capability limit. Validate or return the effective count and test boundary parity.

<a id="r67"></a>

### 067 · Apply a common speaker-count limit

Bindings · [ffi.txt](ffi.txt) · [src/capi.zig#L429](../../src/capi.zig#L429) · [ts/index.ts#L350](../../ts/index.ts#L350) · [src/main.zig#L356](../../src/main.zig#L356)

A Bun call with 1,025 speakers succeeded while the CLI and HTTP cap the setting at 1,024.

**Change and acceptance test** — Validate speaker counts at the common transcription boundary and report an infeasible count for tiny clips.

<a id="r68"></a>

### 068 · Align caption option bounds across clients

Bindings · [ffi.txt](ffi.txt) · [ts/index.ts#L345](../../ts/index.ts#L345) · [src/capi.zig#L739](../../src/capi.zig#L739) · [src/server.zig#L909](../../src/server.zig#L909) · [Earlier review 68](../../docs/round4.md)

Bun accepted width 4,097 and cue limit 5,000. A zero width maps to 42 in C, is accepted by the CLI and is rejected by HTTP.

**Change and acceptance test** — Define a shared zero and maximum policy. Compare rendered line widths and error classes across interfaces.

<a id="r69"></a>

### 069 · Reject unsupported export formats before inference

Bindings · [ffi.txt](ffi.txt) · [ts/index.ts#L394](../../ts/index.ts#L394) · [src/capi.zig#L676](../../src/capi.zig#L676)

An invalid Bun format reaches zsr_result_format_v1 only after a full transcription. It also requests a more expensive both-mode result.

**Change and acceptance test** — Validate case and aliases against the native format table before loading audio. Use a counting reader to verify zero reads on invalid format.

<a id="r70"></a>

### 070 · Classify empty reader EOF as invalid media

C ABI · [ffi.txt](ffi.txt) · [src/capi.zig#L166](../../src/capi.zig#L166) · [src/capi.zig#L809](../../src/capi.zig#L809) · [Earlier review 52](../../docs/round4.md)

A zero-byte read at the start with trackId=1 returned status 2, EndOfStream. An ordinary empty recording should not be reported as a transport fault.

**Change and acceptance test** — Map initial EOF and incomplete headers consistently across bytes, files and callbacks. Keep distinct read errors.

<a id="r71"></a>

### 071 · Preserve delivered counts when reformatting native summaries

C ABI · [reader.txt](reader.txt) · [src/capi.zig#L726](../../src/capi.zig#L726) · [src/capi.zig#L918](../../src/capi.zig#L918) · [src/export/formats.zig#L394](../../src/export/formats.zig#L394) · [Earlier review 70](../../docs/round4.md)

All three result modes delivered four callbacks and returned four from the accessor. Reformatting native-only results as verbose JSON reported zero segments. Both other modes reported four.

**Change and acceptance test** — Populate segment_count from owned.delivered. Compare native-only verbose reformatting with the accessor and original JSON result.

<a id="r72"></a>

### 072 · Name structured speech exceptions accurately

Bindings · Source review · [ts/index.ts#L105](../../ts/index.ts#L105) · [ts/index.ts#L701](../../ts/index.ts#L701) · [Earlier review 111](../../docs/round4.md)

SpeechError extends Error without setting name. Worker serialization forwards the generic name even with a numeric speech status.

**Change and acceptance test** — Set name to SpeechError and test class identity, name, status and stack on both paths.

<a id="r73"></a>

### 073 · Expose detection and adapter management in workers

Bindings · Source review · [ts/index.ts#L749](../../ts/index.ts#L749) · [ts/worker.ts#L9](../../ts/worker.ts#L9)

SpeechWorker can transcribe and stream but has no operation for language detection, model inspection or attaching an adapter after load.

**Change and acceptance test** — Add serialized operations respecting the same single-pending-work contract. Verify disposal and failure during each operation.

<a id="r74"></a>

### 074 · Avoid building both native and JSON results for verbose JSON requests

C ABI · Source review · [src/capi.zig#L467](../../src/capi.zig#L467) · [src/capi.zig#L685](../../src/capi.zig#L685) · [ts/index.ts#L341](../../ts/index.ts#L341)

The binding requests both representations for every formatted output. A verbose_json request then duplicates the already-produced JSON and builds the same transcript twice in memory.

**Change and acceptance test** — Reuse the original JSON string when possible. Compare bytes and peak allocation for a long word-aligned transcript.

<a id="r75"></a>

### 075 · Reject track IDs on single-stream formats

Audio · [more.txt](more.txt) · [src/audio/ingest.zig#L261](../../src/audio/ingest.zig#L261) · [src/audio/ingest.zig#L445](../../src/audio/ingest.zig#L445) · [src/main.zig#L1606](../../src/main.zig#L1606) · [Earlier review 64](../../docs/round4.md)

A nonexistent track 999 still transcribed FLAC, MP3, ADTS AAC and Ogg Opus. WAV and AIFF explicitly reject track selection.

**Change and acceptance test** — Validate explicit track IDs once the container is known. Require TrackNotFound on unsupported formats and retain selection tests on MP4 and WebM.

<a id="r76"></a>

### 076 · Explain text changes when enabling speaker labels

Recognition · [extra.txt](extra.txt) · [src/decode/Transcriber.zig#L215](../../src/decode/Transcriber.zig#L215) · [src/decode/Transcriber.zig#L220](../../src/decode/Transcriber.zig#L220) · [src/main.zig#L356](../../src/main.zig#L356) · [Earlier review 79](../../docs/round4.md)

In the two-voice pair, default and word timing each made two edits. Diarization, forced speaker counts and disabling VAD produced zero. A metadata request can change the recognized text.

**Change and acceptance test** — Record region cuts and decoder inputs for the pair. Isolate the preprocessor change and test text invariance when only label generation changes.

<a id="r77"></a>

### 077 · Accept the explicit stdin marker for streaming

CLI · [cli.txt](cli.txt) · [src/main.zig#L754](../../src/main.zig#L754) · [src/main.zig#L758](../../src/main.zig#L758)

With PCM on stdin, stream - returned FileNotFound because the dash was opened as a file.

**Change and acceptance test** — Share stdin resolution with transcribe. Compare omitted path, dash and a PCM file, including cleanup of borrowed handles.

<a id="r78"></a>

### 078 · Make the batch CPU budget predictable

CLI · Source review · [src/main.zig#L393](../../src/main.zig#L393) · [src/main.zig#L395](../../src/main.zig#L395) · [Earlier review 108](../../docs/round4.md)

Workers receive at least one thread each. With 16 inputs, 16 jobs and one requested thread the calculation permits 16 simultaneous single-thread inferences.

**Change and acceptance test** — Define whether threads is global or per job and report the effective split. Exercise jobs greater than threads and non-divisible totals.

<a id="r79"></a>

### 079 · Flag overlap between training and validation

Training · [cli.txt](cli.txt) · [src/main.zig#L902](../../src/main.zig#L902) · [src/main.zig#L924](../../src/main.zig#L924) · [src/main.zig#L940](../../src/main.zig#L940) · [Earlier review 86](../../docs/round4.md)

The same manifest in both roles produced an ordinary saved-adapter validation loss. Duplicate recordings across differently named manifests would be equally hard to notice.

**Change and acceptance test** — Report overlap by audio identity, with an explicit opt-in for in-sample evaluation. Test identical files, aliases and disjoint sets.

<a id="r80"></a>

### 080 · Make adapter format unambiguous

Training · [cli.txt](cli.txt) · [src/main.zig#L988](../../src/main.zig#L988) · [src/main.zig#L993](../../src/main.zig#L993) · [Earlier review 102](../../docs/round4.md)

Training accepted adapter.gguf and wrote Safetensors. Model verification then failed with MissingVocabulary, which gives little indication of what happened.

**Change and acceptance test** — Warn on incompatible container extensions and identify the produced format in output. Test adapter attachment separately from base-model validation.

<a id="r81"></a>

### 081 · Eliminate backward-pass allocations from validation

Training · Source review · [src/train/Trainer.zig#L455](../../src/train/Trainer.zig#L455) · [src/train/Trainer.zig#L465](../../src/train/Trainer.zig#L465) · [src/train/Trainer.zig#L593](../../src/train/Trainer.zig#L593) · [Earlier review 86](../../docs/round4.md)

The evaluation-only path materializes two F32 MLP matrices and initializes both Adam states before reaching its no-update branch.

**Change and acceptance test** — Factor out forward loss evaluation. Compare token loss and allocation high-water marks on the same saved adapter.

<a id="r82"></a>

### 082 · Release training resources before reloading the saved adapter

Training · Source review · [src/main.zig#L895](../../src/main.zig#L895) · [src/main.zig#L995](../../src/main.zig#L995) · [Earlier review 86](../../docs/round4.md)

Validation loads a second model while the training model, serialization blob and training cache remain alive.

**Change and acceptance test** — Scope the training stage separately. Measure peak resident memory with validation enabled and retain the saved-file reload check.

<a id="r83"></a>

### 083 · Avoid an extra decode of every uncached training clip

Training · Source review · [src/main.zig#L957](../../src/main.zig#L957) · [src/main.zig#L963](../../src/main.zig#L963) · [src/train/Trainer.zig#L554](../../src/train/Trainer.zig#L554) · [Earlier review 83](../../docs/round4.md)

After the 64 MiB feature budget is exhausted, preflight still decodes full audio and discards it before the first training read.

**Change and acceptance test** — Reuse validated features via bounded spill or combine validation and the first read. Count decoder calls with a corpus larger than the cache.

<a id="r84"></a>

### 084 · Connect explicit preset downloads to offline use

Models · Source review · [src/main.zig#L1347](../../src/main.zig#L1347) · [src/model/hub.zig#L291](../../src/model/hub.zig#L291) · [src/model/hub.zig#L313](../../src/model/hub.zig#L313)

models get defaults to .zsr-models while loading by alias looks in the environment cache. A successful fetch can be followed by another download attempt.

**Change and acceptance test** — Offer a cache-install mode and print a working offline invocation. Test get then transcribe by alias with networking disabled.

<a id="r85"></a>

### 085 · Give a targeted repair path for a broken cached preset

Models · Source review · [src/model/hub.zig#L296](../../src/model/hub.zig#L296) · [src/model/hub.zig#L304](../../src/model/hub.zig#L304)

An existing cache hit returns the loader error directly. The caller cannot tell which resolved file to replace from an alias alone.

**Change and acceptance test** — Include the resolved path and a repair command that preserves unrelated presets. Test an incomplete cached copy without requiring network access.

<a id="r86"></a>

### 086 · Make cache cleanup failures observable

Models · Source review · [src/main.zig#L1243](../../src/main.zig#L1243) · [src/main.zig#L1246](../../src/main.zig#L1246) · [src/main.zig#L1255](../../src/main.zig#L1255) · [Earlier review 103](../../docs/round4.md)

Lock, stat and delete failures all silently continue. Zero removals can mean a clean cache, a busy download or a permissions problem.

**Change and acceptance test** — Count busy and failed entries separately, expose failures in JSON and exercise a held lock and a non-writable directory.

<a id="r87"></a>

### 087 · Validate the whole numeric literal before removing separators

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L86](../../src/eval.zig#L86) · [src/eval.zig#L92](../../src/eval.zig#L92) · [Earlier review 22](../../docs/round4.md)

The scorer marked 1.25,000 equal to 1.25000 and 1.2.3 equal to 1 2.3. A local three-digit check can absorb the wrong group.

**Change and acceptance test** — Parse a complete number with one decimal and valid integer groups. Keep malformed versions distinguishable and preserve valid grouped integers.

<a id="r88"></a>

### 088 · Handle space grouping in French numbers

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L56](../../src/eval.zig#L56) · [src/eval.zig#L116](../../src/eval.zig#L116) · [Earlier review 22](../../docs/round4.md)

French 1 500,25 and 1500,25 differed by a word edit. The narrow no-break space is processed like a word boundary.

**Change and acceptance test** — Handle valid three-digit groups with French spacing before punctuation cleanup. Include ordinary phrases with numbers on either side.

<a id="r89"></a>

### 089 · Compare decimal digits across writing systems

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L84](../../src/eval.zig#L84) · [src/eval.zig#L116](../../src/eval.zig#L116)

Equivalent digits in Arabic, Devanagari and fullwidth forms all scored as substitutions against ASCII.

**Change and acceptance test** — Offer Unicode decimal-digit folding for numeric comparisons. Test multiple scripts, leading zeros and non-decimal symbols.

<a id="r90"></a>

### 090 · Use Turkish case rules for dotted and dotless I

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L59](../../src/eval.zig#L59)

With tr selected, both I versus ı and İ versus i received WER 1.

**Change and acceptance test** — Apply language-specific folding before generic case normalization. Test both equivalent pairs and retain the distinction between i and ı.

<a id="r91"></a>

### 091 · Make whitespace treatment explicit for character scoring

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L41](../../src/eval.zig#L41) · [src/eval.zig#L564](../../src/eval.zig#L564) · [Earlier review 89](../../docs/round4.md)

The only difference between 北京 北京 and 北京北京 yielded CER 0.2. Japanese 今日 は versus 今日は likewise incurred an edit.

**Change and acceptance test** — Offer a documented space-insensitive CER policy for unsegmented writing. Version baselines and test whitespace-only edits and real character changes.

<a id="r92"></a>

### 092 · Keep spoken arithmetic distinct from unrelated digits

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L98](../../src/eval.zig#L98) · [src/eval.zig#L116](../../src/eval.zig#L116)

2+2 and 2 2 scored as an exact match. The plus sign survives only as a unary sign.

**Change and acceptance test** — Recognize infix operators in numeric contexts. Test two plus two, two two, signed literals and hyphenated words.

<a id="r93"></a>

### 093 · Score major and minor currency units together

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L138](../../src/eval.zig#L138) · [src/eval.zig#L154](../../src/eval.zig#L154) · [Earlier review 88](../../docs/round4.md)

$1.00 versus one dollar yielded WER 0.5 and $1.50 versus one dollar fifty cents yielded 0.75.

**Change and acceptance test** — Normalize money using exact minor units within a currency. Check zero cents, leading zero cents, singular units and cross-currency mismatches.

<a id="r94"></a>

### 094 · Support mixed written and spoken magnitudes

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L250](../../src/eval.zig#L250) · [src/eval.zig#L321](../../src/eval.zig#L321)

1 billion differed from 1000000000 although ordinary hundred expressions matched.

**Change and acceptance test** — Extend the bounded English number parser to mixed digit and scale phrases. Test million and billion forms, adjacent unrelated numbers and overflow handling.

<a id="r95"></a>

### 095 · Resolve manifest audio paths consistently

Evaluation · [corpus.txt](corpus.txt) · [src/main.zig#L957](../../src/main.zig#L957) · [src/main.zig#L1061](../../src/main.zig#L1061) · [scripts/corpus.ts#L28](../../scripts/corpus.ts#L28) · [Earlier review 106](../../docs/round4.md)

A relative a.wav beside a manifest outside the working directory succeeded in the script and failed in CLI evaluation after removing the language column. Training also uses the raw path.

**Change and acceptance test** — Provide a shared explicit path-base policy with a migration path for existing files. Test all three commands from a different directory.

<a id="r96"></a>

### 096 · Report primary metrics per language for mixed corpora

Evaluation · Source review · [src/main.zig#L1137](../../src/main.zig#L1137) · [src/main.zig#L1147](../../src/main.zig#L1147) · [Earlier review 89](../../docs/round4.md)

CLI summaries pool all words and characters. A long unsegmented utterance may contribute only one reference word and the pooled totals conceal individual language regressions.

**Change and acceptance test** — Include per-language denominators, errors and selected metrics. Check against separate evaluations of each subset.

<a id="r97"></a>

### 097 · Retain per-clip regressions when totals cancel

Evaluation · Source review · [scripts/corpus.ts#L33](../../scripts/corpus.ts#L33) · [scripts/corpus.ts#L60](../../scripts/corpus.ts#L60) · [Earlier review 106](../../docs/round4.md)

Only aggregate counts survive successful examples. A newly broken utterance can be offset by an unrelated win.

**Change and acceptance test** — Persist per-item edits and error status under stable IDs. Report improved and regressed examples separately for an equal-total baseline.

<a id="r98"></a>

### 098 · Check for newly added language groups

Evaluation · Source review · [scripts/corpus.ts#L52](../../scripts/corpus.ts#L52) · [Earlier review 106](../../docs/round4.md)

Baseline comparison walks old keys only. A new language with no baseline can be included without any coverage diagnostic.

**Change and acceptance test** — Compare both key sets and identify unbaselined additions explicitly. Test added and removed languages independently.

<a id="r99"></a>

### 099 · Give measured latency a regression policy

Evaluation · Source review · [scripts/corpus.ts#L45](../../scripts/corpus.ts#L45) · [scripts/corpus.ts#L60](../../scripts/corpus.ts#L60) · [Earlier review 106](../../docs/round4.md)

The script calculates p95 but accepts any slowdown if recognition totals hold. It also omits the runner and binary identity.

**Change and acceptance test** — Record the execution configuration and add an optional repeated-run budget on comparable machines. Simulate a stable slowdown with unchanged edits.

<a id="r100"></a>

### 100 · Exclude simple confirmation extensions from revision counts

Benchmarks · Source review · [bench/main.zig#L240](../../bench/main.zig#L240) · [bench/main.zig#L243](../../bench/main.zig#L243) · [Earlier review 104](../../docs/round4.md)

If a tentative “red fox” becomes confirmed “red fox jumps” with an empty tentative suffix, the comparison retains the old tentative string and counts a revision.

**Change and acceptance test** — Compare the combined visible hypothesis before trimming the accepted prefix. Test extension, partial acceptance, actual replacement and flush.

<a id="r101"></a>

### 101 · Match stage timings to the reported benchmark run

Benchmarks · Source review · [src/main.zig#L1517](../../src/main.zig#L1517) · [src/main.zig#L1519](../../src/main.zig#L1519) · [src/main.zig#L1523](../../src/main.zig#L1523)

RTF uses the fastest iteration, mean includes all iterations and the timings object always comes from the last. A slow last run can distort attribution.

**Change and acceptance test** — Publish timings for the best run and stage averages under explicit keys. Test a three-iteration sequence where the middle one wins.

<a id="r102"></a>

### 102 · Bound startup waits in the contention test

Benchmarks · Source review · [scripts/contention.ts#L14](../../scripts/contention.ts#L14) · [scripts/contention.ts#L38](../../scripts/contention.ts#L38) · [Earlier review 98](../../docs/round4.md)

The request timeout starts only after a help string appears on stderr. A live process that never prints that marker leaves the test pending indefinitely.

**Change and acceptance test** — Race readiness against exit and a deadline, continuously drain diagnostics and always reap the child. Test a silent stub process.

<a id="r103"></a>

### 103 · Exercise shared compute under the highest client load

Benchmarks · Source review · [scripts/contention.ts#L32](../../scripts/contention.ts#L32) · [scripts/contention.ts#L43](../../scripts/contention.ts#L43) · [Earlier review 98](../../docs/round4.md)

With the default four cores and four clients, the set of thread counts becomes just one. The busiest profile never exercises multi-thread inference.

**Change and acceptance test** — Add an explicitly labeled shared-pool contention case. Report effective compute concurrency, queue delay and sample counts for both configurations.

<a id="r104"></a>

### 104 · Make the manual quality job runnable on a clean checkout

Delivery · Source review · [.github/workflows/ci.yml#L133](../../.github/workflows/ci.yml#L133) · [.github/workflows/ci.yml#L147](../../.github/workflows/ci.yml#L147) · [Earlier review 106](../../docs/round4.md)

The job requires a versioned corpus and local model, but only checks out this tree, which contains neither. A missing baseline also turns comparison into measurement alone.

**Change and acceptance test** — Provide a documented fixture provisioning step and explicit measurement versus regression modes. Test a clean runner, missing model and missing baseline.

<a id="r105"></a>

### 105 · Publish the package that passed the platform smoke tests

Delivery · Source review · [.github/workflows/release.yml#L70](../../.github/workflows/release.yml#L70) · [.github/workflows/release.yml#L98](../../.github/workflows/release.yml#L98) · [.github/workflows/release.yml#L186](../../.github/workflows/release.yml#L186) · [Earlier review 121](../../docs/round4.md)

Smoke jobs install the staged archive. Registry publication later invokes a fresh publish from the working directory without checking archive equivalence.

**Change and acceptance test** — Promote the staged archive directly or compare the packed file contents and modes before release. Change one staged file in a dry run to test the check.

<a id="r106"></a>

### 106 · Check packaged binary identity and permissions

Delivery · Source review · [scripts/check-pin.ts#L48](../../scripts/check-pin.ts#L48) · [Earlier review 121](../../docs/round4.md)

The artifact check only tests whether each name exists. An empty file or swapped target satisfies it until a later smoke job.

**Change and acceptance test** — Validate executable mode where applicable, nonempty contents and target architecture in the staged archive. Test swapped ARM and x86 files.

<a id="r107"></a>

### 107 · Measure loss of labels at the end of a turn

Speakers · [extra.txt](extra.txt) · [src/decode/Transcriber.zig#L677](../../src/decode/Transcriber.zig#L677) · [src/decode/Transcriber.zig#L692](../../src/decode/Transcriber.zig#L692) · [Earlier review 79](../../docs/round4.md)

Automatic diarization kept “Friday morning” with the first voice. Specifying two speakers split “morning.” into its own unassigned segment before 1.2 s of silence.

**Change and acceptance test** — Measure unknown-word rate near turn boundaries. Evaluate adaptive context for the last word while keeping ambiguous overlaps unassigned.

<a id="r108"></a>

### 108 · Reset display width at explicit line breaks

Captions · [text.txt](text.txt) · [src/export/formats.zig#L537](../../src/export/formats.zig#L537) · [src/export/formats.zig#L545](../../src/export/formats.zig#L545) · [Earlier review 115](../../docs/round4.md)

With width 14 the timestamp literal 00:03:04,555 was split after the seconds even though it fits on its own line. The wrapper treats newlines inside a word as additional columns.

**Change and acceptance test** — Wrap logical lines independently. Cover CRLF, tabs, wide characters and text that starts a new line near the width limit.

<a id="r109"></a>

### 109 · Bound accumulated ASS timing drift

Captions · [text.txt](text.txt) · [src/export/formats.zig#L820](../../src/export/formats.zig#L820) · [src/export/formats.zig#L821](../../src/export/formats.zig#L821) · [Earlier review 92](../../docs/round4.md)

Two adjacent 3 and 4 ms segments pushed a later 1.660 s start to 1.670 s. Applying a minimum duration independently can push a dense sequence past the recording.

**Change and acceptance test** — Coalesce intervals that cannot fit at centisecond precision or jointly quantize boundaries. Test 100 consecutive sub-tick events with a known duration.

<a id="r110"></a>

### 110 · Resolve LRC timestamp collisions

Captions · [text.txt](text.txt) · [src/export/formats.zig#L767](../../src/export/formats.zig#L767) · [Earlier review 93](../../docs/round4.md)

Segments at 1,650 and 1,653 ms both became [00:01.65]. Players that index by timestamp may only display one lyric.

**Change and acceptance test** — Group colliding lines deterministically or expose finer precision. Check preservation using a timestamp-keyed reader.

<a id="r111"></a>

### 111 · Avoid silently ignoring ASS caption controls

Captions · [text.txt](text.txt) · [src/export/formats.zig#L129](../../src/export/formats.zig#L129) · [src/main.zig#L368](../../src/main.zig#L368)

Despite width 14 the final ASS dialogue line exceeded that width. ASS rendering receives no caption options even though the CLI computes word times.

**Change and acceptance test** — Support ASS line wrapping and cue splitting with rebased karaoke times, or reject unsupported controls. Test visible widths excluding tags.

<a id="r112"></a>

### 112 · Preserve literal multiline Markdown transcripts

Exports · [text.txt](text.txt) · [src/export/formats.zig#L330](../../src/export/formats.zig#L330)

Only the first line of the multiline utterance has the list prefix and timestamp. Literal markup such as &lt;c&gt; is emitted directly.

**Change and acceptance test** — Indent or break continuation lines inside one item and escape structural markup. Render test phrases with headings, emphasis, angle brackets and line breaks.

<a id="r113"></a>

### 113 · Represent unavailable confidence in CSV

Exports · [text.txt](text.txt) · [src/export/formats.zig#L741](../../src/export/formats.zig#L741) · [src/model/MoonshineModel.zig#L609](../../src/model/MoonshineModel.zig#L609)

The segment marked confidence_available=false emitted 0.0000 in the CSV score column, indistinguishable from a measured zero. JSONL kept the availability flag.

**Change and acceptance test** — Emit an empty value or add an availability column. Round-trip missing, zero and negative scores through a CSV reader.

<a id="r114"></a>

### 114 · Search the original transcript independently of annotations

Viewer · [viewer.txt](viewer.txt) · [src/export/formats.zig#L253](../../src/export/formats.zig#L253) · [src/export/formats.zig#L265](../../src/export/formats.zig#L265) · [Earlier review 114](../../docs/round4.md)

Searching estimated matched the hidden timing note. Confidence matched another segment, and 00:01 matched all four without those strings in the source text.

**Change and acceptance test** — Search dataset.text and keep speaker and time filters separate. Verify visible matches against the exported selection.

<a id="r115"></a>

### 115 · Mark transcript language for assistive technology

Viewer · [text.txt](text.txt) · [src/export/formats.zig#L160](../../src/export/formats.zig#L160) · [src/export/formats.zig#L228](../../src/export/formats.zig#L228)

The test transcript specifies French but the viewer sets the entire document to English. Speech segments have no language override.

**Change and acceptance test** — Set a validated language tag on the transcript container and keep the controls in their own language. Check French, Arabic and undetermined text.

<a id="r116"></a>

### 116 · Only confirm clipboard writes that succeeded

Viewer · Source review · [src/export/formats.zig#L213](../../src/export/formats.zig#L213)

The copy button switches to Copied immediately, even if the optional clipboard API is absent or the promise rejects.

**Change and acceptance test** — Await success, expose a fallback for denied access and announce the result. Test successful, unavailable and rejected writes.

<a id="r117"></a>

### 117 · Size per-segment caption buffers to the segment

Viewer · Source review · [src/export/formats.zig#L220](../../src/export/formats.zig#L220) · [src/export/formats.zig#L595](../../src/export/formats.zig#L595) · [Earlier review 116](../../docs/round4.md)

Each HTML iteration copies the transcript view and narrows only segments. SRT reserves capacity based on the whole transcript text on every iteration.

**Change and acceptance test** — Point the one-segment view at seg.text or reuse a scratch buffer. Track cumulative requested bytes as segment count doubles.

<a id="r118"></a>

### 118 · Keep full-text download spacing consistent

Viewer · [text.txt](text.txt) · [src/export/formats.zig#L214](../../src/export/formats.zig#L214) · [src/export/formats.zig#L339](../../src/export/formats.zig#L339) · [Earlier review 116](../../docs/round4.md)

The TXT button always inserts a newline between segments. The native TXT exporter uses the original joined text. The supplied fixture joins the first two sentences with a space.

**Change and acceptance test** — Use original transcript text for an unfiltered export. Define a join policy for filtered segments and test punctuation and scripts without word spaces.

<a id="r119"></a>

### 119 · Compare file identity within its filesystem

Files · Source review · [src/main.zig#L175](../../src/main.zig#L175) · [src/main.zig#L206](../../src/main.zig#L206) · [src/main.zig#L226](../../src/main.zig#L226) · [Earlier review 1](../../docs/round4.md)

The destination guard compares inode numbers alone. Two unrelated existing files on separate volumes can share that number and trigger a false conflict.

**Change and acceptance test** — Compare a filesystem identifier together with the file ID. Test identical inode numbers on different volumes and hard links on the same volume.

## P3 · Lower

<a id="r120"></a>

### 120 · Include speaker changes in live text

CLI · Source review · [src/main.zig#L261](../../src/main.zig#L261) · [src/main.zig#L251](../../src/main.zig#L251) · [Earlier review 58](../../docs/round4.md)

The text callback prints times and speech only. The JSONL callback receives the speaker field on the same segment.

**Change and acceptance test** — Render an optional speaker label for known speakers and snapshot known, unknown and changing labels.

<a id="r121"></a>

### 121 · Separate random streams by seed and epoch

Training · Source review · [src/train/Trainer.zig#L534](../../src/train/Trainer.zig#L534) · [src/train/Trainer.zig#L537](../../src/train/Trainer.zig#L537) · [Earlier review 84](../../docs/round4.md)

Shuffle uses seed plus epoch, so adjacent seeds repeat each other’s order one epoch apart. Augmentation uses a separate hardcoded epoch sequence.

**Change and acceptance test** — Derive independent deterministic sequences for shuffling and augmentation. Test adjacent seeds and uninterrupted versus resumed runs.

<a id="r122"></a>

### 122 · Complete portable filename handling

Models · Source review · [src/model/hub.zig#L364](../../src/model/hub.zig#L364) · [src/model/hub.zig#L725](../../src/model/hub.zig#L725) · [Earlier review 101](../../docs/round4.md)

The decoded component filter handles separators and trailing dots but accepts device basenames such as CON.bin and LPT1.gguf.

**Change and acceptance test** — Apply the portability rule before creating temporary files. Cover mixed case, extensions and near matches like console.bin.

<a id="r123"></a>

### 123 · Complete common spelling families

Scoring · [cli.txt](cli.txt) · [src/eval.zig#L444](../../src/eval.zig#L444)

Colour matched color but colouring and favourite failed against coloring and favorite.

**Change and acceptance test** — Maintain tested spelling families for the English policy. Exercise inflections and words that must stay distinct.

<a id="r124"></a>

### 124 · Preserve manifest line numbers on failures

Evaluation · [corpus.txt](corpus.txt) · [scripts/corpus.ts#L12](../../scripts/corpus.ts#L12) · [scripts/corpus.ts#L40](../../scripts/corpus.ts#L40) · [Earlier review 106](../../docs/round4.md)

A missing recording on line three was reported as row one after a comment and blank line were removed.

**Change and acceptance test** — Capture physical line numbers before filtering. Test comments, blank lines, CRLF and leading whitespace.

<a id="r125"></a>

### 125 · Verify exact sets of release targets and loader mappings

Delivery · Source review · [scripts/check-pin.ts#L34](../../scripts/check-pin.ts#L34) · [scripts/check-pin.ts#L46](../../scripts/check-pin.ts#L46) · [Earlier review 120](../../docs/round4.md)

Regular expressions and includes check for expected strings. Duplicate slugs, stale extra mappings and entries in comments can evade those checks.

**Change and acceptance test** — Use one typed target table or parse real mappings. Test duplicate keys, extra platforms and a commented-out loader entry.

<a id="r126"></a>

### 126 · Offer a speaker-aware TSV schema

Exports · [text.txt](text.txt) · [src/export/formats.zig#L713](../../src/export/formats.zig#L713) · [src/export/formats.zig#L735](../../src/export/formats.zig#L735)

TSV drops the speaker values preserved in CSV and gives no indication of the timestamp unit in its header.

**Change and acceptance test** — Offer an extended schema with start_ms, end_ms and nullable speaker while preserving the legacy form. Check IDs above 99 and unknown turns.

<a id="r127"></a>

### 127 · Distinguish short segments in the visible time range

Viewer · [text.txt](text.txt) · [src/export/formats.zig#L224](../../src/export/formats.zig#L224) · [src/export/formats.zig#L237](../../src/export/formats.zig#L237)

The viewer shows 00:01 to 00:01 for multiple distinct subsecond ranges even though exact times are available in SRT.

**Change and acceptance test** — Show fractional seconds for short ranges and an accessible precise interval. Test segments within the same second and clips over one hour.

<a id="r128"></a>

### 128 · Label the transcript controls explicitly

Viewer · Source review · [src/export/formats.zig#L202](../../src/export/formats.zig#L202) · [src/export/formats.zig#L204](../../src/export/formats.zig#L204)

The text input relies on a placeholder and the speaker select has no associated label. The selected option changes as the user filters.

**Change and acceptance test** — Give both controls persistent accessible names and announce the remaining segment count. Test keyboard navigation and clearing each filter.
