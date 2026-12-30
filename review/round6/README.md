# Speech recognition review · Round 6

[Interactive report](index.html) · [CSV](findings.csv) · [Experiments and reproduction](experiments.md) · [Round 5 resolutions](../../docs/round5.md)

**138 ranked improvements** on the working tree based on 720091a, including the prior 128 changes. This pass produced review materials only. File references use the local lines as reviewed.

**Start with [redirected audio loss](#r1).** I used a temporary WAV as both the source of redirected standard input and the output path. The command exited successfully and replaced the recording with transcript text. A separate [model save test](#r4) replaced a disposable copy of a Q8 model with Q5 weights.

| Priority | Findings | Suggested use |
|---|---:|---|
| P0 | 1 | Protect the original recording before another write |
| P1 | 26 | Address silent loss of speech, incorrect masking, saved state and misleading success results |
| P2 | 100 | Improve accuracy, interoperability, validation, performance and release checks |
| P3 | 11 | Improve diagnostics, portability and usability |

**Evidence** is marked per item. 97 link to a recorded experiment and 41 rely on source review alone. Each entry includes the observed behavior or risk, a proposed change and an acceptance test. Recommendations include optional capabilities, deliberately constructed edge cases and follow-ups to earlier work. Success on a probe establishes the observed behavior under those conditions. It does not establish frequency or a unique root cause.

## Recommended order

1. **Protect inputs.** Compare redirected regular files with output destinations. Reserve [first-use cache paths](#r7) and [content-detected sidecars](#r8) even when an input has an unexpected name.
2. **Restore phone audio and speaker handoffs.** [Six G.711 WAV variants](#r2) produced only zero samples. [Twelve of sixteen live two-voice trials](#r3) lost the whole second sentence. Use the clean PCM and pause controls before tuning thresholds.
3. **Check redaction in both directions.** [International phone formats](#r9) and [dictated addresses](#r13) can remain visible. [Unrelated prose after a mailbox](#r14) can disappear.
4. **Validate training outputs.** A [changed checkpoint coefficient](#r5) altered the exported adapter. A [metadata-only change to a WAV](#r6) allowed training audio into validation.
5. **Make clients agree.** Preserve [explicit JSON metadata](#r20), [transferred PCM buffers](#r21) and [canonical caption text](#r27). Then align model support and error reporting.
6. **Make comparisons trustworthy.** Reject [incomplete baselines](#r24), align [language hints](#r25) and check [the installed worker](#r119) during release testing.

The [Zig build](tests.txt) passed 15 of 15 steps, with cached Zig test runs and a fresh C smoke run. [Bun](bun.txt) passed 10 tests with 104 assertions. The [integration suite](integration.txt) and [distribution guards](distribution.txt) passed. The [experiment notes](experiments.md) distinguish reference controls from deliberately difficult inputs and explain coverage limits.

## Coverage by area

| Area | P0 | P1 | P2 | P3 | Total |
|---|---:|---:|---:|---:|---:|
| Audio | 0 | 1 | 5 | 0 | 6 |
| Benchmarks | 0 | 2 | 14 | 1 | 17 |
| Bindings | 0 | 1 | 7 | 2 | 10 |
| CI | 0 | 0 | 2 | 0 | 2 |
| CLI | 1 | 2 | 2 | 0 | 5 |
| Captions | 0 | 1 | 5 | 0 | 6 |
| Compute | 0 | 0 | 2 | 0 | 2 |
| Distribution | 0 | 0 | 5 | 1 | 6 |
| Evaluation | 0 | 0 | 4 | 0 | 4 |
| Exports | 0 | 0 | 1 | 1 | 2 |
| HTTP | 0 | 1 | 7 | 1 | 9 |
| Interfaces | 0 | 0 | 3 | 0 | 3 |
| Maintenance | 0 | 0 | 1 | 0 | 1 |
| Models | 0 | 2 | 8 | 0 | 10 |
| Recognition | 0 | 1 | 2 | 0 | 3 |
| Redaction | 0 | 6 | 8 | 0 | 14 |
| Scoring | 0 | 0 | 9 | 3 | 12 |
| Speakers | 0 | 1 | 2 | 0 | 3 |
| Streaming | 0 | 4 | 1 | 1 | 6 |
| Training | 0 | 2 | 7 | 0 | 9 |
| Viewer | 0 | 0 | 2 | 1 | 3 |
| Workers | 0 | 2 | 3 | 0 | 5 |

## P0 · Critical

<a id="r1"></a>

### 001 · Protect redirected audio used as standard input

CLI · [cli.txt](cli.txt) · [src/main.zig#L288](../../src/main.zig#L288) · [src/main.zig#L585](../../src/main.zig#L585) · [Earlier review 1](../../docs/round5.md)

Transcribing a disposable WAV with input redirected from that file and -o aimed at the same path returned success. Its RIFF header became The quick-brown fox. The preflight skips the dash path.

**Change and acceptance test** — When stdin is a regular file compare its device and inode with each output. Test a direct name and hard link plus a pipe control. Preserve the original bytes on rejection.

## P1 · High

<a id="r2"></a>

### 002 · Stop treating G.711 WAV speech as silence

Audio · [wave.txt](wave.txt) · [src/audio/ingest.zig#L377](../../src/audio/ingest.zig#L377) · [src/audio/ingest.zig#L616](../../src/audio/ingest.zig#L616)

All six μ-law and A-law WAV cases produced zero RMS through file, pipe and bytes. The CLI returned success with an empty transcript. Linear PCM controls retained speech at the same rates.

**Change and acceptance test** — Decode both companding laws before mixing or return an explicit unsupported codec result. Compare sample values with a known decoder and require nonempty transcripts on these fixtures.

<a id="r3"></a>

### 003 · Recover speech missing from the final live transcript

Streaming · [endpoint.txt](endpoint.txt) · [src/decode/stream.zig#L514](../../src/decode/stream.zig#L514) · [src/decode/stream.zig#L328](../../src/decode/stream.zig#L328) · [Earlier review 11, 46](../../docs/round5.md)

The two-voice AB recording returned only the first sentence in 12 of 16 runs despite a 3.6 s second voice. All four step sizes failed with endpointing disabled or set near the default.

**Change and acceptance test** — Compare the last credible speech frame with decoded coverage before committing. Retry an uncovered tail independently and reconcile at a word boundary. Require both clauses at all four steps.

<a id="r4"></a>

### 004 · Give native model saves the CLI's input protection

Bindings · [abi.txt](abi.txt) · [src/capi.zig#L393](../../src/capi.zig#L393) · [ts/index.ts#L537](../../ts/index.ts#L537) · [src/main.zig#L1613](../../src/main.zig#L1613) · [Earlier review 1](../../docs/round5.md)

Saving a disposable Q8 model back to its source as Q5 succeeded and replaced the 43,550,795-byte file with 32,187,378 bytes. The loaded model retained the original weights. CLI quantize guards against this alias.

**Change and acceptance test** — Track file-backed model identity and reject implicit in-place conversion. Provide explicit overwrite semantics if needed. Check the same path, an alias and a distinct destination.

<a id="r5"></a>

### 005 · Detect finite checkpoint data changes

Training · [train.txt](train.txt) · [src/train/Trainer.zig#L428](../../src/train/Trainer.zig#L428) · [src/train/Trainer.zig#L457](../../src/train/Trainer.zig#L457) · [Earlier review 30](../../docs/round5.md)

Changing one finite adapter coefficient in a disposable completed checkpoint produced a different exported adapter and a successful exit. The signature describes the inputs only.

**Change and acceptance test** — Version the snapshot and verify a checksum covering header, progress and payload before restore. Keep exact replay as a positive control.

<a id="r6"></a>

### 006 · Detect validation overlap after file metadata changes

Training · [train.txt](train.txt) · [src/main.zig#L1061](../../src/main.zig#L1061) · [src/train/Trainer.zig#L464](../../src/train/Trainer.zig#L464) · [Earlier review 79](../../docs/round5.md)

Adding a WAV title left every decoded sample identical. Direct reuse failed correctly but the retagged copy passed and produced a validation score.

**Change and acceptance test** — Compare canonical decoded samples for overlap using the same downmix and sample rate. Cache identities and keep the explicit in-sample override.

<a id="r7"></a>

### 007 · Reserve the preset path before a first download

CLI · Source review · [src/main.zig#L212](../../src/main.zig#L212) · [src/main.zig#L287](../../src/main.zig#L287) · [src/model/hub.zig#L310](../../src/model/hub.zig#L310) · [Earlier review 1](../../docs/round5.md)

Training, transcription and evaluation check existing file identities before first-use resolution. A missing preset and its future output destination have no file identity yet. The final write can replace the just-downloaded model.

**Change and acceptance test** — Reserve normalized prospective cache paths as well as existing file identities. Simulate an empty cache and a local download fixture across all three commands.

<a id="r8"></a>

### 008 · Protect sidecars for content-detected Safetensors

Models · Source review · [src/model/hub.zig#L195](../../src/model/hub.zig#L195) · [src/model/hub.zig#L266](../../src/model/hub.zig#L266) · [src/main.zig#L283](../../src/main.zig#L283) · [Earlier review 1](../../docs/round5.md)

Whisper weights can be recognized by their bytes with an arbitrary filename and still load vocab.json. The destination guard protects sidecars only when the name ends in .safetensors.

**Change and acceptance test** — Use the detected format and actual resolved auxiliary paths when protecting inputs. Test a renamed valid model with a disposable vocabulary as the attempted destination.

<a id="r9"></a>

### 009 · Match area codes in parentheses after country codes

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L70](../../src/decode/redact.zig#L70) · [Earlier review 39](../../docs/round5.md)

+81 (3) 1234-5678 passed through the default redactor. The international branch recognizes a parenthesized trunk zero only.

**Change and acceptance test** — Parse a balanced area group after the country code. Test against the existing UK trunk case and an unrelated parenthetic aside.

<a id="r10"></a>

### 010 · Recognize typographic phone separators

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L70](../../src/decode/redact.zig#L70) · [src/decode/redact.zig#L351](../../src/decode/redact.zig#L351) · [Earlier review 39](../../docs/round5.md)

Both +1 212 555 0123 with nonbreaking spaces and 212–555–0123 with en dashes survived intact.

**Change and acceptance test** — Fold allowed spacing and dash variants while retaining byte offsets. Split each example across updates and verify the final and intermediate results.

<a id="r11"></a>

### 011 · Support dotted calendar dates with a birth cue

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L75](../../src/decode/redact.zig#L75) · [src/decode/redact.zig#L139](../../src/decode/redact.zig#L139) · [Earlier review 5](../../docs/round5.md)

DOB 31.01.1990 passed unchanged. The validator only sees slash and hyphen candidates.

**Change and acceptance test** — Accept same-separator dotted day/month/year with calendar validation. Include an impossible date and an IPv4 control.

<a id="r12"></a>

### 012 · Keep spaced web prefixes together

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L74](../../src/decode/redact.zig#L74) · [src/decode/redact.zig#L431](../../src/decode/redact.zig#L431) · [Earlier review 42](../../docs/round5.md)

www. example.org/sample is unchanged. A space after the prefix is enough to lose the path.

**Change and acceptance test** — Allow a narrow whitespace gap before a valid host and hold the prefix until the next chunk. Check prose ending with www.

<a id="r13"></a>

### 013 · Cover a dictated mailbox name in full

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L169](../../src/decode/redact.zig#L169) · [src/decode/redact.zig#L263](../../src/decode/redact.zig#L263) · [Earlier review 38](../../docs/round5.md)

first dot last at example dot com leaves first dot in the output. The local-part scan stops at the first space.

**Change and acceptance test** — Recognize spoken dot and other explicit local-part connectors before a validated domain. Test incremental publication after first dot.

<a id="r14"></a>

### 014 · Preserve the next clause after an international email

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L183](../../src/decode/redact.zig#L183) · [Earlier review 9](../../docs/round5.md)

The domain scan admits every high byte. Both the Chinese text following a fullwidth comma and the English word after an em dash were removed.

**Change and acceptance test** — Classify code points at domain boundaries and preserve punctuation plus following text while keeping international labels covered.

<a id="r15"></a>

### 015 · Retain the first phrase after a speaker handoff

Streaming · [turns.txt](turns.txt) · [src/decode/stream.zig#L254](../../src/decode/stream.zig#L254) · [src/decode/stream.zig#L291](../../src/decode/stream.zig#L291) · [Earlier review 13](../../docs/round5.md)

ABC, ABA and ABAB streams lose Please bring the green bag on the first handoff. The B recording alone and the 400 ms gap sequence retain it.

**Change and acceptance test** — Inspect hypotheses around the handoff and keep enough overlap to recover the onset. Require both mentions of green bag and no duplicate across the join.

<a id="r16"></a>

### 016 · Preserve a softly spoken closing sentence

Streaming · [turns.txt](turns.txt) · [src/decode/stream.zig#L245](../../src/decode/stream.zig#L245) · [src/decode/stream.zig#L422](../../src/decode/stream.zig#L422) · [Earlier review 14](../../docs/round5.md)

In quiet3 the stream loses the entire closing question. Both offline models still include it. There is no following loud speech to trigger recovery.

**Change and acceptance test** — At EOF inspect low-energy trailing frames separately and retry when they contain speech evidence. Compare with a true silence tail.

<a id="r17"></a>

### 017 · Detect duplicated text after a gain dip

Streaming · [turns.txt](turns.txt) · [src/decode/stream.zig#L291](../../src/decode/stream.zig#L291) · [src/decode/stream.zig#L663](../../src/decode/stream.zig#L663) · [Earlier review 13](../../docs/round5.md)

The quiet2 stream repeats Before we begin across the transition to C. The source contains that clause once.

**Change and acceptance test** — Track the audio support for each occurrence during reconciliation. Enforce one occurrence here and two when the closing clip is doubled.

<a id="r18"></a>

### 018 · Reject modulated tones without suppressing voiced speech

Recognition · [turns.txt](turns.txt) · [src/model/MoonshineModel.zig#L579](../../src/model/MoonshineModel.zig#L579) · [src/decode/stream.zig#L245](../../src/decode/stream.zig#L245) · [src/audio/vad.zig#L153](../../src/audio/vad.zig#L153) · [Earlier review 15](../../docs/round5.md)

All three amplitude-modulated single tones produce You in Moonshine and live mode. Offline Q8 returns I don&#x27;t know at 4 Hz modulation.

**Change and acceptance test** — Compare stable spectral peaks across energy changes before trusting short output. Cover all nine mode and tone pairs with sustained vowel and voiced-speech controls.

<a id="r19"></a>

### 019 · Avoid splitting an identical recorded voice into two people

Speakers · [turns.txt](turns.txt) · [src/decode/Transcriber.zig#L738](../../src/decode/Transcriber.zig#L738) · [src/decode/Transcriber.zig#L775](../../src/decode/Transcriber.zig#L775) · [Earlier review 76](../../docs/round5.md)

Automatic labels on AAA with 1400 ms gaps alternate between two IDs within every copy of one recording. The false split recurs at the same words.

**Change and acceptance test** — Score within-utterance speaker switches on exact duplicates. Require one stable ID and keep a genuine two-voice control.

<a id="r20"></a>

### 020 · Preserve requested metadata in explicit CLI JSON

CLI · [cli.txt](cli.txt) · [src/main.zig#L355](../../src/main.zig#L355) · [src/export/formats.zig#L388](../../src/export/formats.zig#L388) · [src/server.zig#L1053](../../src/server.zig#L1053) · [Earlier review 22](../../docs/round5.md)

The CLI accepts -f json --word-timestamps and returns only text. The equivalent HTTP path promotes the response when timings are requested.

**Change and acceptance test** — Share output planning across interfaces. Produce segment words or reject the incompatible choice before inference. Include speaker labels in the same matrix.

<a id="r21"></a>

### 021 · Reject a track selector on raw PCM before transfer

Workers · [ffi.txt](ffi.txt) · [ts/index.ts#L805](../../ts/index.ts#L805) · [ts/index.ts#L812](../../ts/index.ts#L812) · [Earlier review 64, 75](../../docs/round5.md)

A 6400-byte array was detached before TrackNotFound. Raw PCM has no selectable container track and the caller already knows the input kind.

**Change and acceptance test** — Reject trackId on PCM before postMessage. Assert that the array stays attached and can be resubmitted without the selector.

<a id="r22"></a>

### 022 · Preserve transferred frames on predictable stream format errors

Workers · [ffi.txt](ffi.txt) · [ts/index.ts#L807](../../ts/index.ts#L807) · [ts/worker.ts#L37](../../ts/worker.ts#L37) · [Earlier review 64](../../docs/round5.md)

Changing the sample rate or channel count produced StreamFormatChanged after each 1280-byte input was detached. Restoring the original format worked.

**Change and acceptance test** — Record the accepted stream format on the caller side after successful pushes. Check incompatible changes locally and clear the state on successful flush, reset and replacement.

<a id="r23"></a>

### 023 · Return a media error for WAV lists

HTTP · [media.txt](media.txt) · [src/audio/ingest.zig#L388](../../src/audio/ingest.zig#L388) · [src/server.zig#L797](../../src/server.zig#L797)

A RIFF LIST containing wavl audio produced HTTP 500 on both transcription and detection. The decoder explicitly identifies this unsupported representation.

**Change and acceptance test** — Map UnsupportedWaveList to 415 on both routes and cover the same waveform in a conventional data chunk as the positive control.

<a id="r24"></a>

### 024 · Require complete baseline metrics

Benchmarks · [corpus.txt](corpus.txt) · [scripts/corpus.ts#L145](../../scripts/corpus.ts#L145) · [scripts/corpus.ts#L159](../../scripts/corpus.ts#L159) · [Earlier review 33](../../docs/round5.md)

Removing edits, charEdits and failed from both the language summary and clip left the comparison green. Undefined comparisons can suppress regressions.

**Change and acceptance test** — Validate the complete versioned schema and finite nonnegative counts before running comparisons. Fail with the missing field and row.

<a id="r25"></a>

### 025 · Separate the reference language from the decoder hint

Benchmarks · [corpus.txt](corpus.txt) · [scripts/corpus.ts#L88](../../scripts/corpus.ts#L88) · [src/main.zig#L1199](../../src/main.zig#L1199) · [Earlier review 32](../../docs/round5.md)

The corpus script forces the manifest language into transcription. CLI eval applies the third column only when scoring. The same English-only model fails a zh-Hant-TW script row that CLI eval can score.

**Change and acceptance test** — Make prompted versus automatic decoding explicit and part of comparison identity. Compare hypotheses from both entry points under identical settings.

<a id="r26"></a>

### 026 · Recognize Moonshine during corpus evaluation

Models · [models.txt](models.txt) · [src/main.zig#L407](../../src/main.zig#L407) · [src/main.zig#L1155](../../src/main.zig#L1155)

A Moonshine model that transcribes the clip correctly fails evaluation with MissingVocabulary. The evaluation path opens it as Whisper.

**Change and acceptance test** — Dispatch corpus recognition through the supported Moonshine path or return an architecture-specific unsupported error before reading Whisper vocabulary. Test the same clip through both commands.

<a id="r27"></a>

### 027 · Preserve text when supplied word timing is partial

Captions · [text.txt](text.txt) · [src/export/formats.zig#L250](../../src/export/formats.zig#L250) · [src/export/formats.zig#L936](../../src/export/formats.zig#L936) · [Earlier review 111](../../docs/round5.md)

In the constructed public Transcript fixture the segment says Hello, brave world while timing covers only Hello, comma and world. ASS and visible HTML silently lose brave. This was a deliberately partial fixture.

**Change and acceptance test** — Validate timing coverage against canonical segment text before rebuilding it. Fall back to untimed text or preserve unmatched spans in every renderer, including split captions.

## P2 · Medium

<a id="r28"></a>

### 028 · Include telephone URI extensions

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L70](../../src/decode/redact.zig#L70)

The base phone is removed but the literal ;ext=19 survives, even though a spoken extension is included.

**Change and acceptance test** — Handle the bounded extension parameter and stop before unrelated parameters. Exercise both ext. 404 and ;ext=19.

<a id="r29"></a>

### 029 · Offer contextual handling for local numbers

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L70](../../src/decode/redact.zig#L70)

The explicit cue phone 555 0199 leaves all seven digits. Matching every seven-digit identifier could also remove unrelated text.

**Change and acceptance test** — Support a phone cue or a configurable regional rule. Keep an isolated seven-digit order ID intact.

<a id="r30"></a>

### 030 · Separate an expiry date from a card number

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L72](../../src/decode/redact.zig#L72) · [src/decode/redact.zig#L244](../../src/decode/redact.zig#L244)

The card pattern absorbs the month in the fixture ending 1111 01/28 and leaves a dangling /28.

**Change and acceptance test** — Determine the card boundary before a month/year pair and specify whether the whole expiry is retained or masked. Never return half of it.

<a id="r31"></a>

### 031 · Resolve dates before longer numeric overlaps

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L244](../../src/decode/redact.zig#L244) · [src/decode/redact.zig#L317](../../src/decode/redact.zig#L317) · [Earlier review 41](../../docs/round5.md)

The date and hour in 2024-01-30 18:27:42 become one PHONE marker. This changes the category and deletes part of the time.

**Change and acceptance test** — Prefer a valid calendar boundary next to a clock. Test all categories, DOB alone and phone alone.

<a id="r32"></a>

### 032 · Offer named-month birth date coverage

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L75](../../src/decode/redact.zig#L75) · [Earlier review 5](../../docs/round5.md)

The spoken form January 31, 1990 remains visible. Numeric date tests cannot detect this common transcription style.

**Change and acceptance test** — Add a locale-aware month grammar with explicit scope and leap-year cases. Test across segment boundaries.

<a id="r33"></a>

### 033 · Recognize a date before an ISO time

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L75](../../src/decode/redact.zig#L75)

A calendar date followed by T18:27:42Z loses its trailing word boundary and passes untouched.

**Change and acceptance test** — Allow a validated timestamp suffix and preserve the clock. Keep dates embedded in arbitrary identifiers out.

<a id="r34"></a>

### 034 · Preserve prose after a URL in multilingual text

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L295](../../src/decode/redact.zig#L295) · [Earlier review 8](../../docs/round5.md)

A fullwidth comma and the word please after the sample URL disappear inside its replacement.

**Change and acceptance test** — Stop at sentence separators when outside structured URL content. Retain valid encoded punctuation and the balanced path tests.

<a id="r35"></a>

### 035 · Avoid consuming ordinary phrases with at and dot

Redaction · [text.txt](text.txt) · [src/decode/redact.zig#L265](../../src/decode/redact.zig#L265) · [Earlier review 38](../../docs/round5.md)

The redactor removes arrive at a dot on from a sentence about a map and hides us at nine dot thirty. The exceptions cover two specific preceding phrases.

**Change and acceptance test** — Use domain plausibility and contextual tests for spoken addresses. Include genuine dictated multi-label domains alongside these negative examples.

<a id="r36"></a>

### 036 · Make automatic endpointing an explicit mode

Streaming · [endpoint.txt](endpoint.txt) · [src/decode/stream.zig#L254](../../src/decode/stream.zig#L254) · [src/main.zig#L1837](../../src/main.zig#L1837) · [Earlier review 46](../../docs/round5.md)

Only the exact value 1200 enables a 140 or 350 ms shortcut. Moving the threshold one millisecond either way changes the algorithm and the returned words.

**Change and acceptance test** — Separate adaptive mode from fixed silence duration across clients. Expose the effective policy and exercise 1199, 1200 and 1201 on the pause controls.

<a id="r37"></a>

### 037 · Keep automatic speaker counts stable as pauses grow

Speakers · [turns.txt](turns.txt) · [src/decode/Transcriber.zig#L738](../../src/decode/Transcriber.zig#L738) · [src/decode/Transcriber.zig#L748](../../src/decode/Transcriber.zig#L748) · [Earlier review 76](../../docs/round5.md)

The same ABA audio with 0 and 1400 ms gaps produces two and three automatic labels respectively. Longer separation assigns the middle voice a third ID.

**Change and acceptance test** — Exclude padding silence from speaker features and compare per-turn labels across 0, 300 and 1400 ms gaps after mapping IDs.

<a id="r38"></a>

### 038 · Measure speaker boundary errors within each word sequence

Speakers · [turns.txt](turns.txt) · [src/decode/Transcriber.zig#L738](../../src/decode/Transcriber.zig#L738) · [src/decode/Transcriber.zig#L773](../../src/decode/Transcriber.zig#L773) · [Earlier review 107](../../docs/round5.md)

Fixed two-speaker ABA at zero gap labels the end of the first and last A turns as B. Counting unique speakers alone passes this case.

**Change and acceptance test** — Measure how many labeled word centers fall in the wrong known interval. Tune padding and minimum persistence while retaining rapid real turns.

<a id="r39"></a>

### 039 · Penalize invented extra repeats on short commands

Recognition · [speech.txt](speech.txt) · [src/decode/Transcriber.zig#L457](../../src/decode/Transcriber.zig#L457) · [Earlier review 10, 19](../../docs/round5.md)

All three default Q8 and Q5 voices insert an extra now on sentence 6. Karen also gains another no. A detector for missing repeats alone would miss this direction.

**Change and acceptance test** — Track insertions and deletions separately by repeated run. Use alignment support when ranking alternatives and keep genuinely spoken quadruples.

<a id="r40"></a>

### 040 · Check for unsupported closing phrases on expanded context

Recognition · [speech.txt](speech.txt) · [src/decode/Transcriber.zig#L473](../../src/decode/Transcriber.zig#L473) · [Earlier review 48](../../docs/round5.md)

Full context on Samantha2 adds Thank you in a 200 ms segment after a complete question. All four other modes end at the question.

**Change and acceptance test** — Include trailing-segment audio support in candidate scoring. Add a positive control with a real spoken thank-you.

<a id="r41"></a>

### 041 · Validate loss and optimizer state by meaning

Training · [train.txt](train.txt) · [src/train/Trainer.zig#L436](../../src/train/Trainer.zig#L436) · [src/train/Trainer.zig#L550](../../src/train/Trainer.zig#L550) · [Earlier review 30](../../docs/round5.md)

The CLI accepted a negative variance and printed a recovered example loss of −1 in separate trials. A finiteness check admits both.

**Change and acceptance test** — Reject negative second moments and invalid cross-entropy metrics on load and save. Preserve signed first moments and unchanged model state on rejection.

<a id="r42"></a>

### 042 · Normalize training language tags consistently

Training · [train.txt](train.txt) · [src/main.zig#L1051](../../src/main.zig#L1051) · [src/eval.zig#L38](../../src/eval.zig#L38) · [Earlier review 31](../../docs/round5.md)

The English training row works with en but en-US fails. The scorer already handles regional tags.

**Change and acceptance test** — Resolve supported variants to model language IDs before encoding. Verify en-US, English and en produce identical targets and unsupported languages still fail.

<a id="r43"></a>

### 043 · Return machine-readable training results

Training · [train.txt](train.txt) · [src/main.zig#L1122](../../src/main.zig#L1122) · [src/main.zig#L1125](../../src/main.zig#L1125)

A successful train --json prints human prose with rounded loss. Validation adds another free-form line.

**Change and acceptance test** — Emit one JSON record containing train and optional validation metrics, counts, adapter path and resume epoch. Test the completed checkpoint path too.

<a id="r44"></a>

### 044 · Decouple checkpoint compatibility from the cache budget

Training · Source review · [src/main.zig#L1074](../../src/main.zig#L1074) · [src/train/Trainer.zig#L537](../../src/train/Trainer.zig#L537) · [Earlier review 27](../../docs/round5.md)

A cached example contributes mel bytes and active length to the signature. A file-backed one contributes a file identity instead. Changing cache placement changes compatibility for the same dataset.

**Change and acceptance test** — Carry a stable per-example identity independent of storage. Resume a run across cached and uncached modes with identical features and compare the final adapter.

<a id="r45"></a>

### 045 · Avoid reading uncached recordings twice just to identify them

Training · Source review · [src/main.zig#L1061](../../src/main.zig#L1061) · [src/train/Trainer.zig#L538](../../src/train/Trainer.zig#L538) · [Earlier review 83](../../docs/round5.md)

Checkpointed CLI training hashes every file in the manifest pass, then hashes uncached files again before the first decode.

**Change and acceptance test** — Share the computed identity with the trainer and validate it during actual reading. Count file reads above the 64 MiB cache threshold.

<a id="r46"></a>

### 046 · Skip copying features when augmentation is disabled

Training · Source review · [src/train/Trainer.zig#L564](../../src/train/Trainer.zig#L564) · [src/train/Trainer.zig#L631](../../src/train/Trainer.zig#L631) · [Earlier review 81](../../docs/round5.md)

Validation and no-augmentation training copy each cached mel matrix into scratch even though only masking mutates that buffer.

**Change and acceptance test** — Borrow immutable mel input on the unaugmented path and allocate scratch only when masking. Compare loss and allocation counts for cached runs.

<a id="r47"></a>

### 047 · Make publication status explicit on validation failure

Training · Source review · [src/main.zig#L1107](../../src/main.zig#L1107) · [src/main.zig#L1121](../../src/main.zig#L1121)

The destination is replaced before the adapter is reloaded and validation runs. A late read or scoring failure can leave a new file despite command failure.

**Change and acceptance test** — Stage and validate before replacing an existing adapter or return a structured published-but-unvalidated outcome. Test a late failure with a prior output present.

<a id="r48"></a>

### 048 · Identify each input in live multi-file output

CLI · [cli.txt](cli.txt) · [src/main.zig#L587](../../src/main.zig#L587) · [src/main.zig#L265](../../src/main.zig#L265) · [Earlier review 47](../../docs/round5.md)

Ordinary text mode prints a filename for each clip. Two live clips print timestamps starting again at zero with no source label.

**Change and acceptance test** — Print one heading per file before the first live segment, including a marker for silent files. Test distinct and repeated filenames.

<a id="r49"></a>

### 049 · Explain when requested file parallelism cannot apply

CLI · [cli.txt](cli.txt) · [src/main.zig#L460](../../src/main.zig#L460) · [src/main.zig#L1799](../../src/main.zig#L1799) · [Earlier review 78](../../docs/round5.md)

Parallel scheduling requires an output directory. The -j 2 stdout case runs serially without a diagnostic. The compact -j2 spelling is rejected.

**Change and acceptance test** — For multiple files with jobs above one and no directory, report the effective mode or buffer ordered stdout results. Show a supported -j 2 example.

<a id="r50"></a>

### 050 · Flag annotations discarded by plain text output

Interfaces · [api.txt](api.txt) · [src/server.zig#L1013](../../src/server.zig#L1013) · [src/export/formats.zig#L379](../../src/export/formats.zig#L379) · [src/main.zig#L404](../../src/main.zig#L404) · [Earlier review 22](../../docs/round5.md)

Both clients accept diarization and word timing options with txt. The output carries neither. CSV and Markdown likewise discard requested word times.

**Change and acceptance test** — Define which formats can render each annotation. Warn or reject explicit unsupported combinations while retaining internal timings needed for split cues.

<a id="r51"></a>

### 051 · Make speaker TSV requirements discoverable

Interfaces · [api.txt](api.txt) · [src/server.zig#L1053](../../src/server.zig#L1053) · [src/export/formats.zig#L786](../../src/export/formats.zig#L786) · [Earlier review 126](../../docs/round5.md)

The speaker TSV response had a blank speaker column until diarize=true was supplied. The CLI showed the same behavior.

**Change and acceptance test** — Document the additional switch in both format selectors or make the speaker-specific format request diarization by default. Test explicit opt-out.

<a id="r52"></a>

### 052 · Canonicalize equivalent language options before conflict checks

HTTP · [api.txt](api.txt) · [src/server.zig#L535](../../src/server.zig#L535) · [Earlier review 55](../../docs/round5.md)

EN plus en and english plus en return ConflictingOptions. A query/form pair reproduces the case mismatch.

**Change and acceptance test** — Compare resolved model language IDs and reserve conflicts for actually different values. Keep unknown-language diagnostics distinct.

<a id="r53"></a>

### 053 · Compare format aliases by output type

HTTP · [api.txt](api.txt) · [src/server.zig#L523](../../src/server.zig#L523) · [src/server.zig#L535](../../src/server.zig#L535) · [Earlier review 55](../../docs/round5.md)

response_format=text plus format=txt is rejected. Equivalent query and multipart aliases also fail.

**Change and acceptance test** — Parse aliases to OutputFormat before equality checks and exercise Markdown, WebVTT and NDJSON variants alongside a real conflict.

<a id="r54"></a>

### 054 · Resolve supported regional tags at inference entry points

Interfaces · [api.txt](api.txt) · [src/server.zig#L1060](../../src/server.zig#L1060) · [src/eval.zig#L38](../../src/eval.zig#L38) · [Earlier review 31](../../docs/round5.md)

HTTP, CLI and the worker reject en-US even though the same model is used for an en-US evaluation row.

**Change and acceptance test** — Use a common code resolver before model validation. Retain the original tag for display and test a genuinely unsupported language.

<a id="r55"></a>

### 055 · Make connection reuse possible for completed responses

HTTP · Source review · [src/server.zig#L847](../../src/server.zig#L847) · [src/server.zig#L850](../../src/server.zig#L850)

The hand-built nonstreaming success path always sends Connection close. Repeated short requests pay a connection setup for every clip.

**Change and acceptance test** — Integrate delivery accounting with the HTTP library&#x27;s connection lifecycle. Verify two sequential requests on one connection and retain bounded write time.

<a id="r56"></a>

### 056 · Clarify detection coverage in delivery counters

HTTP · Source review · [src/server.zig#L842](../../src/server.zig#L842) · [src/server.zig#L1151](../../src/server.zig#L1151) · [Earlier review 62](../../docs/round5.md)

Detection uses the ordinary response writer and skips the counters incremented by transcription delivery. The metric names do not identify that scope.

**Change and acceptance test** — Separate per-route outcomes or explicitly label transcription-only counters. Check a known mix of detect, ordinary and streamed calls.

<a id="r57"></a>

### 057 · Unify response headers for event streams and regular responses

HTTP · Source review · [src/server.zig#L612](../../src/server.zig#L612) · [src/server.zig#L851](../../src/server.zig#L851)

The SSE header is assembled with a literal wildcard origin and a fixed set of fields. Ordinary responses use the response object&#x27;s origin and extra headers.

**Change and acceptance test** — Build both headers from the same request policy. Test consistent origin and request identification on both success paths.

<a id="r58"></a>

### 058 · Distinguish final event encoding errors from disconnects

HTTP · Source review · [src/server.zig#L710](../../src/server.zig#L710) · [src/server.zig#L1118](../../src/server.zig#L1118) · [Earlier review 62](../../docs/round5.md)

Every error from complete sets cancelled. A local serialization failure follows the disconnect path and prevents the terminal error event even if the writer remains usable.

**Change and acceptance test** — Separate encoding from transport outcomes. Inject an encoding failure before the completion frame and check that the client receives a terminal error.

<a id="r59"></a>

### 059 · Preflight model-dependent task support

Workers · [ffi.txt](ffi.txt) · [ts/index.ts#L805](../../ts/index.ts#L805) · [ts/worker.ts#L14](../../ts/worker.ts#L14) · [Earlier review 64](../../docs/round5.md)

Translation on the synthetic English-only model failed after the transferred audio was detached. This is knowable from model info before sending the clip.

**Change and acceptance test** — Cache capabilities at worker initialization. Reject incompatible tasks before ownership changes and allow translation for supporting models.

<a id="r60"></a>

### 060 · Validate blank and unknown language requests locally

Workers · [ffi.txt](ffi.txt) · [ts/index.ts#L328](../../ts/index.ts#L328) · [ts/index.ts#L811](../../ts/index.ts#L811) · [Earlier review 64](../../docs/round5.md)

Whitespace and zzz both reach UnsupportedLanguage after detachment. auto works with the same clip.

**Change and acceptance test** — Validate nonempty canonical language choices against the known model options before transfer. Test blank, unknown, auto and a valid code.

<a id="r61"></a>

### 061 · Preserve hotword array element boundaries

Bindings · [ffi.txt](ffi.txt) · [ts/index.ts#L401](../../ts/index.ts#L401) · [src/capi.zig#L449](../../src/capi.zig#L449) · [Earlier review 64](../../docs/round5.md)

The JS API accepts a list of strings but joins them with commas. Native parsing splits again at commas, semicolons and newlines. New York, NY cannot be expressed as a single hint through that path.

**Change and acceptance test** — Provide a counted list or reject delimiter-bearing entries with a precise error. Verify the token sequence for a phrase containing punctuation using a real tokenizer.

<a id="r62"></a>

### 062 · Check caption controls against their selected output

Bindings · [ffi.txt](ffi.txt) · [ts/index.ts#L381](../../ts/index.ts#L381) · [ts/index.ts#L385](../../ts/index.ts#L385) · [Earlier review 68](../../docs/round5.md)

The binding accepts a cue size for txt and width for JSON. A nonzero cue size also requests word alignment although txt cannot display cues.

**Change and acceptance test** — Limit explicit caption controls to formats that consume them or document a separate purpose. Verify no alignment work for plain text.

<a id="r63"></a>

### 063 · Avoid cloning an entire backing store for small views

Workers · Source review · [ts/index.ts#L810](../../ts/index.ts#L810) · [ts/index.ts#L812](../../ts/index.ts#L812) · [Earlier review 23](../../docs/round5.md)

The partial-view fallback sends the original view to structured cloning. A few milliseconds cut from a large recording can require copying its whole backing buffer. This is a performance risk to measure.

**Change and acceptance test** — Copy only the visible elements into a new owned buffer and transfer that buffer. Measure worker-side buffer size and verify parent and sibling views stay attached.

<a id="r64"></a>

### 064 · Score subunit-only prices without a spoken zero

Scoring · [score.txt](score.txt) · [src/eval.zig#L272](../../src/eval.zig#L272) · [src/eval.zig#L275](../../src/eval.zig#L275) · [Earlier review 93](../../docs/round5.md)

$0.50 versus fifty cents incurs two deletions because the symbol expansion includes zero dollars.

**Change and acceptance test** — Allow omission of a zero major amount when the minor amount is nonzero. Keep zero dollars meaningful and compare one penny with £0.01.

<a id="r65"></a>

### 065 · Treat a single fractional currency digit as tenths

Scoring · [score.txt](score.txt) · [src/eval.zig#L272](../../src/eval.zig#L272) · [Earlier review 93](../../docs/round5.md)

$1.5 takes the unexpanded decimal path, whereas $1.50 takes the minor-unit path. Formatting alone changes the token sequence.

**Change and acceptance test** — Canonicalize one fractional digit to two for supported currencies and keep longer fractions precise. Test both spellings against one dollar fifty cents.

<a id="r66"></a>

### 066 · Accept a connector between major and minor amounts

Scoring · [score.txt](score.txt) · [src/eval.zig#L275](../../src/eval.zig#L275) · [src/eval.zig#L293](../../src/eval.zig#L293) · [Earlier review 93](../../docs/round5.md)

$1.05 and one dollar and five cents differ by one word. The same happens with fifty cents.

**Change and acceptance test** — Allow and only inside a matched major/minor phrase. Preserve the connector between two independent purchases.

<a id="r67"></a>

### 067 · Compose decimal magnitude expressions

Scoring · [score.txt](score.txt) · [src/eval.zig#L311](../../src/eval.zig#L311) · [src/eval.zig#L443](../../src/eval.zig#L443) · [Earlier review 94](../../docs/round5.md)

1.2 million and 2.5 billion each score a full substitution/deletion load against their integer equivalents. Integer magnitude tests pass.

**Change and acceptance test** — Scale decimal digits with checked arithmetic. Include nonintegral, overflow and isolated decimal controls.

<a id="r68"></a>

### 068 · Apply a currency unit after its magnitude

Scoring · [score.txt](score.txt) · [src/eval.zig#L266](../../src/eval.zig#L266) · [src/eval.zig#L311](../../src/eval.zig#L311) · [Earlier review 94](../../docs/round5.md)

$5 million expands the unit before the scale and scores 0.67 WER against five million dollars.

**Change and acceptance test** — Parse the complete monetary expression before adding the unit. Check both symbol and spoken forms, including an unrelated following number.

<a id="r69"></a>

### 069 · Map Arabic decimal and grouping separators

Scoring · [score.txt](score.txt) · [src/eval.zig#L106](../../src/eval.zig#L106) · [src/eval.zig#L143](../../src/eval.zig#L143) · [Earlier review 89](../../docs/round5.md)

The Arabic digits in ١٢٣٫٤٥ fold successfully but the Arabic decimal marker still causes a full word mismatch against 123.45.

**Change and acceptance test** — Map locale-specific numeric separators only between digits and validate grouping before erasing separators. Include thousands and an invalid grouping control.

<a id="r70"></a>

### 070 · Normalize fullwidth Latin forms in mixed-script transcripts

Scoring · [score.txt](score.txt) · [src/eval.zig#L106](../../src/eval.zig#L106)

Under zh the fullwidth letters ＡＢＣ versus abc produce CER 1. Numeric digit folding alone misses Latin brand names and abbreviations.

**Change and acceptance test** — Add a narrow width-folding policy for Latin letters before case folding. Retain distinct CJK characters and punctuation controls.

<a id="r71"></a>

### 071 · Expose primary-metric equality alongside exact text equality

Scoring · [score.txt](score.txt) · [src/eval.zig#L722](../../src/eval.zig#L722) · [src/eval.zig#L51](../../src/eval.zig#L51) · [Earlier review 91](../../docs/round5.md)

Chinese and Thai spacing pairs score zero CER but exact_match is false. A consumer counting exact clips gets a different answer from one counting zero primary edits.

**Change and acceptance test** — Retain exact normalized string equality and add a clearly named primary-zero-edits flag. Document both results with the spacing examples.

<a id="r72"></a>

### 072 · Preserve the meaning of spoken ampersands

Scoring · [score.txt](score.txt) · [src/eval.zig#L171](../../src/eval.zig#L171)

R&amp;D scores one insertion against R and D because punctuation cleanup removes the connective.

**Change and acceptance test** — Expand ampersands between lexical elements under the English policy. Exercise punctuation adjacent to digits and non-English controls.

<a id="r73"></a>

### 073 · Validate reference-language metadata before recognition

Evaluation · [cli.txt](cli.txt) · [src/main.zig#L1200](../../src/main.zig#L1200) · [src/main.zig#L1204](../../src/main.zig#L1204) · [Earlier review 32](../../docs/round5.md)

The manifest scorer transcribes the clip before rejecting an invalid language. A late bad row can waste a full corpus run and report an unrelated audio failure first.

**Change and acceptance test** — Validate manifest shape and language policy in a cheap first pass. Assert no model invocation for an invalid final row and retain physical line numbers.

<a id="r74"></a>

### 074 · Define consistent undetermined-language behavior

Evaluation · [cli.txt](cli.txt) · [src/main.zig#L1204](../../src/main.zig#L1204) · [src/main.zig#L1331](../../src/main.zig#L1331) · [Earlier review 32](../../docs/round5.md)

Literal eval accepts und and keeps one distinct from 1. A manifest row declaring und fails with UnsupportedLanguage.

**Change and acceptance test** — Distinguish an explicitly undetermined language from parse failure. Permit a documented neutral policy or reject it identically in both modes.

<a id="r75"></a>

### 075 · Keep JSON-mode errors parseable on manifest failures

Evaluation · [cli.txt](cli.txt) · [src/main.zig#L1191](../../src/main.zig#L1191) · [src/main.zig#L1204](../../src/main.zig#L1204) · [Earlier review 124](../../docs/round5.md)

Invalid language rows prepend a human-readable row message to a JSON error on stderr. Parsing the entire stream as JSON fails.

**Change and acceptance test** — Include manifest and line fields in the structured error. Assert one parseable error object for row failures in training and evaluation.

<a id="r76"></a>

### 076 · Unify zero-reference rate semantics

Evaluation · [cli.txt](cli.txt) · [src/main.zig#L1266](../../src/main.zig#L1266) · [src/main.zig#L1292](../../src/main.zig#L1292)

On an all-silence manifest the aggregate WER and CER are 0 or 1, while the language rate is null for the same denominator. The corpus script also emits null.

**Change and acceptance test** — Pick a consistent undefined-rate representation with explicit insertion and false-speech counts. Check both silent controls and mixed corpora.

<a id="r77"></a>

### 077 · Reject duplicate baseline item identities

Benchmarks · [corpus.txt](corpus.txt) · [scripts/corpus.ts#L164](../../scripts/corpus.ts#L164) · [Earlier review 33](../../docs/round5.md)

A baseline with one duplicated item and an unchanged total passed. The Map silently replaces a prior item with the same ID.

**Change and acceptance test** — Require unique IDs, an exact row count and matching language membership. Preserve intentionally repeated clips using their occurrence suffixes.

<a id="r78"></a>

### 078 · Compare speaker coverage against its baseline

Benchmarks · [corpus.txt](corpus.txt) · [scripts/corpus.ts#L52](../../scripts/corpus.ts#L52) · [scripts/corpus.ts#L182](../../scripts/corpus.ts#L182) · [Earlier review 107](../../docs/round5.md)

The checker accepted a prior 50 boundary words against a different count. Turn-end coverage is printed but does not influence the comparison.

**Change and acceptance test** — Compare denominators and unknown rates when speaker evaluation is enabled. Fail or flag vanished word data before interpreting an improved rate.

<a id="r79"></a>

### 079 · Report regressions in the full-context control

Benchmarks · [corpus.txt](corpus.txt) · [scripts/corpus.ts#L118](../../scripts/corpus.ts#L118) · [scripts/corpus.ts#L171](../../scripts/corpus.ts#L171) · [Earlier review 48](../../docs/round5.md)

Changing the baseline full-context edit count to zero left a worse current control unreported. Only the primary run participates in the row comparison.

**Change and acceptance test** — Compare the optional control by ID and report changes separately. Catch missing controls and allow an explicit advisory mode.

<a id="r80"></a>

### 080 · Canonicalize corpus tags once before grouping and scoring

Benchmarks · [corpus.txt](corpus.txt) · [scripts/corpus.ts#L73](../../scripts/corpus.ts#L73) · [scripts/corpus.ts#L110](../../scripts/corpus.ts#L110) · [Earlier review 31](../../docs/round5.md)

en_US is split successfully for recognition and rejected by the scorer. Space-padded en also fails. English and en-US form different buckets from en.

**Change and acceptance test** — Trim fields and resolve or reject tags consistently before inference. Store both the original tag and canonical grouping code.

<a id="r81"></a>

### 081 · Validate the score returned by the selected binary

Benchmarks · Source review · [scripts/corpus.ts#L111](../../scripts/corpus.ts#L111) · [scripts/corpus.ts#L137](../../scripts/corpus.ts#L137)

Missing or nonnumeric score counters can produce NaN totals or null output. The script validates transcript presence but assumes every score field is usable.

**Change and acceptance test** — Check primary metric, component counts and denominators immediately after each CLI score. Exercise an older CLI fixture with a missing field.

<a id="r82"></a>

### 082 · Separate control failures from primary recognition failures

Benchmarks · Source review · [scripts/corpus.ts#L113](../../scripts/corpus.ts#L113) · [scripts/corpus.ts#L128](../../scripts/corpus.ts#L128)

A failed optional full-context run marks the entire item failed after the primary metrics have already been added. This mixes successful edits with a failed clip count.

**Change and acceptance test** — Track each attempt and stage independently. Simulate a failing control after a successful primary run and check denominators.

<a id="r83"></a>

### 083 · Measure control latency with the same repeat policy

Benchmarks · Source review · [scripts/corpus.ts#L102](../../scripts/corpus.ts#L102) · [scripts/corpus.ts#L125](../../scripts/corpus.ts#L125) · [Earlier review 99](../../docs/round5.md)

Control time comes from one pass while default time is the mean of all repeats. The control always runs last, so warm cache effects bias addedMs.

**Change and acceptance test** — Use paired repetitions with alternating order and summarize paired deltas. Require equal sample counts under ASR_REPEATS.

<a id="r84"></a>

### 084 · Measure real speaker changes as well as long pauses

Benchmarks · Source review · [scripts/corpus.ts#L57](../../scripts/corpus.ts#L57) · [Earlier review 107](../../docs/round5.md)

The boundary metric treats gaps of at least half a second and the end of the file as turn ends. A direct speaker handoff contributes no boundary.

**Change and acceptance test** — Name the pause proxy explicitly and support reference turn intervals. Use gapless ABA and same-speaker pauses as separate controls.

<a id="r85"></a>

### 085 · Retain per-clip latency with the clip identity

Benchmarks · Source review · [scripts/corpus.ts#L97](../../scripts/corpus.ts#L97) · [scripts/corpus.ts#L136](../../scripts/corpus.ts#L136) · [Earlier review 99](../../docs/round5.md)

Sorting all elapsed times within a language loses the mapping back to the long-running file. A p95 failure gives no actionable clip list.

**Change and acceptance test** — Save trial times and duration with each item. Show which rows account for the high percentile and separate timeouts from completed runs.

<a id="r86"></a>

### 086 · Separate configured compute slots from observed concurrency

Benchmarks · [contention.txt](contention.txt) · [scripts/contention.ts#L48](../../scripts/contention.ts#L48) · [src/server.zig#L79](../../src/server.zig#L79) · [Earlier review 103](../../docs/round5.md)

The contention tool prints min(clients, 3) as maxConcurrentInference. It does not observe simultaneous compute, and the server limit is duplicated.

**Change and acceptance test** — Read the configured cap and a measured high-water mark from the server. Report both and test staggered requests that never overlap.

<a id="r87"></a>

### 087 · Report queue components under load

Benchmarks · [contention.txt](contention.txt) · [scripts/contention.ts#L39](../../scripts/contention.ts#L39) · [src/server.zig#L1106](../../src/server.zig#L1106) · [Earlier review 60](../../docs/round5.md)

The contention summary reports just queue_ms. It cannot show whether four-client delay is initial dispatch or waiting for compute slots.

**Change and acceptance test** — Retain per-request dispatch, compute wait and processing durations. Check their accounting against the verbose JSON and show separate percentiles.

<a id="r88"></a>

### 088 · Verify recognition results under contention

Benchmarks · Source review · [scripts/contention.ts#L39](../../scripts/contention.ts#L39) · [Earlier review 103](../../docs/round5.md)

A successful HTTP response with timings is counted even if the transcript is empty or changes under load. That can inflate measured throughput.

**Change and acceptance test** — Check deterministic text and duration against a serial control, retaining mismatches as failed requests. Use an explicit silence case too.

<a id="r89"></a>

### 089 · Distinguish unsupported WAV compression from corrupt audio

Audio · [wave.txt](wave.txt) · [src/audio/ingest.zig#L377](../../src/audio/ingest.zig#L377) · [src/server.zig#L799](../../src/server.zig#L799)

Valid Microsoft ADPCM was called InvalidAudio with HTTP 400. IMA ADPCM also fails on all three local paths. This makes it hard to tell whether conversion is needed.

**Change and acceptance test** — Classify known unsupported WAV format codes separately from malformed headers. Return the same unsupported result across bytes, reader, CLI and HTTP.

<a id="r90"></a>

### 090 · Preserve native media failure categories across the C boundary

Bindings · [abi.txt](abi.txt) · [src/capi.zig#L164](../../src/capi.zig#L164) · [src/audio/ingest.zig#L388](../../src/audio/ingest.zig#L388)

The Bun probe returned status 2, I/O error, for UnsupportedWaveList. The C status map also sends unsupported timelines to that generic fallback.

**Change and acceptance test** — Audit recognized media errors against the ABI status list. Add C smoke checks for unsupported WAV lists, unsupported timelines and genuine I/O failures.

<a id="r91"></a>

### 091 · Give Matroska FLAC an explicit compatibility path

Audio · [audio.txt](audio.txt) · [src/audio/ingest.zig#L438](../../src/audio/ingest.zig#L438)

Native FLAC works through all three ingestion paths. Remuxed FLAC in Matroska returns UnsupportedCodecOrLayout on each path with no indication of the supported alternative.

**Change and acceptance test** — Document the container and codec matrix and surface a remux suggestion, or route the FLAC track through the existing decoder. Compare with native FLAC and WebM Opus.

<a id="r92"></a>

### 092 · Avoid spending the detection window on a short transient

Audio · Source review · [src/audio/ingest.zig#L143](../../src/audio/ingest.zig#L143) · [src/audio/ingest.zig#L155](../../src/audio/ingest.zig#L155)

One 20 ms frame over the variance threshold permanently selects the start of the detection window. A click followed by a long pause can displace later speech within the two-minute search.

**Change and acceptance test** — Require sustained activity or resume searching after an isolated transient. Compare a click, 35 seconds of silence and speech against the same speech without the click.

<a id="r93"></a>

### 093 · Replace repeated detection pre-roll copies with a ring

Audio · Source review · [src/audio/ingest.zig#L144](../../src/audio/ingest.zig#L144) · [src/audio/ingest.zig#L152](../../src/audio/ingest.zig#L152)

While searching through silence the detector copies 3200 samples each time the retained buffer reaches 6400. Most copies are discarded before detection.

**Change and acceptance test** — Keep a circular pre-roll and linearize it once on onset. Test onset on both sides of the wrap and measure copies across the maximum silent search.

<a id="r94"></a>

### 094 · Smooth gain transitions between normalization windows

Audio · Source review · [src/audio/ingest.zig#L1033](../../src/audio/ingest.zig#L1033) · [src/audio/ingest.zig#L1052](../../src/audio/ingest.zig#L1052) · [src/audio/ingest.zig#L1094](../../src/audio/ingest.zig#L1094)

The normalizer applies one gain per one-second block with no transition. Even a continuous waveform can change scale abruptly at a block boundary.

**Change and acceptance test** — Ramp between gains or use a bounded envelope. Compare peak discontinuity, clipping, phase and packet-size parity on a slowly changing signal.

<a id="r95"></a>

### 095 · Resolve model directories consistently

Models · [models.txt](models.txt) · [src/main.zig#L1548](../../src/main.zig#L1548) · [src/main.zig#L407](../../src/main.zig#L407)

models info review/ms succeeds but transcribe -m review/ms reports IsDir. Supplying the model.safetensors path succeeds.

**Change and acceptance test** — Use one model-spec resolver for inspection, verification, preflight and inference. Check directory and explicit-file equivalence with sidecars.

<a id="r96"></a>

### 096 · Accept neutral Moonshine options in shared command templates

Models · [models.txt](models.txt) · [src/main.zig#L639](../../src/main.zig#L639) · [src/main.zig#L651](../../src/main.zig#L651)

Explicit -j 1 and --max-words-per-cue 0 each fail, even though omitting them requests the same effective behavior.

**Change and acceptance test** — Validate effective settings. Accept neutral defaults and reject meaningful unsupported requests such as multiple jobs or a nonzero cue cap.

<a id="r97"></a>

### 097 · Distinguish empty cache entries from usable models

Models · [models.txt](models.txt) · [src/model/hub.zig#L397](../../src/model/hub.zig#L397) · [src/main.zig#L1354](../../src/main.zig#L1354) · [Earlier review 85](../../docs/round5.md)

An empty file under the preset filename is reported as cached true with zero bytes. A user planning offline inference sees a misleading readiness signal.

**Change and acceptance test** — Report empty or invalid entries separately and reserve verified status for successfully inspected files. Keep the ordinary list operation inexpensive.

<a id="r98"></a>

### 098 · Expose the storage format and quantization in model info

Models · [models.txt](models.txt) · [src/main.zig#L1557](../../src/main.zig#L1557) · [src/model/hub.zig#L331](../../src/model/hub.zig#L331)

The Q8 input and both converted Q5 outputs share the tiny.en preset label. The JSON lists byte totals without the container type or tensor quantization mix.

**Change and acceptance test** — Include detected container and a per-type tensor count or byte histogram. Verify both converted copies reload and report their actual formats.

<a id="r99"></a>

### 099 · Honor JSON output during quantization

Models · [models.txt](models.txt) · [src/main.zig#L1639](../../src/main.zig#L1639)

Both successful models quantize --json runs print a prose sentence despite adjacent info and list commands returning JSON.

**Change and acceptance test** — Return input, output, target type, detected format and byte size in a single object. Round-trip it through a JSON parser and compare with model info.

<a id="r100"></a>

### 100 · Avoid treating access errors as an absent local model

Models · Source review · [src/model/hub.zig#L285](../../src/model/hub.zig#L285) · [src/model/hub.zig#L296](../../src/model/hub.zig#L296) · [Earlier review 85](../../docs/round5.md)

Both the local path and preset cache access checks discard all errors. A permissions or filesystem error can lead to a download attempt or a misleading fallback.

**Change and acceptance test** — Continue resolution only for missing paths and report unreadable existing files with the original cause. Exercise an injected access failure without network access.

<a id="r101"></a>

### 101 · Reduce duplicate model reads by concurrent cache waiters

Models · Source review · [src/model/hub.zig#L505](../../src/model/hub.zig#L505) · [src/model/hub.zig#L519](../../src/model/hub.zig#L519)

Each automatic waiter that finds the completed file recomputes a digest over the whole model while holding the exclusive lock. Large presets serialize startup across processes.

**Change and acceptance test** — Move read-only work outside the fill lock or share publication metadata validated against file identity. Measure concurrent warm-up bytes and wait times.

<a id="r102"></a>

### 102 · Preserve failed download status and retry context

Models · Source review · [src/model/hub.zig#L556](../../src/model/hub.zig#L556) · [src/model/hub.zig#L592](../../src/model/hub.zig#L592)

Non-200 HTTP responses collapse to DownloadFailed. The final diagnostic loses the difference between missing content and a temporarily busy service.

**Change and acceptance test** — Include the status code and attempt count. Test local simulated 404, 429 and 503 responses and verify only transient failures retry.

<a id="r103"></a>

### 103 · Make CLI benchmark results self-describing

Benchmarks · [models.txt](models.txt) · [src/main.zig#L1661](../../src/main.zig#L1661) · [src/main.zig#L1713](../../src/main.zig#L1713) · [Earlier review 101](../../docs/round5.md)

The JSON keys omit iteration count, synthetic versus supplied audio, beam settings, VAD, dynamic context and word alignment. Runs using different workloads have indistinguishable metadata.

**Change and acceptance test** — Include effective benchmark options, input kind and model quantization. Validate the records from the default, no-VAD and word-timing probes.

<a id="r104"></a>

### 104 · Report elapsed throughput alongside processing RTF

Benchmarks · Source review · [src/main.zig#L1696](../../src/main.zig#L1696) · [src/main.zig#L1708](../../src/main.zig#L1708) · [Earlier review 101](../../docs/round5.md)

The best run is selected by processing_ms. The top-level real-time factor uses that number even when loading audio or waiting dominates the observed time.

**Change and acceptance test** — Label compute RTF explicitly and add per-run wall RTF, median and sample count. Verify on a file-backed run with nonzero input time.

<a id="r105"></a>

### 105 · Limit thread dispatch to available chunks

Compute · Source review · [src/tensor/thread_pool.zig#L181](../../src/tensor/thread_pool.zig#L181) · [src/tensor/thread_pool.zig#L187](../../src/tensor/thread_pool.zig#L187)

Parallel work takes the global pool and activates the requested workers even when the entire range fits in a single chunk.

**Change and acceptance test** — Cap active workers by the number of chunks and run one-chunk work locally. Measure small kernels under contention and verify exactly-once execution.

<a id="r106"></a>

### 106 · Expose when the library must run single-threaded

Compute · Source review · [src/tensor/thread_pool.zig#L14](../../src/tensor/thread_pool.zig#L14) · [src/capi.zig#L184](../../src/capi.zig#L184) · [Earlier review 66](../../docs/round5.md)

The Linux library without libc disables background spawning. The C query still returns the compile-time maximum of eight, which can overstate effective concurrency.

**Change and acceptance test** — Expose a capability query reflecting build constraints separately from the argument ceiling. Exercise a no-libc library and a normal executable.

<a id="r107"></a>

### 107 · Keep standalone punctuation with a lexical word

Captions · [text.txt](text.txt) · [src/export/formats.zig#L679](../../src/export/formats.zig#L679) · [src/export/formats.zig#L744](../../src/export/formats.zig#L744) · [Earlier review 108](../../docs/round5.md)

A one-word cue limit produces a four-millisecond cue containing only a comma in SRT and VTT. The public timing list can include punctuation entries.

**Change and acceptance test** — Group punctuation with its neighboring word before applying the limit. Require two readable cues for Hello, world and test leading quotation marks.

<a id="r108"></a>

### 108 · Keep speaker labels intact at narrow widths

Captions · [text.txt](text.txt) · [src/export/formats.zig#L657](../../src/export/formats.zig#L657) · [Earlier review 108](../../docs/round5.md)

With width nine the SRT writer splits SPEAKER_102 across lines and places the closing digits beside a comma.

**Change and acceptance test** — Treat the speaker marker as an indivisible prefix or supply it on a dedicated line. Test long labels, narrow cues and line wrapping of the actual speech.

<a id="r109"></a>

### 109 · Label every transition in merged ASS dialogue

Captions · [text.txt](text.txt) · [src/export/formats.zig#L925](../../src/export/formats.zig#L925) · [src/export/formats.zig#L932](../../src/export/formats.zig#L932) · [Earlier review 109](../../docs/round5.md)

The A, B, A fixture shares a display tick. The merged event labels B but leaves the return to A unmarked because every comparison uses the first speaker.

**Change and acceptance test** — Compare each run with its predecessor and reintroduce returning labels. Include A, B, B and unknown-speaker cases.

<a id="r110"></a>

### 110 · Disambiguate literal LRC timestamps

Captions · [text.txt](text.txt) · [src/export/formats.zig#L851](../../src/export/formats.zig#L851) · [src/export/formats.zig#L858](../../src/export/formats.zig#L858) · [Earlier review 110](../../docs/round5.md)

A segment beginning with [00:01.20] produces adjacent timestamp fields after the generated cue time. A reader may attribute the line to both times.

**Change and acceptance test** — Encode or visibly delimit timestamp-shaped leading text. Parse the fixture back and verify a single timestamp and retained literal content.

<a id="r111"></a>

### 111 · Define literal markup handling for SRT

Captions · [text.txt](text.txt) · [src/export/formats.zig#L657](../../src/export/formats.zig#L657) · [src/export/formats.zig#L710](../../src/export/formats.zig#L710)

The sample SRT contains literal tag-like text and an arrow line. WebVTT escapes the equivalent payload. Some subtitle readers interpret these characters as formatting.

**Change and acceptance test** — Provide a documented literal-text mode for common SRT readers. Verify a tag, ampersand and arrow survive a parser round trip without changing cue count.

<a id="r112"></a>

### 112 · Make unavailable confidence unambiguous in JSON

Exports · [text.txt](text.txt) · [src/export/formats.zig#L322](../../src/export/formats.zig#L322) · [src/export/formats.zig#L498](../../src/export/formats.zig#L498) · [Earlier review 113](../../docs/round5.md)

The fixture with confidence_available false still emits a numeric avg_logprob of 0.0000 in JSONL. Consumers using that number alone may interpret it as very high confidence.

**Change and acceptance test** — Document the sentinel in all schemas and offer nullable confidence in a versioned output. Test aggregation with both known and unavailable values.

<a id="r113"></a>

### 113 · Isolate speech direction from timestamp and speaker prefixes

Viewer · Source review · [src/export/formats.zig#L220](../../src/export/formats.zig#L220) · [src/export/formats.zig#L245](../../src/export/formats.zig#L245) · [Earlier review 115](../../docs/round5.md)

The main element uses automatic direction, but every article starts with timing and can include a Latin speaker label. These prefixes can determine direction before Arabic or Hebrew speech.

**Change and acceptance test** — Set direction on an isolated transcript text span per segment and keep timestamps LTR. Test mixed-language turns with speaker labels on and off.

<a id="r114"></a>

### 114 · Reduce work per keystroke on lengthy transcripts

Viewer · Source review · [src/export/formats.zig#L275](../../src/export/formats.zig#L275) · [src/export/formats.zig#L277](../../src/export/formats.zig#L277) · [Earlier review 114](../../docs/round5.md)

Each filter event collects all segments, lowercases their full text, writes display styles and scans the DOM again to count matches.

**Change and acceptance test** — Cache rows and normalized search text once and count in the matching pass. Benchmark a long transcript and preserve filtered TXT and SRT behavior.

<a id="r115"></a>

### 115 · Distinguish a delivered reader summary in the type system

Bindings · [abi.txt](abi.txt) · [ts/index.ts#L557](../../ts/index.ts#L557) · [ts/index.ts#L265](../../ts/index.ts#L265) · [Earlier review 71](../../docs/round5.md)

The callback received one segment while the returned Transcript had segment_count 1, empty text and zero retained segments. This is documented but the normal return type hides the distinction.

**Change and acceptance test** — Add an overload or discriminated summary type for onSegment calls. Type-check consumers that use the delivered count separately from retained text.

<a id="r116"></a>

### 116 · Offer detection options to native callers

Bindings · Source review · [src/capi.zig#L914](../../src/capi.zig#L914) · [src/capi.zig#L917](../../src/capi.zig#L917) · [include/zig_speech_recognition.h#L154](../../include/zig_speech_recognition.h#L154)

The byte-detection function hardcodes default preprocessing and four threads. Callers cannot select the same track and thread budget used for their transcription.

**Change and acceptance test** — Add a versioned detection options entry point and mirror it in Bun. Preserve v1 defaults and verify selection on a two-track fixture.

<a id="r117"></a>

### 117 · Allow binary discovery without opening the native library

Bindings · Source review · [ts/index.ts#L39](../../ts/index.ts#L39) · [ts/index.ts#L92](../../ts/index.ts#L92)

Importing the module to call asrBinaryPath immediately runs dlopen. A usable standalone CLI cannot be located through this helper when only the library is missing.

**Change and acceptance test** — Move discovery into a lightweight export or lazy-load symbols. Test a CLI-only installation and check that a later model call still explains the missing library.

<a id="r118"></a>

### 118 · Make shipped build steps reproducible from source archives

Distribution · [package.txt](package.txt) · [package.json#L18](../../package.json#L18) · [build.zig#L203](../../build.zig#L203) · [build.zig.zon#L35](../../build.zig.zon#L35)

The local Bun archive contains build.zig but omits tests/c/smoke.c, bench/main.zig and tools/fuzz.zig. Zig package paths omit the same targets. A consumer cannot run every offered step.

**Change and acceptance test** — Include the required source files or gate checkout-only steps with clear diagnostics. Build and run the advertised tests from a freshly unpacked source archive.

<a id="r119"></a>

### 119 · Exercise packaged worker and stream loading on each runner

Distribution · Source review · [.github/workflows/release.yml#L96](../../.github/workflows/release.yml#L96) · [.github/workflows/release.yml#L98](../../.github/workflows/release.yml#L98) · [Earlier review 105](../../docs/round5.md)

The installed-package smoke starts the CLI and reads a synthetic model&#x27;s metadata. It never resolves the relative worker URL or transfers a stream update through FFI.

**Change and acceptance test** — Start a synthetic worker from the installed package, push PCM, flush, verify cursor and close. Run outside the checkout on each currently supported smoke runner.

<a id="r120"></a>

### 120 · Check standalone release archives against tested binaries

Distribution · Source review · [.github/workflows/release.yml#L43](../../.github/workflows/release.yml#L43) · [.github/workflows/release.yml#L73](../../.github/workflows/release.yml#L73) · [.github/workflows/release.yml#L164](../../.github/workflows/release.yml#L164) · [Earlier review 106](../../docs/round5.md)

The packaging job validates prebuilt files inside the Bun package. Separate GitHub release ZIP and tar archives are built earlier and attached without an equivalent payload comparison.

**Change and acceptance test** — List and extract each standalone archive, check expected member name, mode and bytes against its prebuilt counterpart. Fail a deliberately swapped archive fixture.

<a id="r121"></a>

### 121 · Track the FreeBSD runtime verification gap

Distribution · Source review · [.github/workflows/release.yml#L23](../../.github/workflows/release.yml#L23) · [.github/workflows/release.yml#L84](../../.github/workflows/release.yml#L84) · [Earlier review 106](../../docs/round5.md)

The release includes a FreeBSD binary and library but no FreeBSD smoke runner. Header inspection cannot demonstrate actual native loading.

**Change and acceptance test** — Add a FreeBSD runtime check for CLI version and C model lifecycle where available. Clearly mark cross-build-only coverage in release evidence until then.

<a id="r122"></a>

### 122 · Check the artifact each registry actually serves

Distribution · Source review · [.github/workflows/release.yml#L149](../../.github/workflows/release.yml#L149) · [.github/workflows/release.yml#L191](../../.github/workflows/release.yml#L191) · [.github/workflows/release.yml#L197](../../.github/workflows/release.yml#L197) · [Earlier review 105](../../docs/round5.md)

The candidate archive is compared with the staged package. Both registry commands subsequently publish from the working directory. The comparison cannot establish what each registry ultimately serves.

**Change and acceptance test** — Use an archive-aware publication path where available or download the exact published version for a post-release comparison. Verify executable modes and required worker files.

<a id="r123"></a>

### 123 · Expose optional quality gates in the manual workflow

CI · Source review · [.github/workflows/ci.yml#L14](../../.github/workflows/ci.yml#L14) · [.github/workflows/ci.yml#L185](../../.github/workflows/ci.yml#L185) · [scripts/corpus.ts#L11](../../scripts/corpus.ts#L11) · [Earlier review 104](../../docs/round5.md)

The workflow selects measure or check but supplies no repeat count, latency budget, speaker count or full-context setting. A baseline built with those optional profiles may be unusable there.

**Change and acceptance test** — Add validated profile inputs, pass them to the script and record effective values in job output. Exercise default and paired latency profiles.

<a id="r124"></a>

### 124 · Keep long corpus measurements independent of branch checks

CI · Source review · [.github/workflows/ci.yml#L21](../../.github/workflows/ci.yml#L21) · [.github/workflows/ci.yml#L143](../../.github/workflows/ci.yml#L143) · [Earlier review 104](../../docs/round5.md)

The shared concurrency key uses only the ref and cancels in-progress work. A new run on the same ref can stop a manual corpus measurement mid-run.

**Change and acceptance test** — Use a separate concurrency group for quality measurements keyed by corpus and mode. Confirm ordinary branch checks still supersede stale runs.

<a id="r125"></a>

### 125 · Check runtime format acceptance along with generated lists

Maintenance · Source review · [scripts/formats.ts#L15](../../scripts/formats.ts#L15) · [ts/index.ts#L352](../../ts/index.ts#L352) · [src/main.zig#L357](../../src/main.zig#L357) · [Earlier review 125](../../docs/round5.md)

The format generator updates the README and TypeScript union. The binding validator and CLI diagnostic maintain independent lists, so a newly generated format can still be rejected.

**Change and acceptance test** — Generate or test canonical names across parsing, help, binding validation and output dispatch. Keep runtime aliases separate from the public union.

<a id="r126"></a>

### 126 · Classify exhausted decoder retries consistently

HTTP · Source review · [src/decode/Transcriber.zig#L485](../../src/decode/Transcriber.zig#L485) · [src/server.zig#L802](../../src/server.zig#L802)

The final split can raise RepetitionLoop or TokenBudgetExceeded. The HTTP mapper recognizes adjacent quality failures as 422 but sends these through its 500 fallback.

**Change and acceptance test** — Map terminal decoding outcomes to a consistent response category. Test both pre-stream responses and a failure after a delivered segment.

<a id="r127"></a>

### 127 · Distinguish recognition quality failures from I/O errors

Bindings · Source review · [src/decode/Transcriber.zig#L470](../../src/decode/Transcriber.zig#L470) · [src/capi.zig#L164](../../src/capi.zig#L164)

LowQualityTranscript and terminal decoding failures default to io_error. An application using only the numeric C status may retry the wrong operation.

**Change and acceptance test** — Add a compatible error-detail query or versioned recognition status. Exercise low quality, exhausted decode and actual read failure through the binding.

## P3 · Lower

<a id="r128"></a>

### 128 · Advertise tabular response types

HTTP · [api.txt](api.txt) · [src/export/formats.zig#L65](../../src/export/formats.zig#L65)

Both TSV schemas return text/plain while CSV and WebVTT use distinct media types. Clients cannot select a tabular importer from the header.

**Change and acceptance test** — Return text/tab-separated-values with UTF-8 for both TSV layouts. Add a content-type assertion to the loopback tests.

<a id="r129"></a>

### 129 · Expose the CLI-compatible step range to library users

Bindings · [ffi.txt](ffi.txt) · [ts/index.ts#L648](../../ts/index.ts#L648) · [src/capi.zig#L981](../../src/capi.zig#L981) · [src/main.zig#L798](../../src/main.zig#L798) · [Earlier review 26](../../docs/round5.md)

A 1 ms step is accepted by the synthetic Bun stream, whereas the CLI requires at least 200 ms. The same options have different portability and compute costs.

**Change and acceptance test** — Keep support for small library steps. Include the CLI-compatible range and extra decode cost in the TypeScript option documentation and surface it in C API comments.

<a id="r130"></a>

### 130 · Expose the minimum effective silence duration

Streaming · [ffi.txt](ffi.txt) · [src/decode/stream.zig#L232](../../src/decode/stream.zig#L232) · [ts/index.ts#L197](../../ts/index.ts#L197)

A 1 ms silenceCommitMs setting is accepted, but positive targets below 125 ms are raised to 125. The CLI guide describes this rule. The TypeScript options give no indication.

**Change and acceptance test** — Expose the effective threshold in stream metadata or option documentation for library users. Cover 0, 1, 124, 125 and 126 ms.

<a id="r131"></a>

### 131 · Avoid building native pointers twice in worker requests

Bindings · Source review · [ts/index.ts#L350](../../ts/index.ts#L350) · [ts/index.ts#L805](../../ts/index.ts#L805) · [Earlier review 64](../../docs/round5.md)

The main thread calls packOptions to validate and discards its byte buffer and encoded strings. The worker then constructs the same native data for inference.

**Change and acceptance test** — Separate pure validation from ABI packing. Check validation parity and benchmark large prompts and long hotword lists.

<a id="r132"></a>

### 132 · Support the cents sign explicitly

Scoring · [score.txt](score.txt) · [src/eval.zig#L266](../../src/eval.zig#L266) · [Earlier review 93](../../docs/round5.md)

50¢ does not match fifty cents and the reference has just one word. The unit disappears during punctuation cleanup.

**Change and acceptance test** — Expand the symbol adjacent to digits before filtering. Keep bare 50 distinct from 50¢.

<a id="r133"></a>

### 133 · Offer an explicit initialism policy

Scoring · [score.txt](score.txt) · [src/eval.zig#L171](../../src/eval.zig#L171)

U.S.A. scores as three reference words against one for USA. U.S. already matches separated u s.

**Change and acceptance test** — Offer controlled joining of dotted capital initials before case folding. Keep ordinary lowercase words and sentence boundaries separate.

<a id="r134"></a>

### 134 · Make non-speech marker handling configurable

Scoring · [score.txt](score.txt) · [src/eval.zig#L171](../../src/eval.zig#L171) · [src/eval.zig#L351](../../src/eval.zig#L351)

The conventional bracketed music tag counts as a deleted word before hello. Ignoring every bracketed span would also discard real speech.

**Change and acceptance test** — Provide an opt-in list of known acoustic tags, preserving arbitrary bracketed text. Report the policy in benchmark identities.

<a id="r135"></a>

### 135 · Identify undersampled latency percentiles

Benchmarks · [contention.txt](contention.txt) · [scripts/contention.ts#L8](../../scripts/contention.ts#L8) · [scripts/contention.ts#L50](../../scripts/contention.ts#L50) · [Earlier review 99](../../docs/round5.md)

A one-round profile reports p95 even for a single request. The default five rounds still use the maximum for low client counts.

**Change and acceptance test** — Show sample count and a small-sample warning. Report min, median and max for short smoke profiles and gate latency only on adequately sized runs.

<a id="r136"></a>

### 136 · Give Markdown transcript entries subsecond timestamps

Exports · [text.txt](text.txt) · [src/export/formats.zig#L341](../../src/export/formats.zig#L341) · [Earlier review 127](../../docs/round5.md)

Three distinct segments in the fixture all appear as 00:01 in Markdown. The HTML viewer already distinguishes millisecond boundaries.

**Change and acceptance test** — Include milliseconds when adjacent rows share a second or expose a precision setting. Verify that short consecutive segments have distinct visible anchors.

<a id="r137"></a>

### 137 · Match canonically equivalent transcript searches

Viewer · Source review · [src/export/formats.zig#L274](../../src/export/formats.zig#L274) · [src/export/formats.zig#L276](../../src/export/formats.zig#L276) · [Earlier review 114](../../docs/round5.md)

The search compares lowercased strings without Unicode normalization. Composed and decomposed accented words can look identical and fail to match.

**Change and acceptance test** — Normalize query and original text to the same Unicode form, respecting supported language casing. Exercise accented text and Turkish I.

<a id="r138"></a>

### 138 · Keep packaged scripts consistent with their files

Distribution · [package.txt](package.txt) · [package.json#L30](../../package.json#L30) · [package.json#L34](../../package.json#L34)

The packed manifest includes check:pin and test. Its archive lacks scripts/check-pin.ts and ts/index.test.ts, so the named checks cannot reproduce checkout behavior.

**Change and acceptance test** — Publish only consumer-runnable scripts or include their dependencies. Verify the actual archive&#x27;s script targets during packaging.
