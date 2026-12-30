# Speech recognition audit · 27 December 2026

**120 ranked improvements** across [zig-speech-recognition 468a3e1](https://github.com/zig-utils/zig-speech-recognition/tree/468a3e15c99742c806a1013748b7ffafb6187b8b) and its pinned [zig-audio 6a51317](https://github.com/zig-utils/zig-audio/tree/6a51317ac9d2affdc132779f81c79fc58f9d402b). The audit used the checked-out speech source and the exact audio package in the manifest. All production files and dependency pins remain unchanged.

[Filter the ranking](index.html) · [Open the CSV](findings.csv) · [Review measurements and rerun probes](experiments.md)

## What to fix first

| Priority | Scope | Why it belongs here |
|---|---|---|
| P0 · 3 critical | #1–3 | Reproduced exposure after masking and two distinct ALAC decoding errors that corrupt or prevent inference. |
| P1 · 31 high | #4–34 | Lost or invented speech, incorrect tasks, severe output delays, reliability risks and the largest measured recurring allocation costs. |
| P2 · 63 medium | #35–97 | Conditional correctness issues, documented limitations and substantial engineering opportunities. |
| P3 · 23 lower | #98–120 | Narrow edge cases, smaller efficiency gains and measurement improvements. |

Within each band, rank reflects impact, likely reach and strength of evidence. **32 findings have direct probe evidence, 2 are measured leads requiring attribution and 86 come from source inspection.** These include design limitations and performance opportunities. A source finding describes a code path and a proposed acceptance test. It does not establish production frequency or a measured speedup.

1. **Protect the published text.** Matching inserts spaces between segments. Rendering omits them before punctuation. The final assembly reproduced an intact email and IPv4 address after masking. Use the same composition and source-offset mapping for redaction, captions, words, SSE and final text. Add every split point to the regression suite.
2. **Repair ALAC in the pinned decoder.** On the same speech, the CLI returned all 16 words for WAV and an empty transcript for ALAC. Negative predictive residuals and zero-run handling each need a correction. In a disposable source copy, changing both restored all eight speech comparisons within 0.000001 of independently decoded references. Land independent waveform tests from #39 alongside #2–3.
3. **Protect completeness before optimizing.** Read both links of chained Ogg, carry over unfinished live audio, and test gain and silent tails. The live decoder lost every word at 1% gain while offline decoding recovered the full sentence. Adding digital silence alone triggered new words.
4. **Treat first output as a separate metric.** On an open WAV pipe, first output appeared after 30 s of input by default, 60 s without VAD and only at EOF with email redaction. Preserve the existing temporary-storage policy. A trailing movie index still determines when arbitrary MP4 samples become decodable.
5. **Target the biggest repeated costs.** Reuse alignment, draft and beam workspaces first. Then reuse Mel and encoder output arrays. Compare allocated bytes, retained bytes, timing, transcript and word boundaries together.

## Reading the evidence

Each finding links to pinned source lines. Probe links open the raw observations. The [experiment notes](experiments.md) explain which controls were used, the exact fixtures and where results are inconclusive. Ranks are stable in the Markdown, CSV and browser views. The browser view filters locally.

## P0 · Critical

### 001 · Mask the exact text that will be published

Privacy · [Probe](offline.log) · [decode/redact.zig#L288](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/redact.zig#L288) · [decode/Transcriber.zig#L531](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L531) · [unicode.zig#L131](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/unicode.zig#L131)

An address or IP split before a dot can reappear intact. The matcher sees an inserted space. The final transcript removes it.

**Next step** — Use the same separator policy for matching and rendering, retaining a byte map to segments and words. Split addresses and IPs before every dot and rescan the transcript, JSON and captions.

### 002 · Correct negative ALAC predictor adaptation

Lossless audio · [Probe](ablation.log) · [audio/codecs/aac_decoder.zig#L1883](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1883) · [audio/codecs/aac_decoder.zig#L1889](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1889)

The negative ALAC prediction residual is driven farther from zero during adaptation. The 16 kHz mono reference diverged at sample 18 with −10.84 dB signal-to-error ratio. Correcting this branch alone restored that case.

**Next step** — Make the update sign-aware, including rounding. Require integer sample parity for both error signs and check independent decoded WAV references.

### 003 · Correct ALAC zero-run sign handling

Lossless audio · [Probe](ablation.log) · [audio/codecs/aac_decoder.zig#L1719](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1719) · [audio/codecs/aac_decoder.zig#L1825](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1825)

The ALAC zero-run sign modifier depends on the cookie max_run. All four 48 kHz speech encodes still failed after the predictor experiment. Changing the run decision as well restored all eight speech comparisons and the tone within 1e−6.

**Next step** — Separate the coding sentinel from the cookie parameter and verify the exact run rule against independent vectors. Include zero runs surrounding impulses, escapes and multiple channel counts.

## P1 · High

### 004 · Read all chained Ogg links

Container coverage · [Probe](formats.log) · [audio/formats/ogg.zig#L761](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L761) · [audio/formats/ogg.zig#L785](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L785) · [audio/formats/ogg.zig#L686](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L686)

Chained Opus returned 79513 samples instead of 159026 with no error. The Vorbis chain also stopped at its first link. Both reader and byte paths bind to a single serial.

**Next step** — Reset codec, pre-skip and granule counters on sequential links. Distinguish multiplexing from chaining, and test two differently spoken links.

### 005 · Recover unfinished live decodes

Live speech · [Probe](live.log) · [decode/stream.zig#L355](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L355) · [decode/stream.zig#L322](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L322) · [decode/decoder.zig#L655](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L655)

A live result that fills the token budget is treated as complete. With max_tokens=4 only four of 16 words survived, followed by an empty successful flush.

**Next step** — Track consumed audio at a verified boundary, retry smaller windows when no boundary exists and fail explicitly if impossible. Compare all 16 words across budgets.

### 006 · Preserve quiet speech in live mode

Live speech · [Probe](live.log) · [decode/stream.zig#L195](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L195) · [decode/stream.zig#L320](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L320)

The absolute 0.004 RMS gate discarded all speech at 1% gain. A louder version of the same clip returned all 16 words. The offline path recovered all 16 words at 1% gain, with or without VAD.

**Next step** — Offer adaptive noise-floor gating and expose threshold controls. Sweep gain, noise and pure silence, measuring deletions and false speech.

### 007 · Suppress hallucinations on silent tails

Accuracy · [Probe](tails.log) · [decode/Transcriber.zig#L364](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L364) · [decode/Transcriber.zig#L387](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L387) · [decode/Transcriber.zig#L289](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L289)

Adding silence after the same speech introduced “And” with default VAD and “Thank you.” over 4.76–30 s without VAD. Disabling previous-text conditioning removed “Thank you.” in all four long trials.

**Next step** — Evaluate speech evidence in the residual after a timestamp cut. Gate history on low-evidence tails. Sweep silent padding and ensure a real quiet final word survives.

### 008 · Protect variable-length card numbers

Privacy · [Probe](edges.log) · [decode/redact.zig#L70](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/redact.zig#L70) · [decode/redact.zig#L157](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/redact.zig#L157)

Card matching requires exactly 16 digits. With phone and card enabled, the 15-digit test number exposed its last five digits after a phone placeholder.

**Next step** — Recognize supported card lengths and separators before resolving overlaps. Check 13–19 digits with privacy-preserving test numbers and all split points.

### 009 · Reject unsupported Moonshine translation

Moonshine · [Probe](moon.log) · [main.zig#L235](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L235) · [main.zig#L483](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L483) · [main.zig#L500](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L500)

The translate command succeeded with Moonshine but returned task=transcribe and ordinary English transcription.

**Next step** — Validate task support before consuming audio. Return a clear unsupported-task result until a translation route is available.

### 010 · Honor MP4 edit lists and encoder delay

Container timing · [Probe](formats.log) · [audio/codecs/aac_decoder.zig#L1628](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1628) · [audio/codecs/aac_decoder.zig#L2160](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2160)

MP4 edit entries are parsed but never applied. The speech M4A had a 341-sample positive lag relative to FFmpeg and ran 359 samples long. A copied edit showed 53 samples of lag.

**Next step** — Map edit and media time scales to sample spans before resampling. Verify priming, leading gaps, multiple edits and tail trim for files and pipes.

### 011 · Decode fragmented MP4 from bytes

Container coverage · [Probe](formats.log) · [audio/codecs/aac_decoder.zig#L2112](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2112) · [audio/codecs/aac_decoder.zig#L2133](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2133) · [audio/ingest.zig#L288](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L288)

Fragmented M4A succeeded via file and stdin but failed as bytes on both generated speech and the bundled fixture. HTTP uploads and the C byte API use this path.

**Next step** — Use the same fragment walker with an in-memory reader. Require matching PCM for bytes, files, pipes, Bun and HTTP.

### 012 · Keep undecided words across rotation

Live speech · [Probe](live.log) · [decode/stream.zig#L201](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L201) · [decode/stream.zig#L348](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L348)

The maximum-window path commits the unstable suffix and hides the overlap from cross-attention. At 2 s, “lazy dog” became the irrevocable “laser”.

**Next step** — Commit to an aligned stable boundary and keep undecided audio visible to cross-attention. Sweep a word across the rotation point.

### 013 · Publish redacted segments as soon as safe

Latency · [Probe](edges.log) · [decode/Transcriber.zig#L93](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L93) · [decode/redact.zig#L281](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/redact.zig#L281)

Redaction held back all 31 test segments, then released 16 at once. At 10 s per segment the first release would take over five minutes.

**Next step** — Compute the longest unresolved match per category, emit safe prefixes promptly and compare all boundary splits against batch masking.

### 014 · Avoid two-window waits without VAD

Latency · [Probe](gate.log) · [audio/ingest.zig#L770](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L770) · [audio/windows.zig#L38](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L38) · [audio/windows.zig#L60](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L60)

The CLI with VAD off emitted nothing at 31 or 59 s, then emitted at 60 s. Its first 30 s conditioning block is 400 samples short of the segmentation trigger. The next block can wait another 30 s.

**Next step** — Release the necessary lookahead as soon as available or coordinate window ownership. With a pipe paused at 31 s, check the callback before closing stdin.

### 015 · Advance VAD before the next full window

Latency · [Probe](edges.log) · [audio/windows.zig#L38](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L38) · [audio/windows.zig#L90](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L90)

Default VAD can hold a completed turn until the next 30 s inspection. A burst ending at 29.25 s produced its first region at 60 s in the window probe.

**Next step** — Advance the VAD frontier at short sample intervals with bounded cached statistics. Measure first callback delay after a known pause.

### 016 · Remove the 30-second preprocessing barrier

Latency · [Probe](gate.log) · [audio/ingest.zig#L111](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L111) · [audio/ingest.zig#L765](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L765) · [main.zig#L159](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L159)

Any preprocessing switch introduces a full 30 s barrier. The CLI always enables DC removal, so even Moonshine’s 10 s window waits for 30 s or EOF.

**Next step** — Provide a continuous DC/high-pass path and a defined rolling level-control policy. Check first nonempty output before 11 s for Moonshine on an open pipe.

### 017 · Recover audio after a repetition stop

Accuracy · Source · [decode/decoder.zig#L634](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L634) · [decode/decoder.zig#L655](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L655) · [decode/Transcriber.zig#L371](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L371)

A repetition stop below the token cap does not set reached_limit. If all retries loop and no complete timestamp survives, the entire remaining audio can be advanced.

**Next step** — Represent repetition as a separate incomplete stop. Verify recovery on looping prefixes followed by a unique final phrase.

### 018 · Handle unusable timestamp advances

Accuracy · Source · [decode/decoder.zig#L99](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L99) · [decode/Transcriber.zig#L364](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L364) · [decode/Transcriber.zig#L371](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L371)

A timestamp boundary that leaves under 400 samples, or consumes under 400, suppresses the token-limit retry even when the returned boundary is unusable.

**Next step** — Track whether a valid cursor advance actually happened. Exercise a 20 ms boundary at the token cap with further unverified text.

### 019 · Interrupt a blocked MP4 pipe read

Cancellation · Source · [audio/codecs/aac_decoder.zig#L2392](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2392) · [audio/codecs/aac_decoder.zig#L2372](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2372) · [audio/codecs/aac_decoder.zig#L2302](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2302)

Atomic cancellation checks surround blocking I/O. A starved pipe inside fillMore or readSliceAll can keep the decoder and the scratch descriptor live indefinitely after the flag changes.

**Next step** — Offer an interruptible reader or I/O cancellation handle and check between bounded transfers. Stall a producer mid-packet and require prompt cancellation without EOF.

### 020 · Stop on live output failure

Reliability · Source · [main.zig#L167](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L167) · [main.zig#L171](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L171) · [main.zig#L172](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L172)

The live CLI ignores both output write and flush failures. A failed destination can lose text while inference continues consuming input.

**Next step** — Propagate callback failure with cancellation and a final write diagnostic. Close the downstream pipe after the first line and assert input stops.

### 021 · Define recovery after a failed live push

Reliability · Source · [decode/stream.zig#L177](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L177) · [decode/stream.zig#L238](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L238) · [decode/stream.zig#L305](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L305)

A failed push can leave advanced PCM, confirmed-prefix and privacy state while its local committed buffer is destroyed. Retrying the same chunk can duplicate audio or lose text.

**Next step** — Make partial failure terminal until reset or expose consumed counts with transactional publication. Inject failures before and after confirmation.

### 022 · Bound the private text suffix

Privacy · [Probe](edges.log) · [decode/redact.zig#L190](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/redact.zig#L190) · [decode/redact.zig#L201](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/redact.zig#L201) · [decode/stream.zig#L305](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L305)

The rolling privacy buffer has no safe release boundary for a long unbroken ASCII token. All 65536 bytes stayed pending. Continued input in the same token can increase retained memory and rescanning cost.

**Next step** — Define a bounded fail-closed policy for long possible matches and incremental scan state. Stress long URLs, punctuation runs and words while monitoring retained bytes.

### 023 · Limit aggregate upload memory

HTTP memory · Source · [server.zig#L24](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L24) · [server.zig#L48](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L48) · [server.zig#L51](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L51) · [server.zig#L381](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L381)

The queue limits job count rather than retained bytes. Six pending plus three active 128 MiB bodies could represent 1,152 MiB of input alone if all slots fill.

**Next step** — Reserve a global byte and active-workspace budget before accepting large uploads. Test concurrent slow clients and account for releases on all exits.

### 024 · Accept incremental HTTP audio uploads

HTTP streaming · Source · [server.zig#L381](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L381) · [server.zig#L786](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L786) · [server.zig#L958](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L958)

The server accepts a completed request body before decoding. SSE streams responses only, so the first transcript cannot arrive while the client is still uploading.

**Next step** — Add a bounded incremental upload API with multipart boundary parsing or a raw audio stream. Verify a delta before the client sends the final bytes.

### 025 · Offer bounded SSE completion

HTTP memory · Source · [server.zig#L553](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L553) · [server.zig#L556](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L556) · [server.zig#L953](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L953) · [decode/Transcriber.zig#L100](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L100)

SSE retains the whole transcript for the final event, renders full verbose JSON then copies it into another buffer. Peak output storage grows with recording length.

**Next step** — Offer an explicit delta-only mode with summary completion. Stream serialization for the existing full-result contract. Measure memory over many segments.

### 026 · Bound Ogg packet scratch on byte input

Memory · Source · [audio/formats/ogg.zig#L722](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L722) · [audio/formats/ogg.zig#L812](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L812) · [audio/ingest.zig#L288](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L288)

The byte-based Ogg packet assembler appends continued data without the reader’s 16 MiB packet cap. Extra scratch can grow with the uploaded packet.

**Next step** — Share the bounded assembler and skip large metadata incrementally. Check a continued packet crossing the cap through both public surfaces.

### 027 · Detect disconnects before first output

HTTP cancellation · Source · [server.zig#L501](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L501) · [server.zig#L537](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L537) · [server.zig#L954](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L954)

Disconnect detection depends on writing an event. A client that leaves before the first segment can consume a full inference pass. Non-SSE requests do not get this cancellation flag.

**Next step** — Wire connection lifetime into queued and running jobs independently of emitted text. Disconnect before first output and during long redaction holds.

### 028 · Apply backpressure to SSE bursts

HTTP reliability · Source · [server.zig#L491](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L491) · [server.zig#L478](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L478) · [decode/Transcriber.zig#L96](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L96)

A 32-entry queue cancels transcription immediately when full. A single publication burst can fill it before the writer is scheduled, even for a responsive client.

**Next step** — Use bounded flow control outside the inference lock. Schedule a burst of 33 or more deltas, test a fast reader and verify a slow-reader deadline.

### 029 · Keep SSE deltas consistent with final text

HTTP accuracy · Source · [server.zig#L485](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L485) · [decode/Transcriber.zig#L531](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L531)

SSE prepends a space to every segment after the first, while final text uses Unicode-aware joining. Concatenated deltas can differ from the completed transcript.

**Next step** — Share separator state between SSE and transcript assembly. Require byte-identical text for punctuation, CJK and mixed scripts.

### 030 · Continue into hybrid MP4 fragments

Container coverage · Source · [audio/codecs/aac_decoder.zig#L1332](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1332) · [audio/codecs/aac_decoder.zig#L1336](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1336)

A movie with ordinary initial samples followed by movie fragments stops at sample_count. Fragment iteration only runs when the initial table is empty.

**Next step** — Transition from the initial sample table to subsequent fragments when indicated. Verify a hybrid recording retains a distinct final phrase.

### 031 · Apply speaker counts at recording scope

Diarization · Source · [decode/diarize.zig#L459](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/diarize.zig#L459) · [decode/diarize.zig#L545](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/diarize.zig#L545) · [decode/diarize.zig#L607](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/diarize.zig#L607)

A recording-level fixed speaker count is imposed independently on each local window. A single uninterrupted speaker can be split into multiple forced groups.

**Next step** — Treat the global count as a cross-window constraint. Test A-only, B-only and mixed windows and report speaker confusion and false switches.

### 032 · Reuse alignment caches and scratch

Performance · [Probe](allocations.log) · [decode/Transcriber.zig#L696](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L696) · [decode/Transcriber.zig#L708](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L708) · [model/Engine.zig#L315](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/Engine.zig#L315)

Warmed word timing cost 6,857,285 allocated bytes per region versus 758,231 for greedy. Alignment allocates a full text-context self-cache and a temporary decode workspace for a short sequence.

**Next step** — Reuse session alignment scratch and size it to the teacher-forced sequence. Compare alignment outputs and cumulative allocation bytes on repeated short regions.

### 033 · Reuse draft decoder state

Performance · [Probe](allocations.log) · [decode/decoder.zig#L686](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L686) · [decode/decoder.zig#L689](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L689) · [decode/decoder.zig#L694](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L694)

Speculation allocated 8,497,403 bytes on each warm region. The draft self-cache, logits and decode workspace are constructed per attempt. The experiment used the same model to isolate setup.

**Next step** — Keep bounded reusable draft scratch in the session. Check greedy output parity and allocation traffic on accepted and rejected drafts.

### 034 · Retain bounded beam scratch

Performance · [Probe](allocations.log) · [decode/decoder.zig#L896](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L896) · [decode/decoder.zig#L907](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L907) · [decode/decoder.zig#L964](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L964)

Beam width three allocated 4,121,495 bytes and made 61 allocations per warm region versus 10 allocations for greedy. Scores and suffix caches are discarded after each search.

**Next step** — Retain reusable beam workspace keyed by geometry, with a cap for idle sessions. Test repeated widths 1, 3 and 8 and teardown.

## P2 · Medium

### 035 · Honor short speech bursts on flush

Live speech · Source · [decode/stream.zig#L320](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L320) · [decode/stream.zig#L192](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L192)

Flush uses whole-active-buffer RMS instead of the short-frame activity decision. A short voiced tail inside long quiet audio can miss its last decode even after activity was detected.

**Next step** — Respect pending frame activity at flush. Compare a brief voiced ending before and just after the step boundary.

### 036 · Honor Moonshine language and search requests

Moonshine · [Probe](moon.log) · [main.zig#L235](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L235) · [main.zig#L483](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L483) · [main.zig#L499](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L499)

An explicit French language request and beam width three silently yielded the same greedy English result with probability 1. The confidence is hard-coded.

**Next step** — Validate model capabilities, reject unsupported language and search options, and distinguish fixed model language from measured confidence.

### 037 · Reject zero token budgets

Accuracy · [Probe](offline.log) · [decode/decoder.zig#L462](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L462) · [decode/Transcriber.zig#L197](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L197)

A zero token budget returns a successful empty transcript even for clear speech, after running the encoder.

**Next step** — Reject zero at option validation or provide an explicit metadata-only operation. Verify no PCM is read for invalid settings.

### 038 · Stabilize cuts around 30 seconds

Segmentation · [Probe](edges.log) · [audio/windows.zig#L38](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L38) · [audio/windows.zig#L61](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L61)

Without VAD, one extra sample beyond 30 s changes the split from one region to two 15 s regions. At 30 s + 400 samples, it switches back to a 30 s region and 25 ms tail.

**Next step** — Reserve a consistent end overlap or move the cut to a nearby pause. Test 479999–480401 samples with words near 15 s and 30 s.

### 039 · Use independent lossless audio references

Codec coverage · [Probe](lossless.log) · [audio/audio.zig#L1196](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/audio.zig#L1196) · [audio/audio.zig#L1201](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/audio.zig#L1201) · [audio/codecs/aac_decoder.zig#L2146](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2146)

The replay test’s ALAC reference uses the same decoder. All input paths agreed on incorrect audio, including the bundled tone with −12.39 dB signal-to-error ratio against FLAC.

**Next step** — Store independent PCM digests or vectors alongside fixtures and compare decoded samples before and after downmix, including mono, stereo and 24-bit input.

### 040 · Stabilize the first post-slide hypothesis

Live speech · [Lead](live.log) · [decode/stream.zig#L360](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L360) · [decode/stream.zig#L390](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L390) · [decode/stream.zig#L412](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L412)

After the first slide on three concatenated utterances the tentative text went blank, looped and recovered late. This is a stability issue on this fixture. The final words recovered.

**Next step** — Trace alignment, prefix and prompt separately with sliding enabled and disabled. Bound time to reconfirm the second utterance and count revisions.

### 041 · Report unavailable Moonshine annotations

Moonshine · [Probe](moon.log) · [main.zig#L483](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L483) · [main.zig#L507](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L507) · [model/MoonshineModel.zig#L548](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/MoonshineModel.zig#L548)

Requesting word timestamps and diarization returned success with no words and no speaker labels.

**Next step** — Implement supported annotations or fail at argument parsing. Cover both flags individually and together, including subtitle exports.

### 042 · Trim final WebM Opus padding

Container timing · [Probe](formats.log) · [audio/formats/matroska.zig#L575](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/matroska.zig#L575) · [audio/formats/matroska.zig#L587](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/matroska.zig#L587) · [audio/audio.zig#L414](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/audio.zig#L414)

WebM Opus retained 63 extra output samples on speech and 56 on the tone. The iterator returns the block without processing the enclosing group’s final discard padding.

**Next step** — Resolve BlockGroup padding before releasing the affected samples. Test positive and negative padding and compare end timestamps.

### 043 · Carry long VAD onsets across trims

Segmentation · Source · [audio/windows.zig#L84](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L84) · [audio/windows.zig#L97](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L97) · [audio/vad.zig#L215](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/vad.zig#L215)

VAD accepts durations longer than the model context but caps its retained guard at one context. An onset that needs more evidence than the retained history can be lost.

**Next step** — Carry pending onset and hangover counters across trims or reject unrepresentable settings at session creation. Test a 65 s minimum with uninterrupted speech.

### 044 · Define language switching across windows

Accuracy · Source · [decode/Transcriber.zig#L338](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L338) · [decode/Transcriber.zig#L381](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L381) · [decode/decoder.zig#L449](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L449)

Auto language detection runs on every window but the transcript reports one language. Later language switches can change the prompt while metadata still describes the first window.

**Next step** — Define per-recording versus per-window policy. Cache stable decisions and expose changes with confidence when switching is enabled.

### 045 · Limit repeated work on live observations

Performance · Source · [decode/stream.zig#L335](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L335) · [decode/stream.zig#L349](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L349) · [decode/stream.zig#L361](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L361)

Each observation re-encodes all retained PCM, reprojects the visible cross-cache and may repeat a teacher-forced alignment pass even when no cut can advance.

**Next step** — Instrument repeat frames and alignment attempts. Schedule alignment on newly confirmed text and minimum usable audio progress. Require transcript parity.

### 046 · Reuse Mel and encoder output storage

Performance · [Probe](allocations.log) · [audio/mel.zig#L203](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/mel.zig#L203) · [model/Engine.zig#L183](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/Engine.zig#L183) · [decode/Transcriber.zig#L300](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L300)

Even warm greedy inference allocates the Mel matrix and encoded hidden output each region. At 348 encoder rows, these two f32 arrays alone account for 757,248 of 758,231 requested bytes.

**Next step** — Add caller-owned output slices to the prepared Mel and encoder APIs. Keep convenience owning wrappers and verify warm allocation bytes and numerical identity.

### 047 · Budget decoded duration as well as bytes

Resource limits · [Probe](edges.log) · [audio/ingest.zig#L946](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L946) · [audio/ingest.zig#L995](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L995) · [audio/ingest.zig#L232](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L232)

The PCM converter and WAV header accept any positive rate. One sample at 1 Hz generated 16000 output samples on finish, so a small container can represent hours of work. The HTTP raw query separately enforces 8–384 kHz.

**Next step** — Define supported rates and enforce decoded-duration and compute budgets before inference. Keep unusual rates opt-in for library callers.

### 048 · Offer a temporary storage budget

Disk use · Source · [audio/codecs/aac_decoder.zig#L2294](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2294) · [audio/codecs/aac_decoder.zig#L2306](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2306) · [audio/codecs/aac_decoder.zig#L2517](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2517)

A non-seekable pre-index mdat has no configurable scratch byte ceiling. A missing or late index can consume available storage, including unrelated video payload.

**Next step** — Expose an optional scratch quota and byte counters. Fail with a distinct error and verify handle reclamation without changing the default input policy.

### 049 · Protect live updates across FFI allocation failure

C and Bun · Source · [capi.zig#L892](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L892) · [capi.zig#L896](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L896) · [capi.zig#L929](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L929) · [capi.zig#L933](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L933)

An allocation failure while wrapping a successful update loses already consumed audio and text. Flush can reset the resampler and session before the wrapper succeeds.

**Next step** — Reserve result storage before irreversible transitions or keep a retrievable pending update. Inject allocation failure during push and flush.

### 050 · Preserve fragment timeline gaps

Container timing · Source · [audio/codecs/aac_decoder.zig#L2435](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2435) · [audio/codecs/aac_decoder.zig#L2457](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2457) · [audio/codecs/aac_decoder.zig#L2489](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2489)

The fragment reader locates payloads by size and offset but does not apply decode-time gaps. Discontinuous fragments are concatenated on a shorter timeline.

**Next step** — Track decode timestamps and sample durations. Map discontinuities into timestamp offsets or report unsupported timelines. Test a known gap.

### 051 · Share WebM delay and gain semantics

Container accuracy · Source · [audio/audio.zig#L430](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/audio.zig#L430) · [audio/formats/matroska.zig#L557](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/matroska.zig#L557) · [audio/audio.zig#L414](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/audio.zig#L414)

The WebM byte decoder hard-codes 312 samples of pre-skip, whereas the reader uses the track header. Both supply unity gain.

**Next step** — Parse and apply the same track delay and output gain semantics on both paths. Test nonstandard delay and nonzero gain.

### 052 · Validate advertised AAC profiles

Container accuracy · Source · [audio/codecs/aac_decoder.zig#L2153](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2153) · [audio/codecs/aac_decoder.zig#L1144](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1144)

Several AAC object types pass validation while the raw decoder initializes LC. Signaling for SBR and PS is parsed without a corresponding branch here. Profile-dependent audio needs independent verification.

**Next step** — Test HE-AAC, PS and other accepted profiles for duration, rate and channels. Implement each advertised extension or reject it explicitly until supported.

### 053 · Bound Whisper cancellation latency

Cancellation · Source · [decode/Transcriber.zig#L287](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L287) · [decode/Transcriber.zig#L305](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L305) · [decode/Transcriber.zig#L325](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L325) · [decode/decoder.zig#L486](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L486)

A cancellation during Whisper encoding can still run cross-projection, draft encoding, detection and prefill before the attempt loop checks the flag.

**Next step** — Add checkpoints across heavy stage boundaries and inside long layer loops. Trigger cancellation from each stage and measure stop latency.

### 054 · Cancel Moonshine inside retries

Cancellation · Source · [model/MoonshineModel.zig#L532](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/MoonshineModel.zig#L532) · [model/MoonshineModel.zig#L538](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/MoonshineModel.zig#L538) · [model/MoonshineModel.zig#L628](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/MoonshineModel.zig#L628)

Moonshine checks cancellation before entering its retry loop. The full token loop and successive smaller windows do not receive the flag.

**Next step** — Thread cancellation through encoding, token steps and retries. Cancel during the first token of a retrying window and assert prompt teardown.

### 055 · Schedule concurrent inference fairly

HTTP throughput · Source · [server.zig#L616](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L616) · [server.zig#L627](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L627) · [server.zig#L666](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L666)

One inference mutex covers every push and finish. A push can process several spans, retries and callbacks while other sessions wait, including short detect requests.

**Next step** — Schedule fair bounded units with a shared compute budget. Measure p95 latency for a short job queued behind a long one and track memory.

### 056 · Identify approximate word timing

Accuracy · Source · [decode/Transcriber.zig#L689](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L689) · [decode/Transcriber.zig#L711](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L711)

If there are no alignment heads or the sequence is too long, word timing silently takes the no-head path. Consumers cannot distinguish fallback timing from attention-based timing.

**Next step** — Expose alignment provenance and confidence. Chunk long alignment sequences with overlap and compare forced fallback output.

### 057 · Preserve usable word durations at cuts

Accuracy · Source · [decode/Transcriber.zig#L731](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L731) · [decode/Transcriber.zig#L732](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L732) · [decode/align.zig#L396](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/align.zig#L396)

Word times are independently clipped after DTW and duration adjustment. A whole out-of-range word can collapse to zero duration at the segment edge.

**Next step** — Fit word boundaries jointly with monotonic constraints and surface insufficient time explicitly. Test dense words around a timestamp split.

### 058 · Exclude failed hypotheses from history

Accuracy · Source · [decode/decoder.zig#L659](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L659) · [decode/Transcriber.zig#L388](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L388)

A failed quality gate can still feed the next window. The rollback bit tests temperature and repetition, missing a low-confidence or overcompressed final choice at low temperature.

**Next step** — Separate quality failure from sampling temperature. Reject poisoned history and test a noisy turn followed by clean speech.

### 059 · Keep prompts consistent with confirmed text

Accuracy · Source · [decode/stream.zig#L254](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L254) · [decode/stream.zig#L357](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L357) · [decode/stream.zig#L225](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L225)

Streaming remembers current model IDs after reconciling a revised prefix with immutable published text. Future prompts can contain different words from the user’s transcript.

**Next step** — Track IDs corresponding to the accepted text, retokenizing only repaired spans. Inspect the next prompt after a prefix correction.

### 060 · Require evidence before discarding revisions

Accuracy · Source · [decode/stream.zig#L458](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L458) · [decode/stream.zig#L469](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L469)

When the alignment search finds no shared ending, it discards as many new units as the old prefix contained. A fresh shorter hypothesis can disappear entirely.

**Next step** — Require a supported anchor or defer reconciliation. Test disjoint, shorter hypotheses and repeated words.

### 061 · Expose beam exhaustion despite early endings

Accuracy · Source · [decode/decoder.zig#L1072](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L1072) · [decode/decoder.zig#L1082](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L1082) · [decode/decoder.zig#L1110](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L1110)

At the beam step limit, any finished path makes all unfinished paths ineligible and suppresses the limit signal. A weak early ending can hide a strong incomplete continuation.

**Next step** — Track residual beam quality and exhaustion separately from completion. Use deterministic logits with a premature EOT and a higher-scoring live prefix.

### 062 · Protect speech during downmix

Accuracy · Source · [audio/ingest.zig#L370](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L370) · [audio/ingest.zig#L387](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L387) · [audio/ingest.zig#L706](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L706)

Equal-weight downmix can cancel opposite-phase stereo speech and dilute a dialogue center channel with surround or LFE content.

**Next step** — Provide channel selection and layout-aware mixing with an explicit phase-safe option. Compare anti-phase, center-only and ordinary stereo speech.

### 063 · Cancel during non-audio metadata skips

Cancellation · Source · [audio/ingest.zig#L229](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L229) · [audio/ingest.zig#L184](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L184) · [audio/formats/matroska.zig#L568](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/matroska.zig#L568)

Outside the MP4 pipe path large skipped metadata and non-audio blocks can bypass the consumer flag until the next PCM emission.

**Next step** — Pass cancellation into demux and bounded skip operations. Stop during a long header or skipped track and count bytes consumed after the request.

### 064 · Capture only useful alignment rows

Performance · Source · [decode/Transcriber.zig#L698](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L698) · [decode/Transcriber.zig#L709](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L709) · [decode/align.zig#L73](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/align.zig#L73)

Alignment materializes every selected head over every decoder position and the entire padded encoder, then consumes only the useful submatrix.

**Next step** — Accumulate normalized selected rows or capture a compact strided submatrix. Verify DTW paths against the full implementation on long and heavily padded clips.

### 065 · Reuse Moonshine workspaces across retries

Performance · Source · [model/MoonshineModel.zig#L538](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/MoonshineModel.zig#L538) · [model/MoonshineModel.zig#L604](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/MoonshineModel.zig#L604) · [model/MoonshineModel.zig#L623](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/MoonshineModel.zig#L623)

Moonshine recreates its encoder workspace, both attention caches, logits and decoder workspace for every window and smaller retry.

**Next step** — Give WindowDecoder reusable workspace and explicit logical resets. Benchmark steady 10 s turns and forced token-budget retries.

### 066 · Expose incremental encoded input through FFI

C and Bun · Source · [capi.zig#L718](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L718) · [capi.zig#L880](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L880) · [capi.zig#L901](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L901) · [ts/index.ts#L448](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/ts/index.ts#L448)

The live ABI accepts only PCM. Compressed uploads via Bun require a complete byte array or a filesystem path and offer no incremental encoded-input callbacks.

**Next step** — Expose reader and segment-callback APIs with explicit buffer lifetimes and cancellation. Verify incremental FLAC and MP4 with bounded input memory.

### 067 · Expose live privacy controls in C and Bun

C and Bun · Source · [capi.zig#L817](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L817) · [capi.zig#L843](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L843) · [ts/index.ts#L485](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/ts/index.ts#L485)

C and Bun live options lack redaction and silence-threshold controls even though the Zig and CLI paths expose different subsets. A caller cannot enable the same privacy policy at the live ABI.

**Next step** — Add versioned options with owned configuration and parity tests for masked tentative text, final output and low-gain speech.

### 068 · Avoid duplicate native and JSON results

C and Bun · Source · [capi.zig#L438](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L438) · [capi.zig#L440](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L440) · [capi.zig#L466](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L466) · [ts/index.ts#L330](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/ts/index.ts#L330)

The C result eagerly builds verbose JSON, duplicates it, then allocates strings for segments and words. Bun immediately parses JSON and frees the native representation.

**Next step** — Offer a JSON-only ownership transfer and a native-only result option. Measure peak output bytes and copies on a word-heavy recording.

### 069 · Stop cloning unchanged tentative text

Performance · [Probe](live.log) · [decode/stream.zig#L301](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L301) · [capi.zig#L862](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/capi.zig#L862) · [main.zig#L648](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L648)

The same tentative text is duplicated for each input call. Twenty-millisecond pushes returned 3600 tentative bytes versus 87 for large pushes with the same final transcript. Allocations rose from 104 to 299 in a separate instrumented run.

**Next step** — Expose versioned borrowed snapshots or a changed flag. Measure allocation count for 249 callbacks with only four decode ticks.

### 070 · Resolve speaker identities jointly

Diarization · Source · [decode/diarize.zig#L370](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/diarize.zig#L370) · [decode/diarize.zig#L374](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/diarize.zig#L374) · [decode/diarize.zig#L386](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/diarize.zig#L386)

Persistent speaker assignment is greedy and excludes already chosen IDs, so a weak early match can claim a stronger later speaker’s identity.

**Next step** — Use a small global assignment over the local-to-persistent similarity matrix. Permute cluster order and require identical mappings.

### 071 · Bound cross-cache replacement traffic

Performance · Source · [decode/Transcriber.zig#L310](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L310) · [decode/Transcriber.zig#L327](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L327)

Above 512 frames, offline cross-cache growth uses the exact next length. Slowly increasing spans repeatedly replace both key and value buffers while the old allocation remains live.

**Next step** — Grow in bounded buckets up to model capacity, with a low-memory policy. Count reallocations and peak simultaneous bytes across an increasing-duration sweep.

### 072 · Reuse features after timestamp rewinds

Performance · Source · [decode/Transcriber.zig#L364](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L364) · [decode/Transcriber.zig#L300](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L300) · [audio/mel.zig#L219](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/mel.zig#L219)

A timestamp cut can make the next iteration recompute features on the same audio suffix. The offline region loop does not share the live raw-frame cache.

**Next step** — Reuse interior feature rows only on matching sample grids and recompute both reflected edges and normalization. Count FFTs and compare scores.

### 073 · Share workers across independent requests

Performance · Source · [tensor/thread_pool.zig#L161](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/tensor/thread_pool.zig#L161) · [tensor/thread_pool.zig#L162](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/tensor/thread_pool.zig#L162) · [main.zig#L300](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L300)

The process-wide dispatch try-lock cannot distinguish nested calls from unrelated concurrent requests. A competing job drops to inline work for that operation.

**Next step** — Separate recursive from independent dispatch and use fair worker quotas. Measure throughput and tail latency at several batch job counts.

### 074 · Reduce Metal synchronization and copies

Performance · Source · [tensor/metal.zig#L783](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/tensor/metal.zig#L783) · [tensor/metal.zig#L908](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/tensor/metal.zig#L908) · [tensor/metal.zig#L951](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/tensor/metal.zig#L951) · [tensor/metal.zig#L958](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/tensor/metal.zig#L958)

Each Metal projection still uploads input, waits for completion and copies output back. Consecutive supported operations cannot keep intermediate activations on device through this interface.

**Next step** — Prototype command batching for compatible projection groups. Measure transfers, waits and total encoder time on Apple hardware, requiring scalar parity.

### 075 · Batch best-of candidates within a budget

Performance · Source · [decode/decoder.zig#L496](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L496) · [decode/decoder.zig#L497](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L497) · [decode/decoder.zig#L601](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L601)

Best-of sampling runs all candidates serially despite sharing prefill and cross keys. Up to 32 candidates can be selected per positive-temperature attempt.

**Next step** — Batch a memory-bounded set of independent sample rows and retain per-candidate random streams. Compare score ranking and throughput.

### 076 · Unify short-clip duration decisions

Segmentation · [Probe](edges.log) · [audio/vad.zig#L50](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/vad.zig#L50) · [audio/vad.zig#L165](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/vad.zig#L165) · [audio/vad.zig#L199](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/vad.zig#L199)

479 active samples produced speech while 480 produced none. With the default 250 ms minimum, 4000 samples also failed and 4320 passed.

**Next step** — Apply minimum duration to covered samples, including frame support, with one consistent short-clip policy. Sweep around both boundaries.

### 077 · Keep the noise estimate stable at seams

Segmentation · Source · [audio/windows.zig#L78](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L78) · [audio/vad.zig#L132](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/vad.zig#L132) · [audio/vad.zig#L154](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/vad.zig#L154)

The spectral VAD recomputes noise percentiles over retained audio plus a fresh window. Future loud sound can change whether an earlier quiet onset survives.

**Next step** — Use explicit running noise statistics and commit hysteresis. Measure recall with a weak onset before a strong neighboring speaker.

### 078 · Report undetected language on silence

Accuracy · Source · [decode/Transcriber.zig#L213](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L213) · [decode/Transcriber.zig#L545](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L545)

A no-speech result before any decode starts with language probability 1 and a default or literal requested language, even “auto”.

**Next step** — Represent undetected language explicitly. Check all-silence JSON for multilingual and English-only models.

### 079 · Match contacts with ASR spacing

Privacy · [Probe](edges.log) · [decode/redact.zig#L67](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/redact.zig#L67) · [decode/redact.zig#L72](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/redact.zig#L72)

Email and URL patterns miss common ASR spacing such as “alice @example.com” and “https:// host.test”. This differs from rejoining punctuation after masking.

**Next step** — Construct a conservative normalized matching view with offsets back to original characters. Test both deliberately spaced contacts and ordinary prose for false positives.

### 080 · Resolve implicit fragment offsets

Container coverage · Source · [audio/codecs/aac_decoder.zig#L2433](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2433) · [audio/codecs/aac_decoder.zig#L2455](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2455)

When no base offset is given the code always uses the moof start, and a run without a data offset falls back to the current reader position. Implicit bases can point elsewhere.

**Next step** — Resolve implicit bases using track-fragment order and preceding run extents. Verify audio after an interleaved track with omitted offsets.

### 081 · Support compact MP4 size tables and description changes

Container coverage · Source · [audio/codecs/aac_decoder.zig#L1564](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1564) · [audio/codecs/aac_decoder.zig#L1575](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1575) · [audio/codecs/aac_decoder.zig#L1349](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1349)

The sample table reader handles stsz and uses samples-per-chunk without switching sample descriptions. Compact stz2 sizes and changing descriptions lack equivalent handling.

**Next step** — Support packed sizes and validate description indices. Exercise 4/8/16-bit sizes and a mid-track format transition.

### 082 · Decode laced WebM packets

Container coverage · Source · [audio/formats/matroska.zig#L588](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/matroska.zig#L588)

WebM rejects every lacing mode. This documented restriction excludes valid multi-packet speech blocks.

**Next step** — Decode Xiph, fixed and EBML lacing with bounded per-packet state. Compare output to the same unlaced packets.

### 083 · Preserve WebM timecode gaps

Container timing · Source · [audio/formats/matroska.zig#L587](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/matroska.zig#L587) · [audio/formats/matroska.zig#L578](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/matroska.zig#L578)

The block timecode is read past and cluster timing is discarded. Silence between disconnected recordings disappears from the reported clock.

**Next step** — Carry cluster time and signed deltas into a sample timeline. Check positive gaps and a negative relative block time.

### 084 · Reconcile short Vorbis clip timing

Accuracy · [Lead](formats.log) · [audio/codecs/vorbis_decoder.zig#L1897](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/vorbis_decoder.zig#L1897) · [audio/codecs/vorbis_decoder.zig#L1899](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/vorbis_decoder.zig#L1899)

The short Vorbis tone yielded 4971 samples versus the comparison decoder’s 5120. Longer speech agreed. This is a timing investigation, as reference padding policy may differ.

**Next step** — Compare first and last granules with a second decoder and known source duration. Establish the intended trim before changing PCM.

### 085 · Distinguish incomplete Ogg streams

Reliability · Source · [audio/formats/ogg.zig#L764](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L764) · [audio/formats/ogg.zig#L783](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L783) · [audio/formats/ogg.zig#L794](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L794)

The stream reader checks sequence and continuation but skips page CRC validation and accepts EOF between pages without a final EOS.

**Next step** — Expose strict integrity checks for complete recordings and explicit live-finalization semantics. Test truncated final pages and intentionally unfinished live feeds.

### 086 · Page large MP4 indexes

Memory · Source · [audio/codecs/aac_decoder.zig#L2347](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2347) · [audio/codecs/aac_decoder.zig#L2367](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2367)

The entire movie index must fit in 16 MiB even on a seekable file. Unrelated artwork or other tracks can exhaust the limit before audio tables are visited.

**Next step** — Walk nested boxes and skip unused metadata. Page large tables on seekable inputs, preserving the restriction on temporary storage for forward-only inputs.

### 087 · Validate saved MP4 payload extents

Disk use · Source · [audio/codecs/aac_decoder.zig#L2306](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2306) · [audio/codecs/aac_decoder.zig#L2383](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2383)

Replay tracks only base and end. Holes between mdat payloads fall inside that range and may read back as zeros instead of being rejected.

**Next step** — Validate reads against saved extents with bounded metadata. Test valid multi-box gaps and samples pointing into an unsaved box.

### 088 · Close the remaining POSIX creation gap

Reliability · Source · [audio/io/temporary.zig#L19](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/io/temporary.zig#L19) · [audio/io/temporary.zig#L25](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/io/temporary.zig#L25)

POSIX blocks cooperative cancellation during create/unlink, but an unlink failure or hard kill between the two calls can leave an empty named file. No media bytes are written before unlink succeeds.

**Next step** — Use anonymous creation where supported and best-effort rollback on unlink error. Fault-inject the failure and document the exact guarantee on remaining platforms.

### 089 · Handle multiple WAV payloads

Container coverage · Source · [audio/ingest.zig#L207](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L207) · [audio/ingest.zig#L236](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L236)

WAV decoding exits header scanning at the first data chunk and returns immediately after it. Additional PCM chunks are never visited.

**Next step** — Define support for multiple data chunks and wavl sequences. Validate total samples and explicitly reject unsupported layouts instead of quietly truncating.

### 090 · Interpret extended WAV formats consistently

Container accuracy · Source · [audio/ingest.zig#L216](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L216) · [audio/ingest.zig#L218](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L218) · [audio/ingest.zig#L235](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L235)

The streaming extensible WAV parser uses only the low 16 bits of the subtype. Valid-bit depth, subtype GUID and channel mask do not inform interpretation.

**Next step** — Validate the full GUID and valid bits. Propagate speaker layout and compare 24-in-32 and alternate layouts with byte decoding.

### 091 · Refine short speaker turns

Diarization · Source · [decode/Transcriber.zig#L586](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L586) · [decode/Transcriber.zig#L613](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L613) · [decode/Transcriber.zig#L621](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L621)

Speaker decisions come from overlapping 500 ms steps and are mapped to word midpoints. Short turns and mixed windows can be assigned to the wrong speaker.

**Next step** — Refine evidence at likely turn boundaries and retain uncertainty for overlaps. Measure short interjections separately from longer turns.

### 092 · Validate stream options before reading

CLI · [Probe](options.log) · [main.zig#L598](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L598) · [main.zig#L606](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L606) · [main.zig#L619](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/main.zig#L619) · [decode/stream.zig#L195](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L195)

Stream validation depends on whether inference starts. Invalid languages succeeded on silent input, rate zero succeeded on empty input and zero threads was accepted.

**Next step** — Validate the full configuration at construction. Require the same diagnostic for empty, silent and voiced input.

### 093 · Separate waiting time from compute

Observability · Source · [decode/Transcriber.zig#L214](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L214) · [decode/Transcriber.zig#L263](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L263) · [decode/Transcriber.zig#L535](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L535)

Processing time includes source waits and time queued on the server mutex. VAD timing also absorbs untimed work inside push such as callbacks, compression and redaction.

**Next step** — Report wall, input wait, queue time, active inference and publication separately. Inject a sleeping producer and callback and check attribution.

### 094 · Distinguish delivery from successful inference

Observability · Source · [server.zig#L965](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L965) · [server.zig#L970](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L970) · [server.zig#L592](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L592)

A streamed transcription is counted successful before final serialization and socket delivery. Writer failure does not revise this metric.

**Next step** — Track inference success separately from delivered responses, cancellation and slow-reader failure. Verify metrics when disconnecting during done.

### 095 · Offer nonblocking Bun inference

C and Bun · Source · [ts/index.ts#L442](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/ts/index.ts#L442) · [ts/index.ts#L461](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/ts/index.ts#L461) · [ts/index.ts#L531](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/ts/index.ts#L531)

Bun’s synchronous native calls block the caller through model inference or a full live re-decode, delaying other real-time work on the same event loop.

**Next step** — Provide an asynchronous worker-backed surface with bounded pending chunks. Measure timer jitter during long transcriptions.

### 096 · Prevent elapsed-time narrowing overflow

Reliability · Source · [decode/Transcriber.zig#L537](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L537) · [audio/windows.zig#L33](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L33)

Elapsed wall time narrows to u32 without the audio-length guard. A slow or paused source can exceed 49.7 wall days with a legal sample count, trapping in checked builds.

**Next step** — Keep elapsed milliseconds wide and use checked conversion at legacy boundaries. Inject a clock beyond the limit.

### 097 · Benchmark streaming behavior in CI

Measurement · Source · [bench/main.zig#L174](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/bench/main.zig#L174) · [bench/main.zig#L185](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/bench/main.zig#L185)

The microbenchmark suite has no rolling stream, decoder-window allocation or delayed-source scenario. Kernel improvements can coexist with large first-output regressions.

**Next step** — Add reproducible prefix latency, confirmed-text delay, revision count, retained bytes and allocation traffic to CI alongside WER and compute throughput.

## P3 · Lower

### 098 · Reduce duplicate sample validation

Performance · Source · [audio/ingest.zig#L75](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L75) · [audio/ingest.zig#L776](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L776) · [decode/Transcriber.zig#L259](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/Transcriber.zig#L259) · [audio/vad.zig#L44](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/vad.zig#L44)

Already checked PCM is rescanned at source, conditioning, session and VAD boundaries.

**Next step** — Keep public validation and propagate trusted finite blocks with cached peaks internally. Check nonfinite rejection at every public entry point.

### 099 · Vectorize live multichannel conversion

Performance · Source · [audio/ingest.zig#L964](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L964) · [audio/ingest.zig#L967](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L967) · [audio/ingest.zig#L628](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L628)

The live resampling path downmixes complete s16 frames in a scalar nested loop, bypassing the existing mono/stereo vector helpers.

**Next step** — Send aligned interiors through the shared fast path and retain only partial frames. Check odd splits and 44.1/48 kHz throughput.

### 100 · Reuse live PCM conversion storage

Performance · Source · [audio/ingest.zig#L957](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L957) · [decode/stream.zig#L146](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L146) · [audio/ingest.zig#L988](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L988)

Every live S16 block materializes and frees an owned float slice before copying into the stream window.

**Next step** — Allow conversion into caller scratch or reserved ring space. Count allocations after warmup on a 20 ms feed.

### 101 · Cache repeating resampler phases

Performance · Source · [audio/ingest.zig#L1011](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L1011) · [audio/ingest.zig#L1018](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L1018)

The sinc inner loop rebuilds phase weights, interpolates and renormalizes in f64 for every output sample even at repeating rational rates.

**Next step** — Cache phase kernels for common ratios, preserving partial-kernel normalization at edges. Check spectral error and split-invariant output.

### 102 · Coalesce disk reads during MP4 replay

Performance · Source · [audio/codecs/aac_decoder.zig#L1354](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L1354) · [audio/codecs/aac_decoder.zig#L2385](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2385)

Saved AAC packets issue individual positional reads. Only constant-size PCM is coalesced. A 48 kHz stream with 1024-sample frames needs about 169000 packet reads per hour.

**Next step** — Read ahead over contiguous sample runs with a fixed cache, retaining random access. Measure system calls per minute and cancellation latency.

### 103 · Avoid premature cuts on flat energy

Segmentation · Source · [audio/vad.zig#L242](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/vad.zig#L242) · [audio/vad.zig#L250](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/vad.zig#L250)

A flat energy plateau always selects the earliest candidate near 60% of the maximum chunk, increasing window count without a better acoustic boundary.

**Next step** — Break equivalent minima toward the later safe cut. Compare region count and WER on stationary and pause-rich recordings.

### 104 · Expose the streaming Silero threshold

Segmentation · Source · [audio/windows.zig#L69](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L69) · [audio/windows.zig#L77](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L77) · [audio/silero_vad.zig#L344](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/silero_vad.zig#L344)

The rolling Silero path hard-codes a 0.5 decision threshold although the lower-level detector accepts a threshold parameter.

**Next step** — Expose one validated threshold through session options and compare score-to-span parity at several operating points.

### 105 · Preserve agreement history after a slide

Live speech · Source · [decode/stream.zig#L404](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L404) · [decode/stream.zig#L232](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L232)

A successful slide clears all extra agreement history. Agreement levels above two must collect evidence again for a suffix already observed.

**Next step** — Trim and retain compatible history with the slide. Compare confirmation latency at N=3 and N=8 before and after a slide.

### 106 · Extend the continuous audio clock

Live speech · Source · [decode/stream.zig#L167](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L167) · [audio/windows.zig#L33](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/windows.zig#L33) · [model/MoonshineModel.zig#L537](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/MoonshineModel.zig#L537)

Cursors stop at u32 milliseconds, about 49.7 days. A continuous service needs an explicit rollover strategy.

**Next step** — Maintain 64-bit sample clocks and add a compatible extended timestamp API. Test a seeded cursor crossing the old boundary.

### 107 · Eliminate repeated quiet-window scans

Performance · Source · [decode/stream.zig#L195](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L195) · [decode/stream.zig#L208](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L208)

Long silence repeatedly scans the retained non-context samples and copies the retained context even when it is all silent.

**Next step** — Track rolling squared energy and use a ring or lazy silence prefix. Measure 10 ms steps on one hour of quiet PCM.

### 108 · Bound prompt copying before concatenation

Performance · Source · [decode/stream.zig#L273](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/stream.zig#L273) · [decode/decoder.zig#L346](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L346)

Every step copies the entire external prompt plus history before retaining only half the decoder context.

**Next step** — Build the bounded suffix directly from two slices. Measure bytes copied with a large fixed prompt.

### 109 · Avoid repeated input compaction

Performance · Source · [audio/ingest.zig#L333](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L333) · [audio/ingest.zig#L1025](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L1025)

Each output block compacts remaining input after resampling. Upsampling small input rates can move the same source tail many times.

**Next step** — Use a read cursor and compact once per producer block. Count bytes moved at 8 kHz and supported lower rates.

### 110 · Select the intended audio track

Container coverage · Source · [audio/codecs/aac_decoder.zig#L2123](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/codecs/aac_decoder.zig#L2123) · [audio/formats/matroska.zig#L565](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/matroska.zig#L565)

Only the first selected audio track is used. A commentary track or unsupported first track can mask the intended language.

**Next step** — Expose track selection and a deterministic default policy, including supported alternatives. Check two-language containers in opposite orders.

### 111 · Avoid full Ogg scans for prefix detection

Performance · Source · [audio/formats/ogg.zig#L674](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L674) · [audio/formats/ogg.zig#L698](https://github.com/zig-utils/zig-audio/blob/6a51317ac9d2affdc132779f81c79fc58f9d402b/src/formats/ogg.zig#L698) · [audio/ingest.zig#L119](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/audio/ingest.zig#L119)

Ogg bytes scan the whole container for the final granule before returning the first packet. Prefix language detection pays for the entire upload.

**Next step** — Derive final trim on the relevant page. Verify bounded bytes visited for a fixed prefix as the trailing recording grows.

### 112 · Adapt speaker history across channel changes

Diarization · Source · [decode/diarize.zig#L364](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/diarize.zig#L364) · [decode/diarize.zig#L386](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/diarize.zig#L386)

All embeddings accumulate indefinitely in f32 speaker sums. Historical audio can dominate after a microphone change and small updates can lose precision.

**Next step** — Track effective weight, normalize periodically and evaluate limited adaptation. Compare long sessions with a mid-recording channel change.

### 113 · Explain inactive search parameters

Accuracy · Source · [decode/decoder.zig#L492](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L492) · [decode/decoder.zig#L593](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L593) · [decode/decoder.zig#L39](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L39)

Positive temperature bypasses beam search and zero-temperature search does not sample best_of candidates. Settings can be accepted with no effect on the active pass.

**Next step** — Document the effective per-attempt strategy and reject settings unused across the entire schedule. Assert candidate counts under fallback.

### 114 · Control randomness across speech windows

Accuracy · Source · [decode/decoder.zig#L611](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L611) · [decode/decoder.zig#L497](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L497)

Sampling reinitializes the PRNG from attempt and sample indices on every region. Repeated windows use the same variate sequence even when independent draws are desired.

**Next step** — Expose a seed and derive independent reproducible streams by session, window and attempt. Test repeatability and cross-window independence.

### 115 · Reduce SSE thread and write overhead

HTTP performance · Source · [server.zig#L607](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L607) · [server.zig#L509](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L509) · [server.zig#L531](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/server.zig#L531)

Each SSE request starts a dedicated writer thread. Every event issues three writes with polling sleeps and separate deadlines.

**Next step** — Use event-driven writable notifications and scatter/gather writes with one deadline per event. Count threads, wakeups and writes per delta.

### 116 · Grow prompt workspaces geometrically

Performance · Source · [model/Engine.zig#L278](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/Engine.zig#L278) · [model/Engine.zig#L282](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/model/Engine.zig#L282) · [decode/decoder.zig#L406](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L406)

Decode workspace grows to exactly the requested length above 16. A steadily lengthening history prompt can reallocate seven arrays per window.

**Next step** — Use geometric capacity up to the decoder context. Exercise incremental prompts of 17–224 tokens and measure allocation count.

### 117 · Stop recopying speculative history

Performance · Source · [decode/decoder.zig#L753](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L753) · [decode/decoder.zig#L754](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L754) · [decode/decoder.zig#L766](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L766)

Each speculative round copies all accepted IDs back into draft history. At near-single-token acceptance the cumulative prefix copy is quadratic.

**Next step** — Keep one history buffer, truncate rejected proposals and append accepted IDs. Test prompt, hotword and repetition state after each rejection.

### 118 · Simplify same-length beam ranking

Performance · Source · [decode/decoder.zig#L978](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L978) · [decode/decoder.zig#L980](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L980) · [decode/decoder.zig#L995](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L995)

At a beam step all live paths have the same next length. The code computes a power per parent and divides every candidate by the same positive denominator before sorting.

**Next step** — Rank same-length live candidates by total score and normalize completed hypotheses once. Preserve tie order and verify beam outputs.

### 119 · Reduce vocabulary passes during sampling

Performance · Source · [decode/decoder.zig#L1178](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L1178) · [decode/decoder.zig#L1198](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L1198) · [decode/decoder.zig#L1235](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L1235)

Temperature sampling scans vocabulary for max, argmax, scaled normalization, cumulative selection and unscaled scoring. At temperature one the two normalization sums coincide.

**Next step** — Reuse the identical sum and fuse compatible scans. Check chosen IDs and log probabilities with fixed draws and measure vocabulary passes.

### 120 · Avoid retry seed collisions

Accuracy · Source · [decode/decoder.zig#L40](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L40) · [decode/decoder.zig#L497](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L497) · [decode/decoder.zig#L611](https://github.com/zig-utils/zig-speech-recognition/blob/468a3e15c99742c806a1013748b7ffafb6187b8b/src/decode/decoder.zig#L611)

At best_of=32, the seed index ti × 31 + si collides between sample 31 and sample 0 of the next retry. Adjacent temperatures share a random sequence.

**Next step** — Use a collision-free index or derive seeds from the pair. Enumerate every supported schedule and assert distinct streams within one decode.
