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
