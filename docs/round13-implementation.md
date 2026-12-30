# Round 13 implementation and results

[Browse all 261 outcomes](../review/round13/index.html) · [Ranked CSV](../review/round13/implementation.csv) · [Measurements](../review/round13/after/results.json) · [Reproduction](../review/round13/README.md)

The [original review](round13.md) remains a baseline. The follow-up records 244 implemented items and 17 speech and audio investigations with measured outcomes. “Implemented” means the code path and its checks are present. “Measured” includes decoder changes, experiments and remaining recognition errors.

## Recognition

The [split syllable follow-up](../review/recognition/crossing/README.md) checks a correction on one Q8 recording, its edited variants and controls on both checkpoints.

The [quiet reply check](recognition.md#a-quiet-reply-after-the-last-sentence) covers short answers after the last detected sentence. The [pause comparison](../review/recognition/answers/README.md#measuring-the-pause-separately) checks the effect of measuring a reply from its onset.

The [syllable replay](recognition.md#a-caption-cut-inside-a-syllable) measures false endings and missed replies when the next speaker is quieter.

The [final word replay](recognition.md#a-final-word-read-twice) checks whether a premature caption boundary causes a repeated word. The [quiet audio replay](recognition.md#quiet-audio-around-sentences) evaluates duplicated endings and brief openings separately. The [later human speech evaluation](recognition.md#one-uncertain-word) covers 1,505 recordings on each of two English checkpoints. The [earlier comparison](recognition.md#fading-endings-and-short-replies) includes separate checks for fading endings, quiet replies and repeated speech. A [separate prompt and non-speech replay](recognition.md#an-empty-first-reading-with-a-prompt) covers a missing sentence and a digital chord. The scores below preserve the original Round 13 measurements.

The frozen set contains repeated and padded synthetic utterances. A match ignores punctuation, case and apostrophes. An alert means at least one low-confidence window.

| Frozen trial outcome | Before | After |
|---|---:|---:|
| Matched words | 190/260 | 196/260 |
| Incorrect with an alert | 69/70 | 64/64 |
| Correct with an alert | 137/190 | 142/196 |
| Matched sentence boundary positions | 166/260 | 166/260 |
| Matched turn partition cases | 8/12 | 8/12 |
| Matched beam-limit cases | 16/18 | 16/18 |

No earlier normalized success regressed. Four improvements concern repeated “Don't” and two concern “Do”. The decoder checks an apparent excess against a second decode with different left context. It may adopt that complete candidate only if the regular envelope supports its count, it has exactly one fewer copy, the same first word and the same remaining words. Three of five recorded excesses persist. No rule substitutes the target spelling. A separate set of three genuine five-copy controls failed to decode correctly even though the correction did not fire.

The [146 additional controls](../review/round13/after/controls.jsonl) include deliberately difficult commands, repeated phrases, perturbed signals and several variants of the same audio. There were 73 matches, 43 correct alerts and **nine errors without an alert**. These counts limit what can be inferred from the frozen set. A separate 57-case [rhythm sweep](../review/round13/after/rhythm.jsonl) recorded two ordinary misses and one stress miss with strict lexical gating disabled. The tests use synthesized voices and signals. They do not establish performance on real speakers or measured room noise.

* In [the original replay](../review/round13/after/speech.jsonl), Karen's repeated “Stock” still becomes “Stop” but now raises a retry alert. The reciprocal pair also fails in both directions on Daniel. Compare the `turns` and `release` controls for word intervals and the final ten 10 ms energy and zero-crossing measurements.
* The eight recovered “Wait” partitions had agreement across separately decoded parts. Daniel's four did not. Three- and four-copy “Ways” and “Wakes” controls still match. The later-speaker controls match one of two requests. The gain and synthetic noise sweep matches eight of twelve.
* The [beam grid](../review/round13/after/beats.jsonl) preserves both greedy limits. Karen's four- and six-beat failures had measured opening ends at 2600 and 3900 ms. The first lexical probabilities were about 0.431 and 0.359. Both retained “I said go”. The boundary is an acoustic estimate of the opening, not a phone-level alignment.
* [Changed readings](../review/round13/after/changes.json) preserve raw alternatives, original intervals and sentence-ending word positions. All [42 older references](../review/round13/after/reference.jsonl) retained their normalized words. One changed punctuation or apostrophes.
* The original short “May” still recovers. Silence, click, pop and steady chord each stayed empty on both engines. Static signal checks use synthetic inputs and cannot rule out false speech on arbitrary music.

## Privacy and scoring

[Expected masking output](../review/round13/expected-masks.tsv) covers both category-only and combined settings. The 81 findings span 82 changed inputs out of 180. The other 98 stayed unchanged. All 27,914 [incremental comparisons](../review/round13/after/policies.txt) match their full-text outputs. The previous 230 policy rows also reproduced byte for byte. Policy coverage depends on which categories and modifiers the caller enables.

The 102 scoring findings span 140 technical, spoken and locale pairs. The [profile replay](../review/round13/after/profile.txt) uses `technical` for the first 83 inputs and `spoken` for the rest. All 268 default and contextual comparisons in the [ordinary replay](../review/round13/after/probe.txt) retained their prior results. Choose a profile up front for a corpus. Literal comparison preserves case, operators and punctuation after whitespace normalization. Spoken comparison applies contextual readings, including English month-first dates. `spoken_dmy` selects day-first numeric dates. The supported lexicons are finite. Ambiguous readings still need application-specific judgment.

## Interfaces and operations

* [Client checks](../review/round13/after/client.jsonl) cover plain configuration records, model and encoding errors, worker transfer ownership, partial packets and generations. The C snapshot uses a caller-supplied size. Configure replaces mask categories and clears modifiers on success. Set modifiers after configuring. A failed configuration leaves the old state intact.
* [CLI checks](../review/round13/after/contracts.json) cover independent alignment and timestamp settings, repeated skipped paths, a preserved destination on rollback, parallel failures, seed bounds, worker limits and silence thresholds. A track ID is a positive 32-bit integer. JavaScript seeds are unsigned 64-bit bigint values.
* Table display bounds, explicit TSV units and hour-aware Markdown are opt-in. ASS collisions appear in `CueStats.speaker_collisions`. Readability reports operate on visible source segments before wrapping, count UTF-8 scalars and use a 1 ms denominator floor. `validate_text` compares non-whitespace bytes including visible masks, ignoring blank continuation rows.
* [Window measurements](../review/round13/after/signals.txt) use 97, 997, 8000 and 32000 sample packets. Columns after `packets` give neural mode, packet length, region count, checksum, peak PCM capacity in bytes, estimated relocated bytes, explicit PCM copies, score copies and flag copies. Relocation counts live data when the allocation address changes. They exclude hidden allocator work. The synthetic neural model exercises the Silero processing path with constant scores. Compare hashes within each mode.
* The GGUF loader accepts strict alignment via `loadWithOptions`. Omitted alignment defaults to 32 bytes. Compatibility mode retains legacy zero handling. Tensor ranges cannot alias or overlap. Diagnostics expose descriptor index, required and available bytes and owned token payload size.
* Training reports unverified legacy settings. `--strict-resume` requires all checkpoint fields. Partial cache selection uses a bounded heap. Planning bytes cover slot indices, counts and heap scratch separately from resident cache use.
* Server metrics split compute wakeups, client cancellation, deadlines and shutdown. A four-thread test covers one of each exit including admission. Option conflicts identify sources without logging submitted values.
* [Local checks](../review/round13/after/verification.txt) include all four Zig roots, C99, Apple Accelerate and Metal parity, Bun, CLI integration, package comparisons and 20,000 fuzz iterations. This Mac used split LLVM compilation for optimized inference after host memory limits interrupted ordinary optimization. The [release workflow](../.github/workflows/release.yml) now gates publishing on the staged CLI and synthetic C test in a pinned [FreeBSD VM](https://github.com/vmactions/freebsd-vm). A separate [local FreeBSD 14.4 guest](../review/round13/after/freebsd.txt) ran the debug CLI, half-second silence transcription and C smoke test with the shared library. The hosted release workflow itself has not run here.

