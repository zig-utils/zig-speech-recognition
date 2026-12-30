# Round 13 review and follow-up

This page records the original baseline. See the [implementation and measured results](round13-implementation.md) for the current behavior and the [per-item outcomes](../review/round13/implementation.csv).

[Search 261 improvements](../review/round13/index.html) · [Ranked CSV](../review/round13/findings.csv) · [Measurements](../review/round13/results.json) · [Reproduce](../review/round13/README.md) · [Round 12](round12-implementation.md)

## What changed

* A cached turn can qualify for early commitment only when the current decode reuses its boundary with sufficient new audio. Older hits in the same packet no longer affect that decision. Reset also clears pending work counters.
* Repetition checks agree on comma-separated tokens. Moonshine can preserve a complete rhythmic opening when another turn follows a pause. The decoder retains recording timestamps, trims excess silence and uses the same trimmed samples during recovery.
* A connected opening with fewer regularly spaced peaks than decoded repetitions can raise the rhythm warning. This is a review signal. It never removes a word. A clip with a pause but no following speech fails the detector's eligibility check.
* Automatic Whisper decoding can retry an empty short command on the original input with two beams. The retry requires a short-attack recovery and an adequate beam budget. The previously blank 253 ms clip now yields “may” with both retry and acoustic warnings.
* Verbose window timing reports total discards and the first eight intervals with sample offsets and reasons. The Bun type describes the same fields. The [silence control](../review/round13/speech.jsonl#L1) accounts for all 16,000 samples.
* Audio windows retain consumed space until the next processing step needs it. Compaction preserves a contiguous FFT input. New checks exercise 997-sample packets, monotonic positions and exact sample order. The build also exposes `test-unit` and `test-c` separately.

## What the recordings show

| Synthetic set | Earlier exact | Current exact | Errors warned | Correct results warned |
| --- | ---: | ---: | ---: | ---: |
| Commands | 74/94 | 74/94 | 20/20 | 62/74 |
| Prompts | 8/10 | 8/10 | 2/2 | 3/8 |
| Minimal pairs | 17/20 | 17/20 | 2/3 | 11/17 |
| Clauses | 4/6 | 4/6 | 2/2 | 4/4 |
| Repeated Do and Don't | 40/60 | 40/60 | 20/20 | 11/40 |
| Additional vocabulary | 46/70 | 47/70 | 23/23 | 46/47 |
| **Matched total** | **189/260** | **190/260** | **69/70** | **137/190** |
| Separate turn-boundary set | 2/12 | 8/12 | 4/4 | 8/8 |

The [matched replays](../review/round13/speech.jsonl) retain all prior normalized successes. They include repeated audio and several synthetic rates or settings. The new peak check flags [five variants](../review/round13/speech.jsonl#L199) of the same repeated phrase. The decoder still inserts one word. [Stock becomes Stop](../review/round13/speech.jsonl#L127) without warning. Reviewing every warning would also require reviewing 72% of correct results. Measure both missed errors and review load on independent human recordings before using these signals for automatic decisions.

Two speakers now keep the correct opening when another speaker follows it at all three tested padding lengths. Daniel still produces “Ways” and “Wakes.” These are added gaps of 399, 400 and 401 ms. Natural silence in the original audio also contributes to the measured pause. All [42 reference texts](../review/round13/reference.jsonl) match the previous outputs, including two prior errors. The five speaker patterns passed. The [beat grid](../review/round13/beats.jsonl) retained 16/18 and stayed within explicit beam limits.

In [21 live trials](../review/round13/streams.jsonl), every committed prefix matched the expected words. First tentative times, all confirmations and work counters matched the earlier run at 500, 1,000 and 1,700 ms steps and at the three partial-turn cutoffs. The six additional two-speaker mixtures kept the same output as before. Five matched after normalizing numbers. The last mixture still duplicated the phrase.

| 60-second PCM control | Regions | Previous moved bytes | Current moved bytes | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Continuous | 28 | 1,939,200 | 1,244,800 | 35.8% |
| Rapid turns | 60 | 7,854,080 | 853,760 | 89.1% |

[Copy accounting](../review/round13/signals.txt#L23) covers deliberate moves of retained samples. The buffer reserves up to three seconds of additional runway when compacting VAD input. The measurement excludes allocator movement, VAD metadata and initial input writes. It cannot establish end-to-end speed or peak memory.

## Verification

The final Debug test graph completed all 17 steps, including the strict C99 smoke test. The default library suite passed 197 tests and skipped three Apple-specific checks. All three passed in the separate Metal and Accelerate run. The 22 Bun tests, strict TypeScript checks, CLI and server integration, distribution checks, version and format checks passed. The offline review passed 764 link checks and browser tests at 390 and 1,280 pixels.

The host repeatedly terminated the ordinary Fast builds of the executable and shared library. The optimized replays and integration tests used local builds compiled in smaller LLVM partitions. Standard optimized compilation and execution on other platforms remain unverified. See the [reproduction notes](../review/round13/README.md).

## New review

The ranked list contains **47 P1**, **79 P2** and **135 P3** proposals. The first priority is preventing silent omissions in privacy settings and masks. P2 covers behavior that can affect correctness or interoperability. P3 includes extensions, observability and verification. The 232 entries with probe evidence link to recorded input or output. The other 29 identify code paths for focused tests. A recorded behavior may be intentional. Each entry states the proposed change and how to evaluate it.

1. **Confirm privacy settings before processing.** [#1–3](../review/round13/index.html#r1) show untyped option shapes that pass preflight. Include the worker path and compare the received configuration before accepting ownership.
2. **Verify span coverage with overlapping categories.** A [third alternate phone suffix](../review/round13/index.html#r8), [slash-separated card](../review/round13/index.html#r24) and [mailbox at an IPv6 host](../review/round13/index.html#r33) expose different failure modes. The synthetic cases use broad options. Several extensions would need explicit opt-in. Real transcripts still require privacy review.
3. **Keep errors machine-readable.** [#54](../review/round13/index.html#r54) captures plain text mixed with JSON during parallel failure. [#89](../review/round13/index.html#r89) and [#91](../review/round13/index.html#r91) cover the remaining high-impact speech errors.
4. **Protect meaning in technical scoring.** Start with [inequality](../review/round13/index.html#r106), [operator width](../review/round13/index.html#r107) and [command options](../review/round13/index.html#r118). Keep optional language and unit equivalence rules separate from literal scoring.
5. **Verify the source findings.** Examples include [model descriptor ranges](../review/round13/index.html#r105), [cache bookkeeping](../review/round13/index.html#r164) and [older checkpoints](../review/round13/index.html#r167). These need controlled tests before changing defaults.

The review spans 81 redaction items, 102 scoring proposals, 39 interface, streaming and export items, 21 speech and audio items, and 18 model, training, server, benchmark, packaging and release items. Existing controls were reused to examine additional behavior. The proposed changes remain open.

