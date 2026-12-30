# Round 7 review

**151 improvements across 11 areas.** Start with the file overwrite in #1. The next priority is protecting transcript content and making the evaluation results trustworthy before changing recognition heuristics.

[Search and filter all findings](../review/round7/index.html) · [Ranked CSV with acceptance tests](../review/round7/findings.csv) · [Reproduction guide](../review/round7/README.md)

Each rank identifies one proposed change. **100** entries cite an observed probe result and **51** come from source review. A probe establishes the example in its log. Some recommendations extend the current contract or propose a scoring policy. The examples do not establish production failure rates or prove a specific internal cause.

| Priority | Count | Meaning |
| --- | ---: | --- |
| P0 | 1 | Reproduced loss of an input file |
| P1 | 32 | Address first because incorrect content, masking, evaluation, artifacts or success signals can go unnoticed |
| P2 | 94 | Correctness in narrower cases, consistency, coverage or measurable efficiency |
| P3 | 24 | Compatibility, diagnostics and optional refinements |

## Start here

| Rank | Observed behavior | First check to add |
| ---: | --- | --- |
| [1](../review/round7/index.html#r1) | A relative manifest entry named `-` opened as a WAV. With `--report -`, evaluation exited successfully and replaced the WAV with JSON. [Disposable file log](../review/round7/cli.jsonl#L6) | Treat a dash as stdin only where the reader does. Reject file aliases before writing and compare the original bytes on failure. |
| [4–8](../review/round7/index.html#r4) | Dictated email separators left part of the name visible. International digits and phone extensions escaped masking. A sentence boundary caused four ordinary words to disappear. [Text cases](../review/round7/text.txt#L3) | Run each example whole and at every chunk boundary. Check the published prefix and final text. Include ordinary prose and adjacent identifiers. |
| [9](../review/round7/index.html#r9) | Two RF64 payloads totalled 400 ms. Adding a trailing metadata chunk produced 500 ms on disk and through stdin. [Container results](../review/round7/media.jsonl#L19) | Resolve each placeholder length from the size table and compare decoded samples with the metadata-free file. |
| [10–15](../review/round7/index.html#r10) | A comment changed which decoder ran first. A duration mismatch in the advisory control then failed the primary run. A missed speaker also disappeared from the reference change count. [Controlled gate results](../review/round7/corpus.txt#L10) | Run both orders against fixed responses. Derive the transition denominator from reference intervals and reject impossible baselines. |
| [18–23](../review/round7/index.html#r18) | Tiny English Q8 recognized “Stop” alone and live. After another speaker's sentence it produced “Still” offline. A three-answer exchange became six words, with only one speaker label. [Paired trials](../review/round7/audio.jsonl#L11) | Compare identical waveforms across offline and live paths. Measure short-answer recall, duplicate words and turn assignments independently. |
| [24–27](../review/round7/index.html#r24) | Normalization dropped the sign of `-$3`. A caption split could change `cannot` to `can not` or make the first word last zero milliseconds. [Scoring](../review/round7/text.txt#L172) · [Captions](../review/round7/captions.jsonl#L13) | Preserve the sign through normalization. Require text fidelity and positive display time after subtitle rounding. |
| [28–29](../review/round7/index.html#r28) | A completed resume reported success without producing its new checkpoint. Explicitly permitted training overlap was invisible in validation metrics. [Training run](../review/round7/train.txt#L3) | Verify the requested artifact exists and restores correctly. Report actual overlap alongside validation loss. |
| [32](../review/round7/index.html#r32) | The server accepted explicit float or 24-bit declarations on its signed 16-bit PCM route. [HTTP responses](../review/round7/http.jsonl#L20) | Reject contradictory declarations before inference. Test valid quoted rates alongside the negative cases. |
| [33](../review/round7/index.html#r33) | The local verifier accepted a Zig archive containing two different copies of a source file. [Offline package cases](../review/round7/package.txt) | Require one member per normalized path and reject duplicates in either order. |

Until #1 is fixed, use a distinct named report path and avoid a literal `-` filename in manifests. No user recordings were used for the overwrite test.

## Work by area

The rank stays the same across the CSV and HTML. Within each priority, related changes are grouped to share tests. Counts in the probe column refer to findings with logs, not the number of executions.

| Area | Total | With probes | Ranks |
| --- | ---: | ---: | --- |
| CLI and files | 18 | 12 | 1–3, 34–47, 128 |
| Redaction | 11 | 11 | 4–8, 48–52, 129 |
| Audio ingestion | 8 | 5 | 9, 53–56, 130–132 |
| Quality gates | 23 | 12 | 10–17, 57–71 |
| Speech | 16 | 10 | 18–23, 72–81 |
| Scoring | 19 | 19 | 24–25, 82–92, 133–138 |
| Captions and export | 13 | 7 | 26–27, 93–99, 139–142 |
| Training | 11 | 5 | 28–31, 100–104, 143–144 |
| HTTP service | 14 | 10 | 32, 105–113, 145–148 |
| Bun and C | 9 | 4 | 114–120, 149–150 |
| Release and CI | 9 | 5 | 33, 121–127, 151 |

## Suggested implementation order

1. **Preserve inputs and outputs.** Fix the dash alias first, then enforce masking boundaries, media lengths, checkpoint creation and PCM interpretation. Pair every rejection with a valid neighboring case.
2. **Repair measurement before tuning models.** Keep control failures separate from primary outcomes. Validate baseline totals, reference speaker coverage and scoring options. Version any changed scoring policy and regenerate affected baselines.
3. **Compare speech changes on the same clips.** Include the passing “No” and “Yes” controls, quiet speech, genuine repeats, closely spaced handoffs and longer clean turns. Check recognition and attribution separately, then confirm on a consented corpus.
4. **Carry invariants across interfaces.** Share vectors for timestamps, rendered text, option conflicts, stream state and error mapping. Exercise distribution checks against the actual staged artifacts before publishing.

## Verification and scope

Reviewed the working tree based on `720091a`, including existing uncommitted Round 6 work. Source lines refer to that snapshot. This pass added review material only.

The native stripped debug CLI, library and all 15 test build steps passed after retries on Apple Silicon. The test graph reused cached steps and an earlier run recorded three skips. The C smoke test, CLI and HTTP integration suite, 11 Bun tests with 120 assertions, distribution guard tests, compiler pin and generated format checks passed. The [ten speech controls](../review/round7/controls.jsonl) passed, including the two closing-phrase cases with and without “Thank you.” Those cases are excluded from this backlog.

The new [42 audio trials](../review/round7/audio.jsonl) use generated voices and signals. The corpus probes run the real comparison script against controlled recognizer replies. The packaging cases use temporary archives and simulated metadata. No external release, production corpus or cross-platform runtime check was performed. The native fast CLI build ended with signal KILL on three attempts, so optimized behavior remains unverified. [Check summary](../review/round7/verification.txt)
