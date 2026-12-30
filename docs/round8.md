# Round 8 review

[Search the 163 findings](../review/round8/index.html) · [Download the ranked CSV](../review/round8/findings.csv) · [Reproduce the probes](../review/round8/README.md)

**Start with redaction and short replies.** A phone number survived masking when its extension matched another detector. Changing a pause turned a single “No” into five or removed it completely. These can change what someone discloses or believes a person said.

The review covers the working tree after Round 7. It leaves the implementation unchanged. Each entry has a proposed fix, an acceptance check and source locations. **145** have a captured example and **18** come from source review. The entries include follow-up cases in previously reviewed areas, optional behavior and test improvements. Several could share a fix.

| Priority | Count | How to use it |
| --- | ---: | --- |
| P1 | 34 | Address first where private data, meaning, results or trust in quality checks can be lost |
| P2 | 102 | Correct narrower failures, inconsistent behavior or missing checks |
| P3 | 27 | Improve diagnostics, usability and compatibility |

## Three failures in the optimized library

The [extended speech controls](../review/round8/controls.jsonl) passed 22 of 25 assertions. I replayed the same PCM through a debug library and twice through an optimized library, with the same Tiny English Q8 weights, four threads and word timings. [Paired transcripts](../review/round8/builds.jsonl) · [Comparison script](../review/round8/builds.ts)

| Input | Debug | Both optimized calls |
| --- | --- | --- |
| [32 · Stop alone](../review/round8/index.html#r32) | Stop | STO |
| [33 · No after the train announcement](../review/round8/index.html#r33) | No | Noah |
| [34 · Four Waits and one instruction](../review/round8/index.html#r34) | Four Waits and one “I said go” | One Wait, unrelated words including “Crisis CAP Laboratories” and two “I said go”s |

The same speaker’s isolated “No” and four “Now”s passed across the libraries. The paired results narrow the investigation to differences between the builds or their execution. They do not identify a compiler or kernel defect. Compare intermediate scores, splits and recovery choices on the same samples before changing thresholds.

## What changed under controlled inputs

| Check | Observed result | Acceptance target |
| --- | --- | --- |
| [1 and 12–19 · Redaction](../review/round8/index.html#r1) | A nine-digit extension was masked as an SSN while the entire US phone number stayed visible. A shorter grouped extension was masked correctly. | Protect the complete base number independently. Check whole text and every publishing boundary. |
| [2–3 · Short replies](../review/round8/index.html#r2) | Tiny English Q8 with speaker detection changed its answer count when only the silence changed. | Keep the sequence and the two speaker changes across a pause sweep. |
| [4 · Silent exports](../review/round8/index.html#r4) | C returned success and zero bytes for silent subtitles. Both Bun paths threw on SRT, JSONL, NDJSON and LRC. | Return an empty formatted string and release the allocation in both clients. |
| [5 · Held-out validation](../review/round8/index.html#r5) | The trainer rejected an exact copy. Adding 100 ms of silence before or after the same clip resulted in zero reported overlaps. | Flag suspected duplicates separately from exact matches before using the validation score. |
| [6–7 · Scoring](../review/round8/index.html#r6) | A space before the currency symbol erased a minus. “Zero thousand” normalized to 1000. | Preserve signed amounts and distinguish a real zero from an omitted multiplier. |
| [8 · Evaluation mode](../review/round8/index.html#r8) | A literal reference and hypothesis supplied with a manifest went unused. The command returned success for the corpus. | Reject ambiguous input modes before loading a model. |
| [9 and 25–30 · Corpus checks](../review/round8/index.html#r9) | Inconsistent speaker counts passed comparison. Changing only the control trial’s speaker or aligned word text escaped repeat checks. | Reconcile the counts and compare annotation stability separately for each decoder mode. |
| [10 · Distribution](../review/round8/index.html#r10) | The offline verifier accepted two incomplete archives that agreed on the same subset of required files. | Check the declared roots independently of agreement between packages. |
| [11 · Native confidence](../review/round8/index.html#r11) | Source review found that reconstructing a segment from native fields can reset unavailable confidence to the default. | Compare cached and reconstructed JSON for an edited segment before changing the ABI. |

The [contention probe](../review/round8/contention.jsonl) also found that the benchmark accepted duplicate stream completions with no text deltas. In a separate case, one malformed warmup set the wrong reference and both valid timed requests counted as mismatches. These fixtures exercise the benchmark itself.

## Pause sweep

The same three voice snippets say “Yes, No, Yes”. The gaps below are additional silence inserted at both joins. Capitalization and punctuation are omitted. [Raw output and segment times](../review/round8/audio.jsonl) · [Probe](../review/round8/audio.py)

| Added gap | Offline | Offline with diarization | Live |
| ---: | --- | --- | --- |
| 175 ms | Yes No Yes | Yes No Yes | Yes No Yes |
| 250 ms | Sequence twice | Yes No No No No No Yes | Yes No Yes |
| 350 ms | Sequence twice | Yes No Yes | Yes No Yes |
| 500 ms | Yes No Yes | Yes No Yes | Yes No Yes |
| 800 ms | Sequence three times | Yes Yes | Yes No Yes |
| 1200 ms | Yes No | Yes No Yes | Yes No Yes |

Forcing a single speaker produced the same missing and repeated words at 800 and 250 ms. Investigate how the audio is split and decoded before tuning the speaker labels. Keep real repeated commands as a counterexample to blanket deduplication. At 100 ms the words are correct but the speaker changes disappear.

## Suggested implementation order

1. Lock down the exposed values, lost negative responses, silent exports and evaluation mode with failing tests. Use additional voices and consented recordings to check generalization.
2. Fix scoring and validation before comparing decoder changes. Tighten the corpus checks and establish a clean baseline so a metric change cannot masquerade as a recognition gain.
3. Compare segmentation and retry changes with paired plain, annotated and live runs. Measure real repetitions, silence and quiet onsets along with ordinary speech.
4. Check output consistency from Zig through C, Bun, CLI and HTTP. Verify timing, ownership and empty results before touching renderer layout.
5. Check contention measurements and package completeness independently. Rerun the standard suites and this probe set.

## Scope and evidence

| Area | Findings | P1 | With probes |
| --- | ---: | ---: | ---: |
| Redaction | 18 | 9 | 18 |
| Recognition | 23 | 9 | 18 |
| Bun and C ABI | 11 | 3 | 7 |
| Scoring | 21 | 2 | 21 |
| Training | 13 | 1 | 10 |
| Corpus checks | 17 | 7 | 16 |
| Command line | 14 | 1 | 14 |
| Audio and detection | 10 | 1 | 10 |
| Timed exports | 11 | 0 | 9 |
| HTTP service | 11 | 0 | 11 |
| Distribution | 6 | 1 | 5 |
| Contention benchmark | 8 | 0 | 6 |

[Standard verification](../review/round8/verification.txt) passed on macOS arm64. A fresh Zig cache produced 168 passes and three skips, with the C smoke executable passing separately. Bun reported 13 passes. The integration, distribution, compiler pin, format catalog, formatting and tracked diff checks passed.

The audio results describe specific clips, models and settings. They cannot estimate production error rates. The synthetic model tests API behavior. The corpus and archive probes use deliberate inconsistencies in temporary fixtures. They establish gaps in checks without implying a published package or a real corpus is affected. The source references identify places to investigate and do not establish a unique cause.
