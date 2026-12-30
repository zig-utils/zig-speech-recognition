# Round 12 review

[Search 232 findings](../review/round12/index.html) · [Download the ranked CSV](../review/round12/findings.csv) · [Reproduce the checks](../review/round12/README.md) · [Previous fixes and measurements](../review/round11/completion/README.md)

The biggest immediate risks are silent failures. A JavaScript caller can ask for a mask using an unrecognized option, get a successful preflight and proceed without the requested masking. A worker can also detach a buffer when given contradictory ownership flags. Both cases deserve a clear failure before audio is processed.

This review originally identified **232 improvements**. The [implementation report](round12-implementation.md) and [ranked change log](../review/round12/implementation.csv) document the follow-up and its limits. Of these, 185 have recorded examples and 47 come from reading the source. Some are optional scoring conventions, additional test cases or diagnostic improvements. Priorities reflect the potential impact and how hard the result is for callers to detect. They are independent of implementation effort.

| Priority | Count | Basis |
| --- | ---: | --- |
| [P1](../review/round12/index.html?priority=P1) | 27 | Unintended disclosure or loss of access to caller data |
| [P2](../review/round12/index.html?priority=P2) | 92 | Incorrect output, confidence, interoperability or reproducibility |
| [P3](../review/round12/index.html?priority=P3) | 113 | Extensions, quality measurements, efficiency and diagnostics |

## Recommended order

1. **Validate caller intent before accepting audio.** [#1](../review/round12/index.html#r1) covers the `mask` spelling on offline and stream inputs. [#2](../review/round12/index.html#r2) covers a buffer whose byte length drops to zero despite `transfer: false` when `requireTransfer` is also set. Check the same requests through direct and worker APIs. The probes use untyped objects, which can arrive through plain JavaScript or a JSON configuration.
2. **Check the full span of sensitive text.** [#3–27](../review/round12/index.html#r3) cover phone numbers spoken in separate sentences, identifiers with visible suffixes, card codes, mail and links. On [one combined-filter example](../review/round12/index.html#r21), the IP address disappears but the mailbox name remains. Keep ordinary quantities, release numbers and short unlabeled numbers in the negative controls. Run every candidate through file and incremental output, including splits inside multi-byte characters.
3. **Distinguish silence, disagreement and confident substitutions.** [#55–73](../review/round12/index.html#r55) include two voices turning Call into Cool without warning. Three other clips return nothing for Lift. The new vocabulary set still has nine empty transcripts. Log the rejection stage, vary padding with identical active samples and evaluate positive and negative examples together. A blanket warning on short utterances already carries a high cost.
4. **Keep streaming and batch states observable.** [#74](../review/round12/index.html#r74) reports agreement before a complete stereo frame arrives. [#81](../review/round12/index.html#r81) identifies five accepted redaction modifiers missing from the C API instructions. [#84](../review/round12/index.html#r84) shows a JSONL consumer receiving a completion record for the first file with no indexed error for the missing second file.
5. **Protect differences that affect meaning in scoring.** [#90–108](../review/round12/index.html#r90) include `.profile` versus `profile`, release `2.10` versus `2.1` and `3 mHz` versus `3 MHz`. Preserve these distinctions in suitable contexts. Evaluate optional spoken equivalents separately by language and retain literal scoring for callers who need it.
6. **Verify the source findings before changing defaults.** Start with [model vocabulary metadata](../review/round12/index.html#r109), [subtitle width](../review/round12/index.html#r110), [resume compatibility](../review/round12/index.html#r112), [cancelled compute waits](../review/round12/index.html#r117) and [independent benchmark references](../review/round12/index.html#r119). These entries include proposed experiments.

## Coverage

| Area | Findings |
| --- | ---: |
| Speech scoring, technical units and locale rules | 79 |
| Redaction coverage and exceptions | 51 |
| Audio, recognition, Moonshine, streaming, timing, confidence and inference cost | 39 |
| TypeScript, C, CLI and language options | 32 |
| Model loading and training | 11 |
| Transcript and caption export | 6 |
| Server, benchmarks and distribution | 14 |

The [probe guide](../review/round12/README.md) distinguishes new inputs, reused controls and speech replays. A finding is a proposed change with a check. Several findings can share a parser or a single fix. The synthetic sets contain repeated voices and options, so their failure counts cannot estimate population accuracy.
