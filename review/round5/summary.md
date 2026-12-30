# Speech recognition review · Round 5

[Search and filter](index.html) · [Download the CSV](findings.csv) · [Experiments and reproduction](experiments.md) · [Earlier resolutions](../../docs/round4.md)

**@@total@@ ranked improvements** against the local working tree after the earlier 121 changes, based on 720091a. The references point at local files as reviewed. A later edit can move a line. The HTML keeps the reviewed line in the link tooltip.

**Four issues need attention before relying on these paths with valuable data.** Three can replace files. The fourth can return personal information in a successful response. Reproductions used disposable copies, generated voices and dummy contact details.

| Priority | Count | How to use it |
|---|---:|---|
| P0 | 4 | Prevent silent file loss or unmasked output after a privacy request |
| P1 | 32 | Address substantial errors in transcripts, saved state, exported content or API behavior |
| P2 | 83 | Close edge cases, align interfaces and improve performance or validation |
| P3 | 9 | Improve portability, usability and diagnostics |

**Evidence.** @@probes@@ entries link to a probe covering the relevant behavior or output. @@source@@ come from source inspection. A probe can establish the symptom without isolating its cause. Several entries propose policy choices or new capabilities. The count includes follow-ups where broader tests exposed gaps in earlier fixes. Earlier IDs identify related work, without claiming that a change introduced the issue.

## Recommended order

1. **Protect stored files.** [Preset alias destinations](#r@1@), [two spellings of a new file](#r@2@) and [Unicode batch collisions](#r@3@) need a shared preflight check before opening any output. Keep the existing atomic writes.
2. **Validate privacy options before recognition.** [Bracketed redaction](#r@4@) returned the dummy address. Run the [date](#r@5@), [IP](#r@7@) and [URL](#r@8@) cases through both complete text and streamed segments.
3. **Preserve speech under difficult conditions.** [Genuine repetitions](#r@16@) can trigger quality rejection. [Quiet middle turns](#r@19@) disappear even when the same speech works in isolation. Keep the earlier runaway-output controls in the same suite.
4. **Protect resumed training.** [Different audio](#r@70@) and [different weights](#r@71@) both resumed from the same checkpoint. Enable [final export recovery](#r@72@) before adding further training features.
5. **Correct client-visible results.** Start with [reader cancellation](#r@58@), [missing delivered counts](#r@59@), [speaker attribution](#r@117@) and [numeric subtitle text](#r@112@). Then align options across HTTP, CLI, C and Bun.
6. **Make future measurements comparable.** [Regional language tags](#r@84@) can change the primary metric. [Changed references](#r@97@) can pass the baseline check. Pin the comparison set before tuning recognition thresholds.

The [Zig build tests](tests.txt) completed with 15 of 15 steps, including cached test runs and a C smoke run. [Bun](bun.txt) passed 9 tests with 85 assertions and the [integration suite](integration.txt) passed. These checks do not cover all the cases below. No implementation changes were made during this pass.
