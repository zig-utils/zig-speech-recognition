# Speech recognition review · Round 6

[Interactive report](index.html) · [CSV](findings.csv) · [Experiments and reproduction](experiments.md) · [Round 5 resolutions](../../docs/round5.md)

**@@total@@ ranked improvements** on the working tree based on 720091a, including the prior 128 changes. This pass produced review materials only. File references use the local lines as reviewed.

**Start with [redirected audio loss](#r@35@).** I used a temporary WAV as both the source of redirected standard input and the output path. The command exited successfully and replaced the recording with transcript text. A separate [model save test](#r@124@) replaced a disposable copy of a Q8 model with Q5 weights.

| Priority | Findings | Suggested use |
|---|---:|---|
| P0 | 1 | Protect the original recording before another write |
| P1 | 26 | Address silent loss of speech, incorrect masking, saved state and misleading success results |
| P2 | 100 | Improve accuracy, interoperability, validation, performance and release checks |
| P3 | 11 | Improve diagnostics, portability and usability |

**Evidence** is marked per item. @@probes@@ link to a recorded experiment and @@source@@ rely on source review alone. Each entry includes the observed behavior or risk, a proposed change and an acceptance test. Recommendations include optional capabilities, deliberately constructed edge cases and follow-ups to earlier work. Success on a probe establishes the observed behavior under those conditions. It does not establish frequency or a unique root cause.

## Recommended order

1. **Protect inputs.** Compare redirected regular files with output destinations. Reserve [first-use cache paths](#r@36@) and [content-detected sidecars](#r@99@) even when an input has an unexpected name.
2. **Restore phone audio and speaker handoffs.** [Six G.711 WAV variants](#r@91@) produced only zero samples. [Twelve of sixteen live two-voice trials](#r@15@) lost the whole second sentence. Use the clean PCM and pause controls before tuning thresholds.
3. **Check redaction in both directions.** [International phone formats](#r@1@) and [dictated addresses](#r@12@) can remain visible. [Unrelated prose after a mailbox](#r@14@) can disappear.
4. **Validate training outputs.** A [changed checkpoint coefficient](#r@26@) altered the exported adapter. A [metadata-only change to a WAV](#r@28@) allowed training audio into validation.
5. **Make clients agree.** Preserve [explicit JSON metadata](#r@39@), [transferred PCM buffers](#r@50@) and [canonical caption text](#r@113@). Then align model support and error reporting.
6. **Make comparisons trustworthy.** Reject [incomplete baselines](#r@76@), align [language hints](#r@80@) and check [the installed worker](#r@130@) during release testing.

The [Zig build](tests.txt) passed 15 of 15 steps, with cached Zig test runs and a fresh C smoke run. [Bun](bun.txt) passed 10 tests with 104 assertions. The [integration suite](integration.txt) and [distribution guards](distribution.txt) passed. The [experiment notes](experiments.md) distinguish reference controls from deliberately difficult inputs and explain coverage limits.
