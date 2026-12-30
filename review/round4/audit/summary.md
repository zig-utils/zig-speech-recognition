# Speech recognition review

[Search the 121 findings](index.html) · [Download the CSV](findings.csv) · [Read the experiment notes](experiments.md)

Reviewed [720091a](https://github.com/zig-utils/zig-speech-recognition/tree/720091a2ff3693c3f6ddf400749c90624c4814b2) with the checked-in dependency pins. The ranking covers 16 areas. Each item includes a source location, proposed change and test. No production files changed.

## Where to start

| Order | Work | Evidence and release check |
|---|---|---|
| 1 | Protect the original recording (#1, #26) | A disposable WAV became plain text when the same path was passed to -o. Reject output aliases before opening a writer and preserve prior files through write failures. |
| 2 | Make privacy settings consistent (#2–4, #36) | The same phone number was masked as a form field and exposed with the multipart query. Repeated flags, repeated fields and a NUL in a Bun option also dropped requested categories. Verify every output path with one shared fixture. |
| 3 | Recover plausible speech (#5–11) | A beam of three produced 132 words from an 11-word clip. Three of four selected live clips failed at EOF. Require complete, timed output, including intentionally repeated speech. |
| 4 | Fix transport and audio parity (#12–19) | Compare the same signed samples, channels, tracks and durations through each input type. Verify both completed and interrupted uploads. |
| 5 | Make improvements measurable (#21–22, #87–89, #104–106) | Correct language normalization, include failed clips and measure flush latency. |

**Until the first fixes land**, write output to a separate path. Supply one comma-separated redaction list in the multipart form, or one list in the raw audio query. Check the resulting transcript before sharing. Pattern matching misses several common spoken forms even with all categories enabled.

## Encoder context experiment

Six sentences spoken by three synthetic English voices produced 180 reference words. The same audio was used for each setting with tiny.en Q8_0 and one thread.

| Context | Word edits | Edits per reference word | Median command time |
|---|---:|---:|---:|
| Dynamic, default | 65 | 36.11% | 337 ms |
| Full, --no-dynamic-ctx | 5 | 2.78% | 1,192 ms |

Full context improved this small sample at about 3.5 times the median elapsed time. Repetition caused many of the errors. Try a selective retry on suspect clips and evaluate on independent human recordings before changing the default. [Paired results](compare.log)

## How to read the ranking

Two P0 items concern irreversible loss or unintended disclosure. The 24 P1 items address high-impact failures. The 80 P2 items cover conditional issues and engineering improvements. The 15 P3 items refine usability, reporting and release checks. Within each priority, related work is grouped for implementation.

**61 findings** cite probes run during this review. **16** cite pre-existing local measurements. **4** more are investigative leads from pre-existing measurements with uncertain attribution. **40** come from reading source. These counts describe evidence for the observation, not proof that a suggested remedy will work. The experiments share fixtures and do not constitute 81 separate tests.
