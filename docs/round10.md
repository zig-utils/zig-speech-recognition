# Round 10 review

See the [implementation notes](round10-implementation.md), [rank tracker](../review/round10/implementation.csv), [completion results](../review/round10/completion/README.md) and [next review](round11.md).

[Search all 220 findings](../review/round10/index.html) · [Ranked CSV](../review/round10/findings.csv) · [Reproduction guide](../review/round10/README.md) · [Standard checks](../review/round10/verification.txt)

**Start with incremental segment redaction.** With the same options, the library masked a card verification code and a birth date when it received all segments together, then exposed them in both display text and timed words when it received the segments one at a time. Turning off grouping did not help.

This review covers the working tree after the [Round 9 changes](round9-implementation.md). It adds only review materials. Of the 220 recommendations, **196 link to captured results** and **24 come from source inspection**. The list includes defects, recognition quality issues, proposed extensions and test improvements. Related entries may share a fix.

| Priority | Count | Suggested work |
| --- | ---: | --- |
| [P1](../review/round10/index.html#r1) | 15 | Preserve masked content, command meaning, numeric distinctions, training data quality and safe replay |
| [P2](../review/round10/index.html#r16) | 130 | Correct narrower behavior, align interfaces and strengthen acceptance checks |
| [P3](../review/round10/index.html#r146) | 75 | Improve diagnostics, optional language coverage, measurements and compatibility |

## What to tackle first

### 1. Keep dependent fields together across segment callbacks

I tested 80 synthetic phrases under the relevant category and again under all categories. Across 13,016 fixed-width text delivery schedules, the incremental text API agreed with whole-text masking every time. That agreement can still reproduce a missed match. For example, appending “one more time” to a nine-digit dictated SSN makes the full sequence visible in both modes.

The segment API produced a different result. Seven of the 80 phrases lost a mask during one-word segment delivery in both category configurations. Five involved card codes and two involved dates. A focused follow-up added 100 ms word timings and varied the grouping flag.

| Synthetic field | All segments together | Incremental segments, grouping off | Incremental segments, grouping on |
| --- | --- | --- | --- |
| CVV after card | Masked | Visible | Visible |
| Four-digit CVC after card | Masked | Visible | Visible |
| 29th February 2024 | Masked | Visible | Visible |
| 1st January, 1990 | Masked | Visible | Visible |
| Spoken email control | Masked | Masked | Masked |

The first fix should retain enough context for the next segment to complete the field. Test every possible cut before publishing either text or timed words. These cases use constructed segments and invented identifiers. They measure the redaction layer independently of speech recognition.

[Timed comparisons](../review/round10/timed.txt) · [Segment sweep](../review/round10/group.txt) · [Text delivery sweep](../review/round10/privacy.txt)

### 2. Compare command meaning across entry points

The CLI and library received the same local Q8 model, four threads and the same WAV for the file comparison. The library also received the encoded bytes and extracted PCM. The [parity capture](../review/round10/parity.jsonl) records the PCM fingerprint for each call.

| Recorded phrase | Observed output | Useful comparison |
| --- | --- | --- |
| Four “Don’t”s followed by “Please listen” | CLI retained four, library retained three | Both spelling variants synthesized to identical PCM |
| Four “Right”s followed by “Please listen” | Default decoding added three “write” tokens | Full context retained the intended four words |
| “Stop. Stop. Stop the car.” | Default decoding emitted four Stops | Full context and the live control emitted three |
| Four “Left”s followed by “Please listen” | Beam two inserted alternating directions | Default decoding preserved the request |

The alternate settings identify where to collect candidate scores and boundaries. Changing the global defaults needs broader evidence. For example, full context still returned “Museum” for “Resume.” The CLI versus library difference also needs investigation before attributing it to a specific stage.

The existing [extended speech controls](../review/round10/controls.jsonl) passed all 60 explicit checks. The separate [strict rhythm sweep](../review/round10/rhythm.jsonl) failed 8 of 57 cases, with seven ordinary misses and one stress miss. These are absolute misses against the test phrases. No earlier rhythm baseline was supplied.

### 3. Correct false matches before relying on accuracy differences

[Contextual scoring](../review/round10/score.txt) gave zero edits to “five to ten miles” against “9:55 miles.” It also broke a valid match between “ten to twelve people” and “10 to 12 people.” Both scoring modes treated “3/5” and “3 5” as identical. Pair each new equivalence test with a counterexample that must incur an edit.

The [corpus harness](../review/round10/corpus.txt) accepted the timed words “hell” and “oworld” for “hello world.” The missing space changes which word owns the timing. Simulated baselines also passed with negative joint searches and an impossible count of word-bearing segments. Validate these measurements before using them to promote a baseline.

### 4. Check the signal and label that reach training

The [training runs](../review/round10/train.txt) accepted a full second of constant PCM at two amplitudes, labelled “Hello.” The silence decision checks literal zeros before preprocessing. A one-sample impulse was accepted too. Check conditioned activity and distinguish clear silence from an advisory for extremely short activity.

A nonbreaking space and a zero-width space each trained as a complete target and produced nonzero loss. Require visible content without removing meaningful internal characters from multilingual text.

### 5. Separate confirmation position from replay position

In the [mixed live exchange](../review/round10/speech.jsonl#L57), the first published word was “Yes” at 2,500 ms. Several further words had already sounded. Restarting from the consumed-audio position risks skipping unconfirmed speech. Test disconnect and replay with a conservative audio offset, then test a writer failure before acknowledging the next event.

## Other measured results

- **Speaker labels** matched the expected number of distinct voices in 11 of 27 count-and-handoff clips. Correct counts can still hide a misplaced handoff. The test varies the count length and all nine ordered pairs of three synthesized voices. See [findings 98–103](../review/round10/index.html#r98).
- **Audio ingestion** accepted contradictory fact metadata with a sentinel data size and rejected an open RF64 stream carrying a correct frame count. The [32 WAV cases](../review/round10/media.jsonl) compare default and strict modes on files and stdin.
- **Model conversion** produced 16 loadable outputs across eight storage types and two containers. A [follow-up](../review/round10/roundtrip.jsonl) reproduced “quick-brown” versus “quick brown” in all three Q8 runs per format. A renamed GGML file was also reported as safetensors.
- **Bindings and service** checks covered 50 local and worker scenarios and 90 loopback requests. Two worker option failures detached the caller’s audio before rejection. Several new CLI settings lack corresponding API fields.
- **Distribution** checks used temporary staged archives and simulated registry responses. The isolated read-back checker accepted a broken root export and matching packages missing an imported Zig source. Separate packaging steps may catch these issues earlier.

## Verification and limits

The default Zig test build succeeded using cached unit-test results and ran the C smoke executable. Optimized CLI and library builds, 16 Bun tests with 189 assertions, integration, distribution, version and target checks, format checks and the tracked diff check passed. The optional strict rhythm command exited 1 as described above.

The review ran locally on Apple silicon with the default CPU builds. The 154 speech runs comprised 102 offline Tiny English Q8, 38 live Q8 and 14 Moonshine calls. The speech and speaker cases use generated voices. They are targeted examples with no population-level accuracy claim. Timing includes process startup and variable machine load. Hardware backends, other operating systems and published registries were outside this pass. The [reproduction guide](../review/round10/README.md) explains the fixtures, settings and capture formats.
