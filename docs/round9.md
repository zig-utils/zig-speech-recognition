# Round 9 review

[Search 189 findings](../review/round9/index.html) · [Ranked CSV](../review/round9/findings.csv) · [Reproduction guide](../review/round9/README.md) · [Verification log](../review/round9/verification.txt)

**Start with incremental redaction.** A sentence that masks correctly on its own can reveal a number when the next clause arrives. In one case enabling every category gave worse results than enabling IP masking alone. The next priorities are preserving the meaning of short commands and correcting scores that treat different numeric values as identical.

This review covers the working tree after the [Round 8 implementation](round8-implementation.md). It adds probes and review materials only. The 189 entries include observed failures, opportunities to improve quality, and suggested controls. **182** link to captured results and **7** are source observations. Related findings may share a fix. Each entry gives a proposed change and a check for that change.

## What to fix first

| Priority | Count | Use |
| --- | ---: | --- |
| [P1](../review/round9/index.html#r1) | 29 | Exposure of private text, changed meaning, false score matches, mislabeled data or release identity |
| [P2](../review/round9/index.html#r30) | 126 | Narrower correctness issues, quality improvements and missing checks |
| [P3](../review/round9/index.html#r156) | 34 | Diagnostics, compatibility, observability and follow-up controls |

### 1. Keep masking consistent across delivery paths

The test appends “and please call me next Thursday after lunch” to each candidate. It runs the entire sentence through the redactor once, then supplies equal-sized chunks followed by a separate final flush. The table counts outputs **different from the one-shot result**. Each width uses the same sentence. These fractions describe the test schedules, not an estimated failure rate on real recordings.

| Candidate | Single category | All categories | First observed discrepancy |
| --- | ---: | ---: | --- |
| Local phone, hyphen | 14/59 | 14/59 | Local number exposed |
| Local phone, spaces | 26/59 | 26/59 | Both groups exposed |
| Local phone with extension | 36/72 | 36/72 | Base and extension exposed |
| Spoken IP address | 37/80 | 80/80 | Four octets exposed |
| IPv4 with spoken dots | 35/72 | 72/72 | Four octets exposed |
| Individually dictated SSN digits | 35/70 | 35/70 | All nine digits exposed |
| Hyphenated SSN control | 0/61 | 0/61 | Matched at every width |

[Chunk-width evidence](../review/round9/trail.txt) · [Segment callback evidence](../review/round9/segments.txt) · [Findings 1–4](../review/round9/index.html#r1)

The one-word segment test exercises a second path. Both spoken IP examples are protected with IP alone and exposed with all categories. “Email j o e at example dot com” releases the first two initials. A marker in every affected segment is intentional. The problem is visible original content. Track the context that made a match valid until the last affected byte or segment can be delivered. Test every emitted fragment as well as the assembled result.

### 2. Preserve commands, counts and speaker turns

| Input | Observed output | Passing comparison |
| --- | --- | --- |
| Four Lefts followed by Please listen | Tiny Q8 inserts Right and two more Lefts | Full context and disabled timestamp tokens both retain the intended sequence |
| Four Rights followed by Please listen | The only segment ends at 1.5 s on a 3.258 s clip | Beam three and full context recover the request |
| Two opening Stops, 100 ms gaps | Live decoding ends with RepetitionLoop at 500 and 1000 ms steps under all four endpoint configurations | The 1700 and 3000 ms steps complete |
| Three, six or nine Yes/No exchanges, 800 ms gaps | Live decoding adds one No per three exchanges | Offline Tiny and Moonshine keep the counts |
| Yes, No, Yes with the outer replies at 10% gain | Three identical speaker labels even when requesting two | Normalization restores the return to the first speaker on that sample |

[Paired search settings](../review/round9/recovery.jsonl) · [Live commit cursors](../review/round9/live.jsonl) · [All 192 audio observations](../review/round9/audio.jsonl)

For the three-pair clip, the default 1000 ms step commits “No. No.” in one update at 8590 ms. Fixed endpointing removes the duplicate but defers some text until the end. A 600 ms silence interval also preserves the six words. Keep the [16 successful trailing double-command controls](../review/round9/live.jsonl) when evaluating any repeat suppression. These are comparisons on synthetic speech with specific models. They identify useful recovery candidates and cannot establish a single cause or a general accuracy rate.

### 3. Fix false matches before using the evaluator to accept decoder changes

With contextual scoring, the evaluator reports zero primary edits for each of `-.5` versus `5`, `.5%` versus `5 percent`, and `- 5%` versus `5%`. It also merges the two observations `2 0.5` into `2.5`. Keep the distinction between a literal decimal and a normalized half fraction. Add negative controls for magnitude, sign and identifier order before extending the optional vocabulary. [Scoring evidence, lines 100, 160 and 260–267](../review/round9/text.txt) · [Finding 6](../review/round9/index.html#r6)

### 4. Check data and interface contracts

- **Training** accepted digital silence labeled Stop, a conflicting padded training copy and two contradictory labels for one held-out recording. The existing validation silence check caught the corresponding held-out silence. [Training runs](../review/round9/train.txt)
- **HTTP** accepted little-endian format metadata on big-endian L16 and rejected matching big-endian metadata. Check both direct and multipart requests using equivalent PCM. [Media requests](../review/round9/http.jsonl)
- **Timed output** put the sign of a negative quantity on the previous subtitle. Other examples split an accent, a flag, an email alias and a degree symbol from their neighbors. [Rendered cues](../review/round9/captions.jsonl)
- **Release checks** accepted simulated matching archives whose own package identity differed from the checkout. This is a test of the standalone read-back script. The release workflow has other gates. No registry was contacted by this probe. [Mock registry results](../review/round9/package.txt)

## Coverage

| Area | P1 | P2 | P3 | Total |
| --- | ---: | ---: | ---: | ---: |
| [Redaction](../review/round9/index.html?area=Redaction) | 10 | 14 | 1 | 25 |
| [Recognition](../review/round9/index.html?area=Recognition) | 9 | 12 | 2 | 23 |
| [Scoring](../review/round9/index.html?area=Scoring) | 4 | 26 | 2 | 32 |
| [Training](../review/round9/index.html?area=Training) | 3 | 4 | 4 | 11 |
| [HTTP service](../review/round9/index.html?area=HTTP%20service) | 1 | 6 | 4 | 11 |
| [Distribution](../review/round9/index.html?area=Distribution) | 1 | 5 | 2 | 8 |
| [Timed exports](../review/round9/index.html?area=Timed%20exports) | 1 | 13 | 2 | 16 |
| [Bun and C ABI](../review/round9/index.html?area=Bun%20and%20C%20ABI) | 0 | 9 | 3 | 12 |
| [Command line](../review/round9/index.html?area=Command%20line) | 0 | 7 | 6 | 13 |
| [Live transcription](../review/round9/index.html?area=Live%20transcription) | 0 | 3 | 1 | 4 |
| [Audio ingestion](../review/round9/index.html?area=Audio%20ingestion) | 0 | 5 | 3 | 8 |
| [Corpus checks](../review/round9/index.html?area=Corpus%20checks) | 0 | 14 | 2 | 16 |
| [Contention benchmark](../review/round9/index.html?area=Contention%20benchmark) | 0 | 8 | 2 | 10 |
| **All areas** | **29** | **126** | **34** | **189** |

## Verification and scope

All 15 Zig build steps succeeded using the local cache. The optimized CLI and native library built successfully. All 15 Bun tests, integration checks, local distribution tests, compiler and format checks, Zig formatting and Git whitespace checks passed. The probes deliberately include failing, advisory and passing examples. A successful probe process simply means it captured the behavior.

This was a macOS arm64 CPU review using Zig 0.17.1 and Bun 1.4.4. It did not exercise Metal, Accelerate, other operating systems, remote registries or publication. The measured speech cases use local models and synthetic voices. Corpus and contention checks use controlled stand-ins. Source references point to this working-tree snapshot.
