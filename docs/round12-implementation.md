# Round 12 implementation and measurements

[Browse all 232 findings](../review/round12/index.html) · [Implementation CSV](../review/round12/implementation.csv) · [Numbers](../review/round12/after/results.json) · [Reproduction](../review/round12/README.md) · [Original review](round12.md)

**201 entries cover implementation changes and 31 cover speech or performance measurements.** A measured item can still have a failed recognition target. The original rank, observation, proposed test and input remain available alongside each change.

## Privacy and caller contracts

The [mask probe](../review/round12/after/probe.txt#L149) covers 115 inputs with category-only and combined policies. Across 51 findings, 49 examples changed under the broad policy. Two deliberately preserve the original output. The opt-in birth-cue policy protects the time in a birth timestamp and leaves unrelated schedules visible. The default masks a full calendar date even without a birth cue. Quantity exceptions are opt-in. The [incremental checks](../review/round12/after/policies.txt) replayed 17,672 chunk widths with a trailing sentence and matched the corresponding full output in every case. This measures consistency. It cannot establish recall on unseen identifiers or prove a transcript safe for publication.

[JavaScript and worker checks](../review/round12/after/client.jsonl) cover option names, ownership before transfer, invalid language qualifiers, disabled endpoints, pending frame formats and worker lifecycle errors. The [C checks](../tests/c/smoke.c) exercise named replacement flags and the checked reason query. [CLI probes](../review/round12/after/cli.jsonl#L42) include indexed batch failures, final summaries, combined output diagnostics and separate JSON warning and error records.

## Recognition

The [before](../review/round11/completion/after.jsonl) and [after](../review/round12/after/speech.jsonl) runs used the same PCM hashes, prompts and flags. They count normalized text matches on synthetic voices. Some clips appear under multiple search settings. These are regression checks for the local models, not population estimates.

| Set | Prior exact | New exact | Errors warned | Correct results warned |
| --- | ---: | ---: | ---: | ---: |
| Isolated commands | 74/94 | 74/94 | 20/20 | 62/74 |
| Context prompts | 8/10 | 8/10 | 2/2 | 3/8 |
| Repeated commands | 17/20 | 17/20 | 2/3 | 11/17 |
| Closing requests | 4/6 | 4/6 | 2/2 | 4/4 |
| Affirmative and negative speech | 39/60 | 40/60 | 15/20 | 11/40 |
| Additional commands | 42/70 | 46/70 | 23/24 | 45/46 |
| **Combined** | **184/260** | **189/260** | **64/71** | **136/189** |

Every previous exact match was retained. Eight of nine blank commands yielded text. Four were correct. The remaining blank, May, triggered decoding and remained empty even with VAD disabled. The final [activity and cutoff replay](../review/round12/after/recheck.jsonl) repeats those nine clips after tightening the fallback. Both sides of 16,800 samples now agree in each input mode. The file recognizer still says List for Lift. None of the four background controls produced text or entered the short fallback. [Level and frame sweeps](../review/round12/after/signals.txt) recovered all 60 interrupted-vowel fixtures and rejected the isolated clicks. The lowest tested level missed the synthetic vowel at all three rates. The production detector runs after resampling to 16 kHz.

**Warnings are sensitive and noisy.** The number of correct results flagged rose from 115 to 136. Both prompted substitutions and both Call → Cool errors in the final controls now carry warnings. The genuine Cool controls also carry warnings. A context conflict can be valid speech. The decoder never substitutes a prompt word solely to resolve a conflict. All five correct Wait runs still triggered review. The [20 repeated requests](../review/round12/after/repeats.jsonl) produced 16 warning windows grouped into 13 events. Karen’s Stock → Stop remained unflagged. Individually extracted beats matched 8/8 Stop and 2/8 Stock. Agreement between searches can be wrong.

The [additional contrasts](../review/round12/after/experiments.jsonl) cover plural endings, vowel and consonant changes, gain, onset context, prompted names and a genuine two-word request. These exploratory runs preceded the last warning and cutoff changes. Use the final recheck for those two behaviors. The [Moonshine rhythm tests](../review/round12/after/results.json) matched 18/18 four-beat and 17/18 five-beat requests. The closing two words survived all 36 tests. Only 2/12 opening-and-follow-up tests were fully correct, both standalone. Joining another turn can still destabilize the repeated opening. Retry costs and successful repairs are counted separately. Discarded samples are aggregated by reason for a recording. The API does not retain an unbounded per-discard trace.

## Timing and cost

[Speaker and list replay](../review/round12/after/voice.jsonl) preserved attribution and word order on all 27 clean speaker pairs, with switch errors at most 10 ms. All 18 ordinary controls matched. At a nominal 100 ms overlap, reduced gain collapsed two speakers into one. One positive-gap case repeated the entire text. These tests vary splice locations and gain and cannot establish accuracy on simultaneous speakers.

The separated list estimates were within 10 ms of the activity reference. The [hand-marked connected lists](../review/round12/after/boundaries.jsonl) use spectrogram landmarks fixed before inspecting the predictions. One list produced a single hyphenated token and had no internal boundaries. For the six intervals on the other, median absolute onset and offset errors were 42.5 and 59 ms. These labels are approximate. Timing refinement remains restricted to matching repeated lists with distinct acoustic islands.

| List cadence | First tentative | First confirmed | Encoder frames | Cached turn hits |
| ---: | ---: | ---: | ---: | ---: |
| 500 ms | 1,000 ms | 1,500 ms | 9,900 | 10 |
| 1,000 ms | 1,000 ms | 2,000 ms | 9,900 | 7 |
| 1,700 ms | 1,700 ms | 3,020 ms | 9,900 | 2 |

Three interleaved trials per cadence preserved committed words. A [300 ms first step](../review/round12/after/profile.txt) made tentative text available at 300 ms. It delayed confirmation at two of the three cadences. The three fragment runs still confirmed at 2,700 ms. They reported zero cached boundary hits. The earlier commit path requires both a cached boundary and prior word agreement. The synthetic threshold test separately checks 14,399, 14,400 and 14,401 samples.

The [preloaded comparison](../review/round12/after/profile.txt) drops trial zero and alternates the order of the two expansion settings. On four deliberately difficult clips repeated four times, full-window recovery scored 12/16 versus 0/16. Median wall times were 5.25 and 5.36 seconds respectively. The observed p95 values were 17.04 and 11.83 seconds. The enabled runs took 14.08 seconds longer in total, or 0.85 additional matches per extra second. Each setting has only 16 observations. Heavy concurrent host activity makes these timings unsuitable for production capacity estimates.

For 60 seconds of PCM, moving retained samples copied 1,939,200 bytes for continuous audio and 7,854,080 for rapid turns. A simulated 96,000-sample buffer with a moving start would copy 1,260,800 and 628,480 bytes respectively. The simulation excludes allocator growth. The current implementation skips zero-distance copies. The repeated hint benchmark needed ten tokenizer calls for both the original and duplicate lists and produced identical sequences.

## Scoring, models and operations

* All 79 ranked contextual scoring checks achieved the expected equivalence or distinction. The 141 previous contextual comparisons retained their prior zero-edit classifications. The [normalized text](../review/round12/after/norm.txt) is ordered by the 148 current rows followed by the 141 older rows. Joined initials and sound-tag filtering are enabled in these probes.
* Borrowed GGUF loads retain a token slice table backed by the model. The test checks every pointer and compares owned slab bytes with the sum of token lengths. Counts and duplicate recognized keys are validated during parsing.
* Checkpoint version 5 stores the optimizer settings alongside the existing configuration. Tests restore versions 3 and 4, verify mismatch diagnostics and compare resumed training. Cached audio identity, reuse ordering, rollback memory and evaluation-only validation have separate handling.
* Server metrics separate cancelled compute waits, include longer histogram buckets and track active uploads. The watchdog shortens its next sleep to the nearest known deadline. The synthetic clock checks rounding. It cannot bound system scheduling delays.
* The contention benchmark reports supplied expectations, warmup failure, exact repeatability, duration tolerance and measured sample counts independently. Package comparison emits machine-readable change types, sizes and modes and distinguishes malformed input from drift.

[Verification details](../review/round12/after/verification.txt) include the host build limitations. The [42 reference cases](../review/round12/after/reference.jsonl) retained 40 matches and all five tested speaker patterns. The [beat grid](../review/round12/after/beats.jsonl) retained 16/18 matches and respected the explicit search caps. All [36 parity records](../review/round12/after/parity.jsonl) passed the word-count check.

