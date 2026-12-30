# Quiet audio at the start and end of a sentence

[Decoder](../../../src/decode/Transcriber.zig) · [Q8](q8.csv) · [Q5](q5.csv) · [Paired replay](overlap.py) · [Offline checks](test_overlap.py)

A window can contain all the words of a sentence even when its last timestamp is early. Decoding the remaining audio a second time produced “around the world” twice on one recording. The first copy occupied just 100 ms of aligned speech. The corrected reading gives the words 880 ms. Another sentence, “She said sadly,” appeared in two consecutive captions. The second copy occupied 80 ms of aligned speech.

## Decision rules

* For a connected ending already supported by two untimed readings and a timed reading with full context, accept a closing timestamp at the window limit. The decoder clamps timestamps to whole milliseconds. Include any remaining fraction of a millisecond. An earlier timestamp must still account for all but 250 ms of the window and advance by at least 300 ms.
* A final vowel can decay into up to 1.2 seconds of trailing audio. The existing tests for a sustained first sound, decay and renewed speech still apply. For quiet background after a sentence of at least four words, the decoder can also check the ending with two untimed searches. Both must agree on the word count and final three words. This leaves the words and original timestamp intact.
* Check overlapping 50 ms blocks of background every 10 ms and include the partial last step. A loud phrase earlier in the window cannot set the threshold on its own. The last 400 ms must contain a 10 ms block with at least one tenth of the peak RMS over the preceding second. A rise above five times the quietest block RMS, subject to a small absolute floor, disqualifies the tail. For ordinary endings the RMS must stay below 0.002 and 1.5% of the preceding peak.
* To shorten an exact three-word repetition, require two adjoining captions with all six words in 1–1.5 seconds. Alignment must put the copies on opposite sides of the cut, with no estimated times. The second copy must occupy at most 180 ms and at most half the duration of the first. A full-context timed reading and a separate untimed reading must both support the shorter phrase. The decoder returns the timed reading and flags the disagreement. This check allows up to 500 ms of quiet background at up to 0.004 RMS and 3% of the previous peak.

The automatic checks use the existing English-only search path. They do not filter specific phrases. A preliminary rule removed the only warning on one quiet “ten seconds” response that both versions missed. Requiring recent strong speech restored that warning. The missed response remains an error.

## Selection and scoring

The [previous replay](../phrases/README.md) supplied the baseline scores and audio. We included all 480 edited controls, both 120-recording batches named `additional` and `next`, and recordings meeting either of the following conditions on either checkpoint.

* A caption after the first lasted at most 1.2 seconds.
* The original run used at least one context check and at least two boundary checks.

The union contains 380 unedited recordings and 480 controls per checkpoint. Both checkpoints use the same IDs. We inspected errors while developing the rules, so these are targeted comparisons. The sample overrepresents difficult endings. Several controls share the same source recording. Treat the groups separately and do not extrapolate the error rate to new speakers.

The tables freeze the selected IDs and WAV hashes. The [runner](overlap.py) checks the audio, reference lengths and ordering through the previous study, pairs the runs and checks caption and word times. `changed` compares normalized words and `retimed` compares caption intervals. The `thanks` columns count adjacent “thank you” tokens in each reference and result. The group named `thanks` contains one genuine occurrence per reference. The [shared evaluation guide](../README.md) defines scoring. Rejected clips count as deletion of the whole reference. Search counts and decoded samples describe work and do not measure latency.

| Checkpoint | Group | Reference words | Word errors before → after | Improved | Worse | Caption times changed |
|---|---|---:|---:|---:|---:|---:|
| Q8 | 380 recordings | 6,937 | 566 → 555 | 5 | 0 | 6 |
| Q5 | 380 recordings | 6,937 | 555 → 552 | 2 | 0 | 3 |
| Q8 | 480 controls | 6,084 | 1,130 → 1,127 | 2 | 0 | 2 |
| Q5 | 480 controls | 6,084 | 1,220 → 1,215 | 3 | 0 | 3 |

On the unedited recordings Q8 ran 15 more boundary searches and one more full-context check. Q5 ran 21 more boundary searches. The number of decoded samples fell slightly for both checkpoints because the decoder skipped redundant windows. The number of genuine “thank you” occurrences recognized in each of the 64 dedicated controls stayed the same.

On Q5, removing a false caption on `5639-40744-0022` removed the only warning, even though “Atmos” for “utmost” and “as” for “and” remained. The Q5 result on `8555-284449-0016` gained a warning on “department” for “deportment.” The corrected Q8 “She said sadly” result also gained a warning because the two searches disagreed.

## Quiet openings

A separate [Q8](lead-q8.csv) and [Q5](lead-q5.csv) comparison starts with the ending corrections already enabled. The detector can isolate a few hundred milliseconds of background as a turn before the first spoken sentence. Decoding the isolated audio on its own sometimes added “you” or “thank you” at the start. The revised decoder keeps all those samples with the sentence. It does not match any particular word.

The rule applies only to a proposed isolated first turn at sample zero under the default energy detector with faint-speech handling and automatic English-only decoding. It requires an opening of 250–600 ms, at least a second of following audio and no more than 15 seconds in the region. The opening must lack sustained pitch evidence. Its absolute peak must stay at or below 0.006. The loudest full 10 ms block must have RMS at or below 0.002 and at most 1% of the next second’s peak RMS. At least three quarters of the opening blocks must reach one tenth of the opening peak RMS. This protects short words with a distinct attack. The following second needs at least five strong blocks.

We screened the earlier 1,985 inputs for a proposed isolated opening of up to 800 ms at the start of the first detected region. The comparison includes all 21 unedited candidates, all 32 word pairs and 48 extra quiet-word controls. Each extra control takes the first word of a repeated pair, reduces its volume by 36, 42 or 48 dB and appends a recorded sentence after 100 ms of silence. The pairs cover four words spoken by four synthesized voices. The `first` columns check the first normalized word. `reviewed` in these tables records any difference in captured fields other than processing time.

A first version let two volume settings of “sit” pass the pitch check. It increased the total errors by one on Q8 and two on Q5. We added the test for how much of the opening contains sound. These controls informed development. Several original words still go unrecognized. Since both studies use some of the same recordings, report the tables separately.

| Group | Examples | Q8 word errors before → after | Q5 word errors before → after |
|---|---:|---:|---:|
| Unedited recordings | 21 | 38 → 31 | 44 → 37 |
| Word pairs | 32 | 44 → 44 | 41 → 41 |
| Quiet first words | 48 | 52 → 52 | 74 → 74 |

The opening check changed caption times on nine recordings per checkpoint. Six Q8 transcripts and seven Q5 transcripts improved. Both checkpoints went from five to ten exact transcripts. On both models, recording `7021-79740-0006` lost its only warnings while two errors remained. The 80 controls kept all recorded fields apart from elapsed time.

Only 9 of 48 quiet first words matched on Q8 and 5 on Q5. Each attenuation level has 16 examples. The count falls as the first word gets quieter, even though the following sentence stays at the same level.

| First word attenuation | Q8 correct | Q5 correct |
|---|---:|---:|
| 36 dB | 5 | 3 |
| 42 dB | 3 | 2 |
| 48 dB | 1 | 0 |

## Interface checks

The tables use the optimized CLI throughout. For the ending changes, the optimized CLI, native file input and native PCM input agreed on all eight Q8 and six Q5 recordings with changed words or caption times. The comparison includes word timestamps.

For the opening changes, the optimized CLI, native file input and native PCM input agreed on all nine retimed recordings per checkpoint. This includes transcript text, word and caption timestamps, warnings and search counters.

Use matching build modes for this comparison. A separate run comparing the optimized CLI with a debug library gave the same text but different timing on four Q8 and five Q5 recordings. On Q5, the caption break in `6829-68771-0010` moved from 6.60 s to 5.90 s and shifted “resources” to the next caption. The debug library also raised a lexical warning on `7021-79740-0006` that the optimized CLI omitted.

## Replay

Use three disposable copies of the same revision with matching dependencies. Set `PREVIOUS` and `MIDDLE` to two of them and run the commands from the third. See the [previous setup](../phrases/README.md#replay) for required archives, checkpoints, voices and tools.

The [full reversal](baseline.diff) restores the preceding decoder with SHA-256 `6641897407f34908ff4f4b29860561c6a7f3d7aa41ac44427747304fa0f9bfbe`. The [opening reversal](lead.diff) keeps the ending changes, with SHA-256 `ab9377ba8003f110a998892813ccb1d3e3ee566ef5d0ae9df18802b11eb18efe`. The hashes refer to `src/decode/Transcriber.zig`. In the third copy, undo the later [quiet turn change](../quiet_turns/README.md) to reproduce the opening scores.

```sh
set -eu
D=review/recognition/overlap
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
(
    cd "$MIDDLE"
    patch -p1 < "$D/lead.diff"
    zig build install lib -Doptimize=fast -j1
)
patch -p1 < "$D/../quiet_turns/baseline.diff"
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
ENDS="$MIDDLE/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 "$D/../real.py" prepare-extra
python3 "$D/../real.py" prepare-fresh
python3 "$D/../contextual/short.py" "$OUT/short" prepare < "$ARCHIVE"
python3 "$D/../clauses/unseen.py" prepare "$OUT/unseen" < "$ARCHIVE"
python3 "$D/../tails/additional.py" "$ARCHIVE" "$OUT/additional"
python3 "$D/../tails/pairs.py" "$OUT"
python3 "$D/../agreement/next_batch.py" prepare "$ARCHIVE" "$OUT/next"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/overlap.py" endings "$cp" "$BEFORE" "$ENDS" "$OUT"
    python3 "$D/overlap.py" openings "$cp" "$ENDS" "$AFTER" "$OUT"
    cmp "$D/$cp.csv" "$OUT/$cp.csv"
    cmp "$D/lead-$cp.csv" "$OUT/lead-$cp.csv"
done
python3 "$D/test_overlap.py"
```
