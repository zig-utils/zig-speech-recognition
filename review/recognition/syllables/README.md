# A caption cut inside a syllable

[Q8 results](q8.csv) · [Q5 results](q5.csv) · [Paired replay](syllables.py) · [Offline tests](test_syllables.py)

Both Tiny English checkpoints added “App” after “He dropped a handful into her lap.” On Q5 the caption ended at 2.00 seconds. Word alignment squeezed “lap” into 1.94–1.98 seconds. With the rest of the audio available, the same word aligned to 2.06–2.40 seconds. The decoder now uses the sound of the final consonant and repeated readings of the sentence to close the caption at 2.30 seconds. Both checkpoints return the sentence once.

## Results

| Input | Q8 trials | Q8 errors | Q8 exact | Q5 trials | Q5 errors | Q5 exact |
|---|---:|---:|---:|---:|---:|---:|
| Original recordings | 31 | 75 → 68 | 6 → 10 | 37 | 84 → 79 | 8 → 11 |
| Appended reply | 24 | 30 → 30 | 3 → 3 | 24 | 24 → 24 | 7 → 7 |
| Reply attenuated by 24 dB | 24 | 45 → 45 | 1 → 1 | 24 | 41 → 39 | 1 → 2 |

Across 164 trials, 11 improved, none gained word errors and none failed. All 19 revised transcripts retained a disagreement warning. Nine more trials changed search statistics only. The original recordings have 566 reference words on Q8 and 578 on Q5. Both models dropped extra words after “it will not happen” and “grandmother did before me.” The first recording still has one word error on each model. Only Q5 removed the extra “sight” after “insight.” Q8 disagreed on an earlier word. The [follow-up on that disagreement](../crossing/README.md) corrected both errors on Q8.

**Short answers remain difficult.** All 48 trials with the original reply level stayed unchanged. The last word matched the reference in 25 of those trials and just 8 of 48 quieter trials. No individual reply gained or lost a final word match. Ten quiet transcripts changed. In eight, the decoder replaced a wrong word with an omission. In another it dropped “And site” but missed “Ah.” In the last it removed “sight” and kept “Ah.”

One example is `237-134500-0019-dark-100-24`. The edited recording places “Dark” at 2.42 seconds. The initial speech window ended at 2.41 seconds. Both models used to add “F.” The revised transcript ends after “lap.” The [following replay](../answers/README.md) shows how checking the remaining audio recovered this reply.

## How it works

The [transcriber](../../../src/decode/Transcriber.zig) extends the [previous ending check](../displaced/README.md) for short gaps in automatic English decoding. It uses the same model for all readings, so agreement can still preserve a mistake.

1. Look for 220–600 ms left after a caption with four to 24 words. Require at least one second of preceding audio and strong activity on each side of the cut. Reject digits, repeated phrases and evidence of a new voice after a pause, including a sustained rise below the preceding speaker’s activity threshold.
2. Allow a brief weak burst with many zero crossings after 50–100 ms of quiet. It must start at least 70 ms after the cut, last at most eight active 10 ms frames and settle for at least 40 ms.
3. Align the original words up to the cut and over the full window. Require exact alignment of the last two words. The original last word has at most 40 ms per letter, capped at 240 ms. The longer alignment must meet the previous displacement check or show a word lasting at least 220 ms that starts no earlier than 160 ms before the cut, ends at least 200 ms later and finishes within 160 ms of the window end.
4. Require agreement on the sentence from two untimed readings at beam widths two and three and a timed reading at width two with the full context. A closing quotation mark can move in the timed reading. Check the proposed end against the audio. A 200 ms advance can suffice when the timestamp lands within 220 ms of the window end.
5. If the timestamp stays fixed, allow a distinct release at least 200 ms later only for endings in p, t, k, b, d or g. Require a stronger lexical score, no temperature fallback and two matching untimed readings on each encoder context.

## Selection and verification

We used archived transcripts from [1,505 audiobook recordings](../phrases/README.md). The final caption had to touch its predecessor, last 25–750 ms after rounding and follow a caption lasting at least one second. The two checkpoints selected overlapping sets. The CSVs freeze the inputs because some archived observations predate other decoder fixes.

For six source sentences, the replay appends another speaker saying “Ah” or “Dark” after zero or 100 ms of silence, at the original level or 24 dB lower. Both checkpoints use the same 48 edits. The source intervals are in the replay script. These recordings informed development. The scores cannot estimate general accuracy on independent speakers or spontaneous dialogue.

We compared compact native Zig builds on 16 kHz mono PCM with DC removal and four threads. On all 28 trials with changed output or search statistics, enabling word timestamps preserved the measured results. The staged CLI also matched the revised scores on all 28. The CLI, native file and signed 16-bit PCM APIs agreed on all 19 transcript changes, including word times and warnings.

The host terminated the standard optimized build. For verification we compiled the same Zig sources in stages, splitting the CLI into six LLVM modules and dropping an unsupported optimizer hint for the local LLVM splitter. The replay below uses standard optimized builds. Performance and exact replay with those builds remain unverified.

## Replay

Run from a disposable checkout. Set `PREVIOUS` to another copy of the same revision. Use the [same model files and audio archive](../phrases/README.md#replay). The [reverse patch](baseline.diff) restores the previous transcriber with SHA-256 `96eae9185d3f5756c17caacf301bf045ea34c803fa48577cfd5b87606b3c75ac`. Run both builds in the same mode.

```sh
set -eu
D=review/recognition/syllables
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
patch -p1 < "$D/../answers/baseline.diff"
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 "$D/../real.py" prepare-extra
python3 "$D/../real.py" prepare-fresh
python3 "$D/../contextual/short.py" "$OUT/short" prepare < "$ARCHIVE"
python3 "$D/../clauses/unseen.py" prepare "$OUT/unseen" < "$ARCHIVE"
python3 "$D/../tails/additional.py" "$ARCHIVE" "$OUT/additional"
python3 "$D/../agreement/next_batch.py" prepare "$ARCHIVE" "$OUT/next"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/syllables.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    cmp "$D/$cp.csv" "$OUT/syllables-$cp.csv"
done
python3 "$D/test_syllables.py"
```
