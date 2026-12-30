# Focused spelling checks

[Recognition report](../../../docs/recognition.md#focused-spelling-checks) · [Q8](q8.csv) · [Q5](q5.csv) · [160 additional clips](transfer.csv) · [320 additional clips](extra.csv) · [Misleading names](distractors.csv) · [Timing](timing.csv)

Both builds receive the same [group lists](../continuity/names.py). The [preceding comparison](../continuity/README.md) defines the inputs, model hashes, normalization, failure handling, warnings and name counts. Neither build receives the reference transcript. A name hit counts a matching occurrence anywhere in a clip. The word error count also measures sequence and possessive errors.

* The 393 main recordings and the 160 additional recordings in `transfer.csv` informed this change. The 320 recordings in `extra.csv` were previously used in other recognition checks. This is their first comparison with the fixed lists. The [runner](../continuity/transfer.py) uses each speaker's original group. Together the Q8 sets cover 873 distinct recordings from 41 speakers. The Q5 set repeats the main sample with a different quantization.
* [Misleading names](distractors.py) selects a subset of the main recordings by reference word and supplies a fixed list of near spellings absent from those references. This is a stress test. The 37 main recordings informed the change. The [additional check](additional.csv) uses the same near spellings on 13 other recordings selected after the last decoder change. These rows overlap with the speech comparisons and are scored separately. The `extra` column counts unwanted occurrences of a supplied spelling.
* The [tests](test_spellings.py) check clip identities, prior results, separate totals, and the timing order. To reproduce the word scores run the commands below. Timings will vary. The reverse patch restores the preceding `Transcriber.zig` with SHA-256 `3bebdeb983a11988777db573e7abf7cfb8829a56f5bbcc8ee3bc68a3068d3178`.

## Replay

Use the [parent instructions](../README.md) for LibriSpeech audio, the two checkpoints and the build environment. Prepare `read`, `tune` and `hold` first. Run from the repository root. Set `PREVIOUS` to the absolute path of an independent copy with identical dependencies and apply the [reversal of the word, prompt and loop checks](../phrases/baseline.diff), [caption confidence reversal](../agreement/baseline.diff), [tail review reversal](../tails/baseline.diff), [clause review reversal](../clauses/baseline.diff), [boundary review reversal](../omissions/baseline.diff) and the [context check reversal](../contextual/baseline.diff) to both copies. Apply the [patch](baseline.diff) only to the earlier copy.

```sh
set -eu
D=review/recognition/spellings
C=review/recognition/continuity
OUTPUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
patch -p1 < "$D/../phrases/baseline.diff"
patch -p1 < "$D/../agreement/baseline.diff"
patch -p1 < "$D/../tails/baseline.diff"
patch -p1 < "$D/../clauses/baseline.diff"
patch -p1 < "$D/../omissions/baseline.diff"
patch -p1 < "$D/../contextual/baseline.diff"
(
    cd "$PREVIOUS"
    patch -p1 < "$D/../phrases/baseline.diff"
    patch -p1 < "$D/../agreement/baseline.diff"
    patch -p1 < "$D/../tails/baseline.diff"
    patch -p1 < "$D/../clauses/baseline.diff"
    patch -p1 < "$D/../omissions/baseline.diff"
    patch -p1 < "$D/../contextual/baseline.diff"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j3
)
zig build install lib -Doptimize=fast -j3
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
python3 review/recognition/real.py prepare-extra
python3 review/recognition/real.py prepare-fresh
python3 "$C/transfer.py" "$BEFORE" "$AFTER" "$OUTPUT"
python3 "$C/transfer.py" "$BEFORE" "$AFTER" "$OUTPUT" extra
python3 "$D/distractors.py" "$BEFORE" "$AFTER" "$OUTPUT"
python3 "$D/distractors.py" "$BEFORE" "$AFTER" "$OUTPUT" additional
for tag in transfer extra distractors additional; do cmp "$D/$tag.csv" "$OUTPUT/$tag.csv"; done
for tag in transfer extra; do python3 "$C/interfaces.py" "$ASR_MODEL" "$OUTPUT/$tag.csv"; done
python3 "$C/controls.py" "$BEFORE" "$AFTER" "$OUTPUT/controls"
python3 "$C/timing.py" "$BEFORE" "$AFTER" "$OUTPUT/timing.csv"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$C/names.py" "$cp" "$BEFORE" "$AFTER" "$OUTPUT"
    cmp "$D/$cp.csv" "$OUTPUT/$cp.csv"
    python3 "$C/interfaces.py" "$ASR_MODEL" "$OUTPUT/$cp.csv"
done
python3 "$D/test_spellings.py"
```
