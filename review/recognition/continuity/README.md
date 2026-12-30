# Checking name spellings

[Recognition report](../../../docs/recognition.md#checking-name-spellings) · [Tiny English Q8](q8.csv) · [Tiny English Q5](q5.csv) · [Timing](timing.csv)

The [runner](names.py) sends the same list to both builds on every recording in each group. The 8, 12 and 10 terms in `NAMES` came from the group references. No hints are selected by recording and no labels enter the decoder. This tests optional vocabulary support when a caller knows names in advance. These results do not estimate unprompted recognition.

* The [parent instructions](../README.md) describe the LibriSpeech audio and scoring. We used `read`, `tune` and `hold` with the original levels, default search, four threads and the default boost of 2.5. The same 393 clips and 8,448 reference words are scored once per model. All these recordings were used in previous studies. The second version used `hold` to investigate split names and a short trailing fragment.
* `names` counts occurrences of list entries in each reference, treating possessives as the same name. `hits` sums the smaller of reference and recognized counts for each entry within the recording. `extra` counts output occurrences beyond the reference count. This scoring is case insensitive and does not check name order. Word error counts use the original ordered scoring including possessives. A refused transcript incurs a deletion for every reference word.
* `changed` compares normalized words. `searches` and `revisions` are the new spelling counters. Both sides report the number of warned windows. Changed and revised recordings are replayed with word timestamps to check alignment bounds, transcript agreement and search counts. [Interface comparisons](interfaces.py) exercise the CLI, file and PCM paths for accepted revisions. [Other controls](controls.py) check zero boost and caller-selected search modes.
* A [further check](transfer.csv) applies the same two speaker-group lists to all 160 recordings in `fresh`, four other recordings per speaker. The [runner](transfer.py) assigns each recording by speaker alone. This check was added after fixing the decoder. The recordings themselves appeared in earlier evaluations without these lists.
* The [timing comparison](timing.py) uses the first recording per speaker in `tune` and `hold`. Each executable gets two warmup clips. Two measured pairs reverse the order and check repeatability. `time` sums CLI processing milliseconds. `cpu_ms` includes child process setup and model loading. Expect timings to vary.

## Replay

Prepare `read`, `tune` and `hold` as in the parent instructions. Keep the original archive for `prepare-fresh`. Use macOS arm64, Zig 0.17.1, Python 3.11 and Bun. Set `PREVIOUS` to the absolute path of an independent source copy with identical dependencies. Apply the [reversal of the word, prompt and loop checks](../phrases/baseline.diff), [caption confidence reversal](../agreement/baseline.diff), [tail review reversal](../tails/baseline.diff), [clause review reversal](../clauses/baseline.diff), [boundary review reversal](../omissions/baseline.diff), the [context check reversal](../contextual/baseline.diff) and the [later spelling reversal](../spellings/baseline.diff) to both working copies first. Apply the [reverse patch](baseline.diff) in the earlier copy only. The previous transcriber SHA-256 is `8292576c5b59b38d03a47844e6a53147d2daaf08f8a2342fb060963a73b6845d`.

```sh
set -eu
D=review/recognition/continuity
OUTPUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
patch -p1 < "$D/../phrases/baseline.diff"
patch -p1 < "$D/../agreement/baseline.diff"
patch -p1 < "$D/../tails/baseline.diff"
patch -p1 < "$D/../clauses/baseline.diff"
patch -p1 < "$D/../omissions/baseline.diff"
patch -p1 < "$D/../contextual/baseline.diff"
patch -p1 < "$D/../spellings/baseline.diff"
(
    cd "$PREVIOUS"
    patch -p1 < "$D/../phrases/baseline.diff"
    patch -p1 < "$D/../agreement/baseline.diff"
    patch -p1 < "$D/../tails/baseline.diff"
    patch -p1 < "$D/../clauses/baseline.diff"
    patch -p1 < "$D/../omissions/baseline.diff"
    patch -p1 < "$D/../contextual/baseline.diff"
    patch -p1 < "$D/../spellings/baseline.diff"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j3
)
zig build install lib -Doptimize=fast -j3
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
python3 review/recognition/real.py prepare-fresh
python3 "$D/transfer.py" "$BEFORE" "$AFTER" "$OUTPUT"
cmp "$D/transfer.csv" "$OUTPUT/transfer.csv"
python3 "$D/controls.py" "$BEFORE" "$AFTER" "$OUTPUT/controls"
python3 "$D/timing.py" "$BEFORE" "$AFTER" "$OUTPUT/timing.csv"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/names.py" "$cp" "$BEFORE" "$AFTER" "$OUTPUT"
    cmp "$D/$cp.csv" "$OUTPUT/$cp.csv"
    python3 "$D/interfaces.py" "$ASR_MODEL" "$OUTPUT/$cp.csv"
done
python3 "$D/test_names.py"
```
