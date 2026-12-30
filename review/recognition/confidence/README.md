# Caption warning comparison

[Results and limitations](../../../docs/recognition.md#reviewing-uncertain-wording) · [Q8 trials](q8.csv) · [Q5 trials](q5.csv) · [Runner](alerts.py) · [Offline tests](test_alerts.py)

Each row represents one human recording at a specified attenuation. The 873 original Q8 recordings use the [selection manifest](../selection/q8.csv). The quiet trials repeat the [50 dB comparison](../faint/README.md) on 240 of them with Q8 and 80 with Q5. Repeated levels and checkpoints are paired observations on the same speech. The development recordings are `read` and `tune` at the original level. Other recordings were used in earlier decoder studies.

The runner checks the checkpoint hash, source audio, order, reference lengths, complete trial counts, caption times and normalized edit totals. Both builds must return the same text, timing, scores, recorded decoding counters and old warning bits. It allows elapsed time, warning counts and bit 128 to change. An empty output counts as a deletion of every reference word. A process or recognition failure stops this comparison.

* `sha` identifies the actual WAV passed to the CLI. `sub`, `delete` and `insert` use the [shared normalization](../README.md).
* `before_warned` and `after_warned` count decoder windows. A positive count selects the whole recording for review. `lexical_segments` counts captions with bit 128. Several can share one window, which can also carry another warning.
* `mean_alert` marks any caption with exported average log probability below −0.30. The comparison adds this signal to the previous warnings. It uses the four-decimal exported value.
* The runner prints the number of incorrect transcripts flagged, exact transcripts flagged and total word errors in flagged transcripts, in that order. It does not infer which word was wrong.

## Replay

Use macOS arm64, Zig 0.17.1, Bun and Python 3.11. Follow the [parent instructions](../README.md) for the audio, dependencies and models. Set `PREVIOUS` to the absolute path of a second source copy. The commands first restore both copies with [the reversal of the word, prompt and loop checks](../phrases/baseline.diff), [the caption confidence reversal](../agreement/baseline.diff), [the tail review reversal](../tails/baseline.diff), [the clause review reversal](../clauses/baseline.diff), [the boundary review reversal](../omissions/baseline.diff), [the context check reversal](../contextual/baseline.diff), [the focused spelling reversal](../spellings/baseline.diff), [the name review reversal](../continuity/baseline.diff), [the faint voice check reversal](../subfloor/baseline.diff), [the normalization reversal](../normalize/baseline.diff). The [reverse patch](baseline.diff) restores the previous decoder, C result storage, TypeScript declarations and parity test. The prior SHA-256 for `src/decode/Transcriber.zig` is `3ea5bcfa48a1a766402f088391fea67981ff7857ba440099c60fc1c69040570a`.

```sh
set -eu
D=review/recognition/confidence
W=zig-out/quality1
OUTPUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
patch -p1 < "$D/../phrases/baseline.diff"
patch -p1 < "$D/../agreement/baseline.diff"
patch -p1 < "$D/../tails/baseline.diff"
patch -p1 < "$D/../clauses/baseline.diff"
patch -p1 < "$D/../omissions/baseline.diff"
patch -p1 < "$D/../contextual/baseline.diff"
patch -p1 < "$D/../spellings/baseline.diff"
patch -p1 < "$D/../continuity/baseline.diff"
patch -p1 < "$D/../subfloor/baseline.diff"
patch -p1 < "$D/../normalize/baseline.diff"
(
    cd "$PREVIOUS"
    patch -p1 < "$D/../phrases/baseline.diff"
    patch -p1 < "$D/../agreement/baseline.diff"
    patch -p1 < "$D/../tails/baseline.diff"
    patch -p1 < "$D/../clauses/baseline.diff"
    patch -p1 < "$D/../omissions/baseline.diff"
    patch -p1 < "$D/../contextual/baseline.diff"
    patch -p1 < "$D/../spellings/baseline.diff"
    patch -p1 < "$D/../continuity/baseline.diff"
    patch -p1 < "$D/../subfloor/baseline.diff"
    patch -p1 < "$D/../normalize/baseline.diff"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 review/recognition/real.py prepare-extra
python3 review/recognition/real.py prepare-fresh
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
python3 "$D/alerts.py" q8 "$BEFORE" "$AFTER" "$W" "$OUTPUT"
ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin" \
    python3 "$D/alerts.py" q5 "$BEFORE" "$AFTER" "$W" "$OUTPUT"
cmp "$D/q8.csv" "$OUTPUT/q8.csv"
cmp "$D/q5.csv" "$OUTPUT/q5.csv"
python3 "$D/test_alerts.py"
python3 - "$OUTPUT" <<'PY' > "$OUTPUT/alerts.txt"
import csv, pathlib, sys
out = pathlib.Path(sys.argv[1])
with (out / "q8.csv").open() as stream:
    for r in csv.DictReader(stream):
        if r["attenuation_db"] == "50" and int(r["after_warned"]):
            print(out / "q8/50" / (r["id"] + ".wav"))
PY
set --
while IFS= read -r file; do
    set -- "$@" "$file"
done < "$OUTPUT/alerts.txt"
bun tests/recognition-parity.ts "$ASR_MODEL" "$@"
```

The parity run requests timed words and compares CLI, file and signed 16-bit PCM results. It also compares each full JSONL segment reconstructed through the C API with the structured segment from the same file call. Raw results remain in the local output directory.
