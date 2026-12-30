# Very quiet speech and noise

[Results](../../../docs/recognition.md#very-quiet-speech-and-noise) · [Q8](q8.csv) · [Q5](q5.csv) · [Q8 with normalization](normalized.csv) · [Noise](noise.csv)

The [paired runner](quiet.py) compares automatic decoding with four threads. It checks the model hash, original audio, reference length and clip order and regenerates attenuated 16 kHz mono signed 16-bit WAVs from the originals. Each sample is multiplied by `10 ** (-attenuation_db / 20)` and rounded to the nearest integer. The SHA-256 column identifies the resulting file. The [parent study](../README.md) describes sources and text normalization.

* The 50 and 58 dB rows use the first 40 recordings each from `tune` and `hold`. Q8 also includes all 160 `fresh` recordings. The levels and the Q5 checkpoint reuse speech. Recordings were used in earlier studies. The 58 dB `tune` group informed the detector design. The gain adjustment also used failure cases from the other groups.
* The 56 dB check uses the first 80 `extra` recordings, two from each of 40 speakers. These recordings were first evaluated at that attenuation after fixing the voicing and gain thresholds. The separate repeating-tone check was added later. These speakers also occur in the other groups.
* For Q8 the runner additionally compares `--normalize` on the first 80 clips at 58 dB. At the original level it checks all 873 recordings with default settings. Both versions must agree on every scored field except elapsed time for that control.
* Each side records substitutions, deletions, insertions, failures, empty outputs, warned windows, decoded samples, active 10 ms hops and the subset of recovered faint hops. A quality refusal counts as a full deletion. Missing files, timing errors, mismatched IDs or other process errors stop the comparison. `changed` compares normalized words. The search counters describe the revised build.
* The [noise runner](noise.py) uses three seconds per clip and no model-specific prompts. The first 60 examples helped develop the voicing checks. The next 32 exposed startup spikes in two bursts of static. The 24 marked `reserved` were originally held out and later informed the repeating-tone check. Treat the full suite as regression tests. `level` sets the target peak in signed 16-bit counts except for digital silence. `text` includes punctuation-only results, `words` counts normalized words and `decoded` counts samples passed to the decoder.

## Replay

Use the [parent instructions](../README.md) for the model, dependencies and audio. Run from the repository root with macOS arm64, Zig 0.17.1, Bun and Python 3.11. Set `PREVIOUS` to the absolute path of a separate source copy with identical dependencies. First apply the [reversal of the word, prompt and loop checks](../phrases/baseline.diff), [caption confidence reversal](../agreement/baseline.diff), [tail review reversal](../tails/baseline.diff), [clause review reversal](../clauses/baseline.diff), [boundary review reversal](../omissions/baseline.diff), the [context check reversal](../contextual/baseline.diff), the [focused spelling reversal](../spellings/baseline.diff) and the [name review reversal](../continuity/baseline.diff) to both copies. The [reverse patch](baseline.diff) restores the preceding energy detector, level adjustment, offline transcription and speech tests.

```sh
set -eu
D=review/recognition/subfloor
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
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 review/recognition/real.py prepare-extra
python3 review/recognition/real.py prepare-fresh
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
python3 "$D/quiet.py" q8 "$BEFORE" "$AFTER" "$OUTPUT"
python3 "$D/noise.py" "$BEFORE" "$AFTER" "$OUTPUT"
ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin" \
    python3 "$D/quiet.py" q5 "$BEFORE" "$AFTER" "$OUTPUT"
for name in q8 q5 normalized noise; do
    cmp "$D/$name.csv" "$OUTPUT/$name.csv"
done
python3 "$D/test_quiet.py"
ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts "$ASR_MODEL"
for cp in q8 q5; do
    python3 - "$OUTPUT" "$cp" <<'PY' > "$OUTPUT/$cp.txt"
import csv, pathlib, sys
out = pathlib.Path(sys.argv[1])
with (out / (sys.argv[2] + ".csv")).open() as stream:
    for r in csv.DictReader(stream):
        if int(r["before_empty"]) and not int(r["after_empty"]):
            print(out / r["attenuation_db"] / (r["id"] + ".wav"))
PY
    set --
    while IFS= read -r file; do
        set -- "$@" "$file"
    done < "$OUTPUT/$cp.txt"
    test "$#" -gt 0
    model="$ASR_MODEL"
    if [ "$cp" = q5 ]; then model="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    bun tests/recognition-parity.ts "$model" "$@"
done
```

The final replay checks the recovered recordings with word timestamps enabled. It compares CLI, file and PCM results and verifies that JSONL preserves the full structured segments. These checks measure consistency. The edit counts in the CSVs measure agreement with the references.
