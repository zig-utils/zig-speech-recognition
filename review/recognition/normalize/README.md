# Optional normalization on faint speech

[Results](../../../docs/recognition.md#optional-normalization-on-faint-speech) · [Q8](q8.csv) · [Q5](q5.csv) · [Paired runner](normalize.py) · [Offline checks](test_normalize.py)

Each comparison uses the same source WAV, attenuation, checkpoint, automatic search and four CLI threads. The 50 dB rows reuse the [confidence study](../confidence/README.md) inputs. For the 58 dB stress test, the first 40 recordings in each of `tune` and `hold` are scaled directly from the original 16-bit samples, rounded once and stored as mono 16 kHz WAV. The 50 dB and 58 dB rows repeat the same voices and words. All recordings have been used in earlier tests.

The [runner](normalize.py) verifies the checkpoint hash, source manifests, clip order, reference lengths and WAV hashes, checks caption bounds and recomputes word errors using [shared normalization](../README.md). Each row has three sets of substitutions, deletions, insertions, failures, empty results and warned windows.

* `default` uses the preceding executable with normalization off.
* `before` and `after` enable `--normalize` on the preceding and revised builds respectively.
* `changed` compares normalized text between the two enabled runs. The remaining search counters are from the revised normalized run. An empty result counts as deletion of the complete reference, including when the process reports a quality rejection. Other process failures stop the run.

## Replay

Use the [audio and model instructions](../README.md), macOS arm64, Zig 0.17.1, Bun and Python 3.11. Set `PREVIOUS` to a separate source copy with the same dependencies. First apply the [reversal of the word, prompt and loop checks](../phrases/baseline.diff), [caption confidence reversal](../agreement/baseline.diff), [tail review reversal](../tails/baseline.diff), [clause review reversal](../clauses/baseline.diff), [boundary review reversal](../omissions/baseline.diff), the [context check reversal](../contextual/baseline.diff), the [focused spelling reversal](../spellings/baseline.diff), the [name review reversal](../continuity/baseline.diff) and the [faint voice check reversal](../subfloor/baseline.diff) to both copies as shown below. The [reverse patch](baseline.diff) restores the earlier level and ingestion code and test settings.

```sh
set -eu
D=review/recognition/normalize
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
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 review/recognition/real.py prepare-fresh
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
python3 "$D/normalize.py" q8 "$BEFORE" "$AFTER" "$OUTPUT"
ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin" \
    python3 "$D/normalize.py" q5 "$BEFORE" "$AFTER" "$OUTPUT"
cmp "$D/q8.csv" "$OUTPUT/q8.csv"
cmp "$D/q5.csv" "$OUTPUT/q5.csv"
python3 "$D/test_normalize.py"
ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts "$ASR_MODEL"
python3 - "$OUTPUT" <<'PY' > "$OUTPUT/recovered.txt"
import csv, pathlib, sys
out = pathlib.Path(sys.argv[1])
with (out / "q8.csv").open() as stream:
    for r in csv.DictReader(stream):
        if int(r["before_empty"]) and not int(r["after_empty"]):
            print(out / r["attenuation_db"] / (r["id"] + ".wav"))
PY
set --
while IFS= read -r file; do
    set -- "$@" "$file"
done < "$OUTPUT/recovered.txt"
test "$#" -gt 0
ASR_PARITY_NORMALIZE=1 bun tests/recognition-parity.ts "$ASR_MODEL" "$@"
```

The Q8 runner also compares normalized output on the first 40 original-level `tune` recordings. All scored fields except elapsed time must agree across the two builds. The runner then repeats the empty revised 58 dB results with `--normalize --no-vad`. It prints each recording ID, word errors and warned windows. This diagnostic uses recordings known to contain speech and does not change the CSV or totals.

The last command compares timed captions, word bounds, reported warnings and search statistics across CLI, file and PCM calls for recordings that previously had no text. The file path also checks reconstructed JSONL segments against the original structured export.
