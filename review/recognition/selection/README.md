# Confirming uncertain sentences

The [recognition report](../../../docs/recognition.md#confirming-uncertain-sentences) compares the automatic decoder on [Tiny English Q8](q8.csv) and [Tiny English Q5](q5.csv). Both tables contain the same 873 English recordings. Their 18,800 reference words count once per model.

* `read` and `tune` are the development recordings for this change. `hold`, `extra` and `fresh` are the other 640 recordings. These groups have been scored in earlier experiments. The name `fresh` refers to the final group from the [preceding evaluation](../sentences/README.md).
* The [paired runner](compare_search.py) checks audio digests and the order of IDs against the earlier manifests. It uses four threads, one recording at a time, in batches of up to 32. Both sides use default search.
* The previous [scoring rules](../README.md) apply. A rejected request scores every reference word as a deletion. `failed` records this explicitly. Unexpected errors terminate the comparison.
* `searches` counts additional beam searches for low lexical confidence. `revisions` counts accepted changes. `warned` counts all low-confidence windows. `changed` compares normalized words. `checks`, `confirmed`, `quality_checks` and `recoveries` refer to the [earlier recovery paths](../sentences/README.md).
* For a successful request without revisions, text, segment times and scores, warning counts and encoded samples must match the earlier result. For every successful request with extra lexical searches, the runner checks timed words against plain text, verifies caption and word bounds and compares recovery statistics.

## Reproduction

Follow the [parent instructions](../README.md) for input preparation, model location and the pinned Zig build. Use macOS arm64 with the same runtime and FFmpeg settings on both sides. Set `PREVIOUS` to an independent copy of the source. The commands apply [the reversal of the word, prompt and loop checks](../phrases/baseline.diff), [the caption confidence reversal](../agreement/baseline.diff), [the tail review reversal](../tails/baseline.diff), [the clause review reversal](../clauses/baseline.diff), [the boundary review reversal](../omissions/baseline.diff), [the context check reversal](../contextual/baseline.diff), [the focused spelling reversal](../spellings/baseline.diff), [the name review reversal](../continuity/baseline.diff), [the faint voice check reversal](../subfloor/baseline.diff), [the normalization reversal](../normalize/baseline.diff), [the confidence reversal](../confidence/baseline.diff), [the faint frame reversal](../faint/baseline.diff) followed by [the quiet speech reversal](../levels/baseline.diff) to both copies first. The [reverse patch](baseline.diff) restores `src/decode/Transcriber.zig` with SHA-256 `eba213037f10fc4eac2dbace5b60a91ae7d82c16a1b98f2fda446b4f72d95631`.

```sh
set -eu
D=review/recognition/selection
W=zig-out/quality1
OUTPUT=$(mktemp -d)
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
patch -p1 < "$D/../confidence/baseline.diff"
patch -p1 < "$D/../faint/baseline.diff"
patch -E -p1 < "$D/../levels/baseline.diff"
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
    patch -p1 < "$D/../confidence/baseline.diff"
    patch -p1 < "$D/../faint/baseline.diff"
    patch -E -p1 < "$D/../levels/baseline.diff"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
zig build install -Doptimize=fast -j1
python3 review/recognition/real.py prepare-extra
python3 review/recognition/real.py prepare-fresh
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER=zig-out/bin/asr
MODELS="$HOME/.cache/zig-speech-recognition/models"
export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"
python3 "$D/compare_search.py" q5 "$BEFORE" "$AFTER" "$W" "$OUTPUT"
cmp "$OUTPUT/q5.csv" "$D/q5.csv"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
python3 "$D/compare_search.py" q8 "$BEFORE" "$AFTER" "$W" "$OUTPUT"
cmp "$OUTPUT/q8.csv" "$D/q8.csv"
python3 "$D/options.py" "$BEFORE" "$AFTER" "$W"
python3 "$D/cost.py" "$BEFORE" "$AFTER" "$W" "$OUTPUT/cost.csv"
python3 "$D/test_selection.py"
```

The [option check](options.py) compares all timed segments and warning counts for seven explicit settings. The [timing comparison](cost.py) uses one recording per speaker from the test-clean groups, warms up both executables and alternates their order. The `time` column sums CLI-reported processing milliseconds and excludes model loading. The `cpu_ms` column sums the child processes' user and system CPU milliseconds, including model loads. Both vary with system load. The [offline checks](test_selection.py) require only Python and the tables.

### Comparing revised results across interfaces

Build the shared library, then pass the revised recordings from each table to the existing [interface check](../../../tests/recognition-parity.ts). The arguments below assume the same directory variables and audio preparation as above.

```sh
zig build install lib -Doptimize=fast -j1
python3 - "$D" "$W" "$MODELS" <<'PY'
import csv, json, subprocess, sys
from pathlib import Path
folder, audio, models = map(Path, sys.argv[1:])
for name, suffix in (("q5", "q5_1"), ("q8", "q8_0")):
    with (folder / (name + ".csv")).open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["revisions"])]
    paths = [audio / (r["id"] + ".wav") for r in rows]
    model = models / f"ggml-tiny.en-{suffix}.bin"
    out = subprocess.check_output(["bun", "tests/recognition-parity.ts", model, *paths])
    for line, row in zip(out.splitlines(), rows, strict=True):
        result = json.loads(line)
        if result["wavHash"] != row["sha"] or result["differences"]:
            raise ValueError(row["id"])
    print(name, len(paths), "revised recordings matched")
PY
```
