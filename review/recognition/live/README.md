# Live repeated commands

Use the model and pinned tools from the [parent evaluation](../README.md). This check uses 16 kHz mono PCM16 and the default adaptive endpoint with a one-second step, four worker threads and a fresh stream per file. A push can return a confirmed prefix followed by tentative text. Only newly confirmed text contributes to the score, including any remaining text at flush.

## What to count

The [similar-word pairs](pairs.csv), [opening runs](cases.csv) and [additional voices](transfer.csv) contain 444 rows. Twenty four-beat recordings occur in two tables. The aggregate groups rows by the SHA-256 digest of the PCM and requires duplicate rows to have identical normalized references, transcripts and failure states. Each of the 424 recordings contributes once to the overall score. The [recognition report](../../../docs/recognition.md#live-repeated-commands) explains the measured changes.

## Reproduction

For this historical comparison, apply `patch -p1 < review/recognition/phrases/baseline.diff`, `patch -p1 < review/recognition/agreement/baseline.diff`, `patch -p1 < review/recognition/tails/baseline.diff`, `patch -p1 < review/recognition/clauses/baseline.diff`, `patch -p1 < review/recognition/omissions/baseline.diff`, `patch -p1 < review/recognition/contextual/baseline.diff`, `patch -p1 < review/recognition/spellings/baseline.diff`, `patch -p1 < review/recognition/continuity/baseline.diff`, `patch -p1 < review/recognition/subfloor/baseline.diff`, `patch -p1 < review/recognition/normalize/baseline.diff`, `patch -p1 < review/recognition/confidence/baseline.diff`, `patch -p1 < review/recognition/faint/baseline.diff`, `patch -E -p1 < review/recognition/levels/baseline.diff`, `patch -p1 < review/recognition/selection/baseline.diff` and then `patch -p1 < review/recognition/sentences/baseline.diff` in both copies to remove the [later sentence-ending changes](../sentences/README.md). Set `PREVIOUS` to the absolute path to the other copy. The [reverse patch](baseline.diff) restores the previous decoder and leaves the evaluation tools available in both copies. Run from the updated project root on macOS with the same system voices and FFmpeg. The exact WAV and PCM checks reject different recordings.

```sh
set -eu
D=review/recognition/live
R=review/recognition/repeats
O=review/recognition/openings
MODEL="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
W=$(mktemp -d)
(
  cd "$PREVIOUS"
  patch -p1 < "$D/baseline.diff"
  zig build install lib -Doptimize=fast -j1
)
zig build install lib -Doptimize=fast -j1
python3 "$R/pairs.py" prepare "$W/pairs"
python3 "$O/fixtures.py" "$W/cases"
python3 "$O/fixtures.py" "$W/transfer" --transfer
for group in pairs cases transfer
do
  bun "$PREVIOUS/$R/bindings.ts" "$MODEL" "$W/$group" --live > "$W/$group.before"
  bun "$R/bindings.ts" "$MODEL" "$W/$group" --live 1600 > "$W/$group.after"
  python3 "$D/compare.py" "$group" "$W/$group" "$W/$group.before" "$W/$group.after" "$W/$group.csv"
  cmp "$W/$group.csv" "$D/$group.csv"
done
python3 "$D/test_live.py"
python3 "$D/compare.py" --aggregate
ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts "$MODEL"
```

The before run uses one push per file as in the [previous live comparison](../parity/bindings.csv). The after run divides it into 100 ms packets. The recognizer still advances at the same internal sample boundaries. The extended controls also exercise single pushes and 1,601-sample packets that cross 10 ms frames. To repeat either run with the other input schedule, omit the last argument after `--live` for a single push or supply the block size in samples.

The [scorer](compare.py) uses the [same normalization and word-level edit distance](../real.py) as the other evaluations. It checks the model and PCM hashes, confirms that the prefix appears intact in the combined transcript and rejects missing or duplicate outputs. If the recognizer returns a recognition failure, the scorer records the error and scores only the previously confirmed words. A failed flush with no confirmed words is a deletion of every reference word. Other exceptions stop the run. The tables contain synthetic transcripts. Their original group names identify where the audio came from. These recordings have been evaluated before and the groups are no longer blind tests.
