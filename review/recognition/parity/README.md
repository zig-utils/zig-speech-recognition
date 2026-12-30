# Comparing the macOS CLI and shared library

The same English Tiny Q8 model and 16 kHz mono WAV could produce different transcripts from the optimized CLI and shared library. The C ABI, the Bun file method and the Bun PCM method all reproduced the library reading. Turning word alignment on or off did not resolve the five wording differences.

## What changed

On this arm64 macOS host, the optimized CLI's 128-bit floating-point conversions brought Zig's compiler runtime into the executable. The optimized shared library instead resolved `expf` and `log10f` from libSystem. Relinking the same library objects with Zig's compiler runtime reproduced the CLI's words for all five affected commands. Explicitly linking libc or allowing inclusion of the compiler runtime without requiring a symbol did not have this effect. The ordinary debug builds already included the runtime on both sides.

The macOS shared library now requires the same compiler-runtime division symbol as the CLI. The three underscores in `___divtf3` include Mach-O's leading underscore. This relies on how Zig 0.17.1 packages these functions together. Recheck after toolchain upgrades. Other platforms and the static archive link step are unchanged. A static consumer controls its own final link.

## Reproduce the builds

For this historical comparison, restore the decoder in both copies with `patch -p1 < review/recognition/phrases/baseline.diff`, `patch -p1 < review/recognition/agreement/baseline.diff`, `patch -p1 < review/recognition/tails/baseline.diff`, `patch -p1 < review/recognition/clauses/baseline.diff`, `patch -p1 < review/recognition/omissions/baseline.diff`, `patch -p1 < review/recognition/contextual/baseline.diff`, `patch -p1 < review/recognition/spellings/baseline.diff`, `patch -p1 < review/recognition/continuity/baseline.diff`, `patch -p1 < review/recognition/subfloor/baseline.diff`, `patch -p1 < review/recognition/normalize/baseline.diff`, `patch -p1 < review/recognition/confidence/baseline.diff`, `patch -p1 < review/recognition/faint/baseline.diff`, `patch -E -p1 < review/recognition/levels/baseline.diff`, `patch -p1 < review/recognition/selection/baseline.diff` and then `patch -p1 < review/recognition/sentences/baseline.diff` followed by `patch -p1 < review/recognition/live/baseline.diff` before starting. This keeps the [later live corrections](../live/README.md) out of the old streaming scores.

Use two separate copies of the project containing the evaluation scripts. Work from the updated project root, set `PREVIOUS` to the absolute path of the other copy and use the [parent instructions](../README.md) for the model, data and dependencies. The [reverse patch](baseline.diff) removes just the new macOS link setting, restoring `build.zig` with SHA-256 `d6694ab9de244e061aa1946f8788c235e6accb6eec61033dfdea9167e433b124`. Build both executables and libraries at the same optimization level.

```sh
set -eu
D=review/recognition/parity
MODEL="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
W=$(mktemp -d)
(
  cd "$PREVIOUS"
  patch -p1 < review/recognition/parity/baseline.diff
  zig build install lib -Doptimize=fast -j1
)
zig build install lib -Doptimize=fast -j1
for binary in "$PREVIOUS"/zig-out/lib/*.dylib zig-out/lib/*.dylib zig-out/bin/asr
do
  echo "$binary"
  nm "$binary" | grep -E '_(log10f|expf|__divtf3)$'
done
```

The symbol listing helps diagnose a mismatch. The recognition checks below make the actual comparison. Each test resolves the executable and shared library relative to its own checkout.

## CLI, WAV and PCM checks

Run `bun tests/recognition-parity.ts "$MODEL"` for the optional macOS suite. It generates twelve commands with the Samantha, Karen and Daniel voices at 175 words per minute, using `say` and FFmpeg. It also accepts paths to 16 kHz mono signed 16-bit PCM WAVs in place of synthesis. Supply recordings with speech and timed words. Each row records model and audio hashes and any unequal fields. It omits the file path and transcript. The process exits nonzero for a mismatch, a failed decode or missing words. A perfect match between interfaces can still be a recognition error.

The [default suite before](auto-before.jsonl) and [after](auto-after.jsonl) includes Karen's “Stock”. It also appears in the [five targeted cases before](mismatch-before.jsonl) and [after](mismatch-after.jsonl). These checks cover 16 distinct PCM inputs. To reproduce the targeted comparison, generate the [paired recordings](../repeats/README.md) once. The earlier executable and library are expected to disagree. Verify that both JSONL files are complete and compare their hashes before attributing any difference to the new build.

```sh
python3 review/recognition/repeats/pairs.py prepare "$W/audio"
set -- "$W/audio/KarenStock.wav" "$W/audio/RishiStop.wav" \
  "$W/audio/Shelley (English (UK))Last.wav" "$W/audio/TaraLast.wav" "$W/audio/TessaGo.wav"
if bun "$PREVIOUS/tests/recognition-parity.ts" "$MODEL" "$@" > "$W/mismatch-before.jsonl"
then
  echo "The earlier build also agrees on these recordings"
fi
bun tests/recognition-parity.ts "$MODEL" "$@" > "$W/mismatch-after.jsonl"
cmp "$D/mismatch-before.jsonl" "$W/mismatch-before.jsonl"
cmp "$D/mismatch-after.jsonl" "$W/mismatch-after.jsonl"
```

## Human speech

Prepare the [four audiobook manifests](../context/README.md) in `zig-out/quality1`. Use the same audio directory for both builds. Run the commands in a shell supporting `pipefail`. The library reads each file without word alignment, as in the earlier CLI study. The scorer checks the manifest order, recording and model digests, segment order and edit counts. Stored CSV files contain only the recording IDs, hashes, reference lengths, edit counts and encoder workload. Raw transcripts stay local.

```sh
set -eo pipefail
for sample in read tune hold extra
do
  manifest="zig-out/quality1/$sample.tsv"
  bun "$PREVIOUS/$D/library.ts" "$MODEL" "$manifest" |
    python3 "$D/score_library.py" "$manifest" > "$W/$sample-before.jsonl"
  bun "$D/library.ts" "$MODEL" "$manifest" |
    python3 "$D/score_library.py" "$manifest" > "$W/$sample-after.jsonl"
  python3 review/recognition/compare.py "$W/$sample.csv" --collect "$manifest" \
    "$W/$sample-before.jsonl" "$W/$sample-after.jsonl"
  cmp "$D/$sample.csv" "$W/$sample.csv"
done
```

To count incorrect clips with no warning, sum one per JSONL row where `edits` is positive and `warning` is zero. Sum each build separately. The warning field counts low-confidence windows and is omitted from the transcript-free CSVs.

## Repeated commands

Use the audio prepared above. The binding test feeds each recording to the offline decoder and then to a fresh live session with one push and a flush. The rhythm test measures 243 combinations of voice, word, count, tempo, gain, padding and search cap. The comparison script checks audio identity against the original sweep. The offline tests compare against the immediately preceding [repeat results](../repeats/README.md) and verify exactly which scores changed.

```sh
R=review/recognition/repeats
bun "$R/bindings.ts" "$MODEL" "$W/audio" > "$W/bindings.jsonl"
python3 "$R/bindings.py" "$W/bindings.jsonl" "$W/bindings.csv"
cmp "$D/bindings.csv" "$W/bindings.csv"
ASR_RHYTHM_EXTENDED=1 bun tests/rhythm-controls.ts "$MODEL" > "$W/rhythm.jsonl"
python3 "$R/sweep.py" "$W/rhythm.jsonl" "$W/rhythm.csv"
cmp "$D/rhythm.csv" "$W/rhythm.csv"
python3 "$D/test_parity.py"
```
