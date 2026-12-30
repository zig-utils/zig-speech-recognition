# Repeated commands and similar words

Use the project root and the [same English Tiny Q8 checkpoint](../README.md) for both builds. These checks use Python 3.11, the macOS system voices at 175 words per minute, FFmpeg, Bun and four native threads. The CLI comparisons use word timestamps. The rhythm comparison uses the native library through the TypeScript PCM binding.

## Decoder versions

For this historical comparison, first restore the decoder in both copies with `patch -p1 < review/recognition/phrases/baseline.diff`, `patch -p1 < review/recognition/agreement/baseline.diff`, `patch -p1 < review/recognition/tails/baseline.diff`, `patch -p1 < review/recognition/clauses/baseline.diff`, `patch -p1 < review/recognition/omissions/baseline.diff`, `patch -p1 < review/recognition/contextual/baseline.diff`, `patch -p1 < review/recognition/spellings/baseline.diff`, `patch -p1 < review/recognition/continuity/baseline.diff`, `patch -p1 < review/recognition/subfloor/baseline.diff`, `patch -p1 < review/recognition/normalize/baseline.diff`, `patch -p1 < review/recognition/confidence/baseline.diff`, `patch -p1 < review/recognition/faint/baseline.diff`, `patch -E -p1 < review/recognition/levels/baseline.diff`, `patch -p1 < review/recognition/selection/baseline.diff` and then `patch -p1 < review/recognition/sentences/baseline.diff` followed by `patch -p1 < review/recognition/live/baseline.diff` to remove the [later streaming changes](../live/README.md). Then apply the [macOS link reversal](../parity/baseline.diff) to both copies before building the shared libraries. This reproduces the math functions used for the original binding and rhythm results. The [later comparison](../parity/README.md) measures the updated library separately. The CLI does not require this reversal.

Build the checkout with the above link reversal as `AFTER`. In a separate copy, apply `patch -p1 < review/recognition/repeats/baseline.diff` and build `BEFORE` with the same compiler settings. The [reverse patch](baseline.diff) restores two files.

| File | SHA-256 after applying the patch |
| --- | --- |
| `src/decode/Transcriber.zig` | `780c1432c523341c80a1041fb68c44fa9767341230de25cbd4040bd4371245ae` |
| `src/decode/decoder.zig` | `ea9749aa6fa67453ae6b445811694af43aceb6430dc64887a9de896f0614d51f` |

Set `BEFORE` and `AFTER` to the two executable paths. Install the current shared library under `zig-out/lib`. If a generated table differs, check the PCM hashes first. Even the same named voice can produce different samples between runs. The paired CLI comparisons use a single synthesis for both builds.

## Similar words

The [paired commands](pairs.csv) compare both directions of Right/Ride, Stop/Stock, Left/Last and Go/No. Each speaker says each command four times, followed by one instruction. The 40 development and 24 additional examples informed the checks on isolated words. The next 24 examples exposed a substitution of “Stark” for “Stock” on the Eddy voice. We used these examples to refine the decision, so they form the challenge group. The final 32 examples use four other voices saying “Start now.” They were reserved for verification. Voices and examples can overlap the other evaluations. Do not sum the results across tables.

```sh
set -eu
D=review/recognition/repeats
W=$(mktemp -d)
MODEL="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
python3 "$D/pairs.py" prepare "$W/audio"
mkdir "$W/before" "$W/after"
"$BEFORE" transcribe -m "$MODEL" -t 4 --word-timestamps -f verbose_json \
    --output-dir "$W/before" "$W/audio/"*.wav
"$AFTER" transcribe -m "$MODEL" -t 4 --word-timestamps -f verbose_json \
    --output-dir "$W/after" "$W/audio/"*.wav
python3 "$D/pairs.py" "$W/audio" "$W/before" "$W/after" "$W/pairs.csv"
cmp "$W/pairs.csv" "$D/pairs.csv"
python3 "$D/options.py" "$BEFORE" "$AFTER" "$MODEL" "$W/audio"
```

The scorer reads each WAV, checks duration and verifies the order, bounds and wording of captions and timed words. It records SHA-256 of the raw 16 kHz mono signed 16-bit little-endian PCM. Each side must produce a result for every recording. `warned` records whether any window had a low-confidence flag. The references are used only for scoring. The two workload fields count samples sent through the encoder, including padding and retries, and the decoder's retry counter. They do not measure latency.

The [option checks](options.py) exercise three recovered recordings with default settings and with explicit beam widths of one and three, an initial prompt, a vocabulary hint and speaker diarization. In each caller-selected mode the transcript, timed segments, warnings, retry count, decoded samples and joint search count must match the earlier decoder.

## PCM and live comparison

Use the same audio directory. The [binding run](bindings.csv) reads the canonical WAVs produced by the preparation step and checks the current library in two modes. The first uses PCM transcription without word alignment. The second creates a separate stream for each clip and concatenates confirmed text from one push and a flush. This measures finalization only. Partial results, chunk boundaries and microphone behavior require separate measurements.

```sh
bun "$D/bindings.ts" "$MODEL" "$W/audio" > "$W/bindings.jsonl"
python3 "$D/bindings.py" "$W/bindings.jsonl" "$W/bindings.csv"
cmp "$D/bindings.csv" "$W/bindings.csv"
```

For the [earlier library](bindings-before.csv), run the same script from the separate checkout with the reverse patch and its matching shared library installed there. Set `PREVIOUS` to the path of that checkout. The binding resolves the library relative to its own source.

```sh
bun "$PREVIOUS/$D/bindings.ts" "$MODEL" "$W/audio" > "$W/before-bindings.jsonl"
python3 "$D/bindings.py" "$W/before-bindings.jsonl" "$W/bindings-before.csv" --before
cmp "$D/bindings-before.csv" "$W/bindings-before.csv"
```

The scorer verifies the exact checkpoint, filename and raw PCM hash for every trial. It reports word edits for each mode and how often offline wording differs from the timed CLI transcript after normalization.

## Repetition counts, tempo and search limits

[The 243 settings](rhythm.csv) reproduce the [previous sweep](../openings/rhythm.csv). The comparison checks the model, ordered settings and audio digests, recalculates word edits and verifies explicit search caps. It treats “5” and “five” as equivalent. The strict zero-error option is off. Read the actual edit counts even when the command exits successfully.

```sh
ASR_RHYTHM_EXTENDED=1 bun tests/rhythm-controls.ts "$MODEL" >"$W/rhythm.jsonl"
python3 "$D/sweep.py" "$W/rhythm.jsonl" "$W/rhythm.csv"
cmp "$W/rhythm.csv" "$D/rhythm.csv"
```

## Changes of word and ordinary speech

To replay [the 270 original openings](cases.csv) and [54 more openings](transfer.csv), use the [opening replay loop](../openings/README.md#replay) with the two executables defined above. Keep the earlier `D=review/recognition/openings` for the scripts, run only `cases` and `transfer` and compare the two outputs against `review/recognition/repeats/$group.csv`. These tables include the WAV header in each digest.

For the 713 audiobook excerpts, prepare the four manifests as in the [sentence-ending comparison](../context/README.md). Use the two executables defined here. Run `real.py` on each side, then run `python3 review/recognition/compare.py OUTPUT.csv --collect MANIFEST.tsv BEFORE.jsonl AFTER.jsonl` with the paths for each group. Compare every JSON record after removing the elapsed `time` field. The remaining fields include the recording ID, transcript, segment times and scores, warnings, edit counts and number of audio samples sent through the encoder. The earlier tables retain the sample IDs and hashes. The audio and raw transcripts stay local.

From the project root, run `python3 review/recognition/repeats/test_repeats.py` to check the stored synthetic results without a model or synthesizer.
