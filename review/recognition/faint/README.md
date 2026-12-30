# Recovering faint parts of a turn

The [results](../../../docs/recognition.md#recovering-faint-parts-of-a-turn) measure the effect of recovering weak frames in the default offline energy detector. The previous build already amplified quiet speech for the decoder. The new step acts on the original samples during speech detection.

## Recordings and checks

* [Tiny English Q8](q8.csv) repeats the [previous quiet comparison](../levels/README.md) with the same audio hashes and reference words at 24, 40 and 50 dB attenuation. Within each group these are three versions of the same 40 utterances. There are 80 distinct originals across `tune` and `hold`.
* The final 160 Q8 rows use the [additional recordings](../sentences/fresh-auto.csv) at 50 dB attenuation. The originals were previously scored at ordinary volume. They use four different utterances per speaker, positions 17–20 in the [manifest order](../README.md). These are additional recordings from the same speakers.
* [Tiny English Q5](q5.csv) uses the same 80 originals at 50 dB attenuation. There are no additional speakers in this file.
* [The runner](faint.py) checks each original WAV hash before applying the same attenuation and nearest-integer rounding as the [previous experiment](../levels/levels.py). It uses four inference threads with automatic decoding. The two builds use identical WAVs. `sha` identifies the attenuated WAV. Each side counts substitutions, deletions and insertions after [normalization](../README.md). Rejection with `LowQualityTranscript` scores as deletion of the whole reference. Other failures stop the comparison.
* `before_warned` and `after_warned` count low-confidence decoder windows in each build. `active` counts detected 10 ms hops. `recovered` is the subset restored from below the ordinary minimum RMS. `changed` compares normalized words and `retimed` compares ordered caption starts and ends. The [other counters](../sentences/README.md) refer to search and recovery decisions. A successful result with no recovered frames must match the previous scored result, excluding elapsed time. A change to words or caption times triggers a second decode to check alignment with word timestamps.
* On the first 80 Q8 trials at 50 dB attenuation, the runner also requires `--vad-threshold 0.0001` to restore the earlier scored results and report zero recovered frames. The [HTTP check](http.ts) compares the local HTTP endpoint and CLI on the same utterance in both modes. It checks text, timed segments, decoded samples and detection counters.
* The [original-level check](../levels/ordinary.py) replays 873 original Q8 recordings against the [previous manifest](../selection/q8.csv). Both builds must agree on all scored fields except processing time.

## Reproduction

Use macOS arm64, Zig 0.17.1, Bun, Python 3.11 and the [parent instructions](../README.md) for the audio archives and checkpoints. Use identical dependencies and FFmpeg builds. Set `PREVIOUS` to the absolute path of a second source copy. The commands first restore both copies with [the reversal of the word, prompt and loop checks](../phrases/baseline.diff), [the caption confidence reversal](../agreement/baseline.diff), [the tail review reversal](../tails/baseline.diff), [the clause review reversal](../clauses/baseline.diff), [the boundary review reversal](../omissions/baseline.diff), [the context check reversal](../contextual/baseline.diff), [the focused spelling reversal](../spellings/baseline.diff), [the name review reversal](../continuity/baseline.diff), [the faint voice check reversal](../subfloor/baseline.diff), [the normalization reversal](../normalize/baseline.diff), [the confidence reversal](../confidence/baseline.diff). The [reverse patch](baseline.diff) restores the preceding detector, transcriber, command-line and server settings, binding types and tests. The prior SHA-256 for `src/audio/windows.zig` is `194f8329d95d842e8ef548958d51e488430be747c85b30f8bf7730b0759380bd`.

```sh
set -eu
D=review/recognition/faint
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
patch -p1 < "$D/../confidence/baseline.diff"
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
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 review/recognition/real.py prepare-extra
python3 review/recognition/real.py prepare-fresh
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
python3 "$D/faint.py" q8 "$BEFORE" "$AFTER" "$W" "$OUTPUT"
ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin" \
    python3 "$D/faint.py" q5 "$BEFORE" "$AFTER" "$W" "$OUTPUT"
cmp "$D/q8.csv" "$OUTPUT/q8.csv"
cmp "$D/q5.csv" "$OUTPUT/q5.csv"
python3 review/recognition/levels/ordinary.py "$BEFORE" "$AFTER" "$W" "$OUTPUT"
bun "$D/http.ts" "$AFTER" "$ASR_MODEL" "$OUTPUT/q8/50/672-122797-0006.wav"
ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts "$ASR_MODEL"
bun tests/recognition-parity.ts "$ASR_MODEL" "$OUTPUT"/q5/50/*.wav
python3 "$D/test_faint.py"
```

The final [table checks](test_faint.py) need only Python and the published tables. Raw output files contain speech and transcripts. Keep them local.
