# Quiet speech and gain changes

The [recognition report](../../../docs/recognition.md#quiet-speech-and-gain-changes) compares default offline decoding, live delivery and explicit preprocessing on Tiny English Q8. This experiment makes clean speech quieter. It adds no room noise and introduces no new speakers.

* [Offline](offline.csv) uses the first 40 recordings in each of the two [multi-speaker manifests](../README.md), two utterances per speaker. The [runner](levels.py) verifies each original WAV digest. For each level it multiplies the signed samples by `10 ** (-attenuation_db / 20)`, rounds to nearest with even ties and writes mono 16-bit, 16 kHz WAV. The `sha` column hashes the resulting file. Each level uses the same 1,914 reference words.
* [Tiny English Q5](q5.csv) repeats the 40 dB offline trial using [the second checkpoint](q5.py) and the identical signed samples, labels and scoring rules.
* [Live](live.csv) uses the first 20 recordings per group at 40 dB attenuation with the [Bun stream driver](../repeats/bindings.ts) and 1,600 samples per push. The runner checks the model, file order, hash of the signed PCM bytes and confirmed prefix. It scores the concatenated confirmed text including finalization. A failed stream retains its already confirmed text. Neither build rejected a stream.
* [Option controls](controls.csv) use the [same paired scorer](controls.py) with `--no-vad` on 40 development recordings and `--normalize` on all 80. Each control compares both builds at the original level and at 40 dB attenuation. These options change the recognition task and are scored separately.
* The [original-level check](ordinary.py) compares both builds on the 873 [previous recordings](../selection/q8.csv). It verifies identities, reference lengths and previous error counts, then checks text, segment bounds, segment scores, warnings and decoder counters. It excludes elapsed time and requires zero quiet regions and no gain buffer allocation.

The [scoring rules](../README.md) apply at every level. `sub`, `del` and `ins` count word substitutions, deletions and insertions. An offline `LowQualityTranscript` counts as a deletion for every reference word. `changed` compares normalized words and `retimed` compares ordered caption starts and ends. The runner checks word alignment on every successful offline result that changed words or times. `regions` counts amplified regions and `scratch_bytes` is the retained capacity in bytes of the extra buffer. The remaining search counters use the [sentence check definitions](../sentences/README.md).

## Reproduction

Use macOS arm64, Zig 0.17.1, Bun and Python 3.11. Prepare the model and audio with the [parent instructions](../README.md). Set `PREVIOUS` to the absolute path of a separate source copy containing these review tools. Keep the build settings and FFmpeg version identical. The commands first restore both copies with [the reversal of the word, prompt and loop checks](../phrases/baseline.diff), [the caption confidence reversal](../agreement/baseline.diff), [the tail review reversal](../tails/baseline.diff), [the clause review reversal](../clauses/baseline.diff), [the boundary review reversal](../omissions/baseline.diff), [the context check reversal](../contextual/baseline.diff), [the focused spelling reversal](../spellings/baseline.diff), [the name review reversal](../continuity/baseline.diff), [the faint voice check reversal](../subfloor/baseline.diff), [the normalization reversal](../normalize/baseline.diff), [the confidence reversal](../confidence/baseline.diff), [the faint frame reversal](../faint/baseline.diff). The [reverse patch](baseline.diff) restores the previous transcriber with SHA-256 `c34fdac91a56eb79ed3d8231ea8834fe0d46247b5075d6acf5057072e8c20778` along with ingestion, live recognition, TypeScript declarations and model tests.

```sh
set -eu
D=review/recognition/levels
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
export ASR_MODEL="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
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
    patch -E -p1 < "$D/baseline.diff"
    zig build install lib -Doptimize=fast -j1
)
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 "$D/levels.py" "$PREVIOUS" "$PWD" "$W" "$OUTPUT"
python3 "$D/controls.py" "$BEFORE" "$AFTER" "$W" "$OUTPUT"
ASR_MODEL="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q5_1.bin" \
    python3 "$D/q5.py" "$BEFORE" "$AFTER" "$W" "$OUTPUT"
for table in offline live controls q5
do
    cmp "$OUTPUT/$table.csv" "$D/$table.csv"
done
python3 review/recognition/real.py prepare-extra
python3 review/recognition/real.py prepare-fresh
python3 "$D/ordinary.py" "$BEFORE" "$AFTER" "$W" "$OUTPUT"
ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts "$ASR_MODEL"
bun tests/recognition-parity.ts "$ASR_MODEL" "$OUTPUT"/live/*.wav
python3 "$D/test_levels.py"
```

The [table tests](test_levels.py) run without models or audio. Keep the output directory private. Raw logs contain speech and transcripts.
