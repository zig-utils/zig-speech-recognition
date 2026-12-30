# Full context for uncertain sentences

[Recognition report](../../../docs/recognition.md#full-context-for-uncertain-sentences) · [Q8](q8.csv) · [Q5](q5.csv) · [Timing](timing.csv)

The [runner](context.py) compares default English transcription without prompts or vocabulary hints. Both builds use four threads, the same audio, and the same quantization within each comparison. This is a test of the default automatic search. Giving the CLI an explicit beam size changes that behavior.

* The 73 `read` and 160 `tune` recordings informed the initial design. The remaining 640 recordings are `hold` (160), `extra` (320) and `fresh` (160). All have appeared in earlier evaluations. Regressions on the wider sample informed the final safeguards, so treat all 873 as development recordings.
* A [separate test](short.py) excludes the 20 previously scored recordings per test-clean speaker. It takes up to eight more per speaker in the same SHA-256 order, limited to recordings lasting 1.8 to 5 seconds. The selection uses only IDs and FLAC durations. [Short Q8](short-q8.csv) and [short Q5](short-q5.csv) cover the same additional speech from familiar readers. Keep their results separate from the development set.
* [Initial Q8](initial-q8.csv) and [initial Q5](initial-q5.csv) record the first run on those 272 additional clips. Two regressions prompted a safeguard for names. The decoder now also ignores proposals that differ only in punctuation, hyphenation or case. The final short tables are a replay after using that evidence. The final acceptance test runs only after a full encoding. We reran all recordings that reached it and reused the unaffected rows. The commands below replay every recording from scratch.
* Each row contains a waveform hash, ordered word errors, before and after sample counts including retries, and counts of warned windows. `changed` compares normalized words. The scorer counts all reference words as deletions on a refused recording. `context_checks` counts additional full-window encodings, and `context_revisions` counts accepted readings. A check without a revision must preserve the text, timing, warning count and previous sentence review result.
* Every recording with a context retry gets a second run with word timestamps. [Additional controls](verify.py) compare the CLI, file and raw PCM paths for every revision. On four selected recordings they also check explicit settings, disabled bias and word alignment against a separate decode using a full window and beam width two.
* The [level check](quiet_check.py) replays all 14 Q8 development recordings that triggered a retry, with the same files attenuated by 24 and 58 dB. Its [separate results](quiet.csv) describe a selected group of uncertain recordings. These are not new speakers or new utterances.
* The [timing sample](timing.py) uses the first recording of each of 40 speakers in manifest order, with two warmup files per executable. Two pairs use opposite orders. The runner checks that repeated outputs and counts agree. `time` sums processing milliseconds from the CLI. Child CPU time includes model loading and startup.

## Replay

For this historical comparison, first apply the [reversal of the word, prompt and loop checks](../phrases/baseline.diff), [caption confidence reversal](../agreement/baseline.diff), [tail review reversal](../tails/baseline.diff), [clause review reversal](../clauses/baseline.diff), then the [boundary review reversal](../omissions/baseline.diff) using `patch -p1` in each separate working copy, including any copy used for the initial results.

The [initial reverse patch](initial.diff) restores the first build evaluated on the 272 short recordings, with `Transcriber.zig` SHA-256 `77dd22980131567c089d956c2b9930b4e4f704cc2a73b385f5d90fea867bfdad`. To reproduce that experiment, use another copy of the current source, apply `patch -p1 < review/recognition/contextual/initial.diff` and build the CLI and library in that copy. Run the short comparison there with the same `BEFORE`, the initial executable as `AFTER` and a new output directory. Compare against `initial-q8.csv` and `initial-q5.csv`.

Use the [parent instructions](../README.md) for the build, models and LibriSpeech audio. Prepare all five groups. The runner checks the audio digests against the historical manifests. Run these commands from the project root on macOS arm64 with Zig 0.17.1, Python and Bun. Set `PREVIOUS` to an independent copy of this checkout with matching dependencies. The [reverse patch](baseline.diff) restores the preceding `Transcriber.zig` with SHA-256 `9f15ee53574c795254cdae0a8571002a12e46e00b16820ce95bdf540544dacb2` and its TypeScript counters. Apply it only in the copy.

```sh
set -eu
D=review/recognition/contextual
OUTPUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j3
)
zig build install lib -Doptimize=fast -j3
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
python3 "$D/verify.py" "$BEFORE" "$AFTER" "$OUTPUT/controls"
python3 "$D/timing.py" "$BEFORE" "$AFTER" "$OUTPUT/timing.csv"
python3 "$D/short.py" "$OUTPUT/short" prepare < zig-out/quality1/test-clean.tar.gz
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/context.py" "$cp" "$BEFORE" "$AFTER" "$OUTPUT"
    cmp "$D/$cp.csv" "$OUTPUT/$cp.csv"
    python3 "$D/verify.py" "$OUTPUT/$cp.csv"
    python3 "$D/short.py" "$OUTPUT/short" "$cp" "$BEFORE" "$AFTER"
    cmp "$D/short-$cp.csv" "$OUTPUT/short/short-$cp.csv"
done
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
python3 "$D/quiet_check.py" "$BEFORE" "$AFTER" "$OUTPUT/q8.csv" "$OUTPUT"
cmp "$D/quiet.csv" "$OUTPUT/quiet.csv"
python3 "$D/test_context.py"
```
