# Speech crossing a caption boundary

[Recognition report](../../../docs/recognition.md#speech-crossing-a-caption-boundary) · [Q8](q8.csv) · [Q5](q5.csv) · [Replies on Q8](replies-q8.csv) · [Replies on Q5](replies-q5.csv) · [Levels on Q8](levels-q8.csv) · [Levels on Q5](levels-q5.csv)

The [runner](boundaries.py) compares automatic decoding without hints on the same 1,145 recordings on each checkpoint. The 873 recordings from the earlier trials and 272 short recordings use the same audio hashes and references as the [preceding comparison](../contextual/README.md). They are reused material. We inspected existing errors across the sample, so these results are development evidence.

* Each row gives the recording ID, reference word count, waveform hash, substitutions, deletions, insertions and rejected requests. A refusal counts as losing the whole reference. Each row also records the number of warned windows and the samples processed including repeated audio. A changed caption interval can leave the transcript intact.
* `boundary_checks` counts additional decoder searches on the same audio encoding. Each `continued_endings` adjustment needs two searches without timestamps. Each `resumed_phrases` adjustment needs a wider timed reading. The latter changes the wording and must carry a warning. A declined review must preserve the previous words, captions, warning count and sample count.
* The earlier build supplied the stored reference outputs. The final change kept the wider search for the remainder of a resumed phrase. Every recording reaching the boundary checks was decoded again with that change. The unaffected rows retain the earlier run. The replay below recomputes all rows from both executables. It also reruns checked recordings with word timestamps, verifies caption and word bounds and checks CLI, file and raw PCM agreement for accepted adjustments.
* [Modes](modes.py) exercises two development recordings under nine explicit settings and with the vocabulary boost disabled. The [level check](levels_check.py) reuses the same two recordings with digital attenuation from 0 to 58 dB. It does not represent additional speakers.
* The [reply test](replies.py) appends different human utterances to four earlier recordings. For each source, it tries four other recordings and a copy of the source itself, each with 0, 100 or 300 ms of added silence and 0 or 18 dB of attenuation on the reply. The cuts preserve some recorded background, so added silence differs from the time between words. These 120 constructed examples are separate from the original speech. The suffix score compares the final normalized words with the appended reference. A complete repeated sentence can match the suffix even if only one copy was recognized. The full word error counts include both copies.

## Reproduction

For this historical comparison, apply the [reversal of the word, prompt and loop checks](../phrases/baseline.diff), [caption confidence reversal](../agreement/baseline.diff), the [tail review reversal](../tails/baseline.diff), then the [clause review reversal](../clauses/baseline.diff) with `patch -p1` in both separate copies.

Use the project root, macOS arm64, Zig 0.17.1, Python, Bun and the audio and model preparation from the [parent instructions](../README.md). Prepare all five earlier groups and retain the verified OpenSLR test-clean archive. Set `PREVIOUS` to an independent copy with matching dependencies. Only in that copy, apply [the reverse patch](baseline.diff). It restores the preceding decoder with `Transcriber.zig` SHA-256 `0d9724322a9d613547f52c61bd1213f364263fa34d2bdf3073d2100fd3b500f8`.

```sh
set -eu
D=review/recognition/omissions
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
python3 "$D/../contextual/short.py" "$OUTPUT/short" prepare < zig-out/quality1/test-clean.tar.gz
python3 "$D/modes.py" "$BEFORE" "$AFTER" "$OUTPUT/modes"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/replies.py" "$cp" "$BEFORE" "$AFTER" "$OUTPUT/replies-$cp"
    cmp "$D/replies-$cp.csv" "$OUTPUT/replies-$cp/replies.csv"
    python3 "$D/boundaries.py" "$cp" "$BEFORE" "$AFTER" "$OUTPUT"
    cmp "$D/$cp.csv" "$OUTPUT/$cp.csv"
    python3 "$D/levels_check.py" "$cp" "$BEFORE" "$AFTER" "$OUTPUT/levels"
    cmp "$D/levels-$cp.csv" "$OUTPUT/levels/levels-$cp.csv"
done
python3 "$D/test_boundaries.py"
```
