# Repeated clauses and compressed word times

[Recognition report](../../../docs/recognition.md#repeated-clauses-and-compressed-word-times) · [Q8](q8.csv) · [Q5](q5.csv) · [Q8 controls](controls-q8.csv) · [Q5 controls](controls-q5.csv) · [Q8 replies](answers-q8.csv) · [Q5 replies](answers-q5.csv) · [Additional Q8 speech](unseen-q8.csv) · [Additional Q5 speech](unseen-q5.csv)

The [runner](clauses.py) compares automatic transcription on the same 1,145 human recordings used for the [boundary review](../omissions/README.md). We studied errors on this material, including the two repeated sentences that motivated this change. The before results use the preceding build's stored responses. The final builds decoded the full sample and all 168 repetition controls again with each checkpoint. After the first comparison, we narrowed the retry for clipped words and revised the handling of quiet gaps after compressed clauses. During development, we replayed the 85 Q8 and 93 Q5 cases that reached a full-context check, including controls. The final full reruns matched all recorded fields except processing time for every trial, including those outside this subset. We used the same normalization and edit costs throughout. The commands below regenerate both sides.

* Each row identifies the recording, SHA-256 of the WAV, word count, errors by type, rejections, decoder searches, samples processed including retries and warned windows. A refused recording loses its entire reference. `changed` indicates a difference in normalized words and `retimed` a difference in caption intervals.
* `reviewed` means at least one count for context checks, context revisions, boundary checks or continued endings differed between builds. It includes unsuccessful searches. We rerun these recordings with word timestamps to check the text, edit count, intervals, processed samples and warnings. We also compare the new CLI, file and raw PCM responses including word times.
* [Timing](timing.py) covers only recordings whose review counts changed. We warmed each build on the first two, then ran four trials per build, reversing the order each time. The [Q8](timing-q8.csv) and [Q5](timing-q5.csv) results give process CPU time including startup, summed transcription processing time, audio duration and errors per batch. Timing varies with the machine and contention. The script checks for stable recognition within each build and matches the aggregate results against the main comparison.
* [Mode checks](modes.py) cover four selected source recordings, nine explicit settings, a zero vocabulary boost and separate full-context decodes with beam width two. The latter check compares the words and their timestamps with an independent run for every full-context revision in those four examples.
* [Repetition controls](controls.py) use 14 short recordings. The first two are the motivating cases. The other twelve are fast readings from twelve other speakers. For each we test four single readings and eight doubles. The single readings use 12, 30 or 48 dB attenuation, or 115% playback speed. The doubles use either normal speed with 0 or 100 ms of added silence, or 115% or 130% speed without added silence. The second copy is played at the original level or 18 dB lower. Linear interpolation changes pitch as well as speed. These are controlled edits of speech. A full doubled reference includes both copies. The `gap_ms` value of −1 denotes a single reading.
* [Appended replies](answers.py) repeat the 120 constructed examples from the preceding comparison. The prior responses come from that comparison. A suffix match compares the last normalized words with the reply. A single copy of a repeated sentence can match its suffix, so also check the full error counts.
* [Additional speech](unseen.py) uses the same OpenSLR test-clean archive. It excludes all 1,145 earlier recording IDs and keeps clips from 1.8 to 5 seconds. Within each speaker it sorts IDs by SHA-256 and interleaves speakers in numerical order, up to 120 recordings. The selection does not use transcripts or model outputs. This is a recording-level check with familiar speakers.

## Replay

For this historical comparison, apply the [reversal of the word, prompt and loop checks](../phrases/baseline.diff), [caption confidence reversal](../agreement/baseline.diff) followed by the [tail review reversal](../tails/baseline.diff) with `patch -p1` in both separate copies.

Use the project root, Zig 0.17.1, macOS arm64, Bun, Python and FFmpeg. Prepare the two Tiny English models, all five groups and the test-clean archive following the [parent instructions](../README.md). Set `PREVIOUS` to a separate working copy of this revision with matching dependencies. Apply [the reverse patch](baseline.diff) only in that copy. The expected SHA-256 of its restored `src/decode/Transcriber.zig` is `e732d4dfeec2a4b51fd0bca9038098220904da5c96cb2360ebcb95680385d040`.

```sh
set -eu
D=review/recognition/clauses
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j2
)
zig build install lib -Doptimize=fast -j2
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 "$D/../contextual/short.py" "$OUT/short" prepare < zig-out/quality1/test-clean.tar.gz
python3 "$D/unseen.py" prepare "$OUT/unseen" < zig-out/quality1/test-clean.tar.gz
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/modes.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    python3 "$D/clauses.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    python3 "$D/timing.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    python3 "$D/answers.py" "$cp" "$BEFORE" "$AFTER" "$OUT/answers"
    cmp "$D/answers-$cp.csv" "$OUT/answers/answers-$cp.csv"
    python3 "$D/unseen.py" "$cp" "$BEFORE" "$AFTER" "$OUT/unseen"
    cmp "$D/$cp.csv" "$OUT/$cp.csv"
    cmp "$D/controls-$cp.csv" "$OUT/controls-$cp.csv"
    cmp "$D/unseen-$cp.csv" "$OUT/unseen/unseen-$cp.csv"
done
python3 "$D/test_clauses.py"
```
