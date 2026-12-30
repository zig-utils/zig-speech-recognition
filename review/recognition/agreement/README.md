# Confidence after extending a caption

[Recognition report](../../../docs/recognition.md#confidence-after-extending-a-caption) · [Decoder](../../../src/decode/Transcriber.zig) · [Q8](q8.csv) · [Q5](q5.csv) · [More speech on Q8](next-q8.csv) and [Q5](next-q5.csv)

The [previous comparison](../tails/README.md) removed false captions from the ends of several recordings. Five recording and checkpoint pairs lost their only warning despite an earlier mistake. The new rule checks the two lowest word probabilities in the caption whose end was extended. It does not change the search or the chosen words.

## Sampling

The [runner](agreement.py) reads the previous tables covering 1,865 cases per model. For each model we selected every recording with positive `after_continued_endings` and one negative control per group, chosen by the lowest WAV SHA-256. The tables contain 50 Q8 and 54 Q5 positive cases, plus 13 controls per model. They cover eight groups of human recordings and five groups of edited or synthetic inputs. The same recording can appear on both models, and the edited examples can reuse speech. Treat this selection as development data.

The [additional check](next_batch.py) uses the next 120 remaining recordings in the [earlier ordering](../tails/additional.py) from test-clean. It starts at offset 120 after excluding the original 1,265 IDs. The original selection and this one share speakers. There is no overlap in IDs or WAV hashes. These 120 recordings cover 35 readers and 1,997 reference words. Neither model extended a caption on this group.

## What the runner checks

* The WAV hash, recording ID, group, reference word count, original error counts, processed samples, earlier warnings and extension counts must match the previous tables. These baseline checks apply to the replayed groups. We compute both sides directly for the additional group.
* We enable word timestamps for both builds and compare text, caption scores, caption and word times, decoded samples and search counters. The comparison ignores performance timings and PCM allocation statistics. Only bit 128 can be added. Earlier warnings must remain set. The number of new warning windows cannot exceed the number of newly flagged captions, and the added duration cannot exceed their total length. A new warning on a previously clear recording must cover the full newly flagged duration.
* The `continued` column counts extensions. The `added` column counts captions that gain bit 128. Multiple captions may share one window. Events group nearby warnings. `warned_ms` counts time covered by warnings. A recording is selected for review if it has any low-confidence window. `errors` counts substitutions, insertions and deletions under the [shared scoring rules](../README.md).
* The original paired run used the previous optimized CLI and the new fast Zig build compiled in smaller LLVM units after the compiler was stopped. We also built the standard optimized CLI and libraries. The interface and caller checks use that standard build.
* [Caller checks](options_check.py) replay the five previously missed cases with seven explicit settings and zero boost. [Interface checks](../../../tests/recognition-parity.ts) compare the CLI, native file result and native raw PCM result for each changed case. The [offline tests](test_agreement.py) verify selection, warning changes, scores and disjoint recording sets.

## Replay

For this historical comparison, first apply the [reversal of the word, prompt and loop checks](../phrases/baseline.diff) in both separate copies with `patch -p1 < review/recognition/phrases/baseline.diff`.

Use the project root, Zig 0.17.1, Python 3.11 or later, Bun, FFmpeg and the [same macOS voices](../tails/README.md). Prepare the two Tiny English models, archive and five earlier speech groups following the [parent instructions](../README.md). Create the remaining inputs using the preparation steps below. Set `PREVIOUS` to a separate working copy of this revision with matching dependencies. Apply [the reverse patch](baseline.diff) only there. The restored `src/decode/Transcriber.zig` has SHA-256 `50ade87bd1619071538cde7649d83c16e92c3b62d1922511e79944b217cc419f`.

```sh
set -eu
D=review/recognition/agreement
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 "$D/../contextual/short.py" "$OUT/short" prepare < "$ARCHIVE"
python3 "$D/../clauses/unseen.py" prepare "$OUT/unseen" < "$ARCHIVE"
python3 "$D/../tails/additional.py" "$ARCHIVE" "$OUT/additional"
python3 "$D/../tails/pairs.py" "$OUT"
python3 "$D/next_batch.py" prepare "$ARCHIVE" "$OUT/next"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    for mode in measure interfaces; do
        python3 "$D/agreement.py" "$cp" "$BEFORE" "$AFTER" "$OUT" "$mode"
        python3 "$D/next_batch.py" "$cp" "$BEFORE" "$AFTER" "$OUT/next" "$mode"
    done
    python3 "$D/options_check.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    cmp "$D/$cp.csv" "$OUT/$cp.csv"
    cmp "$D/next-$cp.csv" "$OUT/next/next-$cp.csv"
done
python3 "$D/test_agreement.py"
```
