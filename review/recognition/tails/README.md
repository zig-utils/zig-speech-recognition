# Fading endings and short replies

[Recognition report](../../../docs/recognition.md#fading-endings-and-short-replies) · [Decoder](../../../src/decode/Transcriber.zig) · [Comparison](tails.py) · [Offline tests](test_tails.py)

Each comparison uses four CPU threads, automatic English transcription, no prompt and no vocabulary hints. Each row identifies the recording and the SHA-256 of the WAV. The two checkpoints use identical input files. The [preceding comparison](../clauses/README.md) supplied the baseline responses for the first three rows below. We verified the baseline executable against that build and ran it on the remaining groups. The new executable decoded every group.

| Sample | Files per checkpoint | Q8 | Q5 |
| --- | ---: | --- | --- |
| Earlier audiobook recordings | 1,265 | [Results](q8.csv) | [Results](q5.csv) |
| Repeat and speed controls | 168 | [Results](controls-q8.csv) | [Results](controls-q5.csv) |
| Earlier appended replies | 120 | [Results](answers-q8.csv) | [Results](answers-q5.csv) |
| Additional audiobook recordings | 120 | [Results](additional-q8.csv) | [Results](additional-q5.csv) |
| Different replies after fading endings | 96 | [Results](challenges-q8.csv) | [Results](challenges-q5.csv) |
| Recorded replies beginning with “Thank you” | 64 | [Results](thanks-q8.csv) | [Results](thanks-q5.csv) |
| Synthetic word pairs | 32 | [Results](pairs-q8.csv) | [Results](pairs-q5.csv) |

## What the groups measure

* The earlier speech combines the 1,145 recordings and 120 further recordings from the previous study. The group named `unseen` retains its original name for matching. All 1,265 are now development material. The [additional selection](additional.py) excludes those IDs, limits duration to 1–8 seconds, sorts IDs by SHA-256 within each speaker and cycles through speakers in numerical order. It uses no labels or predictions to choose files. The 120 recordings come from familiar test-clean speakers. We kept this comparison separate from the development examples.
* [Repeat controls](../clauses/controls.py) vary the speed, level, pause and number of copies of 14 recordings. [Earlier replies](../omissions/replies.py) combine four sources with four different replies or a second copy of the source. They use three pauses and two levels. Changing the gap or gain does not create a new independent utterance.
* The [second reply test](challenges.py) uses four fading endings, four different recorded replies, 0 or 200 ms of added silence and 0, 18 or 36 dB of attenuation on the reply. We trim the end of the first recording and start of the reply to retain up to 100 ms around the outermost 10 ms frame exceeding 4% of each recording's peak frame RMS.
* [Spoken thanks](thanks.py) combines the same four sources with four human recordings from three speakers. Each reply begins with “Thank you” and continues with more speech. The added gaps are 0 and 200 ms, with 0 or 18 dB of attenuation. We count adjacent occurrences of the two normalized words separately from whether the entire reply is correct. This checks for losing the phrase or repeating it and cannot prove which acoustic event produced a given copy.
* The [synthetic pairs](pairs.py) use macOS voices Daniel, Karen, Moira and Samantha at 160 words per minute. We render each word in isolation, trim both ends with the same rule and join the two words with 100 ms of silence. Each voice has four repeated and four contrasting pairs. A preliminary search produced “See you soon” for a pair of words. That observation informed the final safeguards. A digit and its written form still differ under the shared scorer. These are diagnostic examples.

## How to read the results

The [scorer](../real.py) counts substitutions, deletions and insertions. A refused recording loses the whole reference. `changed` compares normalized words. `retimed` compares the ordered caption intervals. `reviewed` marks any difference between the two stored responses except processing time, including search counters, segment scores or warnings. The search counts are per recording. A single recording can contain several windows. The suffix columns compare the final normalized words to the complete reply. A single copy can still match the suffix of a doubled reference, so check the full edit counts as well.

For every reviewed recording the runner enables word timestamps and checks text, edits, caption intervals, processed samples, warnings and boundary counters. It also compares CLI, file and raw PCM results through the [parity test](../../../tests/recognition-parity.ts). The [settings check](options_check.py) replays six examples with nine explicit caller settings, compares zero vocabulary boost with no hints, and independently verifies two selected closing times against a full-context beam of width two. Where the decoder replaces a word, it also checks the replacement word alignment. For a timing-only repair, it checks that the original wording remains.

## Replay

For this historical comparison, first apply the [reversal of the word, prompt and loop checks](../phrases/baseline.diff) followed by the [caption confidence reversal](../agreement/baseline.diff) in both separate copies with `patch -p1 < review/recognition/phrases/baseline.diff` and `patch -p1 < review/recognition/agreement/baseline.diff`.

Run from the project root with Zig 0.17.1, Python 3.11 or later, Bun, FFmpeg and macOS arm64 with the four named voices installed. Different voice releases or WAV encoders can change the audio hashes. Prepare the [models, archives and five earlier groups](../README.md) first. Use a separate working copy of this revision for `PREVIOUS` with matching dependencies. Apply [the reverse patch](baseline.diff) only there. Its restored `src/decode/Transcriber.zig` has SHA-256 `c12d8053c0ceed046c017140fdccbb8b655e2c351be1c5a0b0965e883fcb1e81`.

```sh
set -eu
D=review/recognition/tails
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
ARCHIVE=zig-out/quality1/test-clean.tar.gz
python3 "$D/../contextual/short.py" "$OUT/short" prepare < "$ARCHIVE"
python3 "$D/../clauses/unseen.py" prepare "$OUT/unseen" < "$ARCHIVE"
python3 "$D/additional.py" "$ARCHIVE" "$OUT/additional"
python3 "$D/pairs.py" "$OUT"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/options_check.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    python3 "$D/tails.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    python3 "$D/thanks.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    for prefix in "" answers- controls- pairs- challenges- additional- thanks-; do
        cmp "$D/$prefix$cp.csv" "$OUT/$prefix$cp.csv"
    done
done
python3 "$D/test_tails.py"
```
