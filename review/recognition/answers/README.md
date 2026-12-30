# A quiet reply after the last detected sentence

[Q8 results](q8.csv) · [Q5 results](q5.csv) · [Paired replay](answers.py) · [Offline tests](test_answers.py)

“He dropped a handful into her lap” ends just before another speaker says “Dark.” The first speaker set the detector’s noise threshold high enough to exclude the reply. The last detected span ended at 2.41 seconds. The reply clip started at 2.42. On this edit, both Tiny English checkpoints now give “Dark” its own caption from 2.41 to 2.89 seconds and keep the first sentence intact.

## Initial results

Each trial runs one checkpoint on one recording. Both checkpoints use the same 78 edited recordings. A final word match compares the last normalized transcript word with the appended word. An exact transcript also requires the first sentence to match.

| Input | Trials | Final word matches | Word errors | Exact transcripts |
|---|---:|---:|---:|---:|
| Original reply level, Q8 | 24 | 11 → 11 | 30 → 30 | 3 → 3 |
| Original reply level, Q5 | 24 | 14 → 14 | 24 → 24 | 7 → 7 |
| Quiet replies, Q8 | 24 | 3 → 6 | 45 → 43 | 1 → 3 |
| Quiet replies, Q5 | 24 | 5 → 8 | 39 → 36 | 2 → 5 |
| Six additional words, Q8 | 30 | 2 → 21 | 40 → 28 | 1 → 13 |
| Six additional words, Q5 | 30 | 1 → 19 | 29 → 11 | 1 → 19 |

The decoder added **43 correct replies**. It kept all preceding text, caption intervals and warning flags. Every new caption carries an acoustic warning. Across the 156 trials, 35 transcripts improved by one word error each. None gained errors or failed. Eight more gained a correct last word without reducing edit distance. For example, after “insight” the earlier Q8 transcript sometimes included a second “sight.” Scoring can count that extra word as a substitution for the missing answer. With the answer present, “sight” becomes an insertion instead.

The detector submitted nine more trials for decoding where the recognizer still omitted the last word. Both checkpoints rejected uncertain spellings for “Emil” on all four edits. Q5 also missed “Venice” after “lap” at 36 dB attenuation. Several other replies still fall inside the preceding span or lack a clear pause.

## Measuring the pause separately

The first check rejected any tail longer than 800 ms. A 790 ms recording of “Venice” could fit after a short gap but disappear after a longer one. The revised check measures the time from the first active 10 ms frame to the end of the recording. The pause still counts toward the decoder’s 1,050 ms limit.

We reused the six “Venice” edits with 100 ms gaps. The other 24 edits combine three preceding sentences with “Direction,” “Fine,” “Indeed” or “Venice” after 200 or 280 ms of silence, 30 dB below the recorded reply level. These are the same preceding speakers used in the first experiment. The time between the detector boundary and the next voice can differ from the inserted silence.

| Checkpoint | Trials | Final word matches | Word errors | Exact transcripts |
|---|---:|---:|---:|---:|
| [Q8](pauses-q8.csv) | 30 | 5 → 20 | 37 → 28 | 3 → 12 |
| [Q5](pauses-q5.csv) | 30 | 4 → 19 | 28 → 13 | 4 → 19 |

For example, on `237-134500-0019-direction-200-30`, Q8 kept “He dropped a handful into her lap” at 0.00–2.29 seconds. The detector’s padded boundary was at 2.41 seconds. The installed CLI added “Direction” as its own caption at 2.41–3.25 seconds with an acoustic warning.

Of 34 new searches, 30 added the correct word and four left the text unchanged. No transcript gained errors. Six Q8 recoveries retained an extra “sight” after “insight,” so their edit distance stayed the same. Q5 still mistook “Fine” for “Bye” in three trials. All added captions carry an acoustic warning. Earlier captions retained their words, times, scores and flags.

Across the 60 trials, decoded samples rose from 8,750,816 to 9,545,632, or 9.1%. Twelve trials also appear in the first comparison. The two tables measure successive changes on overlapping development sets.

On all 2,620 unedited LibriSpeech test-clean recordings, neither version scheduled a separate reply. This check measured the detector only. On the 102 distinct edited recordings from both experiments, all region counts and final intervals matched across whole input and packets of 317 and 8,000 samples for each version.

## How the detector and decoder cooperate

* The [window scheduler](../../../src/audio/windows.zig) checks only the audio left after the last padded speech span at end of input. It requires the default energy detector with faint speech handling enabled. Caller-selected thresholds, neural detection and diarization skip this path.
* The [audio check](../../../src/audio/level.zig) needs a preceding second with a strong signal, 250–1,050 ms left over and a pause of at least 60 ms. It allows 200–800 ms from the detected onset to the end of the recording. The next voice must start within 300 ms, have a peak below one eighth of the previous peak and contain sustained sound and voiced frames. A stable periodic signal can veto the candidate.
* The [automatic English decoder](../../../src/decode/Transcriber.zig) reads a qualifying tail without the previous sentence as a prompt. It lets the ordinary retry finish before checking for a single complete word. It requires a passing quality check, a speech probability check, zero sampling temperature and mean text token log probability of at least −0.8. Timestamp probabilities cannot rescue a weak word.
* The first caption stays fixed. The additional caption can only use samples outside the preceding span. Recognition can still miss a reply if the detector trimmed the first syllable or if the reply starts immediately.

## Selection, cost and limits

The first 48 edits come from the [syllable replay](../syllables/README.md). They use “Ah” and “Dark,” with zero or 100 ms of silence at the original level or 24 dB lower. Before this change the energy detector kept the entire reply in all 24 original-level edits. Of 24 quiet edits, it kept nine in full, part of nine and none of six. Three more now reach the decoder in full.

For the additional edits we extracted “Emil,” “Again,” “Fine,” “Indeed,” “Oh” and “Venice” from audiobook recordings. We paired each with up to three preceding sentences, excluding same-speaker pairs. We inserted 100 ms of silence and attenuated each answer by 24 or 36 dB. The replay script specifies each source interval. The additional edits helped identify an early version which guessed spellings for “Emil.” These are development examples with reused speakers, phrases and silence edits. They cannot estimate general accuracy in spontaneous conversation or noisy rooms.

The number of samples processed by the decoder, including retries, rose from 20,406,272 to 21,389,312 across these trials, or 4.8%. It rose by 9.6% on the additional edits. These counts measure decoding work. They do not predict wall time.

## Verification

A separate check compared the two window schedulers on [1,505 original recordings](../phrases/README.md). None triggered the extra region. On the 78 edited recordings the new scheduler produced the same region count, last interval and frame counts whether given whole recordings or packets of 317 or 8,000 samples. The Zig tests also exercise steady tones, noise, short impulses, repeated finalization and custom detector settings.

The initial comparison used compact native Zig builds on 16 kHz mono signed PCM with DC removal and four threads. Repeating the 52 trials with changed search activity on both versions with word timestamps enabled gave the same output and counters. We later built the first revision using standard optimized Zig 0.17.1. All 156 results matched the saved substitution, insertion, deletion, warning and decoded sample counts and first and last word scores. For all 43 changed transcripts the optimized CLI, native file interface and PCM interface agreed. We did not rerun the initial baseline with standard optimization.

For the pause comparison, both builds used standard optimized Zig 0.17.1. All 60 trials reproduced the saved scores with and without word timestamps. Across both runs, the transcript text, segment times, acoustic scores, warning flags and decoder counters matched for each build. With timestamps enabled, the earlier captions and their individual word alignments were identical across builds. The optimized CLI, native file interface and PCM interface agreed on the text, timings, warning flags and decoder counters of all 30 changed transcripts.

## Replay

Use macOS arm64 with Zig 0.17.1, Bun, Python and FFmpeg. Use the [same models](../phrases/README.md#replay) and [LibriSpeech test-clean archive](https://openslr.elda.org/resources/12/test-clean.tar.gz). A ZIP containing the original FLACs and chapter transcripts also works. The script reads just the 12 required recordings for the first comparison and 13 for the second. It checks the reference text and each decoded WAV against saved hashes. Omit `--archive` to reuse the full prepared corpus from the earlier replay.

Run from the root of a disposable checkout. Set `PREVIOUS` and `FIRST` to the absolute paths of two other disposable copies of the same source tree. The [initial reverse patch](baseline.diff) restores the version before the reply check. Its transcriber has SHA-256 `d0bb7d5092b061712cf316f42dcad2bc2ce7d75f7de6b715d762a54d092b00b9`. The [pause reverse patch](pauses.diff) restores the first reply check. The [next reverse patch](../crossing/baseline.diff) restores the version used at the end of the second comparison in the working checkout.

```sh
set -eu
D=review/recognition/answers
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
(
    cd "$FIRST"
    patch -p1 < "$D/pauses.diff"
    zig build install lib -Doptimize=fast -j1
)
patch -p1 < "$D/../crossing/baseline.diff"
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
MIDDLE="$FIRST/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/answers.py" "$cp" "$BEFORE" "$MIDDLE" "$OUT" --archive "$ARCHIVE"
    cmp "$D/$cp.csv" "$OUT/answers-$cp.csv"
    python3 "$D/answers.py" "$cp" "$MIDDLE" "$AFTER" "$OUT" --archive "$ARCHIVE" --pauses
    cmp "$D/pauses-$cp.csv" "$OUT/pauses-$cp.csv"
done
python3 "$D/test_answers.py"
```

### Replay just the detector

The [scheduler check](scheduler.zig) runs the default energy detector without a model. The [driver](scheduler.py) verifies the 102 edited WAVs and the manifest of all 2,620 source FLACs. This check requires the complete test-clean archive. After the two source trees and dependencies are ready, run these commands from the current checkout.

```sh
SOURCE_DIR="$FIRST/src" RESULTS_DIR="$OUT/first" sh "$D/../build-probe.sh" scheduler
RESULTS_DIR="$OUT/current" sh "$D/../build-probe.sh" scheduler
python3 "$D/scheduler.py" "$OUT/first/scheduler" "$ARCHIVE"
python3 "$D/scheduler.py" "$OUT/current/scheduler" "$ARCHIVE"
```

The first check scheduled 27 replies on the edited WAVs and the current check scheduled 44. Both scheduled zero replies on the original FLACs. For each edit the driver also checks the region count, final interval, reply status and active and faint frame counts across three packet sizes.
