# A disputed word before a split syllable

[Q8 results](q8.csv) · [Q5 results](q5.csv) · [Replay](crossing.py) · [Offline checks](test_crossing.py)

On LibriSpeech `8463-294825-0005`, Tiny English Q8 produced “sparkling with width, information, and insight. sight.” The first caption stopped at 7.00 seconds, partway through “insight.” A separate caption repeated “sight” through 7.50 seconds. The decoder had already found a better ending but rejected the whole reading because it disagreed on “width.”

The revised caption ends at 7.47 seconds and reads “Other subtleties occur inside each episode, the textures sparkling with wit, information, and insight.” It matches the normalized reference and keeps a warning about disagreement. Q5 already read the sentence correctly.

## Paired results

Each trial compares two optimized builds on one recording and checkpoint. Errors count word substitutions, deletions and insertions. Exact matches use the [same normalization](../real.py) on both sides.

| Input | Q8 trials | Q8 errors | Q8 exact | Q5 trials | Q5 errors | Q5 exact |
|---|---:|---:|---:|---:|---:|---:|
| Selected originals | 28 | 48 → 46 | 10 → 11 | 34 | 63 → 63 | 11 → 11 |
| Additional originals | 10 | 13 → 13 | 4 → 4 | 10 | 13 → 13 | 4 → 4 |
| Repeated ending | 8 | 17 → 17 | 3 → 3 | 8 | 17 → 17 | 3 → 3 |
| Change of speaker | 4 | 9 → 9 | 1 → 1 | 4 | 9 → 9 | 1 → 1 |
| Deliberately repeated “insight” | 2 | 1 → 1 | 1 → 1 | 2 | 3 → 3 | 1 → 1 |
| Same sentence with a reply | 28 | 52 → 16 | 0 → 15 | 28 | 15 → 15 | 15 → 15 |

**Every improvement came from one source sentence.** Of the 166 trials, 22 improved, 144 tied and none gained errors. The 21 improved edits all repeat the same correction. On a further edit with “Dark” 24 dB quieter and no added silence, Q8 removed the duplicate but kept “width” and missed “Dark.” A substitution became a deletion. Fifteen revised transcripts had a later reply caption. All 15 kept its words, times, word alignment and warning flags. The change did not recover any new replies.

Other endings still produce extra words. On `6829-68771-0017`, Q8 returned “Follow it” after “Beth followed.” On `8555-292519-0014`, Q5 added “It” after “She was alone that night.”

The controls still contain errors. With “insight” repeated immediately, Q5 added “and site, insight.” With 180 ms of silence, Q8 still returned “width.” These results do not estimate accuracy on new speakers or conversational audio.

Q8 used 129 boundary checks across the 80 inputs, up from 83. It decoded fewer samples overall, down from 13,408,656 to 12,969,584, because it avoided a separate pass over the final syllable. Q5 used 83 checks and 13,204,368 samples both times. These counts cannot establish a change in elapsed time.

## Decision rule

The [transcriber](../../../src/decode/Transcriber.zig) keeps the [acoustic and alignment checks](../syllables/README.md) for a cut within sustained speech. The additional path requires automatic English decoding with a shortened encoder context, no sampling fallback, no prompt or hotwords and no diarization.

1. Require 220–600 ms remaining, a sentence of 6–24 words and one unusually weak word outside the first two and last three positions. Its minimum token probability must be below 0.50 and at least 0.05 below the next weakest word.
2. Read the shortened encoding without timestamps at beam widths two and three. Both readings must preserve the word count and agree everywhere outside that fixed position.
3. Read the full encoding with timestamps at width two. Require a single complete caption and a closing time at least 300 ms later and within 160 ms of the window end. The mean lexical log probability must reach −0.35 and match or exceed the previous score. Check the signal for a separate onset before extending the caption.
4. Check the full encoding without timestamps at widths two and three. Reject changes outside the selected word. If these readings disagree at that word, keep the original text, update the closing time and flag the disagreement.
5. To replace the reading, all three full readings must agree. Require gains of at least 0.025 in both the mean lexical log probability and the weakest word probability. The weakest two probabilities must reach 0.30 and 0.50 respectively. The two spellings must be lowercase letters with the same first two letters. Allow one substitution in a word of at least four letters, or up to two added letters preserving the shorter spelling of at least three letters in order. A suffix alone cannot qualify. If these checks fail, keep the original wording.

All readings use one model. Agreement can preserve a shared error. The decoder accepts a full reading or keeps the existing words. It has no list of preferred substitutions.

## Selection and verification

* Selected originals are the test-clean recordings from the [syllable comparison](../syllables/README.md). The three development recordings per checkpoint are excluded.
* For additional originals, exclude the [earlier selection](../phrases/README.md) and sort the remaining test-clean utterance IDs by ascending SHA-256 of the ID. Take the first ten distinct speakers with 8–15 space-separated words and a final word of at least four letters ending in p, t, k, b, d or g. Both checkpoints use the same recordings. Speakers can overlap the earlier selection.
* The eight repeated endings and four speaker changes reuse the [earlier controls](../displaced/README.md). The two additional repeats append 6.82–7.50 seconds of the source to its first 7.50 seconds with zero or 180 ms of silence.
* The 28 reply edits use all distinct variants of this sentence from the [two reply comparisons](../answers/README.md). The replay verifies every WAV and the ordered reference texts before scoring.

The main comparison uses one thread and word timestamps. A separate four-thread comparison checks the CLI, native file interface and PCM interface on the original sentence and its two deliberate repeats on each checkpoint plus every edited recording that changed. On Q8 the original also matched across builds with each of six separate overrides, including an explicit beam of two, full encoder context, disabled timestamps, diarization, the prompt “A lecture” and the hotword “information.” Those overrides can still produce incorrect transcripts.

With word alignment output disabled, the installed four-thread CLI reproduced the text, segment times, warning flags, decoded sample counts and context and boundary counters on the original for both checkpoints and on the Q8 edits `dark-0-24` and `again-100-24`. These cover both keeping the original wording and accepting the longer reading with a separate reply.

## Replay

Use macOS arm64, Zig 0.17.1, Bun, Python 3.11, FFmpeg and the [same models and archive](../answers/README.md#replay). A ZIP with the original FLACs and chapter transcripts also works. Set `PREVIOUS` to an absolute path to a disposable copy of this checkout. The [reverse patch](baseline.diff) restores the previous transcriber with SHA-256 `3e94704c5dd5ddaa2ace82ebefcf4a85fd51af89d889709038347ced52d886c2`.

```sh
set -eu
D=review/recognition/crossing
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
zig build install lib -Doptimize=fast -j1
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/crossing.py" "$cp" "$ARCHIVE" "$PREVIOUS/zig-out/bin/asr" "$PWD/zig-out/bin/asr" "$OUT"
    cmp "$D/$cp.csv" "$OUT/crossing-$cp.csv"
done
python3 "$D/test_crossing.py"
```
