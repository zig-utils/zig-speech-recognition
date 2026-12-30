# When the last word lands in the next caption

[Q8 results](q8.csv) · [Q5 results](q5.csv) · [Paired replay](endings.py) · [Offline tests](test_endings.py)

## Results

“Goliath makes another discovery” used to end with an extra “Discovery” on both Tiny English checkpoints. The decoder had put the closing timestamp partway through the sentence. It then read the remaining audio a second time. Aligning the words with the rest of the recording helped it find a better closing time. When we added a different speaker saying “Dark” after the sentence, both models dropped the extra “Discovery” and kept “Dark.”

| Input | Q8 trials | Q8 word errors | Q5 trials | Q5 word errors |
|---|---:|---:|---:|---:|
| Original recordings | 18 | 32 → 30 | 26 | 49 → 45 |
| Repeated final word or phrase | 8 | 17 → 17 | 8 | 18 → 18 |
| Another speaker follows | 4 | 10 → 9 | 4 | 10 → 9 |

On the original audio, Q5 also dropped an extra “Dark,” an extra “Ah” and “account” after “said the count.” Q8 dropped a second “scientific textbooks.” That recording still has five word errors, including the difference between “textbooks” and the reference “TEXT BOOKS.” Exact transcripts rose from 7 to 12 across the 44 original trials.

Eight of 68 trials improved. None gained errors or failed. Seven revisions changed caption intervals. “Indeed. Ah.” retained both original intervals. All eight results carry a disagreement warning. Ten more trials changed search counters without changing the captions. All 16 deliberate repeats kept their previous transcripts, but only five of those transcripts were correct. A change in speaker can still go unheard.

## Wider check

After fixing the decoder we widened the timing criteria to clips up to seven seconds long with touching final captions. The last caption could last 400–2,000 ms. We excluded each checkpoint’s original selection and ran both versions on all remaining matches in the archived transcripts. This uses the same audiobook collection, so it provides a regression check on additional trials. It cannot estimate accuracy on independent speakers.

| Checkpoint | Trials | Reference words | Errors on both versions | Exact on both versions |
|---|---:|---:|---:|---:|
| [Tiny English Q8](wider-q8.csv) | 63 | 1,072 | 82 | 26 |
| [Tiny English Q5](wider-q5.csv) | 62 | 1,055 | 103 | 23 |

All 125 trials kept the same text and caption intervals. On Q8 the new check flagged “dig it off” where the reference says “take it off.” Both versions made that mistake. On Q5 a different recording needed an extra search and retained its warning. The other 123 trials kept the same recorded search counters and warnings.

## How the decoder checks the ending

The [transcriber](../../../src/decode/Transcriber.zig) reviews a complete reading when the ordinary sentence and context checks have no correction. This applies to automatic, timestamped English decoding with a smaller model, dynamic context, no active prompt or vocabulary hints, and no diarization. The original reading must pass the quality check. The decoder does not look for particular phrases or delete matching text across captions.

1. Look for 400–2,000 ms of remaining audio with activity after a single caption. Skip already explained releases, digits and repeated phrases. For gaps up to one second, consider two to eight words. Longer gaps require six to 32 words with a substantial final pair.
2. Align the same tokens twice, first up to the original cut and then over the whole window. Both alignments need exact timing for the final two words. The last word must be squeezed into at most 80–200 ms depending on its length, or the last pair into 120 ms. With more room, the ending must move forward by at least 300 ms and land within 300 ms of the edge.
3. Require two complete untimed readings at beam widths two and three and a timed reading at width two on the full encoder context. All three must keep the same words. If the initial reading needed temperature fallback, run both untimed checks on the full context as well.
4. Check the new closing timestamp against the audio. Allow a short final hiss for words ending in s or z, or brief decay into stable background. A fresh attack after a pause can veto the extension. Use the new reading and its encoder output for word timestamps.

These are additional searches on the same model and can agree on the wrong text. The extra alignments and full encoder passes cost time. The study does not measure production latency.

## Selection and limits

The 1,505 [audiobook recordings](../phrases/README.md) supplied the original audio. We used archived transcripts to select clips up to five seconds long whose final caption lasted 400–1,000 ms and started exactly where its predecessor ended. We also checked four recordings on both models where at least one model had repeated the last word or pair across a touching caption boundary. The CSVs freeze the selection. The two models can select different clips. Some of the archived transcripts predate other ending fixes, so a fresh baseline may no longer show the same cut.

For each of the four recordings we appended its last word or phrase twice in separate versions, once immediately and once after 180 ms of silence. A third version appends a different speaker's ending after 80 ms. The source intervals and reference word counts are in the replay script. Both checkpoints use the same 12 edits. These examples informed development and reuse speakers and audio. They cannot estimate general word error rate or performance on spontaneous dialogue.

## Verification

We compared compact native builds of the two Zig sessions on 16 kHz mono PCM with DC removal and four threads. We repeated the 18 initial trials and two wider trials with observable changes on both builds with word timestamps enabled. The words, caption times, warnings and recorded search counters matched the corresponding runs without word timestamps.

For the eight transcript changes and one warning-only revision, we checked the CLI, native file API and signed 16-bit PCM API with word timestamps enabled. All nine comparisons agreed. The host terminated the standard optimized build. We used the same source to build the CLI and shared library in stages with backend optimization disabled. The replay below uses standard optimized builds, which were not verified on this host.

## Replay

Run from a disposable checkout. Set `PREVIOUS` to another copy of the same revision. Use the [same model files and audio archive](../phrases/README.md#replay). The [reverse patch](baseline.diff) restores the previous transcriber with SHA-256 `82cdcaada316075d88d842fac839ce4a2ecebea3d68ab71acaeb739bf36f3a7e`. Run both builds in the same mode.

```sh
set -eu
D=review/recognition/displaced
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
patch -p1 < "$D/../syllables/baseline.diff"
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 "$D/../real.py" prepare-extra
python3 "$D/../real.py" prepare-fresh
python3 "$D/../contextual/short.py" "$OUT/short" prepare < "$ARCHIVE"
python3 "$D/../clauses/unseen.py" prepare "$OUT/unseen" < "$ARCHIVE"
python3 "$D/../tails/additional.py" "$ARCHIVE" "$OUT/additional"
python3 "$D/../agreement/next_batch.py" prepare "$ARCHIVE" "$OUT/next"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/endings.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    cmp "$D/$cp.csv" "$OUT/endings-$cp.csv"
    cmp "$D/wider-$cp.csv" "$OUT/endings-wider-$cp.csv"
done
python3 "$D/test_endings.py"
```

