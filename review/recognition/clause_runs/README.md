# When a caption repeats

[Q8 trials](q8.csv) · [Q5 trials](q5.csv) · [Paired replay](runs.py) · [Offline tests](test_runs.py)

## Results

Two different speakers had a phrase repeated in the transcript. On Tiny English Q8, “always irritable, cold, indifferent” appeared three times. The revised reading keeps one copy and the next sentence. An extra “the” remains. On Q5, “Today I shouted” appeared twice. Keeping one copy removes three words. The reference spells “TO DAY” as two words, so this correction saves two word errors under the existing scoring rules.

On the edited recordings, each checkpoint originally rejected four copies of “But we're going just the same” and four copies of “The Count shook his head.” Each now returns the four timed captions with a quality warning on every one. Those two recoveries account for 44 reference words on each checkpoint. Counting all rejected words as deletions makes the results look much larger than the gain on unedited recordings.

| Input | Q8 trials | Q8 word errors | Q5 trials | Q5 word errors |
|---|---:|---:|---:|---:|
| Unedited recordings | 14 | 44 → 36 | 11 | 27 → 25 |
| Deliberate repetitions | 20 | 98 → 54 | 20 | 76 → 32 |
| Interrupted repetitions | 20 | 16 → 16 | 20 | 15 → 15 |

Six of the 105 trials improved. No trial gained errors. The remaining 99 retained the same words, warning counts, caption times and recorded search counters. The Q8 correction preserved both caption intervals. The Q5 correction extended the caption by 80 ms. The two original recordings still count as imperfect under the reference scoring. On each checkpoint, five of the 20 interrupted controls still contain errors.

## Decoder checks

The [transcriber](../../../src/decode/Transcriber.zig) uses two kinds of evidence.

* **Extra words in a single caption.** A fallback reading can nominate a short, dense sentence whose entire word sequence repeats. Each copy must have three or more words. The review excludes digits, adjacent identical words and repeated two-word commands. It needs exact, ordered word alignment showing that the additional copies occupy far less time than the first. It also checks the audio after the closing timestamp. Separate timed and untimed searches on the full encoder context must agree on the shorter reading. A fallback correction must improve mean lexical log probability by at least 0.05 and keep the closing timestamp within 300 ms. Accepted captions carry a disagreement warning.
* **Repeated speech in separate captions.** When the full-context retry would reject a complete reading for high compression, the decoder can check three to five matching captions covering up to eight seconds. Each caption must span 0.8–3 seconds. A gap over 200 ms, overlap, weak signal in any third of a caption, or different words stop recovery. The decoder reads each interval without timestamps or previous text. If that search stops on a token loop, it retries the interval once with full encoder context. Every interval must produce a complete, confident reading with the same words. The original timings and quality warnings remain, and the result stays out of prompt history. A stricter compression threshold disables this recovery.

These checks use the existing automatic English search with dynamic context on small models, without prompts, active hotwords or diarization. Rechecking a failed recording adds encoder work. These examples used four to nine quality checks in total per recovered recording, including checks elsewhere in the session. The same model supplies each reading, so agreement alone cannot establish correctness.

## Selection and limits

We selected original recordings from the 1,505 audiobook inputs in the [previous studies](../phrases/README.md). The reference or an earlier transcript contained an immediately repeated sequence of 2–10 words, or the [earlier ending check](../overlap/README.md) had changed the transcript. The files in each CSV freeze the selection and input hashes. The two models can select different recordings.

For the controls, we took the fastest eligible sentence from each of ten distinct speakers, ranked by reference words per second of trimmed audio. Eligible sentences had 3–6 distinct words and lasted 0.4–2.25 seconds. We repeated each trimmed waveform three times with no gap and four times with 120 ms gaps. In two more versions, we replaced the third of four copies with equal-duration silence or the next speaker's sentence. This checks whether missing or changed speech is incorrectly restored.

All of these inputs were available during development. The controls reuse the same waveforms, and both checkpoints hear the same controls. This study cannot estimate the effect on spontaneous repetition, other languages or general word error rate.

The comparison used compact native programs running the previous and revised Zig sessions with the same model files, DC removal, four threads and 16 kHz mono PCM. All revised readings also ran with word alignment enabled. Caption text, times, warning counts and recorded search counters were stable. The host terminated the standard optimized release build. The CLI and shared library used for interface checks were built in stages from the same source without backend optimization. For all six changed readings, the CLI, native file API and signed 16-bit PCM API agreed with word timestamps enabled. The replay below uses standard release builds.

## Replay

Run from a disposable checkout. Set `PREVIOUS` to another copy of the same revision. Use the [same model files and audio archive](../phrases/README.md#replay). The [reverse patch](baseline.diff) restores the previous transcriber with SHA-256 `7ffaf517e9b3d4cad5a34aab2512306510fb1b72a02cd938a2fdb9427c7a0d26`. Run both builds in the same mode.

```sh
set -eu
D=review/recognition/clause_runs
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
patch -p1 < "$D/../displaced/baseline.diff"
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
    python3 "$D/runs.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    cmp "$D/$cp.csv" "$OUT/runs-$cp.csv"
done
python3 "$D/test_runs.py"
```

