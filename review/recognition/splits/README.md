# Checking a possible word split after an early timestamp

[Q8 results](q8.csv) · [Q5 results](q5.csv) · [Paired replay](splits.py) · [Offline checks](test_splits.py) · [Decoder settings](options.ts)

## Results

Both Tiny English checkpoints recovered “Gates at” in the same recording. All 38 improved transcripts contain that recording, either alone or combined with other speech. The unedited sentence went from five errors to three on both checkpoints. “Maybe” for “May we” and “as” for “asked” remain wrong. There is no evidence here of a gain on a second independent sentence.

| Inputs | Q8 clips | Q8 word errors | Q5 clips | Q5 word errors |
|---|---:|---:|---:|---:|
| Unedited audiobook recordings | 148 | 272 → 270 | 150 | 306 → 304 |
| Earlier controls with a lexical check | 97 | 405 → 393 | 84 | 347 → 335 |
| Two speakers at different levels | 76 | 246 → 226 | 76 | 250 → 222 |
| Quiet first word and a sentence | 48 | 44 → 44 | 48 | 47 → 47 |
| Additional commands | 24 | 32 → 32 | 24 | 33 → 33 |
| Total | 393 | 999 → 965 | 382 | 983 → 941 |

The source sentence appears in 47 Q8 inputs and 43 Q5 inputs. On each checkpoint the change helped the unedited recording and six controls. It also helped ten two-speaker clips on Q8 and fourteen on Q5. No clip gained word errors. Each changed reading needed one additional encoder pass and two searches. No other clip triggered the new check. These totals describe selected difficult examples and include repeated audio. They cannot estimate a general word error rate.

All 17 Q8 revisions and six of 21 Q5 revisions moved the caption end by 20–60 ms. No start moved. Other captions kept their intervals, scores and warnings. Each revised caption gained a disagreement warning. Some already had another warning, so the count of low-confidence windows rose from 337 to 352 on Q8 and 323 to 342 on Q5. Every first-word match result stayed the same.

## Measurement scope

The baseline uses the preceding optimized CLI. The comparison used the revised Zig session with the same mono 16 kHz PCM, DC removal, model files and four threads in a small native test program. The previous CLI and the new session each repeated all revised inputs with word timestamps enabled. The words, caption intervals, warning counts and recorded search counters were stable within each build. Checks of the previous CLI against earlier published scores also passed.

The replay below uses the full CLI and checks native file and PCM interfaces. The host terminated the full release compiler during this run. The compact native measurements are included here so that a full replay can compare them directly.

## Why check the sentence again

The sentence “May we see Gates at once asked Kenneth” received an early closing timestamp at 2 seconds. The decoder extended the caption through the last syllable but still returned “Maybe see Gator once as Kenneth.” Its usual full-context review had already skipped this sentence because more than 300 ms of audio remained at the original cut.

The [decoder](../../../src/decode/Transcriber.zig) now checks the words after another reading confirms the ending. This path uses the same limits on model size, dynamic audio context and automatic English decoding as the earlier [context review](../contextual/README.md). A short sentence must have a single timed caption, 6–12 words, a mean text log probability below −0.32 and a verified end within 300 ms of the window edge. The original cut must precede that end. The search skips prompts, active vocabulary hints, explicit beams, diarization and untimed requests.

The weakest word must have a unique minimum token probability below 0.40, at least five letters and at least two words on each side. The full-context reading must replace that word with two words while preserving all other words. At most the final two letters of either stem can differ. The second word must have one to three lowercase letters. Simply inserting an extra word fails the check.

The candidate must improve the minimum word confidence by at least 0.05 and the mean text log probability by at least 0.06. Both the timed reading and an untimed three-beam reading must score at least −0.35 and agree on every word. These readings share a model and encoder output, so they can make the same mistake. The timed reading provides the tokens and alignment. The caption retains the verified end or a later closing time within 120 ms of it. Accepted changes carry the disagreement warning.

## Inputs

The [previous 1,985-clip study](../phrases/README.md) records which clips triggered a lexical check on each checkpoint. We used all such clips up to 5.5 seconds, allowing room for trimming silence around a five-second window. That selected 245 clips on Q8 and 234 on Q5. For each checkpoint we also replayed the 148 [quiet turn examples](../quiet_turns/README.md). Their openings and follow-up sentences recur across inputs. The original recording and edited clips containing that recording are correlated.

## Replay

Run from the project root with two disposable copies of the same revision. Set `PREVIOUS` to the other copy. Use the [same audio archive, model files, voices and tools](../phrases/README.md#replay). The [reverse patch](baseline.diff) restores `src/decode/Transcriber.zig` with SHA-256 `6121733ab7d62ef1623d5434830d8d55ceac1055309e1cbd17d3cd945906aac8`. Use matching build modes for the CLI and native library.

```sh
set -eu
D=review/recognition/splits
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
patch -p1 < "$D/../clause_runs/baseline.diff"
zig build install lib -Doptimize=fast -j1
BEFORE="$PREVIOUS/zig-out/bin/asr"
AFTER="$PWD/zig-out/bin/asr"
python3 "$D/../real.py" prepare-extra
python3 "$D/../real.py" prepare-fresh
python3 "$D/../contextual/short.py" "$OUT/short" prepare < "$ARCHIVE"
python3 "$D/../clauses/unseen.py" prepare "$OUT/unseen" < "$ARCHIVE"
python3 "$D/../tails/additional.py" "$ARCHIVE" "$OUT/additional"
python3 "$D/../tails/pairs.py" "$OUT"
python3 "$D/../agreement/next_batch.py" prepare "$ARCHIVE" "$OUT/next"
export ASR_MODEL="$MODELS/ggml-tiny.en-q8_0.bin"
for cp in q8 q5; do
    if [ "$cp" = q5 ]; then export ASR_MODEL="$MODELS/ggml-tiny.en-q5_1.bin"; fi
    python3 "$D/splits.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    cmp "$D/$cp.csv" "$OUT/splits-$cp.csv"
    bun "$D/options.ts" "$ASR_MODEL" "$OUT/short/6829-68769-0013.wav"
done
python3 "$D/test_splits.py"
```

