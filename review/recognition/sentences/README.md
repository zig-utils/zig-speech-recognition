# Checking sentence endings and wider searches

The [recognition report](../../../docs/recognition.md#checking-sentence-endings-and-wider-searches) covers 713 English audiobook recordings under three settings. The main tables follow the four manifests used for the [earlier automatic decoder](../context/README.md). Their IDs identify matching SHA-256 WAV digests in those manifests. An additional sample uses the next four utterances per speaker in the same ordering, positions 17 through 20. These 160 recordings were selected before scoring. The [automatic](fresh-auto.csv), [width two](fresh-2.csv) and [width three](fresh-3.csv) tables for that sample include the audio hashes. The settings repeat the same audio. Do not sum them as independent examples.

* [Automatic](auto.csv) uses the default decoder.
* [Width two](2.csv) and [width three](3.csv) use the corresponding `--beam-size`. Width one is an explicit greedy limit and skips the additional confirmation searches.
* `before_failed` and `after_failed` record whole requests rejected with `LowQualityTranscript`. The reference words count as deletions on that side. Other errors, missing files or changed hashes stop the replay.
* `quality_checks` counts additional searches after a failed quality check on the same encoder output. `recoveries` counts accepted results. An accepted result must carry a warning. Failed requests provide no counters and record zeroes.
* `sub`, `del` and `ins` count substitutions, deletions and insertions. `changed` compares normalized word sequences. `checks` and `confirmed` count ending checks and extensions by the updated decoder. A word can change without an extension, for instance when a single-word reply passes the extra quality check.

## Reproduction

Use macOS arm64, Zig 0.17.1 and the model and audio preparation in the [parent instructions](../README.md). Set `PREVIOUS` to a separate copy of this checkout. The commands apply [the reversal of the word, prompt and loop checks](../phrases/baseline.diff), [the caption confidence reversal](../agreement/baseline.diff), [the tail review reversal](../tails/baseline.diff), [the clause review reversal](../clauses/baseline.diff), [the boundary review reversal](../omissions/baseline.diff), [the context check reversal](../contextual/baseline.diff), [the focused spelling reversal](../spellings/baseline.diff), [the name review reversal](../continuity/baseline.diff), [the faint voice check reversal](../subfloor/baseline.diff), [the normalization reversal](../normalize/baseline.diff), [the confidence reversal](../confidence/baseline.diff), [the faint frame reversal](../faint/baseline.diff) followed by [the quiet speech reversal](../levels/baseline.diff) and [the lexical check reversal](../selection/baseline.diff) in both copies to restore the decoder used in this comparison. The [reverse patch](baseline.diff) restores the earlier `Transcriber.zig` with SHA-256 `cc351d7d6fb7bee016c6056f7ed3755132c59315ab5203daf42f7dbb32e08c9f`. Both copies keep the same compiler runtime and streaming changes.

```sh
set -eu
D=review/recognition/sentences
W=zig-out/quality1
OUTPUT=$(mktemp -d)
patch -p1 < "$D/../phrases/baseline.diff"
patch -p1 < "$D/../agreement/baseline.diff"
patch -p1 < "$D/../tails/baseline.diff"
patch -p1 < "$D/../clauses/baseline.diff"
patch -p1 < "$D/../omissions/baseline.diff"
patch -p1 < "$D/../contextual/baseline.diff"
patch -p1 < "$D/../spellings/baseline.diff"
patch -p1 < "$D/../continuity/baseline.diff"
patch -p1 < "$D/../subfloor/baseline.diff"
patch -p1 < "$D/../normalize/baseline.diff"
patch -p1 < "$D/../confidence/baseline.diff"
patch -p1 < "$D/../faint/baseline.diff"
patch -E -p1 < "$D/../levels/baseline.diff"
patch -p1 < "$D/../selection/baseline.diff"
(
    cd "$PREVIOUS"
    patch -p1 < "$D/../phrases/baseline.diff"
    patch -p1 < "$D/../agreement/baseline.diff"
    patch -p1 < "$D/../tails/baseline.diff"
    patch -p1 < "$D/../clauses/baseline.diff"
    patch -p1 < "$D/../omissions/baseline.diff"
    patch -p1 < "$D/../contextual/baseline.diff"
    patch -p1 < "$D/../spellings/baseline.diff"
    patch -p1 < "$D/../continuity/baseline.diff"
    patch -p1 < "$D/../subfloor/baseline.diff"
    patch -p1 < "$D/../normalize/baseline.diff"
    patch -p1 < "$D/../confidence/baseline.diff"
    patch -p1 < "$D/../faint/baseline.diff"
    patch -E -p1 < "$D/../levels/baseline.diff"
    patch -p1 < "$D/../selection/baseline.diff"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
zig build install -Doptimize=fast -j1
python3 review/recognition/real.py prepare-extra
python3 review/recognition/real.py prepare-fresh
python3 "$D/trials.py" "$PREVIOUS/zig-out/bin/asr" zig-out/bin/asr "$W" "$OUTPUT"
python3 "$D/trials.py" "$PREVIOUS/zig-out/bin/asr" zig-out/bin/asr "$W" "$OUTPUT" --fresh
for mode in auto 2 3
do
    cmp "$OUTPUT/$mode.csv" "$D/$mode.csv"
    cmp "$OUTPUT/fresh-$mode.csv" "$D/fresh-$mode.csv"
done
python3 "$D/test_sentences.py"
python3 review/recognition/context/endings.py
python3 "$D/options.py" "$W"
```

The [runner](trials.py) verifies the model, WAV hashes and manifest order. It scores batches of up to 32 files with four threads. It replays each successful updated transcript with timed words if its words changed or either check ran. Timed words and captions must stay in bounds, the transcript must match and the diagnostic counts must agree. The `shared` counts in the output compare only recordings accepted by both decoders. The [offline tests](test_sentences.py) check the main tables against the earlier evaluation and check that the new sample has distinct recordings and balanced speakers. The final two commands exercise the explicit greedy limit and opt-outs including prompts, hotwords and diarization for both kinds of check.
