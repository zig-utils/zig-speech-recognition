# Checking changes of word after repeated commands

These checks use English Tiny Q8 on macOS. Each recording contains a repeated word, a single beat and a closing phrase. A regular pattern of energy can locate the beats but cannot establish that they all contain the same word.

The [development table](cases.csv) uses 270 recordings. Five synthetic voices each read six word pairs with three, four and five repetitions. Each combination has three versions. The `change` version ends the run with a different word, `same` repeats it after a full stop and `joined` repeats it after a comma. The `count` column excludes this last beat. All versions end with “Please listen.” Different punctuation can affect synthesized speech.

The [additional table](transfer.csv) uses 54 recordings prepared after selecting the changes. Tessa, Rishi and Tara read three other word pairs with different closing phrases. The same three repetition counts apply. Only `same` and `change` are present. All recordings in both sets come from the same speech synthesizer family and use 175 words per minute. These are correlated checks and do not estimate conversational word error rate.

The [single-word table](singles.csv) uses eight voices and eight short words including “Help”, “Held” and “Hell”. The longest clip has 12,931 samples. The earlier side used the decoder before the single-word correction. The other changes to the repeated opening require at least 22,000 samples. [The isolated reverse patch](echo.diff) removes just the single-word correction.

## Scoring

The [scorer](score.py) checks the generated reference, unique WAV hashes, caption order and word timings. The timed words and captions must agree with the transcript after normalization. Spelling comparisons use the [same rules as the human recordings](../README.md). Each row gives the reference and the two transcripts. `sub`, `delete` and `insert` count word edits. An explicit `LowQualityTranscript` has no output and counts as a failed request with every reference word deleted. An unexpected missing file or other failure stops scoring. `warned` is one if the decoder flagged at least one window, zero if it flagged none and empty for failed requests.

## Replay

From the repository root, use the model and pinned dependencies in the [parent instructions](../README.md). Build both CLIs with the same settings after applying [the reversal of the word, prompt and loop checks](../phrases/baseline.diff), [the caption confidence reversal](../agreement/baseline.diff), [the tail review reversal](../tails/baseline.diff), [the clause review reversal](../clauses/baseline.diff), [the boundary review reversal](../omissions/baseline.diff), [the context check reversal](../contextual/baseline.diff), [the focused spelling reversal](../spellings/baseline.diff), [the name review reversal](../continuity/baseline.diff), [the faint voice check reversal](../subfloor/baseline.diff), [the normalization reversal](../normalize/baseline.diff), [the confidence reversal](../confidence/baseline.diff), [the faint frame reversal](../faint/baseline.diff) followed by [the quiet speech reversal](../levels/baseline.diff), [the lexical check reversal](../selection/baseline.diff), [the beam and ending reversal](../sentences/baseline.diff), [the live reversal](../live/baseline.diff) and [the repeat reversal](../repeats/baseline.diff) and then [the sentence-ending reversal](../context/baseline.diff) to both copies. To build the earlier CLI, also apply [baseline.diff](baseline.diff) with `patch -p1` in a separate copy of this checkout. This restores the previous `src/decode/Transcriber.zig` with SHA-256 `f78ad5520116cd5a72c36b0cd4b8f064020eb133c9a7c6aca5c78c63d4b7f3a9`. Set `BEFORE`, `AFTER` and `MODEL` to the executable and model paths.

```sh
set -eu
D=review/recognition/openings
B=$(mktemp -d)
for group in cases transfer singles
do
    work="$B/$group"
    set --
    if [ "$group" = transfer ]; then set -- --transfer; fi
    if [ "$group" = singles ]; then set -- --singles; fi
    python3 "$D/fixtures.py" "$work/audio" "$@"
    for side in base final
    do
        mkdir "$work/$side"
        exe="$BEFORE"
        if [ "$side" = final ]; then exe="$AFTER"; fi
        if ! "$exe" transcribe -t 4 -m "$MODEL" --word-timestamps -f verbose_json \
            --output-dir "$work/$side" "$work"/audio/case*.wav 2>"$work/$side.trace"
        then
            grep -q '(transcribe) LowQualityTranscript' "$work/$side.trace"
        fi
    done
    python3 "$D/score.py" "$work" "$work/results.csv" "$@"
    cmp "$work/results.csv" "$D/$group.csv"
done
```

The [rhythm sweep](rhythm.csv) covers 243 settings. Its verifier checks the 57 original waveform hashes and exact transcript strings, recalculates word edits for every row, and rejects search widths above an explicit cap. It normalizes the numeral 5 to “five” as the TypeScript test does. To reproduce the historical table on macOS, also apply the [link reversal](../parity/baseline.diff) before building the shared library. Install the resulting library in `zig-out/lib` and run these commands from the same shell.

```sh
ASR_RHYTHM_EXTENDED=1 bun tests/rhythm-controls.ts "$MODEL" >"$B/rhythm.jsonl"
python3 "$D/rhythm.py" "$B/rhythm.jsonl" "$B/rhythm.csv"
cmp "$B/rhythm.csv" "$D/rhythm.csv"
```

Synthesis requires the named system voices and FFmpeg. Existing matching PCM from the earlier reviews is reused. Compare hashes before interpreting differences on another host. To verify the stored tables without a model or audio, run `python3 review/recognition/openings/test_openings.py`.
