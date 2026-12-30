# Sentence endings on English recordings

Use the [parent instructions](../README.md) for the datasets, model hash, audio conversion and scoring. Work in the project root. First apply [the reversal of the word, prompt and loop checks](../phrases/baseline.diff), [the caption confidence reversal](../agreement/baseline.diff), [the tail review reversal](../tails/baseline.diff), [the clause review reversal](../clauses/baseline.diff), [the boundary review reversal](../omissions/baseline.diff), [the context check reversal](../contextual/baseline.diff), [the focused spelling reversal](../spellings/baseline.diff), [the name review reversal](../continuity/baseline.diff), [the faint voice check reversal](../subfloor/baseline.diff), [the normalization reversal](../normalize/baseline.diff), [the confidence reversal](../confidence/baseline.diff), [the faint frame reversal](../faint/baseline.diff) followed by [the quiet speech reversal](../levels/baseline.diff), [the lexical check reversal](../selection/baseline.diff), [the beam and ending reversal](../sentences/baseline.diff), [the live reversal](../live/baseline.diff) and [the repeat reversal](../repeats/baseline.diff) to two separate copies of this checkout. Build `AFTER` from the first copy. In the second copy apply `patch -p1 < review/recognition/context/baseline.diff` and build `BEFORE` using the same settings. This restores the previous `src/decode/Transcriber.zig` with SHA-256 `31335a44b6a0633b1a7b2f64eb9d3fa6577e5b1b27a2ba84a348b1ee34144bd4`.

The development samples are `read` and `tune`. The `hold` speakers were reserved for the original recognition study and have been evaluated before. The `extra` sample uses the next eight recordings in the SHA-256 ordering for each of the same 40 speakers from `test-clean`. The four sets have no recordings in common. The extra set tests transfer to new utterances from familiar speakers.

```sh
set -eu
D=review/recognition
W=zig-out/quality1
python3 "$D/real.py" prepare-extra
for sample in read tune hold extra
do
  ASR="$BEFORE" python3 "$D/real.py" "$sample" > "$W/$sample-previous.jsonl"
  ASR="$AFTER" python3 "$D/real.py" "$sample" > "$W/$sample-updated.jsonl"
  python3 "$D/compare.py" "$W/$sample-endings.csv" --collect \
    "$W/$sample.tsv" "$W/$sample-previous.jsonl" "$W/$sample-updated.jsonl"
  cmp "$W/$sample-endings.csv" "$D/context/$sample.csv"
  ASR="$AFTER" python3 "$D/context/endings.py" "$sample" "$W/$sample-updated.jsonl"
done
ASR="$AFTER" python3 "$D/context/endings.py"
python3 "$D/test_real.py"
```

The live check verifies WAV hashes, caption order, word timings and agreement between the timed words and the transcript. For each sample it replays every recording with an extra reading and compares both counters and normalized wording against the run without word timestamps. It compares the automatic decoder with an explicit greedy search on four development examples. Additional controls check prompted, vocabulary-biased, diarized and timestamp-free requests. This check requires the Tiny English Q8 checkpoint used in the evaluation.

The offline tests verify each original recording's ID, hash, word count, errors and decoded sample count against the prior evaluation. They also check that each of the 40 speakers supplies eight more recordings, and that IDs and WAV hashes do not overlap. The CSVs omit the text and the audio. The raw JSONL files also include `ending_checks` and `confirmed_endings` from `timings.windows`. These count extra decoder passes and accepted extensions. They reuse the same encoder output, so `decoded_samples` alone cannot measure the change in computation.
