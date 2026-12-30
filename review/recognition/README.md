# Matched recognition checks

Use the project root. The CLI and model stay fixed within each comparison except for the decoder change. The evaluation uses Python 3.11, FFmpeg and DuckDB. These tools are only needed to prepare or score fixtures. Keep the audio, labels and raw outputs under `zig-out`.

The [LibriSpeech sample](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) supplies one development speaker. The larger sample comes from [OpenSLR 12](https://www.openslr.org/12/), LibriSpeech by Panayotov, Chen, Povey and Khudanpur, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `real.py` checks each archive before extracting examples. It converts the FLAC recordings to 16 kHz mono signed 16-bit PCM. Use the same FFmpeg build on both sides because the digest includes the WAV container.

```sh
D=review/recognition
W=zig-out/quality1
mkdir -p "$W"
python3 -m pip install --target "$W/site" duckdb==1.4.3
curl -fL https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet -o "$W/clean.parquet"
curl -fL https://openslr.elda.org/resources/12/test-clean.tar.gz -o "$W/test-clean.tar.gz"
PYTHONPATH="$W/site" python3 "$D/real.py" prepare
python3 "$D/real.py" prepare-test
python3 "$D/test_real.py"
```

The 73 development recordings use manifest `read`. For the other archive, sort the 40 speaker IDs numerically. The first, third and remaining odd positions form `tune`. The even positions form `hold`. Within each speaker, sort utterance IDs by their SHA-256 digest and select the first eight. This leaves 160 recordings per group. Treat `read` and `tune` as development results. Once a held-out result is used to make a change, use fresh audio for further validation.

## Replay

Set `BEFORE` and `AFTER` to two built executables. To replay the original tables, apply [the combined reversal of the ending, word, prompt and loop checks](phrases/baseline.diff), [the caption confidence reversal](agreement/baseline.diff), [the tail review reversal](tails/baseline.diff), [the clause review reversal](clauses/baseline.diff), [the boundary review reversal](omissions/baseline.diff), [the context check reversal](contextual/baseline.diff), [the focused spelling reversal](spellings/baseline.diff), [the name review reversal](continuity/baseline.diff), [the faint voice check reversal](subfloor/baseline.diff), [the normalization reversal](normalize/baseline.diff), [the confidence reversal](confidence/baseline.diff), [the faint frame reversal](faint/baseline.diff) followed by [the quiet speech reversal](levels/baseline.diff), [the lexical check reversal](selection/baseline.diff), [the beam and ending reversal](sentences/baseline.diff), [the live reversal](live/baseline.diff) and [the repeat reversal](repeats/baseline.diff) and then [the sentence-ending reversal](context/baseline.diff) to both builds. For the earlier decoder only, then apply [the opening and single-word reversal](openings/baseline.diff) followed by [baseline.diff](baseline.diff). Use `patch -p1` from the root of a separate copy of the project before building that copy. The baseline file's SHA-256 is `40f52d59b53bbff4db0d0bf3377104a121a48d2ec56c18f5d29259c92679a47e`. The [sentence ending](context/README.md) and [repeat](repeats/README.md) evaluations also have individual replay instructions. Keep build settings and dependencies identical.

The default model is `~/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin` with SHA-256 `5bc2b3860aa151a4c6e7bb095e1fcce7cf12c7b020ca08dcec0c6d018bb7dd94`. Set `ASR_MODEL` to override it. Use four threads, one file at a time and default transcription options.

```sh
for set in read tune hold
do
  ASR="$BEFORE" python3 "$D/real.py" "$set" > "$W/$set-before.jsonl"
  ASR="$AFTER" python3 "$D/real.py" "$set" > "$W/$set-after.jsonl"
  python3 "$D/compare.py" "$W/$set.csv" --collect "$W/$set.tsv" "$W/$set-before.jsonl" "$W/$set-after.jsonl"
done
```

The scorer lowercases English text, removes straight and curly apostrophes and compares runs of ASCII letters and digits. Spelled-out numbers, contractions and abbreviations can still differ. Dynamic programming minimizes word edits and breaks ties by fewer substitutions, then fewer deletions. WER divides total substitutions, deletions and insertions by total reference words. Perfect clips have zero edits. Speaker counts compare total edits across that speaker's clips. Ties can include changes in wording. `decoded` counts encoder input samples including retries and padding. Measure latency separately.

`compare.py` checks both outputs against the same manifest and WAV digests, checks caption order and duration, recalculates edits and stores only identifiers, hashes, counts and decoder workload. To recalculate an aggregate from an existing table without downloading any speech, run `python3 review/recognition/compare.py PATH.csv`.

The [automatic sentence comparison](selection/README.md) replays 873 recordings on two English Tiny checkpoints. It checks changes in wording and timings alongside the cost of extra searches.

The [beam and sentence-ending comparison](sentences/README.md) covers automatic decoding and beam widths two and three on all 713 recordings. It includes unsuccessful requests in the scores.

The [live command comparison](live/README.md) scores repeated instructions and deliberate changes of word across different input packet sizes. It also covers recovery after a failed flush.

The [macOS interface comparison](parity/README.md) uses the same model and all four audiobook manifests. It also explains how to restore the earlier shared library link settings for historical experiments.

## Base English and synthetic command checks

The second checkpoint used the [Base English Q8 weights](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.en-q8_0.bin), SHA-256 `a4d4a0768075e13cfd7e19df3ae2dbc4a68d37d36a7dad45e8410c9a34f8c87e`. Set `ASR_MODEL` to the downloaded file and repeat the `read` comparison for this checkpoint.

`commands.py` uses the [earlier synthetic fixtures](../round12/after/speech.jsonl). It regenerates missing files with the original macOS voices and rejects mismatched PCM hashes. Both sides use identical audio, four threads, Tiny English Q8 and word timestamps. The second run adds the same 14 hotwords to every example. Results are indexed by one-based row number in that earlier file.

```sh
ASR="$AFTER" python3 "$D/commands.py" "$W/commands.csv"
```

The optional extended checks use `ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts MODEL`. The noisy handoff cases now require “please bring” in both offline and live output and a word timestamp for the offline onset. See the [report](../../docs/recognition.md) for known failures and the [repeated command and single-word evaluations](openings/README.md) for their independent replays.


The [quiet speech comparison](levels/README.md) covers three recording levels, live delivery, original-volume controls and the effects of explicit normalization.

The [faint speech comparison](faint/README.md) measures detected frames, omissions and timed words after recovering weak parts of a turn.

The [warning comparison](confidence/README.md) measures how many incorrect and exact transcripts were flagged at ordinary and very quiet levels.

The [normalization comparison](normalize/README.md) checks speech below the previous RMS floor against the default settings and both normalized builds.

The [very quiet speech comparison](subfloor/README.md) checks the default detector against human recordings and synthetic noise, including inputs below the previous gain threshold.

The [name review comparison](continuity/README.md) measures how a fixed list of names affects errors both inside and outside the list.

The [focused spelling comparison](spellings/README.md) checks a narrower retry against the preceding name review, including misleading lists and additional recordings.

The [full-context comparison](contextual/README.md) measures selective re-encoding of uncertain sentences with no vocabulary hints.

The [boundary review](omissions/README.md) checks for words split by a timestamp and new phrases that begin before the preceding caption ends.

The [clause review](clauses/README.md) tests short captions with unusually compressed word times against real speech and deliberate repetitions.

The [tail review](tails/README.md) checks early caption endings, quiet replies and pairs of words beginning with a sustained consonant.

The [caption confidence](agreement/README.md) study checks warnings on captions whose final word crossed a timestamp.

The [quiet audio replay](overlap/README.md) checks duplicated speech, real repetitions, quiet replies after a timestamp and faint audio before the first sentence.

The [split syllable replay](crossing/README.md) checks whether disagreement on an earlier word can cause the decoder to repeat the final syllable. It includes genuine repeats and appended replies.

The [quiet reply replay](answers/README.md) measures short answers beyond the last detected speech span, including six additional words spoken by other readers. The [follow-up](answers/README.md#measuring-the-pause-separately) checks four words after longer pauses.

The [syllable replay](syllables/README.md) checks for extra words after a cut inside a syllable and measures whether a quieter reply survives.

The [final word replay](displaced/README.md) checks for a word read twice across a caption boundary. It includes deliberate repetitions and changes of speaker.

The [repeated speech replay](clause_runs/README.md) checks extra words in a single caption, separately timed repetitions and missing or changed copies.

The [word split replay](splits/README.md) checks whether a verified ending also supports a correction earlier in the sentence.

The [quiet turn replay](quiet_turns/README.md) compares first words, complete openings and whole transcripts across 148 clips with a change in speaker level.

The [single word correction study](phrases/README.md) checks when the decoder can change a word inside an otherwise confident sentence.
