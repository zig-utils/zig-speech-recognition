# Returning speaker checks

The [recognition report](../../../docs/recognition.md) gives the results and limitations. These checks compare speaker labels, independently of word accuracy.

## Human speech

Prepare `tune.tsv`, `hold.tsv` and the WAV files with [the parent instructions](../README.md). Both sets have already been used to inspect the speaker matcher. Treat these as development measurements.

`fixtures.py human` orders each group as eight rounds of twenty speakers. Every recording supplies up to 2.2 seconds of reference speech and up to 500 ms for a reply. Start at the first 10 ms frame whose peak-to-peak swing exceeds 10% of the recording's maximum absolute sample. The short excerpts are speech fragments and can end inside a word.

For every reply, `matches.zig` tests the seven other rounds. In each round the reference speakers are the same person and a different person offset by the round shift. No trial compares two portions of the same recording. Each trial starts with a fresh speaker bank seeded from the reference embeddings. The three modes are

* **Return.** Only the correct speaker is known. Reusing the label is correct.
* **New.** Only the unrelated speaker is known. Creating a label is correct.
* **Choice.** Both are known. The order alternates. Reusing the correct label, reusing the other label and assigning a new label are recorded separately.

Each mode has 2,240 comparisons. They reuse 320 clips. These counts do not represent independent speakers. [The transition table](replies.json) also counts the decisions flagged by `ambiguous_windows`.

## Mixed recordings

`fixtures.py synthetic` uses the frozen macOS voices in `review/round12` and regenerates missing clips with `say` and FFmpeg. It concatenates clean PCM without extra pauses for the [60 mixtures](mixtures.csv). Each of the twenty ordered pairs from five voices contributes three arrangements.

* `pair` uses two voices in the order A, B, A, B with two one-word replies between the longer sentences.
* `long` uses three sentences in the order A, B, A.
* `new` changes the voices of the final two turns. Some speakers can recur. The reference column gives the order for each mixture.

[Five repetition probes](repeated.csv) play the same material twice with 900 ms of silence in between. These contain the same source voices and measure stability over later turns.

For each input turn the scorer uses the speaker label of the caption with greatest positive time overlap. It assigns digit zero to the first speaker encountered and consecutive digits to new ones. A dash means unknown. The exact-pattern check requires every turn to match. Missed returns count pairs of turns from the same person that receive different labels. False joins count pairs from different people that receive the same label. Overlapping fragments inside a turn can be missed by this measure. Use a frame-level reference for diarization error rate.

## Replay

Run `python3 review/recognition/voices/test_voices.py` from the repository root for the five offline checks. These verify the published counts and scoring logic without downloading any recordings.

For a full replay, run from the repository root with the pinned dependencies. Set `OLDER` to the root of a separate checkout or copy with [baseline.diff](baseline.diff) applied using `patch -p1`. The patch restores only the speaker matcher. Build both command-line tools with identical settings. Set `BEFORE` and `AFTER` to those executable paths and `MODEL` to the Tiny English Q8 model used in the parent checks.

```sh
D=review/recognition/voices
B=zig-out/quality2/replay
mkdir -p "$B/base" "$B/final"
python3 "$D/fixtures.py" human
python3 "$D/fixtures.py" synthetic
SOURCE_DIR="$OLDER/src" RESULTS_DIR="$B/pre" sh "$D/build.sh"
RESULTS_DIR="$B/post" sh "$D/build.sh"
"$B/pre/matches" zig-out/quality2/human.bin 2>"$B/initial.csv"
"$B/post/matches" zig-out/quality2/human.bin 2>"$B/final.csv"
cp zig-out/quality2/*.wav zig-out/quality2/mixtures.json zig-out/quality2/repeated.json "$B/"
for side in base final
do
  exe="$BEFORE"
  if [ "$side" = final ]; then exe="$AFTER"; fi
  "$exe" transcribe -t 4 -m "$MODEL" --diarize --word-timestamps -f verbose_json \
    --output-dir "$B/$side" "$B"/pair*.wav "$B"/long*.wav "$B"/new*.wav "$B"/twice*.wav
done
python3 "$D/score.py" "$B" "$B/tables"
for table in replies.json mixtures.csv repeated.csv
do
  cmp "$D/$table" "$B/tables/$table" || exit 1
done
```

