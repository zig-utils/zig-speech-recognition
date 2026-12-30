# A weak word in an otherwise confident sentence

[Recognition results](../../../docs/recognition.md#one-uncertain-word) · [Decoder](../../../src/decode/Transcriber.zig) · [Q8 cases](q8.csv) · [Q5 cases](q5.csv)

The [earlier sentence review](../selection/README.md) compares the average log probability of all text tokens with −0.30. A sentence can clear that threshold even when one word has weak support. This study asks whether two wider readings can correct that word without rewriting the rest.

## What changed

* The new check applies to the higher scoring branch only. It uses the existing automatic, deterministic English-only sentence review with no active hints. Both readings must have 6–32 whitespace-separated words without adjacent repetitions. The weakest original word must have a text piece with probability below 0.25. We ignore pieces without ASCII letters or digits when locating the weak word. The token-based word count must match the displayed one.
* A timed three-beam search must improve the mean text log probability by at least 0.015 to change one letter of a 4–16 letter word. It can also join two final fragments with a gain of at least 0.06. The joined word must be longer than either fragment and start with the first fragment followed by at least the first three letters of the second. Both kinds of edit must cover the weakest word. Tokens containing digits must match, including punctuation.
* The original and proposed endings must be within 300 ms of each other and within 800 ms of the end of the window. A second three-beam reading without timestamps must agree on the words and pass the same edit restrictions. Both searches reuse the original encoding. The decoder returns the complete timed reading, which can also change capitalization, punctuation and caption times. Each revision carries a disagreement warning.
* The pilot included broader changes that produced plausible wrong words. For example, Q5 changed “kattles” to “candles” where the reference was “kettles.” Both readings scored one substitution there. The final rule rejects that replacement. This is a development comparison on familiar data. The checkpoints share recordings and many recordings share speakers.

## Measurements

The [runner](phrases.py) checks nine groups of unedited LibriSpeech recordings and five groups of [controls](../tails/README.md). The recordings include 73 development clips and 1,432 from test-clean. The last 120 recordings come from the [caption confidence experiment](../agreement/README.md). We kept them out of the exploratory search. The runner checks the WAV hash, ID, reference word count and order against earlier results. The [offline checks](test_phrases.py) also compare baseline errors and warnings against those tables.

The comparison uses two optimized builds on identical audio. We restored the test-clean recordings from [OpenSLR’s Parquet distribution](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test) after the first replay was interrupted. The WAV hashes matched the original archive for every recording. The commands below use the original archive.

* Each row gives substitutions, deletions and insertions before and after under the [shared scoring rules](../README.md). A rejected transcript counts as deletion of every reference word. The controls include edits of the same source and stay separate from the unedited recordings.
* `before_checks` and `after_checks` count extra lexical searches. `checks` and `confirmed` are separate ending checks. `changed` compares normalized words, `retimed` compares caption intervals, `warnings` counts flagged windows and `disputes` counts captions carrying disagreement bit 2. An unaccepted review must preserve all captured fields except search counts and processing time.
* We check each revision with word timestamps and compare the CLI, native file and native PCM interfaces. [Caller checks](options_check.py) compare explicit settings on the revised clips. Zero hotword boost must agree with ordinary automatic decoding.

## Prompt and tone controls

The [prompted replay](prompt_check.py) uses the same two checkpoints and the same prompt, “A reading.” Each run has 13 short recordings, 32 recordings from the last group, four paired commands and three four-second signals. We include the failure that motivated this check on Q8 and also occurred on Q5. We select the other 12 short recordings and the 32 additional recordings by ascending WAV hash. The paired commands include repeated and contrasting words. All runs request word timestamps.

A recovery must replace an empty reading, reduce word errors, retain word alignment, add one disagreement and a warning, and use two or three searches on the same encoding. The [Q8](prompt-q8.csv) and [Q5](prompt-q5.csv) tables give word errors, extra quality searches, confirmed recoveries and stationary sample counts. In these tables, `changed` compares raw text. The script also compares seven explicit settings on the motivating recording. A changed result under an explicit setting fails that check.

The silence, click and chord controls must all return empty text and no words or segments. The 220, 330 and 440 Hz chord previously produced text with the prompt. All 64,000 samples must now count as stationary with no neural decoding. The script also looks for repeating nonzero blocks in the unfiltered WAV files. The [native speech controls](../../../tests/speech-controls.ts) cover a chord mixed with speech, a live stream and the offline VAD bypass.

The full unprompted comparison ran before the prompted recovery and digital loop check. At that point, `src/decode/Transcriber.zig` had SHA-256 `7b3c2c8197bfb3947e2c6f08c55b53916b6ac4c5155d68e9bb19fe5ae76eeecd`. We subsequently replayed the default audio preprocessing and window detection with the final loop detector on all 1,985 inputs per checkpoint. It rejected none of the 1,990 detected regions per checkpoint. The prompted branch requires prompt tokens. The commands below rerun both comparisons against the combined build.

## Replay

Run at the project root with Zig 0.17.1, Bun, Python 3.11 or later, FFmpeg and the [same macOS voices](../tails/README.md). Prepare the first three groups, archive and both Tiny English checkpoints using the [parent instructions](../README.md). Use two disposable copies of this revision with matching dependencies. Run the commands from the first copy and set `PREVIOUS` to the second. The [combined reverse patch](baseline.diff) restores the earlier baseline directly, including reversal of the later [opening and ending changes](../overlap/README.md). For the newer side of this historical comparison, reverse only those later changes in the first copy. The restored `src/decode/Transcriber.zig` has SHA-256 `3f53e3e807ad6ab141b0ae1f371960876300d9c6a69ad54bfb963a28558827c1`.

```sh
set -eu
D=review/recognition/phrases
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
patch -p1 < "$D/../overlap/baseline.diff"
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
    python3 "$D/phrases.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    python3 "$D/options_check.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    python3 "$D/prompt_check.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    cmp "$D/$cp.csv" "$OUT/$cp.csv"
    ASR_PARITY_PROMPT='A reading.' bun tests/recognition-parity.ts "$ASR_MODEL" "$OUT/short/7176-92135-0008.wav"
    cmp "$D/prompt-$cp.csv" "$OUT/prompt-$cp.csv"
done
ASR_EXTENDED_CONTROLS=1 bun tests/speech-controls.ts "$MODELS/ggml-tiny.en-q8_0.bin"
python3 "$D/test_phrases.py"
```
