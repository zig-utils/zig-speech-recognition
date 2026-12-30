# Quiet speech before a louder sentence

[Q8 results](q8.csv) · [Q5 results](q5.csv) · [Paired replay](turns.py) · [Offline checks](test_turns.py) · [Previous study](../overlap/README.md)

In one example the recording begins with “Poor Alice” and another speaker takes over after a pause. Both checkpoints returned “Or Allen” at 48 dB attenuation and “for hours” at 54 dB. After the change both recognize “Poor Alice” at both levels. On the 48 dB example both lost the only warning while three substitutions and two deletions remained later in the transcript.

## Results

The [shared scoring convention](../README.md#replay) counts insertions, deletions and substitutions across the entire clip. An opening match requires all words of the quiet part in order at the beginning. It distinguishes “6” and “six.” The paired CSVs also record the first word alone, caption timing changes, warnings, sample counts and gain events. `reviewed` marks any change in captured fields except elapsed time.

| Group | Inputs | Q8 word errors | Q5 word errors | Q8 opening matches | Q5 opening matches |
|---|---:|---:|---:|---:|---:|
| First word followed by recorded speech | 48 | 52 → 44 | 74 → 47 | 9 → 13 | 5 → 9 |
| Two recorded speakers | 76 | 250 → 246 | 254 → 250 | 27 → 29 | 27 → 29 |
| Additional commands | 24 | 32 → 32 | 33 → 33 | 12 → 12 | 12 → 12 |

Five clips improved on Q8 and nine on Q5 in the first group. Two improved on each checkpoint in the second. None gained word errors. On Q5 the opening “Oh, Amyl” changed to “Oh, Amo” for “Oh Emil,” leaving the error count unchanged. “Soup” still produced words like “soon.” Even on Q8, 35 of the 48 quiet first words remain incorrect under this scoring convention.

For each checkpoint, 12 clips in the first group and eight in the second used the new gain adjustment. Enabling word timestamps preserved the words, warnings, search counts and caption intervals on the earlier and revised builds. On the revised build, the optimized CLI, native file input and PCM input agreed on all 20 clips per checkpoint, including word times.

The [settings check](options.ts) uses one model instance to decode a quiet “Sit” followed by a sentence. On both checkpoints, automatic decoding recognized “Sit” and used a single gain adjustment. Nine explicit configurations bypassed this adjustment, including a fixed beam of one, a vocabulary hint and a custom speech padding interval. Returning to automatic mode recovered “Sit” again.

The recordings were edited to control the relative levels. They reuse speakers and sentences. Both the first and second groups informed development. The additional commands were generated after the detector was chosen and produced no change in measured outputs. These results do not estimate performance on naturally mixed conversations.

## Audio and decision rules

* The first group reuses the [48 quiet openings](../overlap/README.md#quiet-openings), including their WAV hashes and earlier scores.
* The second uses all 19 one- and two-word references from the earlier unedited groups. Each is trimmed using the [active range](../tails/challenges.py), attenuated by 36, 42, 48 or 54 dB, then followed by a 100 or 200 ms pause and one of four recorded sentences. The sentence also changes across levels, so comparisons across levels are confounded. Only compare the two decoders on the same audio.
* The third places each of six commands spoken by four macOS voices at 46 dB attenuation. A 150 ms pause separates the voice from a recording of “The variability of multiple parts.” The words are Blue, Home, Next, Call, Stop and North.

The [level detector](../../../src/audio/level.zig) checks the first 1.5 seconds for a pause of at least 90 ms and a new attack. The opening needs at least 100 ms of connected sound above 30% of its peak frame RMS. It must have a sample peak between 0.0006 and 0.006. The next second must peak at least 32 times higher and show a strong rise within 150 ms. Both sides require evidence of voicing. Repeated tones are excluded.

The [decoder](../../../src/decode/Transcriber.zig) applies this only at sample zero on its automatic English-only path with the default energy detector and faint-speech support. It skips inputs already leveled as a whole. It retains an existing boundary for any isolated command up to 1.05 seconds without changing the gain. A longer existing cut is eligible only if the new estimate is within 20 ms, and the original cut stays in place. Where there was no cut the decoder can split the opening with 85 ms of pre-roll for the next turn. It scales the opening in reusable storage toward a peak of 0.25 with gain capped at 256. The original samples and the following sentence keep their levels. An adjusted opening counts once in `quiet_regions`.

In development, boosting the first word and disabling turn detection raised word errors to 103 on Q8 and 138 on Q5 in the first group. Applying gain before ordinary turn detection still worsened seven examples on each checkpoint. Repeated bell strikes also passed an early voicing test. The connected-sound requirement excluded those strikes. A separate detector check found zero triggers in 150 constructed non-speech openings including bells, clicks, carriers, tones and hiss. This check concerned the gain decision alone.

## Replay

Run from the project root with two disposable copies of the same revision. Set `PREVIOUS` to the other copy. Use the [same audio archive, model files, voices and tools](../phrases/README.md#replay). The [reverse patch](baseline.diff) restores `src/decode/Transcriber.zig` with SHA-256 `a1baeb4a26b04c4efed5df892a1ff2c6b64841c7810f8a50092056df0d4f730a` and the preceding level detector. Use matching build modes for the CLI and native library.

```sh
set -eu
D=review/recognition/quiet_turns
OUT=$(mktemp -d)
MODELS="$HOME/.cache/zig-speech-recognition/models"
ARCHIVE=zig-out/quality1/test-clean.tar.gz
(
    cd "$PREVIOUS"
    patch -p1 < "$D/baseline.diff"
    zig build install -Doptimize=fast -j1
)
patch -p1 < "$D/../splits/baseline.diff"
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
    python3 "$D/turns.py" "$cp" "$BEFORE" "$AFTER" "$OUT"
    cmp "$D/$cp.csv" "$OUT/turns-$cp.csv"
    bun "$D/options.ts" "$ASR_MODEL" "$OUT/soft/4-3-42.wav"
done
python3 "$D/test_turns.py"
```

