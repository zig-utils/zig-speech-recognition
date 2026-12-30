# Round 11 follow-up

[Original 205 items](../implementation.csv) · [Matched results](results.json) · [Next review](../../round12/index.html)

The follow-up covers the remaining command, timing, attribution and model work from the [first implementation](../../../docs/round11-implementation.md). Both builds used the same model weights. The [before](before.jsonl) and [after](after.jsonl) rows match on the audio digest, sample count, voice, engine, flags, prompt, speed and padding. A row is a configuration, so repeated audio with different options counts more than once.

## Matched speech replays

Matches ignore case, punctuation and apostrophes. A warning means at least one low-confidence window anywhere in the recording. Warning columns describe the final build only.

| Test | Earlier matches | Final matches | Errors warned | Matches warned |
| --- | ---: | ---: | ---: | ---: |
| Short commands | 68/94 | 74/94 | 20/20 | 55/74 |
| Writing and navigation prompts | 5/10 | 8/10 | 1/2 | 3/8 |
| Stop, Stock, Go and Wait with a closing request | 17/20 | 17/20 | 2/3 | 11/17 |
| Moonshine repeated Wait and Wait for me | 1/6 | 4/6 | 2/2 | 4/4 |
| Moonshine Do and Don’t at three speeds with and without padding | 39/60 | 39/60 | 15/21 | 11/39 |
| Additional vocabulary across five voices | 42/70 | 42/70 | 17/28 | 31/42 |

No previously matching row became incorrect. The six recovered short-command rows include repeated configurations of three clips. Nine additional-vocabulary clips still returned no text. Karen’s prompted Right became Ride without a warning. Daniel still produced Ways or Wakes on both clause lengths. The scores measure model output and need calibration before use as probabilities. These synthetic voices do not establish performance on human recordings.

## Changes and controls

* **Short commands and hints** (25, 27, 143–146, 154–155, 202). Recover a leading fricative only with sustained following voice on a short input. Keep the initial prompt through an expanded retry, retain disagreement and exclude the end token from the hint confidence calculation. The new duration threshold changes smoothly. The [beat grid](beats.jsonl) matched 16/18 phrases. Both explicit greedy misses generated warnings and every explicit beam limit held.
* **Repeated speech and captions** (147–152, 203–204). Refine word timing only on a matching sequence of separated activity regions. Keep approximate timing visible, allow later words to align past an unmatched caption and guard timestamp arithmetic. In the [regression capture](regression.jsonl) all 18 repetition controls and nine stream step or fragment configurations matched. The three six-number lists improved from median boundary differences of 145, 175 and 230 ms to zero. The largest differences were 0, 0 and 10 ms against a 10 ms audio activity proxy. Human word boundaries were unavailable.
* **Attribution** (156–160, 205). Combine pitch evidence with independent spectral differences. Preserve a reliable numeric prefix while retrying speech after a switch. On the same [earlier recordings](../after/voice.jsonl), correct speaker order rose from 26 to 27 of 27 and correct spoken words from 21 to 27. The final set has zero speaker-attributed edits and switches within 10 ms of the splice. All five returning-speaker patterns matched in the [reference sweep](reference.jsonl). Spoken words matched in 40 of 42 trials. Daniel’s repeated Stop became Stock in both search configurations.
* **Moonshine** (24, 26, 148, 151). Reuse a verified repeated prefix only with a fresh closing clause. Keep token-weighted scores across joined windows, exclude the end token, withhold unsupported trimmed scores and count unresolved loop warnings in CLI output. All nine reference polarity clips matched. The speed grid above shows the limits of that result.
* **Bindings** (153). All 36 [word-count checks](parity.jsonl) passed across six clips and six input or decoder configurations. This compares counts. It does not certify transcript or timestamp identity.

## Verification and reproduction

Run `python3 review/round11/completion/check.py` from the repository root to verify the captures and regenerate the results. This needs no models. The original evidence remains in `../after`.

The standard `zig build test -j1 -Dstrip=true --summary all` succeeded on macOS arm64 with Zig 0.17.1. It passed 204 tests and skipped three optional Apple backend cases. The C smoke program also passed against the dynamic library. Bun passed 19 tests with 250 expectations, followed by CLI and HTTP integration. Distribution, compiler pin, format catalog, Zig formatting and Git whitespace checks passed.

Standalone CLI and dynamic-library builds repeatedly received SIGKILL, including after disk space was recovered. Local inference, integration and dynamic-library checks used optimized builds from the final sources via the [split LLVM procedure](../../round10/completion/verification.txt). The local compiler emitted LLVM bitcode. The conversion removed the unsupported `nocreateundeforpoison` attribute, split the module into ten pieces and compiled them with `zig cc -O2` before linking. Standard standalone builds and optional Apple acceleration remain unverified. Concurrent jobs affected elapsed times. No throughput improvement is inferred.

For new runs use the [Round 11 prerequisites](../README.md), the Tiny English Q8 model, local Moonshine weights, ffmpeg and macOS voices Samantha, Daniel, Karen, Moira and Aman. Set `BEFORE_ASR` to the earlier executable and `ASR` to the current executable, both absolute paths. Build the matching current dynamic library. Use one PCM cache for both runs. Fresh synthesis may differ across systems.

```sh
set -eu
out=zig-out/completion-replay
mkdir -p "$out"
export ASR_FIXTURES="$out/audio"
export ASR
python3 review/round10/completion/fixtures.py
ASR="$BEFORE_ASR" python3 review/round11/completion/replay.py single prompt pairs clauses polarity novel > "$out/before.jsonl"
python3 review/round11/completion/replay.py single prompt pairs clauses polarity novel > "$out/after.jsonl"
python3 review/round11/voice.py pairs timing controls padding > "$out/regression.jsonl"
python3 review/round10/completion/replay.py moon edges live lists return suffix > "$out/reference.jsonl"
python3 review/round10/beat-grid.py > "$out/beats.jsonl"
bun review/round11/parity.ts "${ZSR_CACHE_DIR:-$HOME/.cache/zig-speech-recognition/models}/ggml-tiny.en-q8_0.bin" > "$out/parity.jsonl"
```
