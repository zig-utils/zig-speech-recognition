# Reproduce Round 12

[Results](../../docs/round12-implementation.md) · [Ranked changes](implementation.csv) · [Original overview](../../docs/round12.md) · [Searchable review](index.html) · [Ranked CSV](findings.csv) · [Speech completion runs](../round11/completion/README.md)

Run from the repository root. `python3 review/round12/check.py` checks the saved inputs, evidence, ranks and links, and regenerates the offline HTML. No compiler, model or network access is needed for that check. Each entry expands to show the observation, suggested change, acceptance check, relevant source locations and any captured example. Search by text or an exact rank such as `#84`. Priorities are sorted first, then related work is grouped by area.

## Fresh runs

The capture used macOS arm64, Zig 0.17.1, Bun 1.4.4, Python 3.15 and the pinned Zig packages. The standalone probes use the CPU build, temporary silence WAVs and synthetic models. The [build notes](../round11/completion/README.md) describe the split LLVM builds used locally for the CLI and native library. When those artifacts are already installed, skip the two standalone build commands.

```sh
set -eu
D=review/round12
export ASR="$PWD/zig-out/bin/asr"
export RESULTS_DIR="$PWD/zig-out/r12/recheck"
mkdir -p "$RESULTS_DIR" zig-out/r9
zig build -Dstrip=true -j1
zig build lib -Dstrip=true -j1
if [ ! -f zig-out/r9/synthetic.bin ]; then bun review/round9/fixture.ts; fi
sh "$D/probes.sh"
bun "$D/client.ts" > "$RESULTS_DIR/client.jsonl"
python3 "$D/cli.py" > "$RESULTS_DIR/cli.jsonl"
python3 "$D/diagnostics.py" > "$RESULTS_DIR/diagnostics.jsonl"
for name in probe.txt client.jsonl cli.jsonl diagnostics.jsonl policies.txt signals.txt; do
  diff -u "$D/after/$name" "$RESULTS_DIR/$name"
done
```

The additional CLI diagnostics use FFmpeg to generate a disposable AAC track. The top-level captures are the original baseline. New runs default to `zig-out/r12/recheck`. The `after` directory keeps the implementation captures. CLI timing values may vary. Keep the original inputs and compare text and policy behavior before interpreting performance.

## Speech, controls and costs

The stored [speech comparison](after/results.json) requires no model to verify. For fresh recordings, first follow the [earlier fixture instructions](../round11/completion/README.md). The synthesis cache, local tiny English Q8 model, Moonshine model and macOS voices must match. The two connected lists use [hand labels](boundaries.py) tied to the exact PCM hash. A different synthesis must be labeled separately.

```sh
python3 review/round11/completion/replay.py single prompt pairs clauses polarity novel > "$RESULTS_DIR/speech.jsonl"
python3 review/round11/voice.py pairs timing controls padding > "$RESULTS_DIR/voice.jsonl"
python3 review/round10/completion/replay.py moon edges live lists return suffix > "$RESULTS_DIR/reference.jsonl"
python3 review/round10/beat-grid.py > "$RESULTS_DIR/beats.jsonl"
bun review/round11/parity.ts "$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin" > "$RESULTS_DIR/parity.jsonl"
python3 "$D/experiments.py" activity stream commands moon budget > "$RESULTS_DIR/experiments.jsonl"
python3 "$D/boundaries.py" > "$RESULTS_DIR/boundaries.jsonl"
python3 "$D/recheck.py" > "$RESULTS_DIR/recheck.jsonl"
python3 "$D/experiments.py" repeats > "$RESULTS_DIR/repeats.jsonl"
```

For the warm runs, compile [profile.zig](profile.zig) as a Fast executable using the same speech module and dependencies as the CLI. Supply its path to `python3 review/round12/profile.py path-to-profile 2> "$RESULTS_DIR/profile.txt"`. This uses a single model, a shorter first step followed by the regular cadence and paired full-context retries. The `budget` group of the exploratory runs varies beam limits in separate CLI processes. Only the warm profile switches expansion in isolation.

Each [signal probe](signals.zig) uses the public PCM resampler and the production windowing path. The dip sweep injects flags at known positions to test the joining rule separately. The [narrow policy tests](../../src/decode/redact.zig) complement the broad policies in the capture. To repeat the normalization comparison, concatenate this round’s `score.tsv` and the previous round’s `score.tsv` in order and run [norm.zig](norm.zig) beside the concatenated file with the same module flags as the probes.

## Reading the captures

* [Scoring](score.tsv) supplies 148 language, reference and hypothesis triples. [Probe output](probe.txt) lines 1–148 give the two zero-edit flags followed by contextual reference word and character counts. The second run enables contextual rules, joined initials and ignored sound tags together. The examples cannot isolate the effect of any one switch.
* [Masking](mask.tsv) supplies 115 category and input pairs. Lines 149–263 give the result for that category alone and for the combined category set. The library harness enables spoken digits, verification codes, partial cards, partial SSNs and quantity preservation directly. Some combinations are unavailable through CLI validation. All identifiers are examples. The probe measures whole strings. Incremental publication requires its own checks.
* Lines 264–276 repeat the earlier 13 export controls. They supply comparison context and are excluded from the count of new probe findings.
* The [71 client rows](client.jsonl) record a test description, outcome and either returned data or an error. The [67 CLI rows](cli.jsonl) include arguments, exit code and abbreviated standard output and error. CLI output is limited to 350 and 215 characters respectively. The path placeholder MODEL denotes the generated model.
* The [matched speech runs](../round11/completion/after.jsonl), [speaker and timing controls](../round11/completion/regression.jsonl) and [beat controls](../round11/completion/beats.jsonl) use local synthetic speech and real model weights. The [completion guide](../round11/completion/README.md) lists exact commands and limitations. Elapsed times include concurrent machine load.
* Source findings describe code paths and proposed tests. A source link uses the line number at review time. Local file viewers may open at the top of a file. The report embeds the referenced probe lines for offline inspection.
