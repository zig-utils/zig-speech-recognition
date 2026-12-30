# Reproduce Round 11

**Follow-up** · [Completion results, remaining errors and rerun instructions](completion/README.md). The original measurements below predate the follow-up.

[Review](../../docs/round11.md) · [Searchable report](index.html) · [CSV](findings.csv) · [Voice reruns and build notes](../round10/completion/README.md)

Run from the project root. The captures use macOS arm64, Zig 0.17.1, Bun 1.4.4 and local dependencies. The library probe imports the pinned packages in `zig-pkg`. Its options describe the CPU build. The Python CLI probe uses temporary WAV files and the Round 9 synthetic fixture. The Bun probe uses the built-in synthetic model. No remote service or model download is needed for these three probes.

```sh
set -eu
R=review/round11
export RESULTS_DIR="$PWD/zig-out/r11/recheck"
export ASR="$PWD/zig-out/bin/asr"
mkdir -p "$RESULTS_DIR" zig-out/r9
zig build -Dstrip=true -j1
zig build lib -Dstrip=true -j1
if [ ! -f zig-out/r9/synthetic.bin ]; then bun review/round9/fixture.ts; fi
sh "$R/probes.sh"
python3 "$R/interfaces.py" > "$RESULTS_DIR/interfaces.jsonl"
bun "$R/bindings.ts" > "$RESULTS_DIR/bindings.jsonl"
diff -u "$R/probe.txt" "$RESULTS_DIR/probe.txt" || test "$?" = 1
python3 "$R/index.py"
```

The index reads the saved artifacts, verifies consecutive ranks, unique titles, source lines and probe ranges, then writes an offline HTML report. Search by words or exact rank such as `#24`. Links to a finding use `#r24`. The area, priority and evidence filters can be combined. The generated page embeds the captured excerpts so it works from a local file. The [voice guide](../round10/completion/README.md) describes model prerequisites, the split LLVM build used under memory pressure and which speech captures preceded final tuning.

## Log conventions

* [Scoring inputs](score.tsv) supply language, reference and hypothesis. Lines 1–141 of [probe.txt](probe.txt) append two zero-edit flags and the reference word and character counts under the second setting. The first flag uses defaults. The second enables contextual handling, joining initials and ignoring sound tags together. A true flag can be a false match. A false flag can be desirable when a distinction matters.
* [Mask inputs](mask.tsv) supply a category and a fictional example. Lines 142–239 append the targeted-category and all-default-category outputs. Both enable spoken digits and verification codes. These are whole-text experiments. Segmented delivery needs separate checks.
* Lines 240–252 give the output format and a JSON-quoted rendering of the same constructed transcript. It includes a grouped marker, a blank continuation, close timestamps, two speakers and a cue crossing 100 hours. The fixture intentionally gives the aggregate text and segment text different content to expose which each format uses.
* [CLI observations](interfaces.jsonl) give the command and a selected help line, or the command, exit code, trimmed output character count and shortened stdout and stderr. Model and temporary paths are replaced. Elapsed times and output lengths can vary.
* [Binding observations](bindings.jsonl) give an operation and either a value or an exception with its code and message. Some lines give the remaining buffer length. Deliberately untyped calls test runtime diagnostics.
* A Probe row cites captured behavior. A Source row proposes a check based on the implementation. A suggested test may go beyond the current fixture. The review does not count each probe line as a finding.

Run `python3 review/round10/completion/check.py` to validate the voice comparisons without loading models. The two original sweeps and the final targeted reruns have separate files. Use the targeted captures for current command and speaker results.

## Check the implementation

[Implementation notes](../../docs/round11-implementation.md) · [Source and verification for every rank](implementation.csv) · [Build and test results](after/verification.txt)

To check the saved results without decoding audio, run the following from the project root with Python assertions enabled.

```sh
R=review/round11
python3 "$R/summarize.py"
python3 "$R/check-after.py"
python3 "$R/index.py"
```

The checker validates references for every rank, compares scoring and masking results, and checks selected behavioral invariants. The Zig, C, Bun and integration suites exercise the implementations. The recorded counts describe these fixtures. The chart includes false alarms and missed errors.

```sh
set -eu
zig build test -j1 -Dstrip=true --summary all
zig build lib -j1 -Dstrip=true
zig build -j1 -Dstrip=true
bun test ./ts
bun tests/integration.ts
bun scripts/check-pin.ts --compiler
bun scripts/formats.ts --check
python3 tests/distribution.py
```

## Regenerate the captures

Use a disposable working copy for the following commands. They replace the files in `after/` and leave the original review logs in place. Use matching optimized CLI and native library builds for the model sweeps. A debug build may exceed the per-recording time limits. Set `ASR_BEFORE` to the equivalent pre-change executable for the alternating training comparison. Without it, keep the saved optimizer comparison and skip that command.

The speech runs require the assets in the [voice guide](../round10/completion/README.md), including `review/ms/ref.pcm`, the Moonshine files under `review/ms`, the cached English tiny Q8 model, ffmpeg, and the macOS voices Samantha, Karen, Daniel, Aman and Moira. Remove only previously generated clips from `zig-out/r11/audio` when changing voices or speech synthesis versions. The fixture generator reuses existing audio. The pace sweep uses fresh synthesis. Keep the initial polarity.jsonl as the comparison and write the second sweep to polarity-repeat.jsonl. The checker distinguishes identical audio from a changed synthesis using the stored PCM hashes.

```sh
set -eu
R=review/round11
D=review/round10
A="$D/completion"
out="$R/after"
export RESULTS_DIR="$PWD/$out"
export ASR="$PWD/zig-out/bin/asr"
mkdir -p "$out" zig-out/r9
if [ ! -f zig-out/r9/synthetic.bin ]; then bun review/round9/fixture.ts; fi
sh "$R/probes.sh"
python3 "$R/interfaces.py" > "$out/interfaces.jsonl"
bun "$R/bindings.ts" > "$out/bindings.jsonl"
python3 "$D/contention.py" > "$out/contention.jsonl"
python3 "$R/load.py" > "$out/load.jsonl"
python3 "$A/fixtures.py"
python3 "$R/voice.py" timing controls heldout padding pairs > "$out/voice.jsonl"
python3 "$R/voice.py" extra screen > "$out/screen.jsonl"
python3 "$R/polarity.py" > "$out/polarity-repeat.jsonl"
python3 "$R/clauses.py" > "$out/clauses.jsonl"
python3 "$A/replay.py" moon edges live lists return suffix > "$out/replay-final.jsonl"
python3 "$D/beat-grid.py" > "$out/beats-final.jsonl"
bun "$R/parity.ts" "$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin" > "$out/parity.jsonl"
python3 "$D/train.py" > "$out/train.txt"
if [ -n "${ASR_BEFORE:-}" ]; then python3 "$R/optimizer.py" > "$out/optimizer.jsonl"; fi
python3 "$R/summarize.py"
python3 "$R/check-after.py"
python3 "$R/index.py"
```
