# Reproduce the Round 13 review

[Implementation report](../../docs/round13-implementation.md) · [Ranked outcomes](implementation.csv) · [Checked results](after/results.json)

The root captures preserve the original observations. The updated checks use
`after/` and `expected-masks.tsv`. Run `python3 review/round13/check.py` to
verify both sets, regenerate the ranked CSV files and rebuild the offline page.
Run `python3 review/round13/browser.py` to check the page in local Chromium.

[Overview](../../docs/round13.md) · [Search the findings](index.html) · [CSV](findings.csv) · [Results](results.json)

From the repository root, run `python3 review/round13/check.py`. This uses only the Python standard library and the recorded outputs. It rebuilds the CSV, HTML and summary and checks ranks, source locations, evidence lines, prior hashes, warning counts, speaker patterns, beam limits, transcript changes and relative links. Open `index.html` locally to filter by priority, area, evidence or a rank such as `#89`. No external scripts or network access are needed. Run `python3 review/round13/browser.py` with `CHROME` pointing to a local Chromium executable to check the filters, links, expansion controls and narrow and wide layouts.

[Interface notes](interfaces.psv) and [system notes](systems.psv) give the priority, area, log, source, title, observation and proposed check. [Mask notes](masking.psv) use one-based input positions in [mask.tsv](mask.tsv) and line numbers in the redactor. [Scoring notes](scoring.psv) use positions in [score.tsv](score.tsv). These files separate the review judgments from observed results. Editing a capture can invalidate those judgments. Store new runs elsewhere first.

## Collect fresh outputs

The recorded environment was macOS arm64 with the pinned Zig 0.17.1 toolchain, Bun, Python, cached Zig dependencies and the synthetic binding model. The commands below use the regular build path. They leave recorded evidence untouched.

```sh
set -eu
D=review/round13
export RESULTS_DIR="$PWD/zig-out/r13/recheck"
export ASR="$PWD/zig-out/bin/asr"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$RESULTS_DIR" zig-out/r9
zig build -Doptimize=fast -Dstrip=true -j1
zig build lib -Doptimize=fast -Dstrip=true -j1
if [ ! -f zig-out/r9/synthetic.bin ]; then bun review/round9/fixture.ts; fi
sh "$D/probes.sh"
bun "$D/client.ts" > "$RESULTS_DIR/client.jsonl"
python3 "$D/cli.py" > "$RESULTS_DIR/cli.jsonl"
python3 "$D/verify_fresh.py" "$RESULTS_DIR"
```

The [fresh comparison](verify_fresh.py) requires the 16 window counters added after this review to be zero on the synthetic silence and export fixtures. It compares the original recognition fields, command statuses and output text. It allows elapsed times and real-time factors to vary on live CLI runs. The signal, policy and binding captures must still match byte for byte.

* [Probe lines 1–268](probe.txt) contain language, reference, hypothesis, the ordinary and contextual zero-edit flags, and contextual reference word and character counts. Contextual mode joins initials and ignores sound tags. Case-sensitive and spoken-form proposals depend on the application.
* Lines 269–448 show the category, synthetic input, category-only output and combined output. Both paths enable verification codes, partial card and SSN matching, quantity preservation and spoken digits directly on the Zig redactor. This deliberately bypasses frontend checks for redundant modifiers. The set includes negative controls. Unchanged output alone does not establish a miss.
* Lines 449–461 exercise all 13 output formats with a custom transcript that deliberately separates aggregate text from segments. Its 100-hour timestamp, blank continuation, mixed speakers and short cues challenge rendering.
* [Signal results](signals.txt) cover onset dips, resampling and two copy workloads. The final column is a simulation with a 96,000-sample buffer. The preceding column is the measured count. A zero count on low-level speech is a sensitivity observation.
* [Client results](client.jsonl) contain the operation, outcome, result or error and applicable buffer size. Rows 41–44 use unusual option containers, identified in [the source](client.ts). JSON serialization loses inherited and non-enumerable keys and turns NaN into null. [CLI cases](cli.jsonl) contain arguments, status, stdout and stderr in a disposable directory. Timing values can vary. The WAV stream inputs deliberately test validation order and do not measure raw PCM success.

## Repeat speech checks

Follow the [earlier fixture instructions](../round11/completion/README.md) for the cached tiny English Q8 and Moonshine models, local capture directories, macOS voices, FFmpeg and prior turn clips. [Replay](replay.py) verifies audio hashes before inference. It stops if synthesis changes. Confirm the location of `zig-out/r11/audio/Dno.pcm` before running the boundary set. Only compare scores when the PCM matches. The streaming runs also require the original Senum, Syes, Dno, Kstop, Sgo, Scount4 and Drequest PCM fixtures in that directory.

```sh
python3 "$D/replay.py" silence partition all > "$RESULTS_DIR/speech.jsonl"
python3 review/round12/experiments.py stream > "$RESULTS_DIR/streams.jsonl"
python3 "$D/beats.py" > "$RESULTS_DIR/beats.jsonl"
python3 "$D/followup.py" > "$RESULTS_DIR/controls.jsonl"
python3 "$D/contracts.py" > "$RESULTS_DIR/contracts.json"
python3 review/round10/completion/replay.py moon edges live lists return suffix > "$RESULTS_DIR/reference.jsonl"
```

[Speech output](speech.jsonl) starts with silence, then 12 separate turn-boundary cases, then the 260 original trials in the order of the [prior speech run](../round12/after/speech.jsonl). The row field maps to the earlier trial with its flags, rate, padding and engine. Token comparison lowercases English words, removes apostrophes and ignores punctuation. The 79 Moonshine rows were replayed after the final warning change. The unchanged Whisper path retained its earlier measurements. [Stream checks](streams.jsonl) include 21 live trials and six offline mixtures of two turns. Live trials compare each newly confirmed prefix with expected words and the first confirmation time with the previous trial. Mixture scoring allows spoken numbers and their digits to match. Reference comparisons use the earlier scoring convention after asserting identical text. The reference and beat controls were run before the connected-peak warning. They check speech and explicit caps, not the final warning distribution.

## Build checks

```sh
zig build test -Dstrip=true -j1 --summary all
zig build test-unit -Dtest-suite=library -Dstrip=true -j1 -Daccelerate=true -Dmetal=true \
  -Dtest-filter='Apple backend parity' -Dtest-filter='a reused matrix address' \
  -Dtest-filter='Accelerate packing' --summary all
bun test ./ts tests/contention.test.ts
bun tests/integration.ts
python3 tests/distribution.py
bun scripts/check-pin.ts --compiler
bun scripts/formats.ts --check
zig fmt --check build.zig build.zig.zon src bench tools review/round13/*.zig
git diff --check
```

Run the Apple step on a compatible Mac. Host limits interrupted ordinary optimized compilation. The local fast CLI and shared library used single-job Zig bitcode generation, LLVM 21-compatible attributes and ten partitions compiled serially. This is a local verification workaround. An ordinary optimized build on a less constrained host and cross-platform execution remain separate checks.

## FreeBSD guest verification

The [release job](../../.github/workflows/release.yml) runs the shared-library test against the staged package. A local repeat uses the [FreeBSD 14.4 amd64 boot-only ISO](https://download.freebsd.org/releases/amd64/amd64/ISO-IMAGES/14.4/FreeBSD-14.4-RELEASE-amd64-bootonly.iso.xz) and checks the compressed image digest before boot. The [guest harness](freebsd.py) needs QEMU, Python 3.11 or newer, and bsdtar. It replaces the startup script in a disposable copy and supplies only the CLI, shared library, test binary and fixtures on a read-only disk. The guest has no network.

```sh
prefix=zig-out/round13-freebsd
zig build -Dtarget=x86_64-freebsd -Dstrip=true -j1 -p "$prefix"
zig build lib -Dtarget=x86_64-freebsd -Dstrip=true -j1 -p "$prefix"
zig cc -target x86_64-freebsd -std=c99 -Iinclude tests/c/smoke.c \
    -L"$prefix/lib" -lzig-speech-recognition -lm -o "$prefix/smoke"
python3 review/round13/freebsd.py FreeBSD-14.4-RELEASE-amd64-bootonly.iso.xz "$prefix"
```

The [recorded run](after/freebsd.txt) expects zero recognized words and a 0.5 second duration. The executable and library here use the debug configuration. The release job checks its own optimized artifacts.
