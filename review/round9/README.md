# Reproduce Round 9

[Review](../../docs/round9.md) · [Searchable findings](index.html) · [Ranked CSV](findings.csv) · [Standard checks](verification.txt)

Use the project root, the pinned Zig 0.17.1 installation and the existing Pantry packages under `zig-pkg`. The snapshot used macOS arm64, Bun 1.4.4 and Python 3.15. All captured data is local. The following commands place new results under `zig-out` so they do not replace the evidence linked from the CSV.

## Build and run

```sh
set -eu
D=review/round9
F=zig-out/r9
export RESULTS_DIR="$PWD/$F/results"
export ASR="$PWD/zig-out/bin/asr" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$RESULTS_DIR"
zig build test -Dstrip=true -j1 --summary all
zig build lib -Dstrip=true -Doptimize=fast -j1
zig build -Dstrip=true -Doptimize=fast -j1
bun test ./ts
bun tests/integration.ts
python3 tests/distribution.py
bun scripts/check-pin.ts --compiler
bun scripts/formats.ts --check
zig fmt --check build.zig build.zig.zon src bench tools
git diff --check
bun "$D/fixture.ts"
for name in text split trail segments captions; do sh "$D/$name.sh"; done
bun "$D/ffi.ts" > "$RESULTS_DIR/ffi.jsonl"
for name in cli media contention; do python3 "$D/$name.py" > "$RESULTS_DIR/$name.jsonl"; done
python3 "$D/service.py" > "$RESULTS_DIR/http.jsonl"
python3 "$D/corpus.py" > "$RESULTS_DIR/corpus.txt"
CHECK_NPM=false python3 "$D/package.py" > "$RESULTS_DIR/package.txt"
```

The five Zig probe scripts share the pinned module paths and a fallback CPU options module. The synthetic model is saved only under `zig-out/r9`. The HTTP checks use loopback with an ephemeral port. The mock registry never makes network requests. The CLI probe also needs the existing Moonshine fixture for its last eight rows.

## Local speech and native checks

Use cached Tiny English Q8 weights and the existing Moonshine model, tokenizer and reference PCM in `review/ms`. Speech controls require macOS `say` with Samantha, Karen and Daniel, plus ffmpeg to convert generated audio to mono 16 kHz signed PCM. They reuse [the speech helpers](../round4/voices.py) at 175 words per minute. Differences in voice revisions, kernels, models and scheduling can change outputs. No weights or generated voice files are distributed with this review.

```sh
M="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
cc -std=c99 -Wall -Iinclude "$D/abi.c" -Lzig-out/lib -lzig-speech-recognition \
  -Wl,-rpath,"$PWD/zig-out/lib" -o "$F/abi"
"$F/abi" "$M" > "$RESULTS_DIR/abi.txt"
python3 "$D/train.py" > "$RESULTS_DIR/train.txt"
for name in audio recovery live; do python3 "$D/$name.py" > "$RESULTS_DIR/$name.jsonl"; done
```

## Reading the captures

The CSV cites 1-based physical lines. Source locations are inspection points, not a claim that a single line caused an observation. A failed negative control is meaningful only with its stated expectation. Some examples are proposals to expand a documented subset. The optional scoring and stress cases are not current correctness guarantees.

| Results | Interpretation |
| --- | --- |
| [Text](text.txt) · [input](cases.tsv) | Lines 1–99 apply all default redaction categories. Later lines give language, reference, hypothesis and primary zero-edit status with contextual scoring, joined initials and sound filtering. The two trailing strings are separate default English normalization diagnostics. |
| [Incremental](split.txt) | The same 99 masking cases using one Unicode scalar per push and a final flush. The last column joins nonempty deliveries with spaces. CJK spacing can differ because of that test join. |
| [Continued speech](trail.txt) | Category, candidate, one-shot result, number of unequal schedules over widths tested, first differing width and first differing result. Every width from one to the sentence length is tried. A difference can be only spacing. Compare the visible example before classifying it. |
| [Segment delivery](segments.txt) | Same candidates, supplied as one word per segment with the final word marked final. Each affected segment may receive its own placeholder. Visible original letters or digits are the concern. |
| [Audio](audio.jsonl) · [recovery](recovery.jsonl) | Case, backend, extra flags, duration, text, then segment bounds and labels or live cursor and event count. On failure, status and diagnostic replace text and timing. The paired search cases keep input PCM fixed within each group. |
| [Live](live.jsonl) | Input group, step, extra settings, exit code, joined confirmations, nonempty confirmed updates with audio cursors, then stderr. Pairs use 800 ms gaps, opening uses 100 ms gaps and real double ends in two intended Stops. |
| [Captions](captions.jsonl) | 38 constructed alignments rendered in SRT, VTT, ASS and HTML. The cue limit is one word with width 18 where supported. ASS uses defaults. HTML and ASS show excerpts. |
| [Bun](ffi.jsonl) | Lines 1–22 compare local and worker stream creation. Lines 23–46 compare local PCM preflight, worker preflight, worker transfer and remaining bytes. Subsequent rows compare raw PCM, pushes, flushes and format changes. |
| [C](abi.txt) | First 15 lines show preflight status and last error. Rendering cases use real PCM with and without word timings. Variants 0, 1 and 2 use widths 0, 42 and 90. Variant 3 uses width 42 and one word per cue. Vertical bars replace newlines in excerpts. |
| [Training](train.txt) | Local, temporary manifests and adapters. The padded row adds 50 ms of zeros. Held-out duplicate and conflict cases use the first 40,000 bytes of the reference PCM. The validation matrix explicitly allows overlap to inspect the reporting behavior. |
| [CLI](cli.jsonl) | Arguments or manifest content, exit code, stdout excerpt and stderr excerpt. Input and output files are disposable. |
| [Media](media.jsonl) | WAV variant followed by default file, default pipe, strict file and strict pipe results. Numbers are reported durations in seconds. |
| [HTTP](http.jsonl) | Rows 1–82 record query, media type, endpoint, HTTP status, warning, exposed headers, response type and body excerpt. SSE adds event count and key sets. Rows 71–82 repeat empty, one-byte and three-byte bodies. Later rows contain metrics and route checks. |
| [Corpus](corpus.txt) | The real corpus script evaluates controlled recognizer and scoring responses. Rows show the scenario, exit code, failures, regressions and advisory controls. The second line lists schema keys. The inputs intentionally isolate individual checks. |
| [Contention](contention.jsonl) | The real benchmark uses a mock loopback server. Each row shows scenario, process status, profile count, calls including warmup and a sample serial or streaming profile. Throughput values are incidental. |
| [Distribution](package.txt) | Read-back script with temporary matching archives and mock registry metadata. The last number before any diagnostic counts metadata reads. Other release gates are outside this simulation. |

## Rebuild the index

Run `python3 review/round9/index.py` from the project root to rebuild the standalone HTML from the CSV and the original captures. The script checks rank order, title uniqueness, source line bounds and evidence line ranges. The index supports priority, area and evidence filters, rank links such as [#6](index.html#r6) and search across the embedded examples.
