# Reproducing Round 8

[Review](../../docs/round8.md) · [Searchable results](index.html) · [CSV](findings.csv) · [Verification](verification.txt)

Run from the repository root on macOS arm64. The capture used asr 0.1.28, CPU dot product kernels without Accelerate or Metal, Zig 0.17.1, Bun 1.4.4 and Python 3.15.3. Use the project’s pinned Zig packages in `zig-pkg`. The synthetic model exercises API behavior with a tiny vocabulary. Its unmapped prompt and hotword examples do not predict failure on ordinary English models.

## Build and prepare

The commands use the usual local build paths. The probes write fresh results under `zig-out/r8/results` to keep the captured evidence intact. The two Zig probe scripts contain the pinned package paths and fallback options. Update those paths if testing a future dependency revision.

```sh
D=review/round8
F=zig-out/r8
export ASR="$PWD/zig-out/bin/asr"
export PYTHONDONTWRITEBYTECODE=1
export RESULTS_DIR="$PWD/$F/results"
mkdir -p "$RESULTS_DIR"
zig build -Doptimize=ReleaseFast -Dstrip=true -j1
zig build lib -Dstrip=true -j1
bun "$D/fixture.ts"
```

## Local contract tests

```sh
sh "$D/text.sh"
sh "$D/captions.sh"
python3 "$D/cli.py" > "$RESULTS_DIR/cli.jsonl"
python3 "$D/media.py" > "$RESULTS_DIR/media.jsonl"
python3 "$D/service.py" > "$RESULTS_DIR/http.jsonl"
bun "$D/ffi.ts" > "$RESULTS_DIR/ffi.txt"
cc -Iinclude "$D/abi.c" -Lzig-out/lib -lzig-speech-recognition -Wl,-rpath,"$PWD/zig-out/lib" -o "$F/abi"
"$F/abi" > "$RESULTS_DIR/abi.txt"
python3 "$D/contention.py" > "$RESULTS_DIR/contention.jsonl"
python3 "$D/corpus.py" > "$RESULTS_DIR/corpus.txt"
CHECK_NPM=false python3 "$D/package.py" > "$RESULTS_DIR/package.txt"
```

| File | Reading the evidence |
| --- | --- |
| [Text](text.txt) · [inputs](cases.tsv) | Lines 1–60 cover masking and 61–68 split publishing. A vertical bar separates the early and final publications. For 69–170, the Boolean indicates zero primary edits with contextual scoring, joined initials and ignored sound tags. The trailing English strings are separate default-normalization diagnostics. |
| [Captions](captions.jsonl) | Seventeen constructed alignments each yield SRT, VTT, ASS and HTML. The cue limit is one word with width 18 where applicable. ASS uses defaults. HTML and ASS rows contain excerpts. |
| [CLI](cli.jsonl) | Case, exit status, stdout and stderr excerpts, plus one output-existence check. The inputs, reports and cache are disposable. |
| [Media](media.jsonl) | Generated WAV variants. Each line lists the case, then file and stdin results with return code and duration in seconds or a diagnostic. This exercises the default tolerant CLI reader. |
| [HTTP](http.jsonl) | Loopback only. Each POST records query, media type, endpoint, status, annotation warning, exposed headers, return type and an excerpt. SSE adds event count and first and last key sets. Lines 60–80 test metrics negotiation, including the Vary header. |
| [Bun](ffi.txt) | Initial rows show options, local preflight, local PCM, worker preflight, worker PCM and remaining caller bytes. The last 19 rows compare formatted silence. “string:0” would indicate a successful empty string. |
| [C](abi.txt) | Storage mode, format, requested words per cue, status, pointer presence and byte count. Modes 0, 1 and 2 retain both, JSON only and native fields only. |
| [Corpus](corpus.txt) | The real comparison script runs with a deterministic temporary recognizer. Each row lists case, exit code, failures, regressions, control failures and control regressions. Controls are advisory. The final six cases change one field during the second trial. |
| [Contention](contention.jsonl) | Each scenario runs the real benchmark with a temporary loopback server. Rows contain scenario, exit code, profile count, requests seen including warmup and one sample profile. Bad stream uses the streaming profile. The other cases show the first nonstreaming profile. |
| [Package](package.txt) | Temporary archives and simulated registry responses only. Even “Verified” lines come from the local stand-in. No downloads or publishing are performed by the probe. |

## Model-backed tests

Use the existing cached Tiny English Q8 model, local Moonshine model and configuration in `review/ms`, and `review/ms/ref.pcm`. Speech synthesis uses macOS say with Samantha, Daniel and Karen at 175 words per minute, then ffmpeg at 16 kHz mono. The generator reuses the [Round 4 helpers](../round4/voices.py). Audio generation uses temporary storage. No model weights or new recordings are bundled here.

```sh
M="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
python3 "$D/train.py" > "$RESULTS_DIR/train.txt"
python3 "$D/levels.py" > "$RESULTS_DIR/levels.jsonl"
python3 "$D/audio.py" > "$RESULTS_DIR/audio.jsonl"
mkdir -p "$F/fast/ts" "$F/fast/tests"
cp ts/*.ts "$F/fast/ts/"
cp tests/speech-controls.ts "$F/fast/tests/"
zig build lib -Doptimize=ReleaseFast -Dstrip=true -j1 -p "$F/fast/zig-out"
bun "$D/builds.ts" "$M" > "$RESULTS_DIR/builds.jsonl"
ASR_EXTENDED_CONTROLS=1 bun "$F/fast/tests/speech-controls.ts" "$M" > "$RESULTS_DIR/controls.jsonl"
```

- [Training](train.txt) uses temporary WAVs, manifests, adapters and checkpoints. Cases 19 and 20 add 100 ms of trailing or leading zeros to the training recording for validation.
- [Levels](levels.jsonl) starts with 30 detection cases. Later rows compare clicks and beeps against silent padding at four speech levels. The language probability of a single-language model is not evidence of speech by itself. Read the detection reason.
- [Speech](audio.jsonl) lists the case, backend, extra flags, seconds, transcript and segment or live cursor data. The first 32 rows use eight gaps, each with offline word timings, automatic diarization, fixed one-speaker decoding and live PCM. The live path differs in more than one setting. These are paired outcomes, not proof of which stage caused the difference.
- [Build comparison](builds.jsonl) uses one generated sample array per case. Each row gives the name, sample count, debug transcript and two fast transcripts. The models load the same weights from disk. Each call receives an independent copy of the same PCM at 16 kHz with four threads and word timings.
- [Extended controls](controls.jsonl) use the repository’s existing real-model checks. Rows with an ok field are assertions. Count and onset diagnostics are separate. Voice revisions, model builds and scheduling can affect results.

## Check and rebuild the report

```sh
zig build test -Dstrip=true -j1 --cache-dir "$F/test-cache" --summary all
bun test ./ts/index.test.ts
bun tests/integration.ts
python3 tests/distribution.py
bun scripts/check-pin.ts --compiler
bun scripts/formats.ts --check
zig fmt --check build.zig build.zig.zon src bench tools
git diff --check
python3 "$D/index.py"
```

The extended run above returned exit code 1 with three failed assertions. The remaining standard checks run independently.

The generator reads the ranked CSV and captured logs, checks references and embeds the cited observations in the standalone index. Ranks and line references belong to this review snapshot. The linked source files are relative to the working tree. Use the CSV to retain the original line numbers after edits.
