# Reproducing Round 7

Open [the searchable index](index.html) locally, or use [findings.csv](findings.csv). See [the review](../../docs/round7.md) for priorities and limitations. Ranks identify proposals. Probe references use one-based physical lines in the captured files. Source entries describe code paths and propose tests. Relative source links require this directory to stay in the repository.

## Build and isolate

Run from the repository root. These commands target macOS arm64 with the repository's Zig 0.17.1, Bun, Python 3 and the pinned packages available under `zig-pkg`. They use a dedicated build prefix and keep the Bun binding next to its matching library. The model-backed checks also need the local fixtures listed below. No downloads or publication are part of the probes.

```sh
D=review/round7
F=zig-out/round7
export ASR="$PWD/$F/bin/asr"
export PYTHONDONTWRITEBYTECODE=1
zig build -j1 -Dstrip=true -p "$F" --summary all
zig build lib -j1 -Dstrip=true -p "$F" --summary all
zig build test -j1 -Dstrip=true -p "$F" --summary all
mkdir -p "$F/native/ts" "$F/native/tests" "$F/native/zig-out/lib" "$F/results"
cp ts/*.ts "$F/native/ts/"
cp tests/speech-controls.ts "$F/native/tests/"
cp "$F/lib/libzig-speech-recognition.dylib" "$F/native/zig-out/lib/"
test -e "$F/native/src" || ln -s "$PWD/src" "$F/native/src"
cp "$D/fixture.ts" "$F/native/"
(cd "$F/native" && bun test ts)
bun "$F/native/fixture.ts" "$F/synthetic.bin" > "$F/results/ffi.txt"
```

The synthetic model exercises argument handling and transport. Its vocabulary is deliberately tiny. An unmappable prompt here establishes the buffer behavior on failure. It does not imply that ordinary English hotwords fail with Whisper.

## Isolated probes

The text and caption scripts compile small Zig programs with the current dependency pins. Their default destinations are the captured results, so the commands below redirect them into scratch space. The remaining commands use the synthetic model, deterministic stubs or local archives. The service binds to loopback on a dynamic port and stops its own server on exit.

```sh
for name in text captions; do
  RESULTS_DIR="$F/results" sh "$D/$name.sh"
done
python3 "$D/service.py" > "$F/results/http.jsonl"
python3 "$D/media.py" > "$F/results/media.jsonl"
python3 "$D/corpus.py" > "$F/results/corpus.txt"
python3 "$D/package.py" > "$F/results/package.txt"
"$ASR" transcribe --help > "$F/results/help.txt" 2>&1
```

- [Text](text.txt) covers 50 whole masks, five split publications and 125 scoring comparisons. The vertical bar separates early and final output in split cases. For scoring, the Boolean is primary zero edits with initial joining and sound-tag filtering enabled. The trailing English strings are separate default-normalizer diagnostics. Empty trailing columns are intentional.
- [Captions](captions.jsonl) renders 12 constructed alignments across four formats. SRT, VTT and HTML use a one-word limit and width 18. ASS uses defaults. The HTML and ASS rows retain the relevant excerpts.
- [HTTP](http.jsonl) records query, content type, endpoint, status, annotation warning, exposed headers, response type and a body excerpt. SSE rows append event counts and key sets. The last two rows are metrics requests.
- [Media](media.jsonl) compares file and pipe exit codes and durations in seconds or error messages. Rows 4 and 19 differ by trailing metadata and its container size.
- [Corpus](corpus.txt) runs the real comparison script with a temporary recognizer that returns controlled outputs. The last pair changes only the manifest comment, which changes trial order.
- [Packages](package.txt) uses temporary archives and a local stand-in for registry responses. The final line inspects the package manifest.

## Model-backed checks

The CLI tests use the existing Moonshine directory in `review/ms` with its configuration and tokenizer. Audio and training also use `review/ms/ref.pcm` and the cached Tiny English Q8 file below. The speech scripts need ffmpeg and the macOS voices Samantha, Daniel and Karen. Audio generation reuses the Round 4 helpers. No model files are included in this folder.

```sh
M="$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin"
python3 "$D/cli.py" > "$F/results/cli.jsonl"
python3 "$D/train.py" > "$F/results/train.txt"
python3 "$D/audio.py" > "$F/results/audio.jsonl"
bun "$F/native/tests/speech-controls.ts" "$M" > "$F/results/controls.jsonl"
```

[CLI](cli.jsonl) uses disposable inputs. For #1 keep the temporary working directory in the script. The example deliberately attempts to overwrite a generated WAV. [Training](train.txt) runs one example in temporary storage. [Audio](audio.jsonl) reports case name, backend, flags, input seconds and text followed by segment boundaries and speaker IDs, or live cursor and event count. [Controls](controls.jsonl) contains ten verdicts and six word-count diagnostics. Voice synthesis, timing, model revisions and thread scheduling may affect the results.

For standard repository checks use `ASR_BIN="$ASR" bun tests/integration.ts` with a local root binding available, `python3 tests/distribution.py`, `bun scripts/check-pin.ts --compiler`, `bun scripts/formats.ts --check` and `zig fmt --check build.zig build.zig.zon src tools bench`. See [verification.txt](verification.txt) for observed build results and retries.
