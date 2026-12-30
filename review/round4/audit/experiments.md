# Experiments and limitations

[Ranked review](README.md) · [Search findings](index.html) · [CSV](findings.csv)

## Build and verification

This review used the macOS ARM64 checkout at 720091a, Zig 0.17.1 and Bun 1.4.4. The default zig on PATH identified itself as a 0.17.0 development build. Its first test invocation exited 137. The pinned compiler was already installed locally. The fast library build succeeded on retry after a compiler process was killed. A staged Bun test initially lacked the audio fixtures and passed after copying them.

- [Zig tests](tests.log) passed 15/15 build steps using -j1. The four Zig test runs were cached and the C smoke binary ran. [Formatting, pins, Bun and integration](validation.log) passed.
- [CLI build and initial library attempt](native.log) · [Successful library build](lib1.log) · [Binary comparison](digests.log). The isolated CLI matched the pre-existing round4 CLI byte-for-byte. The root zig-out artifacts differed. For that reason the binding evidence uses the isolated library and a copy of the current TypeScript sources. [Staged tests](local.log) passed seven Bun tests, 43 assertions and the CLI and server integration suite.
- Tests here cover this machine, without a fresh cross-platform, safe-mode, accelerated or fuzz run. No network model downloads were needed. The Python and audio generation tools below are review utilities only.

The [browser checks](browser.log) exercised the filters, search, expansion, deep links and layout at two viewport widths. The temporary compiled artifacts and staged fixture directory were removed after verification. The commands below recreate them.

## New observations

| Evidence | Method |
|---|---|
| [Context comparison](compare.log) · [script](compare.py) | Paired 18-clip test, three voices and six prompts from [voices.py](../voices.py). Each voice was generated with macOS say at rate 175 and converted to mono 16 kHz s16le with FFmpeg. Each clip was decoded once per setting in a new process. |
| [CLI and recognition](check.log) · [script](check.py) | Text normalization probes, temporary WAV output paths, Moonshine silence, and four cases selected because of earlier errors. Each selected voice was evaluated with greedy, full context, beam 3, no timestamps, live and live plus two seconds of silence. Indices are zero-based. Only a disposable WAV in a temporary directory was overwritten. |
| [HTTP](api.log) · [script](api.py) | Local ephemeral server, same WAV through raw and form paths, synthetic contact speech, model inspection and model-name selection. Each log entry includes status, media type, request ID and an excerpt. |
| [Privacy and exports](text.log) · [Zig harness](text.zig) | Direct all-category matching with artificial examples, then the same two-segment transcript with speaker 34, a timed pause, CJK and a short multiline event. The HTML result is included as plain text in the log. |
| [Bindings](local-bindings.log) · [script](local-bindings.ts) | Real contact audio and a real reader callback, followed by synthetic model checks for cancellation, exceptions, invalid options and stream replacement. The synthetic callback intentionally exercises an unsupported async return from JavaScript. |
| [Chunk comparison](local-chunks.log) · [script](local-chunks.ts) | Fixed 79,513-sample recording, step sizes 500 and 1,000 ms, five push sizes. The plain field deliberately concatenates unmodified deltas. Counts include flush and exclude unchanged no-op pushes. |
| [Training](train.log) · [script](train.py) | One temporary recording, one epoch, no augmentation. Compared default, zero learning rate and zero threads. Read the exported native adapter header and counted nonzero values in both matrices. |

Word edits use lowercase English words extracted with the regular expression in [measure.py](../measure.py), followed by Levenshtein distance. This deliberately separates the context comparison from the built-in evaluation rules under review. Counts include substitutions, insertions and deletions, so repetition can drive the rate above 100%. Timing includes launch and model load. The run used fixed order and shared the host with other work. Treat timings as illustrative. Speech generation can vary between runs. The two settings within a pair shared exactly the same waveform. A few repeated sentences strongly affect totals.

## Earlier local evidence

These logs existed before this review. They are kept separate from fresh runs. The ranking labels them Prior or Lead. Source inspection supports the proposed test locations. The binaries for the earlier custom Zig harnesses were not independently rebuilt here.

- [Endpoint, gain and seam sweeps](../measure.log) · [live traces](../updates.jsonl) · [offline traces](../decoded.jsonl). Short speech quality failures can originate in the model, preprocessing, segmentation or reconciliation. Attribution requires tracing the intermediate outputs.
- [Request cases](../httpcases.log) · [driver](../httpcases.py). The queue example used three paused uploads for two seconds. Its wait time is a controlled demonstration of scheduling, not an estimate of normal traffic.
- [Containers](../containers.log) · [driver](../containers.py) · [ingestion harness](../ingress.zig). File, stdin and memory outputs are compared as float PCM. Fixture generation failed for Vorbis on this host, so there is no new Vorbis finding. Intentional presentation offsets are not classified as decoding errors from FFmpeg differences alone.
- [Allocations](../allocations.log) · [harness](../allocations.zig). Modes 0 to 4 mean baseline, word timing, beam 3, same-model draft and diarization. The counts include owned transcript output. The meter reports requests and retained bytes, not peak RSS. Each offline session returned to zero after deinit.
- [Earlier voice survey](../voices.log) guided the selected cases. Its live summary divides by words from all clips while omitting failed attempts from the numerator. Do not compare that percentage with offline results.

## Rerun on this checkout

Run from the repository root with the pinned compiler first on PATH. The local scripts read the existing review/ms/ref.pcm, review/ms/ref.wav, review/ms/model.safetensors and sidecars, review/round4/contact.aiff and contact.pcm, and the cached ggml-tiny.en-q8_0.bin. The scripts use existing local test audio. Run check.py with its default temporary directory.

```sh
D=review/round4/audit
zig build test -j1 --summary all
zig build -j1 -Doptimize=fast -p "$D/native"
zig build lib -j1 -Doptimize=fast -p "$D/native"
export ASR="$D/native/bin/asr"
python3 "$D/check.py"
python3 "$D/compare.py"
python3 "$D/api.py"
python3 "$D/train.py"
OPT=debug zsh "$D/probe.zsh" text
mkdir -p "$D/fixture/ts" "$D/fixture/tests" "$D/fixture/src/audio"
cp ts/*.ts "$D/fixture/ts/"
cp tests/integration.ts "$D/fixture/tests/"
cp -R src/audio/fixtures "$D/fixture/src/audio/"
ln -sfn ../native "$D/fixture/zig-out"
bun test "$D/fixture/ts"
bun "$D/fixture/tests/integration.ts"
bun "$D/local-bindings.ts"
bun "$D/local-chunks.ts"
python3 "$D/render.py"
```

The renderer checks local source line references at the reviewed commit and reads the saved logs. Reruns above print observations and do not replace the evidence automatically.
