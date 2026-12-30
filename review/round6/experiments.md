# Round 6 experiments

[Report](README.md) · [Search](index.html) · [CSV](findings.csv)

The review used the local Darwin arm64 checkout based on 720091a after the Round 5 implementation, with Zig 0.17.1 and Bun 1.4.4. The existing CLI and native library were used. No Zig file under src was newer than the CLI. Standalone probes compile against the current source. The review did not edit product code, run a registry publication or exercise remote downloads. All replacement tests used disposable copies.

## Speech and timing

Eight new prompts, each spoken by Samantha, Daniel and Karen using macOS speech at rate 175, produced 24 clips. FFmpeg converted them to 16 kHz mono PCM. Each mode was run once per clip with one requested inference thread. Scores below use lowercased English word tokens with digits and apostrophes, so a transcription of nine as 9 costs one edit. These are diagnostic word edits, separate from the CLI normalization tests.

| Decoder | Completed | Edits / words | Exact clips | Median command time |
|---|---:|---:|---:|---:|
| Whisper tiny.en Q8 | 24/24 | 17 / 237 | 11 | 188 ms |
| Q8 full context | 24/24 | 16 / 237 | 15 | 1,347 ms |
| Whisper tiny.en Q5 | 24/24 | 15 / 237 | 13 | 221.5 ms |
| Q8 live | 24/24 | 19 / 237 | 14 | 423 ms |
| Moonshine | 24/24 | 13 / 237 | 16 | 133.5 ms |

[Prompt definitions](speech.py) · [Readable results](speech.txt) · [Raw responses](speech.jsonl)

The sample is small and synthetic. Wall times include process startup and model loading. Model order was fixed and other local work can affect timings. The prompts differ from Round 5. Differences between the two rounds are unsuitable for estimating a change in accuracy.

### Speaker changes and silence

[Turn probes](turns.py) produced [54 results](turns.txt) with [raw transcripts and timings](turns.jsonl). A, B and C are the first three prompts spoken by Samantha, Daniel and Karen respectively. The quiet cases scale one turn by 0.01. The sequence control adds 400 ms between speakers. AAA reuses the identical waveform three times. The modulated tones have no spoken words. Of nine tone decodes, seven produced text. All 60 segments with word timing in this matrix had positive word durations, stayed within their segment and reconstructed the segment after removing spaces.

[Endpoint probes](endpoint.py) produced [28 results](endpoint.txt) with [all events](endpoint.jsonl). Each value below is the number of word edits on the same 22-word AB recording. Concatenation uses confirmed text verbatim. The recognizer consistently rendered nine as 9.

| Step | No silence commits | 1,199 ms | 1,200 ms | 1,201 ms |
|---|---:|---:|---:|---:|
| 500 ms | 13 | 13 | 6 | 13 |
| 1,000 ms | 13 | 13 | 6 | 13 |
| 1,700 ms | 13 | 13 | 6 | 13 |
| 3,000 ms | 13 | 13 | 6 | 13 |

All twelve 13-edit trials lacked B entirely. The default preserved the latter part of B. Twelve separate pause controls using the earlier reference plus A each had one edit. These results isolate sensitivity to the policy and audio content. Locating precisely where the words disappear requires decoder instrumentation.

## Other probes

| Area | Evidence and interpretation |
|---|---|
| Audio | [Container comparison](audio.txt) reports sample count, RMS and RMS difference against FFmpeg in file, pipe and bytes order. Different stereo mixing gains can explain a nonzero difference. [WAV matrix](wave.txt) adds 30 cases across ten codecs and three rate/channel configurations. All 18 linear or float PCM controls produced speech. All six G.711 files returned empty text. Six ADPCM files were rejected. This host lacked libvorbis and gsm_ms encoders, so those codecs have no result. |
| HTTP | [37 loopback requests](api.txt) cover outputs, options and detection. [Seven media checks](media.txt) compare phone audio, WAV lists and ordinary PCM. Response excerpts are shortened. Both servers used ephemeral local ports and were stopped after the tests. |
| Files and models | [CLI](cli.txt) checks destination handling, live labels and evaluation. [Model operations](models.txt) include directory resolution, a deliberately empty cache entry and two Q5 conversions of Q8. Both converted files transcribed the control. No original recording or weights were used as an output. |
| Native and Bun | [Bindings](abi.txt) exercised the shared library with a disposable model, language detection and reader callback. [Worker results](ffi.txt) show byte lengths before and after each call. An explicitly transferred full buffer normally detaches. The recommendations concern locally knowable errors. Synthetic-model tokenizer limits are separate from real model behavior. |
| Redaction and exports | [52 dummy strings and rendered outputs](text.txt) come from [this fixture](text.zig). Redaction examples exercise whole strings. Chunk-split checks are proposed follow-ups. The missing word, punctuation-only timing and three sub-tick speaker changes are constructed public API inputs. They are not claimed to occur routinely in decoder output. |
| Training | [One-epoch runs](train.txt) use the same local clip and compare short identifiers of saved adapter contents. The changed coefficient, negative loss and negative moment trials each start from the original completed checkpoint. The overlap test asserts identical decoded WAV samples before running validation. |
| Scoring | [80 literal pairs](score.txt) log the language, reference, hypothesis, equality marker, reference word count, primary metric, WER and CER. Some equivalences are proposals for configurable text normalization. A mismatch alone need not indicate an error. |
| Benchmarks | [Corpus comparisons](corpus.txt) use deliberate baseline edits and a single clip. [Contention](contention.txt) exercises six profiles with one round each, sufficient for response shape and accounting checks only. |
| Packaging | [Local archive inventory](package.txt) uses a temporary Bun archive. The cross-platform assets built during CI are outside this run. [Pin and format checks](pin.txt), [distribution tests](distribution.txt), [Zig](tests.txt), [Bun](bun.txt) and [integration](integration.txt) give the standard checks. |

## Reproduction

Run from the repository root on a matching local checkout. Use an existing zig-out build. The speech scripts depend on the earlier review helpers, local Moonshine model and sidecars in review/ms, the existing reference WAV and PCM, dummy contact audio in review/round4, local tiny.en Q8 and Q5 presets, macOS say voices and FFmpeg. The commands regenerate review evidence in place. Re-running timing trials can change measurements.

```sh
export ASR=zig-out/bin/asr
export PYTHONDONTWRITEBYTECODE=1
export ZSR_CACHE_DIR="${ZSR_CACHE_DIR:-$HOME/.cache/zig-speech-recognition/models}"
D=review/round6
for probe in speech turns endpoint
do
    python3 "$D/$probe.py" > "$D/$probe.jsonl"
done
python3 "$D/stats.py"
sh "$D/text.sh"
sh "$D/audio.sh"
python3 "$D/audio.py" > "$D/audio.txt"
python3 "$D/wavcheck.py" > "$D/wave.txt"
for probe in score cli train api media models corpus package
do
    python3 "$D/$probe.py" > "$D/$probe.txt"
done
bun "$D/ffi.ts" > "$D/ffi.txt"
bun "$D/abi.ts" "$ZSR_CACHE_DIR/ggml-tiny.en-q8_0.bin" > "$D/abi.txt"
bun scripts/contention.ts "$ZSR_CACHE_DIR/ggml-tiny.en-q8_0.bin" review/ms/ref.wav 1 4
zig build test -Dstrip=true -j1 --summary all
bun test ts
bun tests/integration.ts
bun scripts/check-pin.ts --compiler
bun scripts/formats.ts --check
python3 tests/distribution.py
python3 "$D/check.py"
python3 "$D/render.py"
bun "$D/dashboard-test.js"
```

The checks compare results with the recorded run. Updating dependencies, voices or the implementation may change the expected results.

The [input rows](rows.txt) are in investigation order. [The generator](render.py) assigns the published rank. Log links support the observation, while the source links locate the relevant code as reviewed. The dashboard check runs the actual filter script with a simulated DOM. This pass did not test a browser layout, a remote release, an external speech corpus, additional operating systems or a clean rebuild of the entire project.
