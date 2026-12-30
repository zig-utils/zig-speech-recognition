# Round 5 evidence and reproduction

[Ranked report](README.md) · [Filter the findings](index.html) · [Spreadsheet data](findings.csv)

The review used the local macOS arm64 working tree based on 720091a, including the earlier changes. The CLI and native library were the existing local builds under zig-out. No source file under src was newer than the CLI. The probes used Zig 0.17.1 and Bun 1.4.4. The Zig test step reused cached test results and ran the C smoke program. The [build log](tests.txt), [Bun log](bun.txt) and [integration log](integration.txt) record the suite results.

## New speech sample

Eight English prompts were spoken by each of three macOS voices at a configured rate of 175. FFmpeg converted them to 16 kHz mono. Each recording was submitted once per mode with one requested inference thread. These are diagnostic examples, with no estimate of real-world accuracy. They are separate from the earlier 18 clips.

| Mode | Completed | Word edits / scored words | Exact clips | Median command time |
|---|---:|---:|---:|---:|
| Whisper tiny.en Q8 default | 24/24 | 29 / 258 | 12 | 184.5 ms |
| Whisper tiny.en Q8 full context | 24/24 | 23 / 258 | 11 | 1,304 ms |
| Whisper tiny.en Q5 | 24/24 | 37 / 258 | 9 | 242.5 ms |
| Moonshine | 24/24 | 15 / 258 | 14 | 133 ms |
| Whisper tiny.en Q8 live | 23/24 | 17 / 249 | 14 | 358 ms |

The edit distance uses lowercased ASCII letter, digit and apostrophe tokens from [measure.py](../round4/measure.py). This differs from the shipping multilingual scorer. The live calculation concatenates confirmed text exactly as delivered. One live command failed with RepetitionLoop on Karen6. The failed nine-word clip is excluded from both the live edit count and median. Each command includes process startup, model loading and I/O. Other work ran concurrently, so treat the times as observations. The full-context pass improved six clips, tied thirteen and worsened five. Its lower total edit count came with one fewer exact match.

The [quality script](quality.py) records the prompts and uses [voices.py](../round4/voices.py). The [short log](quality.txt) and [full trace](quality.jsonl) include 120 voice comparisons and 45 stress cases. The [follow-up script](extra.py), [short log](extra.txt) and [full trace](extra.jsonl) cover 43 further cases. The 208 records include errors and one timeout.

## Controls and boundary cases

- **Repeated speech.** The same 16-word phrase concatenated three, five and seven times failed offline with LowQualityTranscript. Raising the compression threshold alone returned all 48 words in the three-copy control. Disabling timestamps produced only eight words. The threshold override is diagnostic. A general relaxation could admit hallucinations.
- **Live cadence.** Seven copies succeeded at a 1,500 ms step with three edits. Steps of 500, 1,000, 3,000, 5,000 and 10,000 ms returned errors. The 200 ms case exceeded a 120-second subprocess timeout. A timeout does not establish a hang. Adding 0 to 2,500 ms of trailing silence to a single copy preserved all 16 words in nine runs.
- **Gain transitions.** A separately generated 11-word Daniel turn between loud utterances disappeared from both Moonshine and live Q8 at 1% gain. At 3%, live still omitted it. At 10% all three modes recovered all 43 words. Offline Q8 retained the middle sentence even at 1% but inserted extra words elsewhere.
- **Speaker changes.** The two-voice pair used a 1.2-second gap. Automatic labeling got both voices. Forcing two speakers left the final word of the first turn unassigned. Inspect the segments in the pair rows of [extra.jsonl](extra.jsonl).
- **Noise controls.** Moonshine emitted “You” for the sine and deterministic random PCM. Both Whisper paths returned empty text. The DC input is a separate control.

## Other evidence

| Script and outputs | What to inspect |
|---|---|
| [cli.py](cli.py) · [log](cli.txt) | 60 scoring comparisons, then CLI option handling, adapter destinations and disposable preset-cache copies. The presetReport and presetTrain lines include replacement size and prefix. |
| [more.py](more.py) · [log](more.txt) | Inputs in separate directories with case-equivalent Unicode stems, live cursor timing and nonexistent track 999 in four formats. The surviving output can depend on scheduling and filesystem case behavior. |
| [api.py](api.py) · [log](api.txt) | Local ephemeral server, query and multipart options, language detection, SSE and synthetic contact speech. The single bracketed request is zsr-23. Compare the ordinary combined list at zsr-20 and conflicting bracketed values at zsr-21. Response excerpts are truncated. |
| [resume.py](resume.py) · [log](resume.txt) | A child trainer is stopped after its first atomic snapshot. Independent runs resume with the original data, silence at the same path and a Q5 replacement for the disposable Q8 copy. The separate one-epoch case checks finalization. |
| [corpus.py](corpus.py) · [log](corpus.txt) | Physical line numbers, manifest paths, a changed reference of the same length and a long text control. The replacement WAV has the same bytes but a different name. |
| [mix.py](mix.py) · [log](mix.txt) | FFmpeg isolates one channel at a time. Each row gives frame count and RMS for file, pipe and memory in that order. Tagged and bare streams contain identical FLAC audio. |
| [reader.c](reader.c) · [log](reader.txt) | Sentinel cancellation and verbose JSON callback summaries in all three native result modes using a synthetic model. |
| [ffi.ts](ffi.ts) · [log](ffi.txt) | Bun options, callback errors, empty buffers and worker ownership with a synthetic model. Deliberately invalid dynamic arguments test runtime behavior. |
| [text.zig](text.zig) · [log](text.txt) | 47 redaction examples followed by nine renderers over the same four segments. Artificial short cues and numeric dialogue isolate serialization behavior. |
| [viewer.py](viewer.py) · [log](viewer.txt) | HTML parsing and execution of the emitted SRT button code in Bun with a captured download. Search uses extracted DOM text. This does not test browser layout, clipboard permissions or screen readers. |

## Repeating the checks

Run from the repository root with the pinned Zig binary first on PATH, Bun, Python 3, a C compiler, FFmpeg and macOS say with Samantha, Karen and Daniel. The harness uses local review fixtures under review/ms and review/round4, including ref.wav, ref.pcm, contact.pcm, the Moonshine checkpoint and its sidecars. The model cache needs ggml-tiny.en-q8_0.bin and ggml-tiny.en-q5_1.bin. No weights or recordings are bundled with the report.

The commands below regenerate evidence in this directory. Preserve the original logs separately if comparing runs. The file replacement tests use temporary directories and disposable model copies. The C and Zig probes use the local build and the dependency paths pinned for this revision.

```sh
D=review/round5
export ASR=zig-out/bin/asr
zig build -Doptimize=fast -j1
zig build lib -j1
zig build test -j1 --summary all >"$D/tests.txt" 2>&1
bun test ts >"$D/bun.txt" 2>&1
bun tests/integration.ts >"$D/integration.txt" 2>&1
bun "$D/ffi.ts" >"$D/ffi.txt" 2>&1
sh "$D/text.sh"
for probe in cli more api resume corpus
do
    python3 "$D/$probe.py" >"$D/$probe.txt"
done
python3 "$D/quality.py" >"$D/quality.jsonl"
python3 "$D/extra.py" >"$D/extra.jsonl"
python3 "$D/check.py"
python3 "$D/render.py"
```

[Build the probes](text.sh) · [Recompute summaries](check.py) · [Report renderer](render.py) · [Finding records](rows.txt). The renderer uses the earlier report stylesheet and filter logic. Findings are authored observations of this run. Rendering validates locations, counts and links, and does not automatically decide whether a later revision fixed a finding.
