# Measurements and reproduction

[Ranked audit](README.md) · [Searchable findings](index.html) · [CSV](findings.csv)

## Conditions

macOS arm64, Zig 0.17.1, speech revision 468a3e1 and the verified package pinned at zig-audio 6a51317. The [fast CLI build](build.log) succeeded. The live, offline and allocation probes used one thread, fast optimization, and the cached ggml-tiny.en-q8_0.bin. The edge and ingestion probes used debug mode. FFmpeg 9.0.2 provided an independent codec comparison during the audit. This adds no runtime dependency.

The generated English clip at review/ms/ref.pcm is 79,513 signed 16-bit mono samples at 16 kHz, about 4.97 s. Its target was “The quick brown fox jumps over the lazy dog. Please call me back on Friday morning.” Observations on one clip cannot establish corpus accuracy. Moonshine used the existing local model and WAV fixture. No weights were downloaded. No code was deployed.

## Privacy and boundaries

- [Final join](offline.log) injected controlled adjacent segments directly into a real Whisper Session and called finish with email, URL and IP masking enabled. The joined address and IP both survived. A fresh pass over the assembled text masked them. The unsplit email control was already masked. This isolates output composition from acoustic recognition.
- [Edge probes](edges.log) exercised VAD, fixed windows, publishSegments, synthetic PII and resampling. The standalone redactor held 65,536 unbroken ASCII bytes without release. This directly measures its boundary policy. Ordinary words often have separators, so a long-recording growth rate cannot be inferred from that one case.
- [Open pipe](gate.log) fed a declared 61-second WAV with the speech at the beginning and silence thereafter. The producer paused at 29, 30, 31, 59 and 60 seconds where applicable. The first readable line arrived at the 30 s checkpoint by default and the 60 s checkpoint with VAD off. With email masking there was no line after waiting 10 seconds at 60 s. EOF then released the lines. These are input positions at checkpoints. Wall-clock delays depend on the producer and compute speed. This four-thread run refines the shorter timeouts in the initial [CLI run](cli.log).
- The 60 s VAD example in [edges.log](edges.log) is different. Its burst lasted 29.25 seconds, close to the first VAD frontier. The measured window included 230 ms of padding. The 60 s no-VAD CLI result arose from the conditioner and fixed lookahead.

## Accuracy controls

| Probe | What changed | Observed behavior |
|---|---|---|
| [Live](live.log) modes 0, 1 | 1 s vs 20 ms pushes with a 1 s decode step | Same words. The application received 87 vs 3,600 cumulative tentative bytes. |
| Live mode 2 | Three copies joined with no inserted gap and automatic silence commitment off | After the first aligned slide, blank and repetitive tentative updates preceded recovery. Inspect confirmation delay separately from final WER. |
| Live modes 3–6 | 2 s maximum window, 500 ms steps, 5 s steps, then agreement of three | The 2 s forced cut committed “laser” for “lazy dog”. With a 5 s step the first result came on flush for this shorter clip. |
| Live mode 7 | Four-token decode budget | “the quick brown fox” and an empty flush. No incomplete status. |
| Live modes 8, 9 and [offline](offline.log) | 3% and 1% gain | Live kept the words at 3% and lost all at 1%. Offline kept all words at 1% with and without VAD. |
| [Silent tails](tails.log) | Same speech padded to 5, 10, 30, 31, 60 and 61 s | Default VAD appended “And” on all four long durations. Without VAD the long recordings added “Thank you.” Disabling previous-text conditioning removed that phrase. The latter is an attribution control, not a proposed workaround. |
| [Moonshine](moon.log) | Translation, French with beam three, word timing and diarization | Each command succeeded with English transcribe metadata and no word or speaker annotations. |
| [Options](options.log) | Invalid language, rate and thread choices on empty or silent input | Some invalid options were accepted when the stream never entered decoding. |

## Codec comparisons

[formats.py](formats.py) decoded each input through the speech file, non-seekable stdin and borrowed-byte APIs. [Raw rows](formats.log) report output sample counts in that order, equality, reference count, zero-lag cosine, best cosine and lag in 16 kHz samples. The lag search used every eighth sample and a coarse then fine search over approximately ±60 ms. Periodic tones are ambiguous for this purpose. The file and pipe results agreed on successful speech cases. In-memory fragmented M4A failed separately. WAV, FLAC, AIFF, MP3 and single-link Opus controls yielded 79,513 samples with cosine rounded to 1.0. The speech M4A had 79,872 samples and best similarity at +341. 

The chained Opus result contained 79,513 samples instead of two groups totaling 159,026. Each link was encoded independently. The chained Vorbis comparison also stopped after a single link. FFmpeg emitted warnings on chained inputs, so use the individual links as the length control. The short Vorbis tone difference remains a lead pending adjudication of padding.

[Lossless test](lossless.log) compares speech ALAC to a float WAV decoded by FFmpeg from that same file. Both go through the same speech downmix and resampling. The bundled stereo tone uses the matching FLAC as a separate reference. The matrix covers 16 and 48 kHz, mono and stereo, and two encoder input formats, s16p and s32p. These refer to encoder input formats, not a claim about stored bit depth.

| Disposable-copy experiment | Speech at 16 kHz | Speech at 48 kHz | Stereo tone |
|---|---|---|---|
| Pinned baseline | All four diverged by sample 18 | All four rejected | Max error 1.375031 |
| Negative predictor adaptation only | Three matched within 1e−6, one still differed | All four rejected | Max error 1.114603 |
| Predictor plus zero-run decision | All four matched within 1e−6 | All four matched within 1e−6 | Max error below 1e−6 |

[Experiment code](ablation.py) · [Controlled results](ablation.log) · [WAV and ALAC CLI comparison](cli.log). The two edits were isolated in temporary copies. This identifies high-value correction points. Confirm the exact coding rules on more vectors and compare integer PCM before merging any implementation. The script floors error power to avoid log of zero, so very large dB figures are numerical artifacts. Use max error and the first difference.

## Performance and memory

[Allocation probe](allocations.zig) used a counting allocator with no failures configured. Each mode exercised three identical preconditioned regions in a single session, with prompt history and fallback disabled. The table uses the second region. Greedy output includes one retained segment per turn. All five sessions returned to zero counted bytes after teardown. Counts exclude any memory allocated outside the supplied allocator.

| Mode | Calls | Bytes allocated during turn | Bytes retained after turn |
|---|---:|---:|---:|
| Greedy | 10 | 758,231 | 25,091,110 |
| Word timing | 54 | 6,857,285 | 25,092,526 |
| Beam 3 | 61 | 4,121,495 | 25,091,110 |
| Same-model draft | 23 | 8,497,403 | 44,014,630 |
| Diarization | 79 | 6,872,122 | 25,093,258 |

[Raw counts](allocations.log). Cumulative allocation traffic differs from peak RSS. The same-model draft is a controlled cost probe, with no claim of realistic speculation speed. The 348 × 384 hidden output plus 696 × 80 Mel output at four bytes per value explain 757,248 bytes of warm greedy traffic. Twenty-millisecond live pushes made 299 allocations versus 104 for 1 s pushes. Both held 25,785,367 bytes after flush before final deinit.

[CLI stage timings](cli.log) are three-run medians in milliseconds from the built-in processing clock, using separate processes. The machine was under varying shared load. These are profiling leads only. Stage medians need not sum to the total median.

| Configuration | Total | Encoder | Decoder | Alignment |
|---|---:|---:|---:|---:|
| Greedy, 1 thread | 307 | 198.71 | 73.50 | 0 |
| Word timing, 1 thread | 268 | 169.44 | 66.13 | 10.01 |
| Beam 3, 1 thread | 354 | 161.55 | 173.37 | 0 |
| Full context, 1 thread | 2,372 | 2,190.27 | 122.95 | 0 |
| Greedy, 4 threads | 104 | 49.81 | 41.20 | 0 |

For decision-quality throughput tests, warm resident models, randomize the order, sample p50 and p95 across speakers and lengths, and report quality alongside cost. No production load test, Apple GPU benchmark, Windows replay, multilingual evaluation or corpus-wide WER study was performed in this audit.

## Rerun

Run from the speech repository root with the existing pinned dependencies, the sibling zig-audio fixtures, and cached models. Set PCM to another raw reference and ZSR_CACHE_DIR to another model directory if needed. The Moonshine probe expects the original review/ms fixture paths. These scripts print observations and create local probe binaries. Capture new logs separately to preserve the originals.

```sh
zig build -j1 -Doptimize=fast --summary all
OPT=debug zsh review/round3/run.zsh edges
OPT=debug zsh review/round3/run.zsh ingress
for p in offline live allocations
do
  zsh review/round3/run.zsh "$p"
done
for p in formats lossless ablation cli gate tails moon options
do
  python3 "review/round3/$p.py"
done
```
