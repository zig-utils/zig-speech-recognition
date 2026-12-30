# Experiments on 98780dd

[Return to ranked findings](README.md)

The experiments used macOS arm64, Zig 0.17.1, two cached tiny.en GGML models, generated English speech and synthetic inputs. No model was downloaded. The results below come from focused probes compiled against the reviewed source. A preliminary C library built before this revision was excluded. Several larger builds were killed locally, including the optimized transcription harness. These timings are **debug diagnostics on a busy machine**. They cannot establish production throughput, a corpus error rate or a preferred quantization. No multilingual, Moonshine or Silero checkpoint was evaluated.

## What failed on the reviewed source

| Probe | Result |
| --- | --- |
| [Four-worker projection](workers.zig) | A 696 × 240 input times 384 F16 rows aborted with integer overflow. The isolated four-thread Mel calculation completed. Four-thread end-to-end transcription aborted with both Q8_0 and Q5_1. |
| [Worker types](checks.zig) | The maximum worker count, effective count and denominator expression all inferred u4. Its largest value is 15. With four workers the scheduler requires 48. |
| [Metal cache](metal.zig) | On the same 64 × 128 input of ones and the same 128 × 128 weight allocation, weights of one produced 128. Changing all weights to two still produced 128. Expected 256. The assertion failed. This tests reused storage, without relying on the allocator to reuse a released model address. |
| [Unpublished redaction tail](private_tail.zig) | With phone and card masking, processing the first 12 digits of a synthetic card produced `[REDACTED:PHONE]11`. Appending the last four and masking again produced `[REDACTED:PHONE]11 1111`. Processing the entire input produced `[REDACTED:CARD]`. The assertion failed. This replays the buffer transformation on known text, independent of speech recognition. |
| [Silence logits](silence.zig) | Three seconds of zeros, 250 encoder frames, one batch containing SOT and no-timestamps. The measured no-speech softmax values were 0.985213 and 0.009480 respectively. The first exceeds the fast-silence cutoff. The second does not. |
| [Other boundary probes](checks.zig) | The four diagnostic tests completed, printing measurements. Three DTW tokens in one frame all mapped to [0,1). A truncated byte token failed UTF-8 validation. VAD returned [0,15230) and [15220,32000) ms on a signal with a 440 ms gap. A zero maximum produced a single 32 s span. |
| [Evaluation](checks.zig) | Zero WER for -10 vs 10 and 3.14 vs 3 14. WER of 1.0 for “a hundred and five” vs “105” and “ΜΉΛΟ” vs “μήλο”. A 24-byte repeated-letter string scored compression 4.0. Python zlib compressed it to 11 bytes, giving 2.182. |

## End-to-end transcription

The [speech probe](speech.zig) converts signed 16-bit mono samples directly to float and calls the Zig PCM transcriber. These observations use one worker, dynamic context and greedy decoding except where indicated. The speech fixture had 79,513 samples at 16 kHz. Its intended text was “The quick brown fox jumps over the lazy dog. Please call me back on Friday morning.”

| Q8_0 condition | Observed output or timing |
| --- | --- |
| Ordinary gain, no VAD, word timing | All 16 words. Both segments reported −0.340 mean log probability. “The” ended at 460 ms and “quick” began at 440 ms. “dog.” ended at 3,060 ms in a segment ending at 2,800 ms. “morning.” ran from 4,760 to 4,969 ms in a segment ending at 4,720 ms. |
| Same audio, timestamps toggled | No-speech probability changed from 0.038017 to 0.000008. Q5_1 changed from 0.032186 to 0.000009. Q5_1 also showed a 20 ms overlap and the same 260 ms overshoot for “dog.” |
| 1/32 gain, VAD and fallback on | Only 2,630–3,550 ms retained. “Please call me back. Please call me back. Please call me back.” |
| 1/32 gain, VAD off, fallback on | “The Quick Brown Fox jumps over the lazy dog. Please call me back on Friday morning.” The quiet input RMS was 0.005092. |
| Three seconds of digital silence, VAD off | Timestamped decoding produced no text, with and without retries. With timestamps off, the corresponding outputs were “you” and “You”. This is an offline decoder test. Live streaming also has an RMS gate. |
| Dynamic vs full audio context | Dynamic encoding took 1,748.9 ms in a word-timed run. Full-context encoding took 21,688.8 ms in a separate run. Both recovered all words. These individual measurements illustrate where processing time went. |
| Same model as target and draft | 3,557 ms total. Mel 21.2 ms, target encoding 1,351.9 ms, target cross-KV 147.7 ms, decoding 404.8 ms. About 1,631 ms lies outside those timers, including the second encoder. This is a timing-accounting control. |

## Isolated scheduler experiment

Only in a disposable copy, I gave the two eff_workers declarations and f32_workers in tensor/gemm.zig explicit usize types. The four- and eight-thread runs then completed and recovered the expected words. The comparison held model, audio, prompt and decode settings constant. After one discarded four-thread warmup, the interleaved debug runs were as follows.

| Workers | Three elapsed times in ms | Median in ms |
| ---: | --- | ---: |
| 1 | 2,663 / 1,668 / 2,459 | 2,459 |
| 4 | 999 / 756 / 724 | 756 |
| 8 | 694 / 467 / 483 | 483 |

The large spread warrants a controlled release benchmark. These runs support the overflow diagnosis. The modified copy was never used for the baseline findings. Changing the thread count in a deployment would leave the arithmetic defect in place.

## Reproduction

Run the [probe driver](probe.zsh) from the repository root with the project dependencies in zig-pkg. Set ZIG to Zig 0.17.1 and ZSR_CACHE_DIR to the model directory if it differs from the default. The speech case uses macOS say with Samantha and Python 3 for fixture preparation. Voice revisions may change exact audio. The model-free tests run separately because some deliberately fail against this revision.

```sh
zsh review/round2/probe.zsh checks
zsh review/round2/probe.zsh workers
zsh review/round2/probe.zsh private_tail
zsh review/round2/probe.zsh metal
zsh review/round2/probe.zsh silence
zsh review/round2/probe.zsh speech
```

Workers is expected to abort. The private-tail and Metal tests assert the desired behavior and currently fail. Metal requires a Mac with a working GPU. The speech case ends with the four-thread reproduction. The diagnostics use 1 for one thread, 8 for eight, g for default four, v for VAD, w for word timing, n for no timestamps, t for fallback, b for width three, s for same-model speculation and f for fixed context. Modes without v or t disable those options to isolate their effects.

| Input | SHA-256 |
| --- | --- |
| ggml-tiny.en-q8_0.bin | `5bc2b3860aa151a4c6e7bb095e1fcce7cf12c7b020ca08dcec0c6d018bb7dd94` |
| ggml-tiny.en-q5_1.bin | `c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b` |
| ref.pcm | `a18f374ab8dfb85992af5ca36b501b6566bc07a5e65b847cb8598b0d8705c1da` |

## Verification before shipping fixes

Use paired clips with pinned weights and reference transcripts. Include conversational, quiet, noisy, multilingual and code-switched speech, names, numbers, deliberate repeats, silence and speaker turns. Keep clips from the same speaker on one side of the evaluation split. Report per-language WER and CER, numeric accuracy, silence insertions, word boundary errors and speaker errors. Compare identical audio packetized in several ways for streaming.

For speed, hold the machine, power mode, build, backend and audio fixed. Separate cold loads from warm runs, interleave variants and report median and p95 real-time factor, first-token latency, streaming commit lag, peak memory, allocation counts and accuracy changes. Include 1, 4 and 8 workers, short clips, full windows and long sessions. Retain per-clip results so a faster average cannot hide dropped audio.
