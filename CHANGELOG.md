# Changelog

## v0.1.28 (2026-12-25)

[Compare changes](https://github.com/zig-utils/zig-speech-recognition/compare/v0.1.27...v0.1.28)

### Performance Improvements

- **train**: reusable EncodeWorkspace and backward scratch, SIMD-skipped cross-entropy, VecLen AdamW, and LR warmup ([`a343c07`](https://github.com/zig-utils/zig-speech-recognition/commit/a343c07aee5c2f7cd8d142247d248985a1910089)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **silero_vad**: comptime hann_256 table and 4-gate unrolled SIMD LSTM GEMV ([`9461b89`](https://github.com/zig-utils/zig-speech-recognition/commit/9461b895f1c66f579aed7cb08955001138d8a34c)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **diarize**: comptime DiarizeTables and 4-lag unrolled SIMD F0 pitch autocorrelation ([`8715e13`](https://github.com/zig-utils/zig-speech-recognition/commit/8715e13096c293d28b07173a70689e054ca1ab0c)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **decoder,ops**: SIMD-block cutoff-skipping log-sum-exp/topK and zero-copy single-use beam KV move ([`5292d9d`](https://github.com/zig-utils/zig-speech-recognition/commit/5292d9df8eb5719e3350a1568439c912162d80c4)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.1.27 (2026-12-25)

[Compare changes](https://github.com/zig-utils/zig-speech-recognition/compare/v0.1.26...v0.1.27)

### Performance Improvements

- **safetensors,moonshine,cli**: single-slab loadVocabJson, zero-copy mmap Moonshine loader, and live stream --redact ([`9cab00a`](https://github.com/zig-utils/zig-speech-recognition/commit/9cab00abf3128556657570dcfc7dd899fbca8a9c)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **quant,gemm,gguf**: stride-prefetched F16/BF16 GEMV, SIMD quantizeRowBF16, and BF16 GGUF v3 export ([`e8f15d0`](https://github.com/zig-utils/zig-speech-recognition/commit/e8f15d0e51167b46292a10a6fd1a5a6d7ef4c9e9)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **ingest**: 8-wide bulk SIMD AudioFrame extraction for s16le/f32le/s32le mono and stereo ([`4e949f9`](https://github.com/zig-utils/zig-speech-recognition/commit/4e949f9730d2b483d69806768fe1f0adf1843f02)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Bug Fixes

- **redact,transcriber,stream**: zero-leak word-span PII redaction, streaming redact, and window-rotation word preservation ([`95c7d49`](https://github.com/zig-utils/zig-speech-recognition/commit/95c7d4904195409d0ce3eb527df44a17191b2657)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.1.26 (2026-12-25)

[Compare changes](https://github.com/zig-utils/zig-speech-recognition/compare/v0.1.25...v0.1.26)

### Bug Fixes

- **quant**: raise comptime eval branch quota in matMul4x4 and vecDot8 for baseline/Windows ARM64 ([`46510a1`](https://github.com/zig-utils/zig-speech-recognition/commit/46510a160d45e813d17625e5f9ff23ec194322d1)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.1.25 (2026-12-25)

[Compare changes](https://github.com/zig-utils/zig-speech-recognition/compare/v0.1.24...v0.1.25)

### Features

- **capi,bun,server**: native zsr_model_save_v1 GGUF/GGML export, SIMD s16le stream FFI, and raw HTTP cue/redact options ([`fc7159b`](https://github.com/zig-utils/zig-speech-recognition/commit/fc7159be1021af4921a7af7e8cb6d084b5db9f99)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Performance Improvements

- **mel,decoder**: comptime RealFft400 tables, stack Mel scratch, and vocab-pruned speculative verify ([`cf39729`](https://github.com/zig-utils/zig-speech-recognition/commit/cf3972900c863ce04895ae798e99ac89254ab562)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **quant,gemm,metal**: stride-prefetched vecDot8Q4_1Stride, 4x4 K-quant/BF16 matMul4x4, and Metal Q4_K/Q6_K shaders ([`df217e4`](https://github.com/zig-utils/zig-speech-recognition/commit/df217e4a32b01edf83c57a38806f2399cdf914e5)) by [@chrisbbreuer](https://github.com/chrisbbreuer)
- **ops,engine,moonshine**: zero-alloc im2col scratch, 4-key alignment attention, and transpose-free Moonshine stem ([`b523b48`](https://github.com/zig-utils/zig-speech-recognition/commit/b523b4881cd352e02f0a02e774eb8cf190371e57)) by [@chrisbbreuer](https://github.com/chrisbbreuer)

### Contributors

- [@chrisbbreuer](https://github.com/chrisbbreuer)

## v0.1.24 - 2026-12-25

- feat(redact,hub,cli): zero-alloc non-capturing Redactor fast-path and Q4_1/Q5_1 + GGUF v3 CLI quantize (aa84a66)
- perf(export): bulk-slice JSON/HTML/CSV/TSV escaping, pre-sized buffers, and accurate verbose_json task field (9b78894)
- feat(quant,ggml,gguf): SIMD Q4_1/Q5_1 quantizers, pre-sized GGML export, and native GGUF v3 writer (15061e9)
- perf(align,vad): SIMD VecLen medianFilter7 network and 3x-faster sliding 10ms hop-block VAD (f304708)

## v0.1.23 - 2026-12-25

- feat(eval,cli): currency/percent/comma WER normalization and streaming SHA-256 asr models verify (7bc59f2)
- perf(decode,tokenizer): reuse EncodeWorkspace/draft CrossKV, zero-dupe word move, and single-pass Tokenizer init/decode (24317b7)
- perf(quant,metal): SIMD dequantizeQ2K/Q3K, 4-row SDOT/AVX2 vecDot4 Q6_K, and Metal BF16/Q4_1 shaders (bca6fd8)
- perf(ops,engine): 4-key unrolled M=1 FlashAttention, reusable EncodeWorkspace, and K-quant detectLanguage (7de091f)

## v0.1.22 - 2026-12-25

- fix(server): allocate dynamic HTTP headers in response arena and propagate X-Request-Id to async jobs (b03d6d5)

## v0.1.21 - 2026-12-25

- fix(vad,server): explicit V4 result before array coercion in Silero STFT and ASCII containsIgnoreCase helper (2f118c4)

## v0.1.20 - 2026-12-25

- feat(capi,ts,server): native 12-format CAPI/Bun exporter, raw s16le PCM FFI/HTTP ingest, and preset/lang headers (2639b9d)
- perf(vad,mel,train): SIMD Silero Conv1d/LSTM gates, FMA Mel filterbank, and reusable LoRA scratch buffers (5f38c3f)
- perf(decoder): duration-capped vocab pruning, pruned-exp topKLogProbs, and zero-copy KV swap in beam search (2b8f68c)
- perf(quant,gemm,ops): stride-direct prefetched Q4_0/Q5_0/Q5_1 GEMV, MT 4x4 FP32 SGEMM, and SIMD RoPE (0b6fa97)

## v0.1.19 - 2026-12-25

- feat(hub,cli): retry with exponential backoff + live progress and auto Moonshine safetensors CLI dispatch (dc7d430)
- perf(audio,diarize): SIMD PCM s16le/f32 stereo downmix and parallel SIMD speaker diarization (598bb62)
- perf(quant): SIMD quantizeRowQ4_0/Q5_0, SIMD dequantizeQ6K, and 4-row SDOT/AVX2 vecDot4 for Q4_K/Q5_K (e58c38c)
- perf(engine,ops): zero-transpose seq-first Whisper Conv1->Conv2 stem with shared Q8 scratch (975c0b3)

## v0.1.18 - 2026-12-25

- feat(app,server): parallel multi-file batch CLI (--jobs), --max-words-per-cue captions & X-Request-Id tracing (77a501e)
- feat(export,decode,unicode): word-timed SRT/VTT cue splitting, JSONL word arrays, multilingual silence filter & Cyrillic/Latin-Ext folding (6ad889a)
- feat(decode,model): deduplicated HotwordTrie prefix boosting, Moonshine safetensors loader & Distil-Whisper preset detection (476d77c)
- perf(quant,gemm): SIMD dequantizeQ4K/Q5K & hardware SDOT/AVX2 integer Q4_K/Q5_K/Q6_K x Q8_0 dot products (125bc38)

## v0.1.17 - 2026-12-25

- feat(app,server): CLI Q5_0 model quantization, beam/patience bench flags & /health uptime/telemetry (4e29c58)
- feat(capi,ffi): zero-breakage patience/hotword_boost/VAD options, fast dynamic-ctx CAPI detect & zsr_stream_new_ex_v1 (fd85ad3)
- perf(audio,model): zero-alloc O(N) histogram VAD noise floor & parallel multi-threaded GGML row quantization (fe74a6d)
- perf(quant,metal,moonshine): SIMD Q4_1 matMul4x4 + BF16 vecDot8 + F16 quant, O(1) Metal cache + Q5/Q4/F16 SIMDgroup GEMV, Moonshine Q8 scratch & SIMD argmax (151ef2e)

## v0.1.16 - 2026-12-25

- fix(decode): only accept top-B EOT candidates into beam search finished pool (d0956aa)

## v0.1.15 - 2026-12-25

- fix(model): call ggml.assignTensorEx in zero-copy safetensors loader (07337ac)

## v0.1.14 - 2026-12-25

- feat(app): fast dynamic-ctx language detection, CLI/server --patience, --agreement-n, --silence-commit-ms, CSV & max_line_width (a0bc504)
- feat(eval,formats,model,train): OpenAI compound English number normalizer, CSV exporter, HTML speaker filter & TXT/SRT download, zero-copy mmap safetensors & SIMD AdamW (3d8f70b)
- perf(decode,align,stream): beam patience & vocab pruning, 13-op median7 & O(F) strided DTW, 1/2-gram loop guard, reusable stream CrossKVCache & agreement_n (1f4ea5c)
- perf(tensor,engine,audio): zero-alloc decoder Q8 scratch, SIMD Q4_1/Q5 dequant, causal 4-row FlashAttn, hoisted RoPE & comptime Mel Hann (771b674)

## v0.1.13 - 2026-12-25

- feat(app): expose --hotword-boost, --vad-min-silence-ms, --vad-speech-pad-ms, redact=all, and Moonshine rmsNormMT (cc23988)
- feat(decode,eval): precompiled Redactor with url/dob/all PII, case-variant hotwords, and expanded OpenAI WER normalizer (90e72ba)
- perf(model,tensor): zero-copy GGUF mmap + single-slab tokenizer, 4-way AVX2 dot32I8x4, rmsNormMT, and reusable CrossKVCache (286077c)
- perf(audio,diarize): precompute Silero VAD FFT/Hann + pause split, O(N^3) Lance-Williams diarization, and 8-wide SIMD ingest (644cacb)

## v0.1.12 - 2026-12-25

- fix(tensor): split x86_64 AVX2 vpmaddwd asm expressions to prevent register clobber (cc4f92d)

## v0.1.11 - 2026-12-25

- fix(tensor): pack (generation, active_bg) atomically and enforce seq_cst Dekker ordering in thread_pool to prevent ARM64 lost wakeups (3c04777)
- feat(app): add stdin (-) audio piping, models clean, --max-line-width captions, and enriched /v1/models metadata (e6bed84)
- feat(audio,stream,train): add SIMD VAD ZCR, silence endpoint auto-commit, and SIMD cross-entropy + L2 LoRA grad clipping (06dfb5e)
- perf(model): single-slab Tokenizer allocation, vocab-range pruning on timestamp steps, and fused zero-alloc Moonshine engine (a54192d)
- perf(tensor): add x86 AVX2 vpmaddwd, stride-prefetched Q8_0 GEMV, encoder Q8 scratch reuse, and Metal SIMDgroup/Q4_1 shaders (36a5766)

## v0.1.10 - 2026-12-25

- perf(tensor): replace CAS loop with single-instruction fetchAdd and 256-row tile cap for 140x RT throughput (09ef72d)
- feat(app): add server CORS/DSP/telemetry headers, repetition-penalty CLI, cached model badges, interactive HTML5 export, and C/Bun ABI options (ba66e89)
- feat(hub): stream model downloads directly to atomic .part file with incremental SHA-256 and cache inspection helper (93eda9b)
- perf(decode): SIMD argmax + pruned-exp 51k logit sampling, early silence exit, repetition penalty, and multilingual hallucination filter (76d3927)
- perf(tensor): add guided work-stealing, 4-way SDOT+ADDP microkernels, SIMD Q5 unpack, 4x tiled Flash-Attention, and zero-copy conv2/KV (75d2a91)

## v0.1.9 - 2026-12-25

- perf(tensor): scale worker count by MAC volume and cap spin-park active workers to eliminate M=1 decoder barrier overhead (6ac5377)

## v0.1.8 - 2026-12-24

- feat(app): add interactive searchable HTML transcript exporter, asr bench subcommand, and --highpass/--normalize CLI flags (ed222f5)
- perf(model): fuse QKV and multi-layer Cross-KV projections, add stage timing telemetry, RMS loudness norm, and Distil-Whisper presets (fb15989)
- perf(tensor): add hybrid spin-park thread pool, vecDot8 GEMV, fused linearForwardMulti, and 2D tiled Flash-Attention (85f1083)

## v0.1.7 - 2026-12-24

- feat(app): fix /metrics?format=prometheus query parsing, add /v1/models/{id} and vad_filter compat, expand benchmarks (c1e5942)
- feat(model): complete Moonshine KV-cached RoPE decoder and end-to-end greedy transcriber (fb87dfe)
- perf(audio): add 12x sparse Mel filterbanks, dynamic Mel frame cap, SIMD VAD, and precomputed 10x faster diarization (92aa5a8)
- perf(tensor): add hardware ARM64 SDOT inline asm for Q8_0/Q5_1/Q5_0/Q4_1/Q4_0, parallel Conv1d, and parallel AMX dequant (2c8be91)

## v0.1.6 - 2026-12-24

- feat(app): add batch multi-file CLI, jsonl/markdown exporters, /v1/audio/detect, Prometheus /metrics, and extended C/Bun ABI (32477d6)
- perf(model): add zero-copy mmap GGML weight loading and auto-cached preset resolution (40e0740)
- perf(decode): add 500x faster language detection, alignment vocab skip, best_of, hallucination guard, and streaming VAD/context carry-over (661f2aa)
- perf(tensor): add 4x4 quantized GEMM, Q5_0/Q5_1/Q4_1 SIMD, AMX tiling, Metal scratch cache, and SIMD GELU/LayerNorm (08bc040)

## v0.1.5 - 2026-12-24

- fix(thread_pool): disable raw non-libc Linux clone threads in library outputs (safe in Debug and Release) (af368d2)

## v0.1.4 - 2026-12-24

- fix(thread_pool): guard Linux non-libc TLS alignment when loaded via C/Bun FFI (e03eeb5)

## v0.1.3 - 2026-12-24

- feat(app): stream live segment-by-segment SSE, add /metrics endpoint, corpus eval --manifest, --speakers, --live, and --without-timestamps (bd07115)
- feat(decode): add sub-segment timestamp splitting, echo dedup, balanced F0+MFCC speaker diarization, live segment callbacks, and 42-char SRT/VTT wrapping (8f95834)
- perf(decode): add zero-alloc DecodeWorkspace, ping-pong beam KV caches, no-speech hallucination guard, and model param/RAM telemetry (13de5bd)
- perf(tensor): add persistent worker pool, 4-row SIMD quantized GEMM, 8.2x faster Flash-Attention, 3.5x faster Log-Mel, and Metal MTLBuffer weight cache (2774218)

## v0.1.2 - 2026-12-24

- fix(build): keep unwind tables on all Windows targets for SEH/mingw-w64 (fbcccf4)

## v0.1.1 - 2026-12-24

- test(capi): check version >= 0.1.0 so automated patch releases stay green (43aa952)
- docs: add README, changelog, and 7-platform release workflow (451470d)
- feat(app): add OpenAI HTTP/SSE server, asr CLI, C99 ABI, Bun FFI, fuzzer, and zig-bench suite (081556a)
- feat(decode): add Whisper decoder, speculative decoding, DTW word alignment, hotwords, diarization, PII redaction, streaming, LoRA trainer, and 8 exporters (11f5450)
- feat(model): add Whisper/Moonshine models, BPE tokenizer, GGML/GGUF/Safetensors loaders, engine, and hub (a2e37ae)
- feat(tensor): add GGML quantization, SIMD/Accelerate GEMM, Metal GPU shaders, KV-cache, and Flash-Attention (26b6047)
- feat(audio): add zig-audio ingestion, exact 400-pt Log-Mel, adaptive VAD, and Silero VAD v5 (132bf69)
- chore: scaffold zig-speech-recognition with Zig 0.17.1 and Pantry dependencies (f6a0901)

## 0.1.0

- Initial release of `zig-speech-recognition`: pure-Zig ASR engine, Whisper (v1–v3-turbo, Distil) & Moonshine architectures, GGML/GGUF/Safetensors loaders, K-quants, Flash-style attention, KV-cache, speculative decoding, dynamic `audio_ctx`, dual VAD (adaptive + Silero VAD v5), DTW word timestamps, LocalAgreement-2 streaming, speaker diarization, `zig-regex` PII redaction, native LoRA trainer, OpenAI SSE HTTP server (`zig-http` + `zig-mime`), `asr` CLI (`zig-cli`), versioned C99 ABI, and Bun FFI binding.
