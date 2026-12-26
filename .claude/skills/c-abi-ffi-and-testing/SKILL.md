---
name: c-abi-ffi-and-testing
description: Maintain zig-speech-recognition's versioned C99 ABI (src/capi.zig, include/zig_speech_recognition.h), Bun FFI binding (ts/index.ts), deterministic fuzzing, benchmarks, and multi-platform releases. Use when running zig build lib, bun test ts, zig build fuzz, zig build bench, or zig build release.
---

# C ABI, Bun FFI, fuzzing, and releases for zig-speech-recognition

## 1. Build and verify every surface

```bash
zig build test --summary all           # Zig unit tests + C smoke tests (tests/c)
zig build lib -Doptimize=fast          # static + shared lib + include/zig_speech_recognition.h
bun test ts                            # Bun FFI binding against zig-out
zig build fuzz -Dfuzz-iterations=100000 -Dfuzz-seed=1
zig build bench -- zig-out/bench.json
bun scripts/check-pin.ts               # verify Zig 0.17.1 & package version pin
```

Cross-compiled CLI release binaries build via `zig build release` (with optional `-Dstrip=true -Dlto=true`).

## 2. ABI & commit conventions

- Keep [`src/capi.zig`](../../../src/capi.zig),
  [`include/zig_speech_recognition.h`](../../../include/zig_speech_recognition.h),
  and [`ts/index.ts`](../../../ts/index.ts) synchronized for every `_v1` symbol
  (including streaming `zsr_stream_*_v1` APIs).
- Push small conventional commits directly to `origin/main` as the human author,
  with no `Co-Authored-By` trailers.
