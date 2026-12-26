# Project skills

Packaged workflows for developing and verifying `zig-speech-recognition`.

| Skill | Use it for |
| --- | --- |
| [`speech-development`](speech-development/SKILL.md) | Whisper/Moonshine/Silero VAD, streaming decoder, diarization, LoRA trainer, SIMD/Accelerate/Metal kernels. |
| [`c-abi-ffi-and-testing`](c-abi-ffi-and-testing/SKILL.md) | `zig build lib`, C99 ABI (`include/zig_speech_recognition.h`), Bun FFI `ts/`, fuzzing, benchmarks, pin checks. |

`.agents/skills` symlinks to this directory so all agent tools share one copy.
