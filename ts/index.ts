/**
 * Bun FFI binding for `zig-speech-recognition` (`libzig-speech-recognition`).
 *
 * Looks up the local Zig build (`zig-out/lib`) first, then `prebuilt/<platform>/`,
 * keeping Whisper models and streaming sessions resident in native memory with zero
 * subprocess or Python overhead.
 */
import { existsSync } from 'node:fs'
import { arch, platform } from 'node:os'
import { join } from 'node:path'
import { CString, JSCallback, toArrayBuffer, dlopen, FFIType, ptr, read, suffix } from 'bun:ffi'

const NAME = 'zig-speech-recognition'
const LIB_FILE = suffix === 'dll' ? `${NAME}.dll` : `lib${NAME}.${suffix}`
const BIN_FILE = platform() === 'win32' ? 'asr.exe' : 'asr'

export function platformSlug(): string | null {
  const key = `${platform()}-${arch()}`
  const slugs: Record<string, string> = {
    'darwin-arm64': 'darwin-arm64',
    'darwin-x64': 'darwin-x64',
    'linux-arm64': 'linux-arm64',
    'linux-x64': 'linux-x64',
    'win32-x64': 'windows-x64',
    'win32-arm64': 'windows-arm64',
    'freebsd-x64': 'freebsd-x64',
  }
  return slugs[key] ?? null
}

export function candidatePaths(root = join(import.meta.dir, '..')): string[] {
  const slug = platformSlug()
  const paths = [join(root, 'zig-out', 'lib', LIB_FILE), join(root, 'zig-out', 'bin', LIB_FILE)]
  if (slug) paths.push(join(root, 'prebuilt', slug, LIB_FILE))
  return paths
}

/** Locate the standalone native `asr` CLI binary shipped with this package. */
export function asrBinaryPath(root = join(import.meta.dir, '..')): string | null {
  const slug = platformSlug()
  const paths = [join(root, 'zig-out', 'bin', BIN_FILE)]
  if (slug) paths.push(join(root, 'prebuilt', slug, BIN_FILE))
  return paths.find(p => existsSync(p)) ?? null
}

const symbols = {
  zsr_version_v1: { args: [], returns: FFIType.u32 },
  zsr_last_error_v1: { args: [], returns: FFIType.ptr },
  zsr_model_load_file_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zsr_model_load_bytes_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zsr_model_load_bytes_with_vocab_v1: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zsr_model_new_synthetic_v1: { args: [FFIType.ptr], returns: FFIType.i32 },
  zsr_model_attach_lora_file_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zsr_model_info_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_model_save_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  zsr_model_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zsr_transcribe_reader_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_transcribe_file_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_transcribe_bytes_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_transcribe_pcm_f32_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u8, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_transcribe_pcm_s16le_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u8, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_result_format_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u32, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_detect_language_bytes_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_result_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zsr_stream_configure_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.bool, FFIType.f32], returns: FFIType.i32 },
  zsr_stream_reset_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zsr_stream_update_time_ms_v1: { args: [FFIType.ptr], returns: FFIType.u64 },
  zsr_stream_update_changed_v1: { args: [FFIType.ptr], returns: FFIType.bool },
  zsr_stream_new_v1: { args: [FFIType.ptr, FFIType.u32, FFIType.ptr], returns: FFIType.i32 },
  zsr_stream_new_ex_v1: { args: [FFIType.ptr, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.u32, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_stream_push_pcm_f32_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr], returns: FFIType.i32 },
  zsr_stream_push_pcm_s16le_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u8, FFIType.ptr], returns: FFIType.i32 },
  zsr_stream_flush_v1: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_stream_update_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zsr_stream_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zsr_string_free_v1: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.void },
} as const

function load() {
  const paths = candidatePaths()
  const found = paths.find(p => existsSync(p))
  if (!found) {
    throw new Error(
      `zig-speech-recognition: no native library for ${platform()}-${arch()}. Looked in:\n${paths.map(p => `  ${p}`).join('\n')}\nRun \`zig build lib\` or install a release with prebuilt/${platformSlug() ?? '<unsupported>'}.`,
    )
  }
  return dlopen(found, symbols)
}

const lib = load()
const encoder = new TextEncoder()

export const Status = {
  ok: 0,
  invalidArgument: 1,
  ioError: 2,
  invalidAudio: 3,
  invalidModel: 4,
  outOfMemory: 5,
  unsupported: 6,
} as const

export class SpeechError extends Error {
  constructor(public readonly status: number, detail?: string) {
    super(`zig-speech-recognition failed (status ${status})${detail ? `: ${detail}` : ''}`)
  }
}

function lastError(): string {
  const p = lib.symbols.zsr_last_error_v1()
  if (!p) return ''
  return new CString(p).toString()
}

function checkStatus(status: number): void {
  if (status !== Status.ok) {
    throw new SpeechError(status, lastError())
  }
}

function takeOwnedString(outPtr: BigUint64Array, outLen: BigUint64Array): string {
  const handle = outPtr[0]!
  const p = Number(handle)
  const len = Number(outLen[0]!)
  try {
    return p ? new CString(p as any, 0, len).toString() : ''
  }
  finally {
    if (handle !== 0n) lib.symbols.zsr_string_free_v1(handle as any, len)
  }
}

/** Library version encoded as major * 10000 + minor * 100 + patch. */
export function version(): number {
  return lib.symbols.zsr_version_v1()
}

export interface ModelInfo {
  preset: string
  params: number
  weight_bytes: number
  n_vocab: number
  n_mels: number
  n_audio_ctx: number
  n_audio_state: number
  n_audio_head: number
  n_audio_layer: number
  n_text_ctx: number
  n_text_state: number
  n_text_head: number
  n_text_layer: number
}

export type QuantType = 'f32' | 'f16' | 'bf16' | 'q8_0' | 'q5_1' | 'q5_0' | 'q4_1' | 'q4_0'

export type OutputFormat = 'txt' | 'json' | 'verbose_json' | 'jsonl' | 'md' | 'html' | 'srt' | 'vtt' | 'tsv' | 'csv' | 'lrc' | 'ass'

export interface TranscribeOptions {
  seed?: bigint
  trackId?: number
  task?: 'transcribe' | 'translate'
  beamSize?: number
  bestOf?: number
  patience?: number
  useVad?: boolean
  vadMinSilenceMs?: number
  vadSpeechPadMs?: number
  /** Encode only the speech plus 2 s (at least 8 s) on small and larger models. Tiny, base and large-v3-turbo always use the full 30 s window. Default true. */
  dynamicAudioCtx?: boolean
  wordTimestamps?: boolean
  withoutTimestamps?: boolean
  diarize?: boolean
  speakers?: number
  temperatureFallback?: boolean
  temperature?: number
  repetitionPenalty?: number
  highpass?: boolean
  normalize?: boolean
  conditionOnPreviousText?: boolean
  threads?: number
  /**
   * Language code, name or BCP-47 tag: `en`, `tl`, `fil`, `fil-PH`, `tagalog`, `ceb`, `bisaya`, `en-PH`.
   * A comma list such as `tl,en` restricts automatic detection to those languages.
   * Cebuano decodes with the Tagalog token and a Cebuano prompt and reports `ceb`.
   */
  language?: string
  prompt?: string
  hotwords?: string[]
  hotwordBoost?: number
  redact?: string[]
  draftModel?: SpeechModel
  /** Optional subtitle/document export format rendered natively into `Transcript.formatted`. */
  format?: OutputFormat
  maxLineWidth?: number
  maxWordsPerCue?: number
}

export interface StreamOptions {
  redact?: string[]
  changesOnly?: boolean
  silenceRmsThreshold?: number
  stepMs?: number
  agreementN?: number
  silenceCommitMs?: number
  threads?: number
  /**
   * Language code, name or BCP-47 tag: `en`, `tl`, `fil`, `fil-PH`, `tagalog`, `ceb`, `bisaya`, `en-PH`.
   * A comma list such as `tl,en` restricts automatic detection to those languages.
   * Cebuano decodes with the Tagalog token and a Cebuano prompt and reports `ceb`.
   */
  language?: string
}

export interface WordTiming {
  word: string
  start: number
  end: number
  probability: number
  approximate: boolean
}

export interface TranscriptSegment {
  id: number
  start: number
  end: number
  text: string
  speaker?: string
  avg_logprob: number
  compression_ratio: number
  no_speech_prob: number
  words?: WordTiming[]
}

export interface StageTimings {
  wall_ms: number
  input_ms: number
  queue_ms: number
  publish_ms: number
  inference_ms: number
  vad_ms: number
  mel_ms: number
  encode_ms: number
  cross_kv_ms: number
  decode_ms: number
  align_ms: number
  diarize_ms: number
}

export interface Transcript {
  task: string
  language: string
  language_probability: number
  duration: number
  processing_ms: number
  rtf: number
  timings?: StageTimings
  text: string
  segments: TranscriptSegment[]
  /** Present when `opts.format` was requested (e.g. `srt`, `vtt`, `csv`, `html`, `ass`, `jsonl`). */
  formatted?: string
}

export interface StreamUpdate {
  confirmedText: string
  tentativeText: string
  tentativeChanged: boolean
  audioCursorMs: number
}

function integer(name: string, value: number, min = 0, max = 0xffffffff): number {
  if (!Number.isInteger(value) || value < min || value > max)
    throw new RangeError(name + ' must be an integer from ' + min + ' through ' + max)
  return value
}

function float(name: string, value: number): number {
  if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value)) || value < 0)
    throw new RangeError(name + ' must be a finite nonnegative float32')
  return value
}

function checkAudio(sampleRate: number, channels: number) {
  integer('sampleRate', sampleRate, 1)
  integer('channels', channels, 1, 255)
}

// Layout of zsr_transcribe_options_v1 on 64-bit platforms (96 bytes):
// 0:  u32 size (96)
// 4:  u8 task, beam_size, use_vad, dynamic_audio_ctx, word_timestamps, diarize, temperature_fallback, without_timestamps
// 12: f32 temperature
// 16: u32 threads
// 24: ptr language
// 32: ptr prompt
// 40: ptr hotwords
// 48: ptr redact
// 56: ptr draft_model
// 64: u32 speakers, best_of
// 72: f32 repetition_penalty
// 76: u8 highpass, normalize, no_condition_on_prev, padding
// 80: f32 patience, hotword_boost
// 88: u32 vad_min_silence_ms, vad_speech_pad_ms
function packOptions(opts?: TranscribeOptions): { buf: Uint8Array, refs: Uint8Array[] } {
  const buf = new Uint8Array(112)
  const view = new DataView(buf.buffer)
  const refs: Uint8Array[] = []

  view.setUint32(0, buf.byteLength, true)
  const seed = opts?.seed ?? 0n
  if (seed < 0n || seed > 0xffffffffffffffffn) throw new RangeError('Invalid seed')
  view.setBigUint64(96, seed, true)
  view.setUint32(104, opts?.format ? 0 : 1, true)
  view.setUint32(108, integer('trackId', opts?.trackId ?? 0), true)
  buf[4] = opts?.task === 'translate' ? 1 : 0
  integer('maxLineWidth', opts?.maxLineWidth ?? 42)
  integer('maxWordsPerCue', opts?.maxWordsPerCue ?? 0)
  buf[5] = integer('beamSize', opts?.beamSize ?? 1, 1, 8)
  buf[6] = (opts?.useVad ?? true) ? 1 : 0
  buf[7] = (opts?.dynamicAudioCtx ?? true) ? 1 : 0
  buf[8] = (opts?.wordTimestamps || opts?.format === 'ass' || !!opts?.maxWordsPerCue) ? 1 : 0
  buf[9] = (opts?.diarize ?? false) ? 1 : 0
  buf[10] = (opts?.temperatureFallback ?? true) ? 1 : 0
  buf[11] = (opts?.withoutTimestamps ?? false) ? 1 : 0
  view.setFloat32(12, float('temperature', opts?.temperature ?? 0.0), true)
  view.setUint32(16, integer('threads', opts?.threads ?? 4, 1), true)

  const setCStr = (offset: number, s?: string) => {
    if (!s) return
    const bytes = encoder.encode(`${s}\0`)
    refs.push(bytes)
    view.setBigUint64(offset, BigInt(ptr(bytes)), true)
  }

  setCStr(24, opts?.language)
  setCStr(32, opts?.prompt)
  if (opts?.hotwords && opts.hotwords.length > 0) setCStr(40, opts.hotwords.join(','))
  if (opts?.redact && opts.redact.length > 0) setCStr(48, opts.redact.join(','))
  if (opts?.draftModel) {
    view.setBigUint64(56, opts.draftModel.rawHandle, true)
  }
  view.setUint32(64, integer('speakers', opts?.speakers ?? 0), true)
  view.setUint32(68, integer('bestOf', opts?.bestOf ?? 1, 1, 32), true)
  view.setFloat32(72, float('repetitionPenalty', opts?.repetitionPenalty ?? 1.0), true)
  buf[76] = (opts?.highpass ?? false) ? 1 : 0
  buf[77] = (opts?.normalize ?? false) ? 1 : 0
  buf[78] = (opts?.conditionOnPreviousText ?? true) ? 0 : 1
  const patience = float('patience', opts?.patience ?? 1)
  if (patience < 1 || patience > 10) throw new RangeError('patience must be between 1 and 10')
  view.setFloat32(80, patience, true)
  view.setFloat32(84, float('hotwordBoost', opts?.hotwordBoost ?? 0.0), true)
  view.setUint32(88, integer('vadMinSilenceMs', opts?.vadMinSilenceMs ?? 0), true)
  view.setUint32(92, integer('vadSpeechPadMs', opts?.vadSpeechPadMs ?? 0), true)
  return { buf, refs }
}

function readResult(resPtr: bigint, opts?: TranscribeOptions): Transcript {
  try {
    // ResultC layout:
    // 0: text ptr, 8: text_len, 16: lang ptr, 24: lang_len, 32: json ptr, 40: json_len
    const p = Number(resPtr) as any
    const jsonPtr = read.ptr(p, 32)
    const jsonLen = Number(read.u64(p, 40))
    const rawJson = new CString(jsonPtr, 0, jsonLen).toString()
    const tr = JSON.parse(rawJson) as Transcript
    if (opts?.format) {
      const fBytes = encoder.encode(opts.format)
      const outPtr = new BigUint64Array(1)
      const outLen = new BigUint64Array(1)
      checkStatus(
        lib.symbols.zsr_result_format_v1(
          p,
          ptr(fBytes),
          fBytes.byteLength,
          opts.maxLineWidth ?? 42,
          opts.maxWordsPerCue ?? 0,
          ptr(outPtr),
          ptr(outLen),
        ),
      )
      tr.formatted = takeOwnedString(outPtr, outLen)
    }
    return tr
  }
  finally {
    lib.symbols.zsr_result_free_v1(Number(resPtr) as any)
  }
}

function readStreamUpdate(updPtr: bigint): StreamUpdate {
  try {
    // StreamUpdateC layout:
    // 0: confirmed ptr, 8: confirmed_len, 16: tentative ptr, 24: tentative_len, 32: audio_cursor_ms
    const p = Number(updPtr) as any
    const cPtr = read.ptr(p, 0)
    const cLen = Number(read.u64(p, 8))
    const tPtr = read.ptr(p, 16)
    const tLen = Number(read.u64(p, 24))
    const cursor = Number(lib.symbols.zsr_stream_update_time_ms_v1(p))
    return {
      confirmedText: cLen > 0 ? new CString(cPtr, 0, cLen).toString() : '',
      tentativeText: tLen > 0 ? new CString(tPtr, 0, tLen).toString() : '',
      tentativeChanged: lib.symbols.zsr_stream_update_changed_v1(p),
      audioCursorMs: cursor,
    }
  }
  finally {
    lib.symbols.zsr_stream_update_free_v1(Number(updPtr) as any)
  }
}

export class SpeechModel {
  private handle: bigint

  private constructor(handle: bigint) {
    this.handle = handle
  }

  get rawHandle(): bigint {
    if (this.handle === 0n) throw new Error('SpeechModel has already been freed')
    return this.handle
  }

  /** Load a Whisper model from disk (`.bin` GGML, `.gguf` GGUF, or `.safetensors`). */
  static loadFile(path: string): SpeechModel {
    const pBytes = encoder.encode(path)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_model_load_file_v1(ptr(pBytes), pBytes.byteLength, ptr(out)))
    return new SpeechModel(out[0]!)
  }

  /** Load a Whisper model from an in-memory buffer. */
  static loadBytes(bytes: Uint8Array, pathHint = 'model.bin', vocabJson?: Uint8Array): SpeechModel {
    const hintBytes = encoder.encode(pathHint)
    const out = new BigUint64Array(1)
    if (vocabJson)
      checkStatus(lib.symbols.zsr_model_load_bytes_with_vocab_v1(ptr(bytes), bytes.byteLength, ptr(hintBytes), hintBytes.byteLength, ptr(vocabJson), vocabJson.byteLength, ptr(out)))
    else
      checkStatus(lib.symbols.zsr_model_load_bytes_v1(ptr(bytes), bytes.byteLength, ptr(hintBytes), hintBytes.byteLength, ptr(out)))
    return new SpeechModel(out[0]!)
  }

  /** Create a tiny synthetic Whisper model for fast testing & CI without external weights. */
  static synthetic(): SpeechModel {
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_model_new_synthetic_v1(ptr(out)))
    return new SpeechModel(out[0]!)
  }

  /** Attach a trained LoRA `.safetensors` adapter onto this model; returns attached adapter count. */
  attachLoraFile(path: string): number {
    const pBytes = encoder.encode(path)
    const outCount = new Uint32Array(1)
    checkStatus(lib.symbols.zsr_model_attach_lora_file_v1(Number(this.rawHandle) as any, ptr(pBytes), pBytes.byteLength, ptr(outCount)))
    return outCount[0]!
  }

  /** Return model hyperparameters & detected Whisper preset name. */
  info(): ModelInfo {
    const outPtr = new BigUint64Array(1)
    const outLen = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_model_info_v1(Number(this.rawHandle) as any, ptr(outPtr), ptr(outLen)))
    return JSON.parse(takeOwnedString(outPtr, outLen)) as ModelInfo
  }

  /** Quantize and save this model to GGML (`.bin`/`.ggml`) or 32-byte-aligned GGUF v3 (`.gguf`). */
  save(path: string, qtype: QuantType = 'q8_0'): void {
    const pBytes = encoder.encode(path)
    const qBytes = encoder.encode(qtype)
    checkStatus(lib.symbols.zsr_model_save_v1(Number(this.rawHandle) as any, ptr(pBytes), pBytes.byteLength, ptr(qBytes), qBytes.byteLength))
  }

  /** Transcribe any audio file on disk (WAV, FLAC, MP3, OGG, Opus, M4A, AAC, WebM, AIFF). */
  transcribeFile(path: string, opts?: TranscribeOptions): Transcript {
    const pBytes = encoder.encode(path)
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_transcribe_file_v1(Number(this.rawHandle) as any, ptr(pBytes), pBytes.byteLength, ptr(buf), ptr(out)))
    void refs
    return readResult(out[0]!, opts)
  }

  /** Fill a borrowed buffer synchronously. Return 0 at EOF or throw to cancel.
   * With onSegment the return value is a summary with no retained segments. */
  transcribeReader(readInto: (buffer: Uint8Array) => number, opts?: TranscribeOptions,
    onSegment?: (segment: Pick<TranscriptSegment, 'id' | 'text' | 'start' | 'end'>) => boolean | void): Transcript {
    if (onSegment && opts?.format) throw new TypeError('Segment delivery cannot retain a formatted transcript')
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    let failure: unknown
    const pull = new JSCallback((_, dest, capacity) => {
      try {
        const n = readInto(new Uint8Array(toArrayBuffer(dest, 0, capacity)))
        if (!Number.isInteger(n) || n < 0 || n > capacity) throw new RangeError('Invalid reader byte count')
        return n
      }
      catch (e) {
        failure = e
        return 0xffffffff
      }
    }, { args: [FFIType.ptr, FFIType.ptr, FFIType.u32], returns: FFIType.u32 })
    let emit: JSCallback | undefined
    try {
      if (onSegment) emit = new JSCallback((_, data, len) => {
        try { return onSegment(JSON.parse(new CString(data, 0, Number(len)).toString())) !== false }
        catch (e) { failure = e; return false }
      }, { args: [FFIType.ptr, FFIType.ptr, FFIType.u64], returns: FFIType.bool })
      const status = lib.symbols.zsr_transcribe_reader_v1(Number(this.rawHandle) as any, null, pull.ptr, emit?.ptr ?? null, ptr(buf), ptr(out))
      void refs
      if (failure !== undefined) throw failure
      checkStatus(status)
      return readResult(out[0]!, opts)
    }
    finally {
      emit?.close()
      pull.close()
    }
  }

  /** Transcribe any in-memory audio file bytes. */
  transcribeBytes(bytes: Uint8Array, opts?: TranscribeOptions): Transcript {
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_transcribe_bytes_v1(Number(this.rawHandle) as any, ptr(bytes), bytes.byteLength, ptr(buf), ptr(out)))
    void refs
    return readResult(out[0]!, opts)
  }

  /** Transcribe raw float32 PCM samples at arbitrary sample rate and channel count. */
  transcribePcm(samples: Float32Array, sampleRate = 16000, channels = 1, opts?: TranscribeOptions): Transcript {
    checkAudio(sampleRate, channels)
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_transcribe_pcm_f32_v1(Number(this.rawHandle) as any, ptr(samples), samples.length, sampleRate, channels, ptr(buf), ptr(out)))
    void refs
    return readResult(out[0]!, opts)
  }

  /** Transcribe raw 16-bit signed little-endian PCM (`Int16Array`) directly via SIMD ingest. */
  transcribePcmS16(samples: Int16Array, sampleRate = 16000, channels = 1, opts?: TranscribeOptions): Transcript {
    checkAudio(sampleRate, channels)
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_transcribe_pcm_s16le_v1(Number(this.rawHandle) as any, ptr(samples), samples.length, sampleRate, channels, ptr(buf), ptr(out)))
    void refs
    return readResult(out[0]!, opts)
  }

  /** Detect the spoken language of encoded audio bytes. */
  detectLanguage(bytes: Uint8Array): { language: string, probability: number } {
    const outPtr = new BigUint64Array(1)
    const outLen = new BigUint64Array(1)
    const outProb = new Float32Array(1)
    checkStatus(lib.symbols.zsr_detect_language_bytes_v1(Number(this.rawHandle) as any, ptr(bytes), bytes.byteLength, ptr(outPtr), ptr(outLen), ptr(outProb)))
    return { language: takeOwnedString(outPtr, outLen), probability: outProb[0]! }
  }

  /** Create a real-time LocalAgreement-N streaming session backed by this model. */
  createStream(stepMsOrOpts: number | StreamOptions = 1000): StreamSession {
    const out = new BigUint64Array(1)
    if (typeof stepMsOrOpts === 'number') {
      checkStatus(lib.symbols.zsr_stream_new_v1(Number(this.rawHandle) as any, integer('stepMs', stepMsOrOpts, 1), ptr(out)))
    }
    else {
      const langBytes = stepMsOrOpts.language ? encoder.encode(`${stepMsOrOpts.language}\0`) : null
      checkStatus(
        lib.symbols.zsr_stream_new_ex_v1(
          Number(this.rawHandle) as any,
          integer('stepMs', stepMsOrOpts.stepMs ?? 1000, 1),
          integer('agreementN', stepMsOrOpts.agreementN ?? 2, 2, 8),
          integer('silenceCommitMs', stepMsOrOpts.silenceCommitMs ?? 1200),
          integer('threads', stepMsOrOpts.threads ?? 4, 1),
          langBytes ? ptr(langBytes) : 0,
          ptr(out),
        ),
      )
      void langBytes
      const handle = Number(out[0]) as any
      try {
        const categories = stepMsOrOpts.redact?.join(',') ?? ''
        if (categories.includes('\0')) throw new RangeError('Invalid redaction category')
        const list = encoder.encode(categories + '\0')
        checkStatus(lib.symbols.zsr_stream_configure_v1(handle, ptr(list), stepMsOrOpts.changesOnly ?? false, stepMsOrOpts.silenceRmsThreshold ?? 0.0001))
      }
      catch (err) {
        lib.symbols.zsr_stream_free_v1(handle)
        throw err
      }
    }
    return new StreamSession(out[0]!)
  }

  free(): void {
    if (this.handle !== 0n) {
      lib.symbols.zsr_model_free_v1(Number(this.handle) as any)
      this.handle = 0n
    }
  }

  [Symbol.dispose](): void {
    this.free()
  }
}

export class StreamSession {
  reset(): void {
    if (this.handle === 0n) throw new Error('Stream is closed')
    lib.symbols.zsr_stream_reset_v1(Number(this.handle) as any)
  }

  private handle: bigint

  constructor(handle: bigint) {
    this.handle = handle
  }

  pushPcm(samples16k: Float32Array): StreamUpdate {
    if (this.handle === 0n) throw new Error('StreamSession has already been freed')
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_stream_push_pcm_f32_v1(Number(this.handle) as any, ptr(samples16k), samples16k.length, ptr(out)))
    return readStreamUpdate(out[0]!)
  }

  /** Push raw 16-bit signed little-endian PCM (`Int16Array`) at any sample rate/channel count via SIMD ingest. */
  pushPcmS16(samples: Int16Array, sampleRate = 16000, channels = 1): StreamUpdate {
    checkAudio(sampleRate, channels)
    if (this.handle === 0n) throw new Error('StreamSession has already been freed')
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_stream_push_pcm_s16le_v1(Number(this.handle) as any, ptr(samples), samples.length, sampleRate, channels, ptr(out)))
    return readStreamUpdate(out[0]!)
  }

  flush(): StreamUpdate {
    if (this.handle === 0n) throw new Error('StreamSession has already been freed')
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_stream_flush_v1(Number(this.handle) as any, ptr(out)))
    return readStreamUpdate(out[0]!)
  }

  free(): void {
    if (this.handle !== 0n) {
      lib.symbols.zsr_stream_free_v1(Number(this.handle) as any)
      this.handle = 0n
    }
  }

  [Symbol.dispose](): void {
    this.free()
  }
}

type WorkerOptions = Omit<TranscribeOptions, 'draftModel'>

/** One worker owns its model and live session. Await each operation before
 * submitting the next chunk. Overlapping submissions fail before copying PCM. */
export class SpeechWorker {
  private readonly worker = new Worker(new URL('./worker.ts', import.meta.url))
  private pending?: { resolve: (result: any) => void, reject: (error: Error) => void }
  private closing?: Promise<void>
  private finishClose?: () => void
  private stopped = false

  private constructor() {
    this.worker.onmessage = ({ data }) => {
      const call = this.pending
      this.pending = undefined
      if (data.closed) this.stop()
      else if (data.error !== undefined) call?.reject(new Error(data.error))
      else call?.resolve(data.value)
      if (this.closing && !this.stopped) this.worker.postMessage({ op: 'close' })
    }
    this.worker.onerror = (event) => {
      this.pending?.reject(new Error(event.message || 'Speech worker failed'))
      this.pending = undefined
      this.stop()
    }
  }

  static async loadFile(path: string): Promise<SpeechWorker> {
    return this.start(path)
  }

  static async synthetic(): Promise<SpeechWorker> {
    return this.start()
  }

  private static async start(path?: string): Promise<SpeechWorker> {
    const client = new SpeechWorker()
    try {
      await client.call('init', path)
      return client
    }
    catch (e) {
      await client.close()
      throw e
    }
  }

  private call<T>(op: string, ...args: unknown[]): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      if (this.closing || this.stopped) throw new Error('Speech worker is closed')
      if (this.pending) throw new Error('Speech worker is busy, await the previous operation')
      this.worker.postMessage({ op, args })
      this.pending = { resolve, reject }
    })
  }

  transcribeFile(path: string, opts?: WorkerOptions): Promise<Transcript> {
    return this.call('file', path, opts)
  }

  transcribeBytes(bytes: Uint8Array, opts?: WorkerOptions): Promise<Transcript> {
    return this.call('bytes', bytes, opts)
  }

  transcribePcm(samples: Float32Array, sampleRate = 16000, channels = 1, opts?: WorkerOptions): Promise<Transcript> {
    return this.call('pcm', samples, sampleRate, channels, opts)
  }

  createStream(opts?: StreamOptions): Promise<void> {
    return this.call('stream', opts)
  }

  pushPcm(samples16k: Float32Array): Promise<StreamUpdate> {
    return this.call('push', samples16k)
  }

  pushPcmS16(samples: Int16Array, rate = 16000, channels = 1): Promise<StreamUpdate> {
    return this.call('push16', samples, rate, channels)
  }

  flush(): Promise<StreamUpdate> { return this.call('flush') }
  reset(): Promise<void> { return this.call('reset') }

  private stop(): void {
    this.stopped = true
    this.worker.terminate()
    this.finishClose?.()
  }

  close(): Promise<void> {
    if (this.stopped) return Promise.resolve()
    return this.closing ??= new Promise<void>((resolve) => {
      this.finishClose = resolve
      if (!this.pending) this.worker.postMessage({ op: 'close' })
    })
  }

  [Symbol.asyncDispose](): Promise<void> { return this.close() }
}
