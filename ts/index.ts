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

import { languageNames, languageProxies, formatNames } from './catalog.ts'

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
  zsr_effective_threads_v1: { args: [], returns: FFIType.u32 },
  zsr_stream_adaptive_endpoint_v1: { args: [FFIType.ptr, FFIType.bool], returns: FFIType.i32 },
  zsr_detect_language_ex_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u32, FFIType.bool, FFIType.bool, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_detect_language_scan_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u32, FFIType.bool, FFIType.bool, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_max_threads_v1: { args: [], returns: FFIType.u32 },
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
  zsr_validate_options_v1: { args: [FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_transcribe_pcm_f32_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u8, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_transcribe_pcm_s16le_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u8, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_result_format_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.u32, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_detect_language_bytes_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },
  zsr_result_free_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zsr_stream_lock_language_v1: { args: [FFIType.ptr, FFIType.bool], returns: FFIType.i32 },
  zsr_stream_configure_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.bool, FFIType.f32], returns: FFIType.i32 },
  zsr_stream_redaction_flags_v1: { args: [FFIType.ptr, FFIType.u32], returns: FFIType.i32 },
  zsr_stream_reset_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zsr_options_layout_v1: { args: [FFIType.ptr,FFIType.u64], returns: FFIType.u64 },
  zsr_stream_update_start_ms_v1: {args:[FFIType.ptr], returns:FFIType.u64},
  zsr_stream_update_reason_v1: {args:[FFIType.ptr], returns:FFIType.u32},
  zsr_stream_diagnostics_v1: {args:[FFIType.ptr,FFIType.ptr], returns:FFIType.i32},
  zsr_stream_pending_v1: {args:[FFIType.ptr], returns:FFIType.bool},
  zsr_stream_frame_remaining_v1: {args:[FFIType.ptr], returns:FFIType.u32},
  zsr_stream_silence_ms_v1: {args:[FFIType.ptr], returns:FFIType.u32},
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
  const native = dlopen(found, symbols)
  if (native.symbols.zsr_max_threads_v1() !== maxThreads) {
    native.close()
    throw new Error('Native thread limit differs from the installed binding')
  }
  return native
}

// Discovery remains usable with a standalone CLI and no FFI library.
let loaded: ReturnType<typeof load> | undefined
const lib = { get symbols() { return (loaded ??= load()).symbols } }
export const maxThreads = 8
export function effectiveThreads() { return lib.symbols.zsr_effective_threads_v1() }
const encoder = new TextEncoder()

export const Status = {
  ok: 0,
  invalidArgument: 1,
  ioError: 2,
  invalidAudio: 3,
  invalidModel: 4,
  outOfMemory: 5,
  unsupported: 6,
  cancelled: 7,
  recognitionFailed: 8,
} as const

export class SpeechError extends Error {
  override name = 'SpeechError'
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
    const detail = lastError()
    if (detail === 'StreamFormatChanged') throw optionError(detail)
    if (detail === 'TruncatedPcmFrame') throw optionError(detail, 'Incomplete PCM frame. Push the remaining samples at the same rate and channel count or reset the stream.')
    throw new SpeechError(status, detail)
  }
}

function takeOwnedString(outPtr: BigUint64Array, outLen: BigUint64Array): string {
  const handle = outPtr[0]!
  const p = Number(handle)
  const len = Number(outLen[0]!)
  try {
    return p && len ? new CString(p as any, 0, len).toString() : ''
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
  multilingual: boolean
  language_count: number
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

export type OutputFormat = 'txt' | 'json' | 'verbose_json' | 'jsonl' | 'md' | 'html' | 'srt' | 'vtt' | 'tsv' | 'tsv_speakers' | 'csv' | 'lrc' | 'ass'
type CatalogFormat = typeof formatNames[number]
type MixedCase<S extends string> = S extends `${infer Head}${infer Tail}`
  ? `${Lowercase<Head> | Uppercase<Head>}${MixedCase<Tail>}` : ''
export type InputFormat = MixedCase<CatalogFormat>
type StreamingReaderOptions = Omit<TranscribeOptions, 'format'> & { format?: never }

interface MaskOptions {
  /** Reject qualifiers the model would ignore. */
  strictLanguage?: boolean
  redactSpokenDigits?: boolean
  redactCardCodes?: boolean
  redactPartialSsn?: boolean
  redactBirthCuesOnly?: boolean
  redactInternalMailboxes?: boolean
  redactPartialCard?: boolean
  redactPreserveQuantities?: boolean
}
export interface TranscribeOptions extends MaskOptions {
  groupRedactions?: boolean
  strictWave?: boolean
  noSpeechThreshold?: number
  compressionRatioThreshold?: number
  logprobThreshold?: number
  seed?: bigint
  trackId?: number
  task?: 'transcribe' | 'translate'
  beamSize?: number
  bestOf?: number
  patience?: number
  useVad?: boolean
  vadMinSilenceMs?: number
  vadSpeechPadMs?: number
  /** Encode only the speech plus 2 s: at least 3 s on English-only models, at least 8 s on small and larger multilingual models. Multilingual tiny, base and large-v3-turbo always use the full 30 s window. Default true. */
  dynamicAudioCtx?: boolean
  /** Align words from cross-attention. Works with or without decoder timing tokens. */
  wordTimestamps?: boolean
  /** Suppress decoder timestamp tokens while retaining segment bounds and optional alignment. */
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
  format?: InputFormat
  maxLineWidth?: number
  maxWordsPerCue?: number
}

export interface StreamOptions extends MaskOptions {
  lockLanguage?: boolean
  redact?: string[]
  changesOnly?: boolean
  silenceRmsThreshold?: number
  /** Library minimum 1 ms. The CLI uses 200..24000 ms within context. */
  stepMs?: number
  agreementN?: number
  /** Zero disables commits. Positive durations have a 125 ms minimum. */
  silenceCommitMs?: number
  /** Defaults to adaptive unless an explicit silence interval is supplied. */
  endpoint?: 'fixed' | 'adaptive'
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
  redaction_continuation?: boolean
  display_end_ms?: number
  confidence_version?: 1
  /** Combined warning bits. Bit 128 marks uncertain wording in this caption. */
  warning_flags?: number
  candidate_margin?: number | null
  confidence_available?: boolean
  confidence_logprob?: number | null
  avg_logprob: number
  compression_ratio: number
  no_speech_prob: number
  words?: WordTiming[]
}

export type SegmentEvent = Pick<TranscriptSegment, 'display_end_ms' | 'redaction_continuation' | 'no_speech_prob' | 'compression_ratio' | 'id' | 'text' | 'start' | 'end' | 'speaker' | 'confidence_version' | 'warning_flags' | 'candidate_margin' | 'confidence_available' | 'confidence_logprob' | 'avg_logprob' | 'words'>

export interface StageTimings {
  wall_ms: number
  input_ms: number
  queue_ms: number
  dispatch_ms: number
  reacquire_ms: number
  publish_ms: number
  inference_ms: number
  vad_ms: number
  mel_ms: number
  encode_ms: number
  cross_kv_ms: number
  decode_ms: number
  align_ms: number
  diarize_ms: number
  draft_ms: number
  expanded_ms: number
  expanded_passes: number
  joint_searches: number
  joint_beam_size: number
  expanded_encode_ms: number
  expanded_decode_ms: number
  early_boundary_retries: number
  implausible_text_retries: number
  quality_retries: number
  loop_retries: number
  detached_tail_expansions: number
  command_retries: number
  search_disagreements: number
  count_disagreements: number
  uncertain_commands: number
  expanded_sampling_schedules: number
  expanded_beam_size: number
  expanded_best_of: number
  expanded_initial_temperature: number
  windows?: {
    /** At most the first eight drops. Both positions use the 16 kHz sample clock. */
    discards: { start_sample: number, samples: number, reason: 'silent' | 'transient' | 'stationary' | 'short' | 'empty' }[]
    discarded_windows: number
    active_frames: number
    /** Subset of active 10 ms hops recovered around faint speech. */
    faint_frames: number
    activity_without_text: boolean
    recovered_short: boolean
    copied_bytes: number
    peak_pcm_bytes: number
    /** Detected regions amplified only for recognition. */
    quiet_regions: number
    /** Retained capacity of the separate level adjustment buffer. */
    level_scratch_bytes: number
    relocated_pcm_bytes: number
    score_copy_bytes: number
    flag_copy_bytes: number
    omitted_discards: number
    warned_ms: number
    confirmed_openings: number
    disputed_openings: number
    connected_checks: number
    connected_repairs: number
    ending_checks: number
    confirmed_endings: number
    /** Searches, final words kept together and phrases recovered across a pause. */
    boundary_checks: number
    continued_endings: number
    resumed_phrases: number
    quality_checks: number
    confirmed_recoveries: number
    spelling_checks: number
    spelling_revisions: number
    lexical_checks: number
    lexical_revisions: number
    /** Full-context checks after an uncertain short sentence, and accepted revisions. */
    context_checks: number
    context_revisions: number
    omitted_candidates: number
    last_discard: { start_sample: number, samples: number, reason: 'silent' | 'transient' | 'stationary' | 'short' | 'empty' } | null
    candidates: { start_ms: number, duration_ms: number, words: number, opening_words: number, lexical_tokens: number, beam: number, score: number | null }[]
    opening_end_ms: number | null
    opening_probability: number | null
    warning_events: number
    capped_searches: number
    decoded_samples: number
    retry_count: number
    recoveries: number
    short_samples: number
    stationary_samples: number
    silent_samples: number
    transient_samples: number
    empty_samples: number
  }
  low_confidence_windows: number
  retry_ms: number
  other_ms: number
}

export interface Transcript {
  task: string
  language: string
  language_probability: number
  duration: number
  processing_ms: number
  rtf: number
  speaker_stats?: { requested: number; usable_windows: number; ambiguous_windows?: number; clusters: number; assigned: number; unlabeled_segment_ms: number }
  timings?: StageTimings
  text: string
  segment_count: number
  words?: WordTiming[]
  segments: TranscriptSegment[]
  /** Present when `opts.format` was requested (e.g. `srt`, `vtt`, `csv`, `html`, `ass`, `jsonl`). */
  formatted?: string
}

export type DetectionOptions = Pick<TranscribeOptions, 'threads' | 'trackId' | 'highpass' | 'normalize'>
export type ReaderSummary = Omit<Transcript, 'text' | 'segments' | 'words' | 'formatted'> & { text: '', segments: [] }
export interface StreamUpdate {
  /** Append verbatim. Includes the separator when one is needed. */
  confirmedText: string
  tentativeText: string
  tentativeChanged: boolean
  audioCursorMs: number
  reason: typeof reasons[number] | 'buffering' | 'idle'
  inputFormat?: string
  pendingStage?: 'frame' | 'resampler' | 'recognizer' | 'redaction'
  generation?: number
  requestedSilenceMs?: number
  sourceFrames?: number
  recognizerSamples?: number
  maskFlags?: number
  silenceClamped?: boolean
  endpoint?: 'disabled' | 'adaptive' | 'fixed'
  effectiveSilenceMs?: number
  spanStartMs: number
  pendingTail: boolean
  remainingFrameSamples: number
}

function integer(name: string, value: number, min = 0, max = 0xffffffff): number {
  if (!Number.isInteger(value) || value < min || value > max)
    throw new RangeError(name + ' must be an integer from ' + min + ' through ' + max + ', received ' + (typeof value === 'number' ? String(value) : typeof value))
  return value
}

function float(name: string, value: number): number {
  if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value)) || value < 0 || (value > 0 && Math.abs(Math.fround(value)) < 2 ** -126))
    throw optionError('InvalidFloat', name + ' must be a finite nonnegative float32')
  return value
}

function checkAudio(sampleRate: number, channels: number) {
  integer('sampleRate', sampleRate, 1)
  integer('channels', channels, 1, 255)
}

// 64-bit zsr_quality_options_v1 embeds the 96-byte v1 options at offset 0.
// 0:  u32 size (136)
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
// 96: u64 seed, u32 result_mode, track_id
// 112: u32 present, reserved
function cString(value: string | undefined): void {
  if (value !== undefined && (typeof value !== 'string' || value.includes('\0')))
    throw new RangeError('Expected a string without embedded NUL characters')
  if (value !== undefined && /[\uD800-\uDFFF]/u.test(value))
    throw optionError('InvalidUtf16','Expected a well-formed Unicode string')
}

function maskList(opts?: StreamOptions | TranscribeOptions) {
  return opts?.redact?.flatMap(category => category.split(/[,;]/).map(v => v.trim().toLowerCase())).join(',') ?? ''
}
function maskFlags(opts?: MaskOptions) {
  return Number(!!opts?.redactSpokenDigits) | Number(!!opts?.redactCardCodes) << 1 |
    Number(!!opts?.redactPartialSsn) << 7 | Number(!!opts?.redactBirthCuesOnly) << 8 |
    Number(!!opts?.redactInternalMailboxes) << 9 | Number(!!opts?.redactPartialCard) << 10 |
    Number(!!opts?.redactPreserveQuantities) << 11
}
function validateBooleans(opts?: object) {
  if (!opts) return
  const options = opts as Record<string, unknown>
  for (const key of ['strictLanguage','useVad','dynamicAudioCtx','wordTimestamps','withoutTimestamps','diarize','temperatureFallback','highpass','normalize','conditionOnPreviousText','redactSpokenDigits','redactCardCodes','redactPartialSsn','redactBirthCuesOnly','redactInternalMailboxes','redactPartialCard','redactPreserveQuantities','requireTransfer','groupRedactions','strictWave','lockLanguage','changesOnly','transfer']) {
    if (options[key] !== undefined && typeof options[key] !== 'boolean') throw new TypeError(key + ' must be a boolean')
  }
}
const commonKeys = ['redact','redactCardCodes','redactSpokenDigits','redactPartialSsn','redactBirthCuesOnly',
  'redactInternalMailboxes','redactPartialCard','redactPreserveQuantities','threads','language','strictLanguage']
const streamKeys = new Set([...commonKeys,'stepMs','agreementN','changesOnly','lockLanguage','silenceCommitMs','endpoint','silenceRmsThreshold'])
const transferKeys = new Set(['transfer','requireTransfer'])
const batchKeys = new Set([...commonKeys,...transferKeys,'draftModel','groupRedactions','strictWave','noSpeechThreshold',
  'compressionRatioThreshold','logprobThreshold','seed','trackId','task','beamSize','bestOf','patience','useVad','vadMinSilenceMs',
  'vadSpeechPadMs','dynamicAudioCtx','wordTimestamps','withoutTimestamps','diarize','speakers','temperatureFallback',
  'temperature','repetitionPenalty','highpass','normalize','conditionOnPreviousText','prompt','hotwords','hotwordBoost',
  'format','maxLineWidth','maxWordsPerCue'])
function validateKeys(opts:object|undefined, keys:Set<string>) {
  if (opts === undefined) return
  if (!opts || typeof opts !== 'object' || Array.isArray(opts)) throw optionError('InvalidOptions')
  const proto = Object.getPrototypeOf(opts)
  if (proto !== null && proto !== Object.prototype) throw optionError('InvalidOptions','Use a plain options record')
  for (const name of Reflect.ownKeys(opts)) {
    const prop = Object.getOwnPropertyDescriptor(opts,name)!
    if (typeof name !== 'string' || !prop.enumerable || !('value' in prop))
      throw optionError('InvalidOptions','Options must be enumerable string data properties')
  }
  const aliases:Record<string,string> = {mask:'redact',redaction:'redact',speaker:'speakers',peakNormalize:'normalize'}
  for (const [key,value] of Object.entries(opts)) {
    if (!keys.has(key)) {
      const suggestion = Object.hasOwn(aliases,key) ? aliases[key]! : key.replace(/_([a-z])/g,(_,c:string)=>c.toUpperCase())
      throw optionError('UnsupportedOption','Unsupported option '+key+(keys.has(suggestion)?'. Use '+suggestion:''))
    }
    if (value === null) throw optionError('InvalidOption',key+' cannot be null')
  }
  const flags = opts as TransferOptions
  if (flags.transfer === false && flags.requireTransfer === true) throw optionError('ConflictingTransfer','transfer is false but requireTransfer is true')
}
function validateStrings(opts?: StreamOptions | TranscribeOptions, stream=false): void {
  validateKeys(opts,stream?streamKeys:batchKeys)
  validateBooleans(opts)
  if (opts?.redact !== undefined && !Array.isArray(opts.redact)) throw new TypeError('redact must be an array')
  cString(opts?.language)
  for (const category of opts?.redact ?? []) {
    if (typeof category !== 'string') throw new TypeError('Expected a redaction category')
    cString(category)
    for (const part of category.split(/[,;]/).map(v => v.trim()))
      if (!/^(all|email|phone|ssn|card|credit_card|ip|url|link|dob|date_of_birth)$/i.test(part)) throw new RangeError('Unknown redaction category ' + part)
    if (!category.replace(/[,;\s]/g, '')) throw new RangeError('Empty redaction category')
  }
  const cats = maskList(opts).split(',')
  const policies = {redactPartialSsn:['ssn'], redactPartialCard:['card','credit_card'], redactBirthCuesOnly:['dob','date_of_birth'],
    redactInternalMailboxes:['email'], redactPreserveQuantities:['phone','ip']} as const
  if (opts?.language !== undefined) {
    const candidates = opts.language.split(',')
    for (const tag of candidates)
      if (recognitionLanguage(tag,opts.strictLanguage).code === 'auto' && candidates.length > 1) throw optionError('UnsupportedLanguage')
  }
  for (const [key,categories] of Object.entries(policies))
    if (opts?.[key as keyof typeof policies] && !cats.includes('all') && !categories.some(c=>cats.includes(c)))
      throw optionError('RedactionCategoryRequired',key+' requires '+categories.join(' or '))
  if (opts?.redactCardCodes && !cats.some(c => ['all','card','credit_card'].includes(c))) throw new RangeError('Card codes require card masking')
  if (opts?.redactSpokenDigits && !cats.some(c => ['all','card','credit_card','phone','ssn','ip','dob','date_of_birth'].includes(c))) throw new RangeError('Spoken digits require a numeric category')
}

function checkArray(op: string, input:unknown) {
  const expected = op==='pcm' || op==='push' ? Float32Array : op==='pcm16' || op==='push16' ? Int16Array : Uint8Array
  if (!(input instanceof expected)) throw new TypeError(op+' requires '+expected.name)
}
function validateSamples(input: Float32Array) {
  checkArray('pcm',input)
  if (input.some(v => !Number.isFinite(v))) throw optionError('InvalidAudio', 'Non-finite sample')
}
function checkKind(kind: InputKind) {
  if (kind !== 'container' && kind !== 'pcm') throw optionError('InvalidInputKind')
}

function synchronous<T>(value: T): T {
  if (typeof (value as any)?.then === 'function') {
    void Promise.resolve(value).catch(() => {})
    throw new TypeError('Reader and segment callbacks must return synchronously')
  }
  return value
}

function requireInput(value: ArrayBufferView | string) {
  if (typeof value === 'string' ? !value.length : !value.byteLength) throw new RangeError('Empty input')
}

function detectionArgs(opts?: DetectionOptions, worker = false): [number, number, boolean, boolean] {
  validateKeys(opts,new Set([...transferKeys,'trackId','threads','normalize','highpass']))
  if (!worker && opts && ('transfer' in opts || 'requireTransfer' in opts))
    throw optionError('WorkerOnly','Ownership options require a SpeechWorker')
  validateBooleans(opts)
  return [opts?.trackId === undefined ? 0 : integer('trackId', opts.trackId, 1),
    integer('threads', opts?.threads ?? 4, 1, maxThreads), !!opts?.highpass, !!opts?.normalize]
}

export type InputKind = 'pcm' | 'container'
function optionError(code: string, message = code) {
  return Object.assign(new RangeError(message), {code})
}

/** Resolve one hint to the language that transcripts report. Region and script subtags do not select a dialect, and `strict` rejects them. */
export function recognitionLanguage(tag:string,strict=false){
  const normalized=tag.trim().toLowerCase()
  const primary=normalized.split(/[-_]/)[0]!
  const code=normalized==='auto'?'auto':languageNames.find(pair=>pair.includes(primary))?.[0]
  if (!code) throw optionError('UnsupportedLanguage')
  if(primary!==normalized) {
    const parts=normalized.split(/[-_]/).slice(1)
    if(strict || primary.length>3 || (normalized.includes('_') && normalized.includes('-'))) throw optionError('UnsupportedLanguage')
    if (/^[a-z]{4}$/.test(parts[0]??'')) parts.shift()
    if (/^(?:[a-z]{2}|[0-9]{3})$/.test(parts[0]??'')) parts.shift()
    if(new Set(parts).size!==parts.length || parts.some(v=>!/^(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3})$/.test(v))) throw optionError('UnsupportedLanguage')
  }
  return {code,regionApplied:false as const,regionIgnored:primary!==normalized}
}

function validateModelOptions(opts: TranscribeOptions | undefined, kind: InputKind, model: ModelInfo) {
  checkKind(kind)
  validateOptions(opts)
  if (kind === 'pcm' && opts?.strictWave) throw optionError('WaveHeaderRequired','strictWave requires container input')
  if (kind === 'pcm' && opts?.trackId !== undefined)
    throw optionError('TrackNotFound', 'Raw PCM has no track ID')
  if (opts?.task === 'translate' && !model.multilingual) throw optionError('UnsupportedTask')
  for (const tag of opts?.language?.split(',') ?? []) {
    const { code } = recognitionLanguage(tag, opts?.strictLanguage)
    if (code === 'auto') return
    const index = languageNames.findIndex(pair => pair[0] === (languageProxies[code] ?? code))
    if (index >= (model.multilingual ? model.language_count : 1)) throw optionError('UnsupportedLanguage')
  }
}

function validateOptions(opts?: TranscribeOptions) {
  validateStrings(opts)
  if (opts?.hotwords !== undefined && !Array.isArray(opts.hotwords)) throw new TypeError('hotwords must be an array')
  if (opts?.groupRedactions && !opts.redact?.length) throw new RangeError('Grouping requires redaction categories')
  for (const [key, low, high] of [['noSpeechThreshold',0,1],['compressionRatioThreshold',2 ** -126,3.4028234663852886e38],['logprobThreshold',-3.4028234663852886e38,0]] as const) {
    const value = opts?.[key]
    if (value !== undefined && (!Number.isFinite(value) || value < low || value > high || (value !== 0 && Math.abs(Math.fround(value)) < 2 ** -126))) throw new RangeError('Invalid ' + key)
  }
  if (opts?.language !== undefined && !opts.language.trim()) throw optionError('UnsupportedLanguage')
  if (opts?.useVad === false && (opts.vadSpeechPadMs !== undefined || opts.vadMinSilenceMs !== undefined))
    throw optionError('VadRequired','VAD settings require useVad')
  if (opts?.hotwordBoost !== undefined && !opts.hotwords?.length) throw new RangeError('hotwordBoost requires phrases')
  if (opts?.diarize === false && opts.speakers !== undefined) throw new RangeError('Conflicting speaker settings')
  if (opts?.format !== undefined && (typeof opts.format !== 'string' ||
    !(formatNames as readonly string[]).includes(opts.format.toLowerCase())))
    throw new RangeError('Unsupported output format')
  if (opts?.wordTimestamps === false && (opts.maxWordsPerCue || /^(ass|ssa)$/i.test(opts.format ?? '')))
    throw optionError('ConflictingWordTimings', 'Requested captions require word timestamps')
  const temp = float('temperature', opts?.temperature ?? 0)
  const beam = opts?.beamSize ?? 1
  if (temp > 2) throw optionError('InvalidTemperature','temperature must be between 0 and 2')
  if (beam > 1 && temp > 0) throw optionError('BeamTemperatureConflict','Beam search requires zero temperature')
  if (beam === 1 && (opts?.patience ?? 1) !== 1) throw optionError('PatienceRequiresBeam','patience requires beamSize above one')
  if (temp === 0 && opts?.temperatureFallback === false && (opts.bestOf ?? 1) > 1)
    throw optionError('BestOfRequiresSampling','bestOf above one requires sampling or temperature fallback')
  if ((opts?.hotwordBoost ?? 0) > 100) throw new RangeError('Invalid hotwordBoost')
  if (opts?.trackId !== undefined) integer('trackId', opts.trackId, 1)
  cString(opts?.prompt)
  for (const word of opts?.hotwords ?? []) {
    if (typeof word !== 'string') throw new TypeError('Expected a hotword phrase')
    cString(word)
    if (!word.trim() || /[,;\n\r]/.test(word)) throw new RangeError('Hotwords must be nonempty phrases without commas, semicolons or line breaks')
  }
  if (opts?.task !== undefined && opts.task !== 'translate' && opts.task !== 'transcribe') throw new RangeError('Invalid task')
  if (opts?.repetitionPenalty !== undefined && !(opts.repetitionPenalty >= 1 && opts.repetitionPenalty <= 10)) throw new RangeError('Invalid repetitionPenalty')
  if (/^(ass|ssa)$/i.test(opts?.format ?? '') && ((opts?.maxLineWidth ?? 42) !== 42 || opts?.maxWordsPerCue))
    throw new RangeError('ASS does not support custom width or cue size')
  integer('maxLineWidth', opts?.maxLineWidth ?? 42, 0, 4096)
  integer('maxWordsPerCue', opts?.maxWordsPerCue ?? 0, 0, 4096)
  if ((opts?.maxWordsPerCue || (opts?.maxLineWidth !== undefined && opts.maxLineWidth !== 42)) &&
      !/^(srt|vtt|webvtt|html|htm)$/i.test(opts.format ?? ''))
    throw new RangeError('Caption controls require SRT, VTT or HTML')
  integer('beamSize', beam, 1, 8)
  integer('bestOf', opts?.bestOf ?? 1, 1, 32)
  integer('threads', opts?.threads ?? 4, 1, maxThreads)
  integer('speakers', opts?.speakers ?? 0, 0, 1024)
  integer('vadMinSilenceMs', opts?.vadMinSilenceMs ?? 0, 0, 60000)
  integer('vadSpeechPadMs', opts?.vadSpeechPadMs ?? 0, 0, 60000)
  float('temperature', temp)
  float('hotwordBoost', opts?.hotwordBoost ?? 0)
  const patience = float('patience', opts?.patience ?? 1)
  if (patience < 1 || patience > 10) throw new RangeError('Invalid patience')
  if (opts?.seed !== undefined && (typeof opts.seed !== 'bigint' || opts.seed < 0n || opts.seed > 0xffffffffffffffffn)) throw optionError('InvalidSeed','seed must be a bigint from 0n to 18446744073709551615n')
}

const fieldNames = ["size","task","beam_size","use_vad","dynamic_audio_ctx","word_timestamps","diarize","temperature_fallback","without_timestamps","temperature","threads","language","prompt","hotwords","redact","draft_model","speakers","best_of","repetition_penalty","highpass","normalize","no_condition_on_prev","patience","hotword_boost","vad_min_silence_ms","vad_speech_pad_ms","seed","result_mode","track_id","present","flags","no_speech","compression","logprob","baseSize","extendedSize","presentSize","qualitySize"] as const
type Layout = Record<typeof fieldNames[number], number>
let offsets:Layout | undefined
function nativeLayout():Layout {
  if (offsets) return offsets
  const fields = new Uint32Array(fieldNames.length)
  if (Number(lib.symbols.zsr_options_layout_v1(ptr(fields),fields.length))!==fields.length || fields[fields.length-1]!==136)
    throw new Error('Unsupported native options layout')
  return offsets=Object.fromEntries(fieldNames.map((name,i)=>[name,fields[i]])) as Layout
}

function packOptions(opts?: TranscribeOptions): { buf: Uint8Array, refs: Uint8Array[] } {
  validateOptions(opts)
  const abi=nativeLayout()
  const buf = new Uint8Array(abi.qualitySize)
  const view = new DataView(buf.buffer)
  const refs: Uint8Array[] = []

  view.setUint32(abi.size, buf.byteLength, true)
  view.setUint32(abi.flags, maskFlags(opts) | Number(!!opts?.groupRedactions) << 2 | Number(!!opts?.strictWave) << 3 |
    Number(opts?.noSpeechThreshold !== undefined) << 4 | Number(opts?.compressionRatioThreshold !== undefined) << 5 |
    Number(opts?.logprobThreshold !== undefined) << 6, true)
  view.setFloat32(abi.no_speech, opts?.noSpeechThreshold ?? 0, true)
  view.setFloat32(abi.compression, opts?.compressionRatioThreshold ?? 0, true)
  view.setFloat32(abi.logprob, opts?.logprobThreshold ?? 0, true)
  view.setUint32(abi.present, Number(opts?.hotwordBoost !== undefined) | (Number(opts?.vadMinSilenceMs !== undefined) << 1) | (Number(opts?.vadSpeechPadMs !== undefined) << 2) | (Number(opts?.beamSize === 1) << 3), true)
  const seed = opts?.seed ?? 0n
  if (seed < 0n || seed > 0xffffffffffffffffn) throw optionError('InvalidSeed','seed must be a bigint from 0n to 18446744073709551615n')
  view.setBigUint64(abi.seed, seed, true)
  view.setUint32(abi.result_mode, opts?.format && opts.format.toLowerCase() !== 'verbose_json' ? 0 : 1, true)
  view.setUint32(abi.track_id, integer('trackId', opts?.trackId ?? 0), true)
  buf[abi.task] = opts?.task === 'translate' ? 1 : 0
  buf[abi.beam_size] = integer('beamSize', opts?.beamSize ?? 1, 1, 8)
  buf[abi.use_vad] = (opts?.useVad ?? true) ? 1 : 0
  buf[abi.dynamic_audio_ctx] = (opts?.dynamicAudioCtx ?? true) ? 1 : 0
  buf[abi.word_timestamps] = (opts?.wordTimestamps || /^(ass|ssa)$/i.test(opts?.format ?? '') || !!opts?.maxWordsPerCue) ? 1 : 0
  buf[abi.diarize] = (opts?.diarize ?? (opts?.speakers !== undefined)) ? 1 : 0
  buf[abi.temperature_fallback] = (opts?.temperatureFallback ?? true) ? 1 : 0
  buf[abi.without_timestamps] = (opts?.withoutTimestamps ?? false) ? 1 : 0
  view.setFloat32(abi.temperature, float('temperature', opts?.temperature ?? 0.0), true)
  view.setUint32(abi.threads, integer('threads', opts?.threads ?? 4, 1, maxThreads), true)

  const setCStr = (offset: number, s?: string) => {
    if (!s) return
    const bytes = encoder.encode(`${s}\0`)
    refs.push(bytes)
    view.setBigUint64(offset, BigInt(ptr(bytes)), true)
  }

  setCStr(abi.language, opts?.language?.trim())
  setCStr(abi.prompt, opts?.prompt?.trim() ? opts.prompt : undefined)
  if (opts?.hotwords && opts.hotwords.length > 0) setCStr(abi.hotwords, opts.hotwords.join(','))
  if (opts?.redact && opts.redact.length > 0) setCStr(abi.redact, maskList(opts))
  if (opts?.draftModel !== undefined) {
    if (!(opts.draftModel instanceof SpeechModel)) throw optionError('InvalidDraftModel','draftModel requires an open SpeechModel')
    try { view.setBigUint64(abi.draft_model, opts.draftModel.rawHandle, true) }
    catch { throw optionError('InvalidDraftModel','draftModel is closed') }
  }
  view.setUint32(abi.speakers, integer('speakers', opts?.speakers ?? 0, 0, 1024), true)
  view.setUint32(abi.best_of, integer('bestOf', opts?.bestOf ?? 1, 1, 32), true)
  view.setFloat32(abi.repetition_penalty, float('repetitionPenalty', opts?.repetitionPenalty ?? 1.0), true)
  buf[abi.highpass] = (opts?.highpass ?? false) ? 1 : 0
  buf[abi.normalize] = (opts?.normalize ?? false) ? 1 : 0
  buf[abi.no_condition_on_prev] = (opts?.conditionOnPreviousText ?? true) ? 0 : 1
  const patience = float('patience', opts?.patience ?? 1)
  if (patience < 1 || patience > 10) throw new RangeError('patience must be between 1 and 10')
  view.setFloat32(abi.patience, patience, true)
  view.setFloat32(abi.hotword_boost, float('hotwordBoost', opts?.hotwordBoost ?? 0.0), true)
  view.setUint32(abi.vad_min_silence_ms, integer('vadMinSilenceMs', opts?.vadMinSilenceMs ?? 0, 0, 60000), true)
  view.setUint32(abi.vad_speech_pad_ms, integer('vadSpeechPadMs', opts?.vadSpeechPadMs ?? 0, 0, 60000), true)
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
    if (opts?.format?.toLowerCase() === 'verbose_json') tr.formatted = rawJson
    else if (opts?.format) {
      const fBytes = encoder.encode(opts.format)
      const outPtr = new BigUint64Array(1)
      const outLen = new BigUint64Array(1)
      checkStatus(
        lib.symbols.zsr_result_format_v1(
          p,
          ptr(fBytes),
          fBytes.byteLength,
          opts.maxLineWidth === 0 && /^(srt|vtt|webvtt|html|htm)$/i.test(opts.format ?? '') ? 0xffffffff : opts.maxLineWidth ?? 42,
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

const reasons=['agreement','adaptive_pause','silence','window','flush','buffering'] as const
function readStreamUpdate(updPtr: bigint,stream:StreamSession): StreamUpdate {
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
      reason: reasons[lib.symbols.zsr_stream_update_reason_v1(p)]!,
      inputFormat:stream.inputFormat, ...stream.diagnostics,
      spanStartMs:Number(lib.symbols.zsr_stream_update_start_ms_v1(p)),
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
    requireInput(path)
    const pBytes = encoder.encode(path)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_model_load_file_v1(ptr(pBytes), pBytes.byteLength, ptr(out)))
    return new SpeechModel(out[0]!)
  }

  /** Load a Whisper model from an in-memory buffer. */
  static loadBytes(bytes: Uint8Array, pathHint = 'model.bin', vocabJson?: Uint8Array): SpeechModel {
    checkArray('bytes',bytes)
    requireInput(bytes)
    requireInput(pathHint)
    if (vocabJson) requireInput(vocabJson)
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
    requireInput(path)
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
    requireInput(path)
    const pBytes = encoder.encode(path)
    const qBytes = encoder.encode(qtype)
    checkStatus(lib.symbols.zsr_model_save_v1(Number(this.rawHandle) as any, ptr(pBytes), pBytes.byteLength, ptr(qBytes), qBytes.byteLength))
  }

  /** Transcribe any audio file on disk (WAV, FLAC, MP3, OGG, Opus, M4A, AAC, WebM, AIFF). */
  transcribeFile(path: string, opts?: TranscribeOptions): Transcript {
    requireInput(path)
    const pBytes = encoder.encode(path)
    this.validateInput(opts)
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_transcribe_file_v1(Number(this.rawHandle) as any, ptr(pBytes), pBytes.byteLength, ptr(buf), ptr(out)))
    void refs
    return readResult(out[0]!, opts)
  }

  /** Fill a borrowed buffer synchronously. Return 0 at EOF or throw to cancel.
   * With onSegment the return value is a summary with no retained segments. */
  transcribeReader(readInto: (buffer: Uint8Array) => number, opts: StreamingReaderOptions | undefined, onSegment: (segment: SegmentEvent) => boolean | void): ReaderSummary
  transcribeReader(readInto: (buffer: Uint8Array) => number, opts?: TranscribeOptions, onSegment?: undefined): Transcript
  transcribeReader(readInto: (buffer: Uint8Array) => number, opts: StreamingReaderOptions | undefined, onSegment: ((segment: SegmentEvent) => boolean | void) | undefined): ReaderSummary | Transcript
  transcribeReader(readInto: (buffer: Uint8Array) => number, opts?: TranscribeOptions,
    onSegment?: (segment: SegmentEvent) => boolean | void): Transcript | ReaderSummary {
    this.validateInput(opts)
    if (onSegment && opts?.format) throw new TypeError('Segment delivery cannot retain a formatted transcript')
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    let failed = false
    let failure: unknown
    const pull = new JSCallback((_, dest, capacity) => {
      try {
        const n = synchronous(readInto(new Uint8Array(toArrayBuffer(dest, 0, capacity))))
        if (!Number.isInteger(n) || n < 0 || n > capacity) throw new RangeError('Invalid reader byte count')
        return n
      }
      catch (e) {
        failed = true
        failure = e
        return 0xffffffff
      }
    }, { args: [FFIType.ptr, FFIType.ptr, FFIType.u32], returns: FFIType.u32 })
    let emit: JSCallback | undefined
    try {
      if (onSegment) emit = new JSCallback((_, data, len) => {
        try { return synchronous(onSegment(JSON.parse(new CString(data, 0, Number(len)).toString()))) !== false }
        catch (e) { failed = true; failure = e; return false }
      }, { args: [FFIType.ptr, FFIType.ptr, FFIType.u64], returns: FFIType.bool })
      const status = lib.symbols.zsr_transcribe_reader_v1(Number(this.rawHandle) as any, null, pull.ptr, emit?.ptr ?? null, ptr(buf), ptr(out))
      void refs
      if (failed) throw failure
      checkStatus(status)
      return readResult(out[0]!, opts)
    }
    finally {
      emit?.close()
      pull.close()
    }
  }

  /** Validate model-dependent recognition options without decoding audio. */
  private capabilities?: ModelInfo
  private validateInput(options?: TranscribeOptions, kind: InputKind = 'container') {
    checkKind(kind)
    validateKeys(options,batchKeys)
    if (options && ('transfer' in options || 'requireTransfer' in options))
      throw optionError('WorkerOnly','Ownership options require a SpeechWorker')
    if (options?.strictWave || options?.language !== undefined || options?.task || (kind === 'pcm' && options?.trackId !== undefined))
      validateModelOptions(options, kind, this.capabilities ??= this.info())
  }

  preflight(options: TranscribeOptions, kind: InputKind = 'container'): void {
    this.validateInput(options, kind)
    const { buf, refs } = packOptions(options)
    try {
      checkStatus(lib.symbols.zsr_validate_options_v1(Number(this.rawHandle) as any, ptr(buf)))
    } catch(error) {
      if (options.hotwords?.length && String(error).includes('UnmappedByte')) {
        for (const [i,hint] of options.hotwords.entries()) {
          const single=packOptions({...options,hotwords:[hint],prompt:undefined})
          const status=lib.symbols.zsr_validate_options_v1(Number(this.rawHandle) as any,ptr(single.buf))
          void single.refs
          if(status) throw optionError('InvalidHotword','Cannot encode hotword at index '+i+' (tokenized even at zero boost)')
        }
      }
      if (options.prompt && String(error).includes('UnmappedByte'))
        throw optionError('InvalidPrompt','Cannot encode prompt with this model')
      throw error
    }
    void refs
  }

  /** Transcribe any in-memory audio file bytes. */
  transcribeBytes(bytes: Uint8Array, opts?: TranscribeOptions): Transcript {
    checkArray('bytes',bytes)
    requireInput(bytes)
    this.validateInput(opts)
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_transcribe_bytes_v1(Number(this.rawHandle) as any, ptr(bytes), bytes.byteLength, ptr(buf), ptr(out)))
    void refs
    return readResult(out[0]!, opts)
  }

  /** Transcribe raw float32 PCM samples at arbitrary sample rate and channel count. */
  transcribePcm(samples: Float32Array, sampleRate = 16000, channels = 1, opts?: TranscribeOptions): Transcript {
    checkArray('pcm',samples)
    requireInput(samples)
    validateSamples(samples)
    checkAudio(sampleRate, channels)
    if (samples.length % channels) throw optionError('TruncatedPcmFrame', 'Incomplete PCM frame')
    this.validateInput(opts, 'pcm')
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_transcribe_pcm_f32_v1(Number(this.rawHandle) as any, ptr(samples), samples.length, sampleRate, channels, ptr(buf), ptr(out)))
    void refs
    return readResult(out[0]!, opts)
  }

  /** Transcribe raw 16-bit signed little-endian PCM (`Int16Array`) directly via SIMD ingest. */
  transcribePcmS16(samples: Int16Array, sampleRate = 16000, channels = 1, opts?: TranscribeOptions): Transcript {
    checkArray('pcm16',samples)
    requireInput(samples)
    checkAudio(sampleRate, channels)
    if (samples.length % channels) throw optionError('TruncatedPcmFrame', 'Incomplete PCM frame')
    this.validateInput(opts, 'pcm')
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_transcribe_pcm_s16le_v1(Number(this.rawHandle) as any, ptr(samples), samples.length, sampleRate, channels, ptr(buf), ptr(out)))
    void refs
    return readResult(out[0]!, opts)
  }

  /** Detect the spoken language of encoded audio bytes. */
  detectLanguage(bytes: Uint8Array, opts?: DetectionOptions): { language: string, probability: number, scannedMs: number, reason: "speech" | "silence" | "scan_limit" } {
    checkArray('bytes',bytes)
    requireInput(bytes)
    const outPtr = new BigUint64Array(1)
    const outLen = new BigUint64Array(1)
    const outProb = new Float32Array(1)
    const scanned = new BigUint64Array(1)
    const reason = new Uint32Array(1)
    checkStatus(lib.symbols.zsr_detect_language_scan_v1(Number(this.rawHandle) as any, ptr(bytes), bytes.byteLength, ...detectionArgs(opts), ptr(outPtr), ptr(outLen), ptr(outProb), ptr(scanned), ptr(reason)))
    return { language: takeOwnedString(outPtr, outLen), probability: outProb[0]!, scannedMs: Number(scanned[0]), reason: reason[0] === 1 ? 'speech' : reason[0] === 3 ? 'scan_limit' : 'silence' }
  }

  /** Create a real-time LocalAgreement-N streaming session backed by this model. */
  createStream(stepMsOrOpts: number | StreamOptions = 1000): StreamSession {
    const out = new BigUint64Array(1)
    const limit=Math.min(24000,(this.capabilities ??= this.info()).n_audio_ctx*20)
    if(typeof stepMsOrOpts!=='number') validateStrings(stepMsOrOpts,true)
    const step = integer('stepMs', typeof stepMsOrOpts === 'number' ? stepMsOrOpts : stepMsOrOpts.stepMs ?? 1000, 1)
    if (step>limit) throw optionError('StreamStepTooLarge','stepMs exceeds the model limit of '+limit+' ms')
    if (typeof stepMsOrOpts === 'number') {
      checkStatus(lib.symbols.zsr_stream_new_v1(Number(this.rawHandle) as any, step, ptr(out)))
    }
    else {
      const language = stepMsOrOpts.language?.trim()
      if (language === '') throw optionError('UnsupportedLanguage')
      const threshold = float('silenceRmsThreshold', stepMsOrOpts.silenceRmsThreshold ?? 0.0001)
      if (threshold > 1) throw optionError('InvalidThreshold')
      const langBytes = language ? encoder.encode(`${language}\0`) : null
      checkStatus(
        lib.symbols.zsr_stream_new_ex_v1(
          Number(this.rawHandle) as any,
          step,
          integer('agreementN', stepMsOrOpts.agreementN ?? 2, 2, 8),
          integer('silenceCommitMs', stepMsOrOpts.silenceCommitMs ?? 1200),
          integer('threads', stepMsOrOpts.threads ?? 4, 1, maxThreads),
          langBytes ? ptr(langBytes) : null,
          ptr(out),
        ),
      )
      void langBytes
      const handle = Number(out[0]) as any
      try {
        const endpoint = stepMsOrOpts.endpoint ?? (stepMsOrOpts.silenceCommitMs === undefined ? 'adaptive' : 'fixed')
        if (endpoint !== 'adaptive' && endpoint !== 'fixed') throw optionError('InvalidEndpoint','endpoint must be fixed or adaptive')
        checkStatus(lib.symbols.zsr_stream_adaptive_endpoint_v1(handle, endpoint === 'adaptive'))
        if (stepMsOrOpts.lockLanguage) checkStatus(lib.symbols.zsr_stream_lock_language_v1(handle, true))
        const categories = maskList(stepMsOrOpts)
        if (categories.includes('\0')) throw new RangeError('Invalid redaction category')
        const list = encoder.encode(categories + '\0')
        checkStatus(lib.symbols.zsr_stream_configure_v1(handle, ptr(list), stepMsOrOpts.changesOnly ?? false, threshold))
        checkStatus(lib.symbols.zsr_stream_redaction_flags_v1(handle, maskFlags(stepMsOrOpts)))
      }
      catch (err) {
        lib.symbols.zsr_stream_free_v1(handle)
        throw err
      }
    }
    const adaptive = typeof stepMsOrOpts==='number' || (stepMsOrOpts.endpoint ?? (stepMsOrOpts.silenceCommitMs===undefined?'adaptive':'fixed'))==='adaptive'
    return new StreamSession(out[0]!,adaptive)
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

function formatChanged(expected: string, received: string) {
  return optionError('StreamFormatChanged', 'StreamFormatChanged. Expected ' + expected + ', received ' + received + ' (Hz/channels)')
}

export class StreamSession {
  reset(): void {
    if (this.handle === 0n) throw new Error('Stream is closed')
    this.cursor = 0
    this.currentFormat = undefined
    lib.symbols.zsr_stream_reset_v1(Number(this.handle) as any)
  }

  private handle: bigint
  private cursor = 0
  private currentFormat?: string
  get inputFormat() { return this.currentFormat }
  get endpoint() { return !this.endpointActive ? 'disabled' as const : this.adaptive ? 'adaptive' as const : 'fixed' as const }
  private readonly snapshot = new Uint32Array(10)
  get diagnostics() {
    const d=this.snapshot
    d[0]=d.byteLength
    checkStatus(lib.symbols.zsr_stream_diagnostics_v1(this.native,ptr(d)))
    const effectiveSilenceMs=d[3]!
    return {generation:d[1]!, requestedSilenceMs:d[2]!, effectiveSilenceMs,
      endpoint:!effectiveSilenceMs?'disabled' as const:this.adaptive?'adaptive' as const:'fixed' as const,
      silenceClamped:effectiveSilenceMs!==d[2],longInterval:effectiveSilenceMs>86_400_000,
      maskFlags:d[4]!, remainingFrameSamples:d[5]!,pendingTail:!!d[6],
      pendingStage:([undefined,'frame','resampler','recognizer','redaction'] as const)[d[7]!],
      sourceFrames:d[8]!,recognizerSamples:d[9]!}
  }
  get pendingStage() {return this.diagnostics.pendingStage}

  private get native() {
    if (!this.handle) throw new Error('Stream is closed')
    return Number(this.handle) as any
  }
  get pendingTail(){ return lib.symbols.zsr_stream_pending_v1(this.native) }
  get remainingFrameSamples(){ return lib.symbols.zsr_stream_frame_remaining_v1(this.native) }
  get silenceCommitMs(){return lib.symbols.zsr_stream_silence_ms_v1(this.native)}
  get endpointActive(){return this.silenceCommitMs>0}

  private unchanged(): StreamUpdate {
    const state=this.diagnostics
    return { confirmedText: '', tentativeText: '', tentativeChanged: false, audioCursorMs: this.cursor, spanStartMs:this.cursor, reason:state.pendingTail?'buffering':'idle', inputFormat:this.inputFormat,...state }
  }

  constructor(handle: bigint, private readonly adaptive=true) {
    this.handle = handle
  }

  pushPcm(samples16k: Float32Array): StreamUpdate {
    if (this.handle === 0n) throw new Error('StreamSession has already been freed')
    checkArray('push',samples16k)
    if (!samples16k.length) return this.unchanged()
    validateSamples(samples16k)
    const format = '16000/1'
    if (this.inputFormat && format !== this.inputFormat) throw formatChanged(this.inputFormat, format)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_stream_push_pcm_f32_v1(Number(this.handle) as any, ptr(samples16k), samples16k.length, ptr(out)))
    this.currentFormat = format
    const update = readStreamUpdate(out[0]!,this)
    this.cursor = update.audioCursorMs
    return update
  }

  /** Push raw 16-bit signed little-endian PCM (`Int16Array`) at any sample rate/channel count via SIMD ingest. */
  pushPcmS16(samples: Int16Array, sampleRate = 16000, channels = 1): StreamUpdate {
    checkAudio(sampleRate, channels)
    if (this.handle === 0n) throw new Error('StreamSession has already been freed')
    checkArray('push16',samples)
    if (!samples.length) return this.unchanged()
    const format = sampleRate + '/' + channels
    if (this.inputFormat && format !== this.inputFormat) throw formatChanged(this.inputFormat, format)
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_stream_push_pcm_s16le_v1(Number(this.handle) as any, ptr(samples), samples.length, sampleRate, channels, ptr(out)))
    this.currentFormat = format
    const update = readStreamUpdate(out[0]!,this)
    this.cursor = update.audioCursorMs
    return update
  }

  /** TruncatedPcmFrame leaves a partial interleaved frame buffered. Supply its
   * remaining samples with the original format and flush again, or reset. */
  flush(): StreamUpdate {
    if (this.handle === 0n) throw new Error('StreamSession has already been freed')
    const out = new BigUint64Array(1)
    checkStatus(lib.symbols.zsr_stream_flush_v1(Number(this.handle) as any, ptr(out)))
    this.cursor = 0
    this.currentFormat = undefined
    const update = readStreamUpdate(out[0]!,this)
    return {...update, generation: (update.generation! - 1) >>> 0}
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

/** Transfer needs a whole owned buffer, a blank or omitted prompt and no nonempty hint list. */
export type TransferOptions = { transfer?:boolean, requireTransfer?:boolean }
export type WorkerOptions = Omit<TranscribeOptions, 'draftModel'> & TransferOptions

type WorkerArgs = {
  init:[string?], info:[], adapter:[string], preflight:[WorkerOptions,InputKind],
  detect:[Uint8Array,(DetectionOptions & TransferOptions)?], file:[string,WorkerOptions?],
  bytes:[Uint8Array,WorkerOptions?], pcm:[Float32Array,number,number,WorkerOptions?],
  pcm16:[Int16Array,number,number,WorkerOptions?], stream:[StreamOptions?],
  push:[Float32Array,TransferOptions?], push16:[Int16Array,number,number,TransferOptions?], flush:[], reset:[]
}
export type WorkerRequest={ [K in keyof WorkerArgs]:{op:K,args:WorkerArgs[K]} }[keyof WorkerArgs]
export type WorkerResponse={closed:true} | {value:unknown} | {error:{name:string,message:string,stack?:string,code?:string,status?:number}}

/** One worker owns its model and live session. Await each operation before
 * submitting the next chunk. Overlapping submissions fail before copying PCM. */
export class SpeechWorker {
  private readonly worker = new Worker(new URL('./worker.ts', import.meta.url))
  get busy(){return !!this.pending}
  get ready(){return !this.pending && !this.stopped && !this.closing}
  private waiters:Array<()=>void>=[]
  /** Wait for the current job to settle. Check ready to distinguish shutdown. */
  whenIdle(): Promise<void> {
    return this.busy ? new Promise(resolve=>this.waiters.push(resolve)) : Promise.resolve()
  }
  private notifyIdle(){for(const done of this.waiters.splice(0))done()}
  /** Cancel delivery. Native work drains before reuse. Transferred inputs stay transferred. */
  cancelPending():boolean {
    const pending=this.pending
    if(!pending || pending.cancelled)return false
    pending.cancelled=true
    pending.reject(Object.assign(new Error('Worker operation cancelled'),{name:'AbortError',code:'Cancelled'}))
    return true
  }
  private pending?: { cancelled?:boolean, resolve: (result: any) => void, reject: (error: Error) => void }
  private closing?: Promise<void>
  private finishClose?: () => void
  private stopped = false
  private streamReady = false
  private capabilities!: ModelInfo
  private inputFormat?: string

  private constructor() {
    this.worker.onmessage = ({ data }:MessageEvent<WorkerResponse>) => {
      const call = this.pending
      this.pending = undefined
      this.notifyIdle()
      if ('closed' in data) this.stop()
      else if ('error' in data) {
        const e = data.error
        const error = typeof e.status === 'number' ? new SpeechError(e.status)
          : e.name === 'RangeError' ? new RangeError() : e.name === 'TypeError' ? new TypeError() : new Error()
        call?.reject(Object.assign(error, e))
      }
      else call?.resolve(data.value)
      if (this.closing && !this.stopped) this.worker.postMessage({ op: 'close' })
    }
    this.worker.addEventListener('close', () => {
      if (this.stopped) return
      this.pending?.reject(new Error('Speech worker exited before replying'))
      this.pending = undefined
      this.stop()
    })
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
      client.capabilities = await client.call<ModelInfo,'init'>('init', path)
      return client
    }
    catch (e) {
      await client.close()
      throw e
    }
  }

  private call<T,K extends keyof WorkerArgs=keyof WorkerArgs>(op: K, ...payload: WorkerArgs[K]): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      if (this.closing || this.stopped) throw Object.assign(new Error('Speech worker is closed'),{code:'WorkerClosed'})
      if (this.pending) throw Object.assign(new Error('Speech worker is busy, await the previous operation'),{code:'WorkerBusy'})
      const args:unknown[]=payload
      const input = args[0]
      if (['pcm','pcm16','push','push16','detect','bytes'].includes(op)) checkArray(op,input)
      const options = args.at(-1) as WorkerOptions | undefined
      const pcm = op === 'pcm' || op === 'pcm16'
      if (op === 'bytes' || pcm || op === 'detect') requireInput(input as ArrayBufferView)
      if (op === 'stream') validateStrings(input as StreamOptions,true)
      if (op === 'detect') detectionArgs(options,true)
      if (op === 'bytes' || pcm || op === 'file')
        validateModelOptions(options, pcm ? 'pcm' : 'container', this.capabilities)
      if (op === 'file' && options?.requireTransfer)
        throw optionError('TransferUnavailable','File paths have no transferable audio buffer')
      if (['push','push16','reset','flush'].includes(op) && !this.streamReady) throw optionError('StreamNotCreated','Create a stream before '+op)
      if (pcm || op === 'push16') checkAudio(args[1] as number, args[2] as number)
      if (pcm && (input as Float32Array).length % (args[2] as number)) throw optionError('TruncatedPcmFrame', 'Incomplete PCM frame')
      // Tokenization depends on the remote model. Preserve the caller's
      // only copy for these requests, even when ownership transfer is allowed.
      if (op === 'push' || op === 'push16') {validateKeys(options,transferKeys); validateBooleans(options)}
      const transfer = (options?.transfer || options?.requireTransfer) && !options.prompt?.trim() && !options.hotwords?.length
      if (input instanceof Float32Array) validateSamples(input)
      const format = op === 'push' ? '16000/1' : op === 'push16' ? String(args[1]) + '/' + String(args[2]) : undefined
      const nonempty = ArrayBuffer.isView(input) && input.byteLength > 0
      if (format && nonempty && this.inputFormat && format !== this.inputFormat) throw formatChanged(this.inputFormat, format)
      const buffers: ArrayBuffer[] = []
      if (input instanceof Float32Array || input instanceof Int16Array || input instanceof Uint8Array) {
        const full = input.byteOffset === 0 && input.byteLength === input.buffer.byteLength && input.buffer instanceof ArrayBuffer
        if(options?.requireTransfer && (!transfer || !full))throw optionError('TransferUnavailable','Transfer requires a whole owned buffer without prompt or hotwords')
        const owned = full ? input : new Uint8Array(input.buffer, input.byteOffset, input.byteLength).slice()
        if (!full) args[0] = input instanceof Float32Array ? new Float32Array(owned.buffer) : input instanceof Int16Array ? new Int16Array(owned.buffer) : owned
        if (transfer || !full) buffers.push(owned.buffer as ArrayBuffer)
      }
      // Strip transport-only settings after validating the original object,
      // before structured cloning can erase hidden or inherited properties.
      if (op==='preflight' || op==='file' || pcm || op==='bytes' || op==='detect') {
        const i = op==='preflight' ? 0 : args.length-1
        const opt = args[i] as WorkerOptions | undefined
        if (opt) {
          const {transfer: _transfer,requireTransfer: _require,...local}=opt
          args[i]=local
        }
      }
      this.worker.postMessage({ op, args }, buffers)
      this.pending = { resolve: value => {
        if (op === 'reset' || op === 'flush' || op === 'stream' || op === 'adapter') this.inputFormat = undefined
        if(op==='stream')this.streamReady=true
        if (format && nonempty) this.inputFormat = format
        resolve(value)
      }, reject }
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

  transcribePcmS16(samples: Int16Array, sampleRate = 16000, channels = 1, opts?: WorkerOptions): Promise<Transcript> {
    return this.call('pcm16', samples, sampleRate, channels, opts)
  }

  createStream(opts?: StreamOptions): Promise<void> {
    return this.call('stream', opts)
  }

  info(): Promise<ReturnType<SpeechModel['info']>> { return this.call('info') }
  /** Check tokenization without handing the worker the caller's audio. */
  async preflight(options: WorkerOptions, kind: InputKind = 'container'): Promise<void> {
    validateModelOptions(options, kind, this.capabilities)
    if (options.requireTransfer && (options.prompt?.trim() || options.hotwords?.length))
      throw optionError('TransferUnavailable','Transfer requires a whole owned buffer without prompt or hotwords')
    await this.call('preflight', options,kind)
  }

  detectLanguage(bytes: Uint8Array, opts?: DetectionOptions & TransferOptions): Promise<ReturnType<SpeechModel['detectLanguage']>> {
    return this.call('detect', bytes, opts)
  }
  attachLoraFile(path: string): Promise<number> {
    return this.call('adapter', path)
  }

  pushPcm(samples16k: Float32Array, options?: TransferOptions): Promise<StreamUpdate> {
    return this.call('push', samples16k, options)
  }

  pushPcmS16(samples: Int16Array, rate = 16000, channels = 1, options?: TransferOptions): Promise<StreamUpdate> {
    return this.call('push16', samples, rate, channels, options)
  }

  flush(): Promise<StreamUpdate> { return this.call('flush') }
  reset(): Promise<void> { return this.call('reset') }

  private stop(): void {
    if (this.stopped) return
    this.stopped = true
    this.notifyIdle()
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
