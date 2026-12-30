// Compare the installed CLI and native library on identical 16 kHz inputs.
// With no WAV arguments, generate a small macOS voice suite for CI.
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { asrBinaryPath, SpeechModel, type Transcript } from '../ts/index.ts'

const [modelFile, ...paths] = process.argv.slice(2)
if (!modelFile) throw new Error('Usage: bun tests/recognition-parity.ts MODEL [WAV ...]')
const normalize = process.env.ASR_PARITY_NORMALIZE === '1'
const names = process.env.ASR_PARITY_NAMES
const prompt = process.env.ASR_PARITY_PROMPT
const cli = asrBinaryPath()
if (!cli) throw new Error('Build the CLI and shared library first')
const model = resolve(modelFile)
const digest = (bytes: Uint8Array) => new Bun.CryptoHasher('sha256').update(bytes).digest('hex')
const modelHash = digest(readFileSync(model))
const fixture = mkdtempSync(join(tmpdir(), 'asr-parity-'))

function run(cmd: string[]) {
  const result = Bun.spawnSync(cmd)
  if (result.exitCode !== 0) throw new Error(result.stderr.toString())
  return result.stdout
}

function generate() {
  const inputs: string[] = []
  for (const voice of ['Karen', 'Daniel', 'Samantha']) {
    for (const command of ['Stock', 'Stop', 'Right', 'Ride']) {
      const phrase = Array(4).fill(command).join(', ') + '. Please listen.'
      const base = join(fixture, voice + command)
      run(['say', '-o', base + '.aiff', '-r', '175', '-v', voice, phrase])
      run(['ffmpeg', '-v', 'error', '-i', base + '.aiff', '-ar', '16000', '-ac', '1',
        '-c:a', 'pcm_s16le', base + '.wav'])
      inputs.push(base + '.wav')
    }
  }
  return inputs
}

function observed(result: Transcript) {
  const windows = result.timings?.windows
  if (!windows || !result.timings || !result.text.trim() || !result.segments.length)
    throw new Error('Expected a spoken transcript with window measurements')
  for (const count of [windows.active_frames, windows.faint_frames, windows.quiet_regions, windows.level_scratch_bytes, windows.quality_checks,
    windows.confirmed_recoveries, windows.spelling_checks, windows.spelling_revisions, windows.lexical_checks, windows.lexical_revisions,
    windows.context_checks, windows.context_revisions, windows.boundary_checks,
    windows.continued_endings, windows.resumed_phrases]) {
    if (!Number.isSafeInteger(count) || count < 0) throw new Error('Invalid decoder counter')
  }
  if (windows.faint_frames > windows.active_frames || Boolean(windows.quiet_regions) !== Boolean(windows.level_scratch_bytes) ||
      windows.confirmed_recoveries > windows.quality_checks ||
      windows.spelling_revisions > windows.spelling_checks ||
      (windows.spelling_revisions && !result.timings.low_confidence_windows) ||
      windows.context_revisions > windows.context_checks || windows.context_checks > windows.retry_count ||
      (windows.context_revisions && !result.timings.low_confidence_windows) ||
      2 * windows.continued_endings + windows.resumed_phrases > windows.boundary_checks ||
      windows.lexical_revisions * 2 > windows.lexical_checks)
    throw new Error('Inconsistent decoder counters')
  const lexical = result.segments.filter(s => (s.warning_flags ?? 0) & 128)
  if (lexical.length && (!result.timings.low_confidence_windows || !windows.warning_events))
    throw new Error('Caption warning missing from window statistics')
  return {
    text: result.text,
    quietRegions: windows.quiet_regions,
    activeFrames: windows.active_frames,
    faintFrames: windows.faint_frames,
    qualityChecks: windows.quality_checks,
    recoveries: windows.confirmed_recoveries,
    spellingChecks: windows.spelling_checks,
    spellingRevisions: windows.spelling_revisions,
    boundaryChecks: windows.boundary_checks,
    continuedEndings: windows.continued_endings,
    resumedPhrases: windows.resumed_phrases,
    contextChecks: windows.context_checks,
    contextRevisions: windows.context_revisions,
    lexicalChecks: windows.lexical_checks,
    revisions: windows.lexical_revisions,
    segments: result.segments.map(s => {
      if (!s.words?.length) throw new Error('Missing word alignment')
      return [s.text, s.start, s.end, s.warning_flags, s.words.map(w => [w.word, w.start, w.end])]
    }),
    warnings: result.timings.low_confidence_windows,
    warningEvents: windows.warning_events,
    warnedMs: windows.warned_ms,
    retries: windows.retry_count,
    samples: windows.decoded_samples,
  }
}

try {
  using speech = SpeechModel.loadFile(model)
  const inputs = paths.length ? paths.map(path => resolve(path)) : generate()
  for (const [index, input] of inputs.entries()) {
    const wavHash = digest(readFileSync(input))
    const expected = observed(JSON.parse(run([cli, 'transcribe', '-m', model, '-t', '4',
      '--word-timestamps', ...(names ? ['--hotword', names] : []),
      ...(prompt ? ['--prompt', prompt] : []), ...(normalize ? ['--normalize'] : []), '-f', 'verbose_json', input]).toString()))
    const opts = { threads: 4, wordTimestamps: true, normalize, prompt, hotwords: names?.split(',') }
    const result = speech.transcribeFile(input, { ...opts, format: 'jsonl' })
    const file = observed(result)
    if (!result.formatted?.trim()) throw new Error('Missing native JSONL')
    const jsonl = result.formatted.trimEnd().split('\n').map(line => JSON.parse(line))
    const pcm = run(['ffmpeg', '-v', 'error', '-i', input, '-ar', '16000', '-ac', '1', '-f', 's16le', '-'])
    const samples = new Int16Array(pcm.buffer, pcm.byteOffset, pcm.byteLength / 2)
    const raw = observed(speech.transcribePcmS16(samples, 16000, 1, opts))
    const differences: string[] = []
    if (!isDeepStrictEqual(jsonl, result.segments)) differences.push('file.jsonl')
    for (const key of Object.keys(expected) as Array<keyof typeof expected>) {
      if (!isDeepStrictEqual(file[key], expected[key])) differences.push('file.' + key)
      if (!isDeepStrictEqual(raw[key], expected[key])) differences.push('pcm.' + key)
    }
    // Keep the transcript and input path out of uploaded diagnostics.
    console.log(JSON.stringify({ index, modelHash, wavHash, pcmHash: digest(pcm), differences }))
    if (differences.length) process.exitCode = 1
  }
} finally {
  rmSync(fixture, { recursive: true, force: true })
}
