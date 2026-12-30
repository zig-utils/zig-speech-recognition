// A consented, offline TSV contains relative path, reference and language.
// Run with a baseline to check coverage and quality. Timings include model loading.
import { languageNames } from '../ts/catalog.ts'
import { dirname, resolve } from 'node:path'
import { createReadStream, existsSync, readFileSync, statSync, openSync, readSync, closeSync } from 'node:fs'
import { arch, cpus, platform, release } from 'node:os'
import { createHash } from 'node:crypto'

const [, , manifest, model, baselinePath] = process.argv
if (!manifest || !model || !existsSync(model)) throw new Error('Provide a versioned TSV and a local model')
const asr = process.env.ASR_BIN ?? 'zig-out/bin/asr'
const repeats = Number(process.env.ASR_REPEATS ?? 1)
const budget = process.env.ASR_P95_BUDGET === undefined ? null : Number(process.env.ASR_P95_BUDGET)
if (!Number.isSafeInteger(repeats) || repeats < 1) throw new Error('ASR_REPEATS must be an integer from 1 through ' + Number.MAX_SAFE_INTEGER + ', received ' + process.env.ASR_REPEATS)
if (budget !== null && (!baselinePath || repeats < 3 || !Number.isFinite(budget) || budget < 1))
  throw new Error('ASR_P95_BUDGET must be >= 1 and requires a baseline and at least three repeats')
for (const key of ['ASR_ALLOW_UNLABELED_WORDS','ASR_COMPARE_CONTEXT','ASR_CONTEXT_ADVISORY','ASR_CONTEXTUAL','ASR_JOIN_INITIALS','ASR_IGNORE_SOUND_TAGS','ASR_PROMPT_LANGUAGE']) {
  const setting = process.env[key]
  if (setting !== undefined && setting !== '0' && setting !== '1') throw new Error(key + ' must be 0 or 1')
}
if (process.env.ASR_SPEAKERS?.trim() === '') throw new Error('Empty ASR_SPEAKERS')
async function digest(path: string) {
  const hash = createHash('sha256')
  for await (const bytes of createReadStream(path)) hash.update(bytes)
  return hash.digest('hex')
}
function fingerprint(value: unknown) {
  return createHash('sha256')
    .update(
      JSON.stringify(value, (_, v) =>
        v && typeof v === 'object' && !Array.isArray(v)
          ? Object.fromEntries(
              Object.keys(v)
                .sort()
                .map(k => [k, v[k]])
            )
          : v
      )
    )
    .digest('hex')
}
const runner = {
  platform: platform(),
  arch: arch(),
  release: release(),
  cpu: cpus()[0]?.model,
  cores: cpus().length,
  bun: Bun.version,
  label: process.env.ASR_RUNNER ?? '',
}
const compareContext = process.env.ASR_COMPARE_CONTEXT === '1'
const speakers = process.env.ASR_SPEAKERS === undefined ? undefined : Number(process.env.ASR_SPEAKERS)
if (speakers !== undefined && (!Number.isInteger(speakers) || speakers < 0 || speakers > 1024))
  throw new Error('Set ASR_SPEAKERS to 0 for automatic or 1 through 1024 for a fixed count')
const speakerArgs = speakers === undefined ? [] : ['--word-timestamps', '--diarize', '--speakers', String(speakers)]
const scoreFlags = [
  ...(process.env.ASR_CONTEXTUAL === '1' ? ['--contextual'] : []),
  ...(process.env.ASR_JOIN_INITIALS === '1' ? ['--join-initials'] : []),
  ...(process.env.ASR_IGNORE_SOUND_TAGS === '1' ? ['--ignore-sound-tags'] : []),
]
const advisory = process.env.ASR_CONTEXT_ADVISORY === '1'
const allowUnlabeledWords = process.env.ASR_ALLOW_UNLABELED_WORDS === '1'
const config = {
  compareContext,
  allowUnlabeledWords,
  speakers,
  version: 6,
  threads: 4,
  scoreFlags,
  language: process.env.ASR_PROMPT_LANGUAGE === '1' ? 'reference' : 'auto',
  format: 'verbose_json',
}
function canonical(raw: string) {
  const tag = raw.trim().toLowerCase()
  if (tag === 'und') return tag
  const primary = tag.split(/[-_]/)[0]
  const code = languageNames.find(pair => pair.includes(primary))?.[0]
  if (!code || (tag !== primary && (primary.length > 3 || !/^[a-z]+([-_][a-z0-9]{2,8})+$/.test(tag))))
    throw new Error('Unsupported language ' + raw)
  return code
}
const metric = (lang: string) => (['zh', 'ja', 'yue', 'th', 'lo', 'km', 'my'].includes(lang) ? 'cer' : 'wer')
const count = (x: unknown) => Number.isSafeInteger(x) && Number(x) >= 0
const duration = (x: number) => Number.isFinite(x) && x >= 0
function score(reference: string, hyp: string, lang: string) {
  const s = run(['eval', '--json', '--ref', reference, '--hyp', hyp, '-l', lang, ...scoreFlags])
  for (const field of ['ref_words', 'ref_chars', 'substitutions', 'deletions', 'insertions', 'char_edits'])
    if (!count(s?.[field])) throw new Error('Invalid CLI score ' + field)
  if (
    s.primary_metric !== metric(lang) ||
    s.substitutions + s.deletions > s.ref_words ||
    !count(s.substitutions + s.insertions + s.deletions) ||
    s.language !== lang
  )
    throw new Error('Invalid primary metric or edit counts')
  const hypothesisWords = s.ref_words - s.deletions + s.insertions
  if (
    !count(hypothesisWords) ||
    (s.false_speech !== undefined && s.false_speech !== (s.ref_words === 0 && hypothesisWords > 0))
  )
    throw new Error('Inconsistent CLI silence score')
  return {
    hypothesisWords,
    words: s.ref_words,
    characters: s.ref_chars,
    charEdits: s.char_edits,
    edits: s.substitutions + s.deletions + s.insertions,
  }
}
function summary(times: number[]) {
  const xs = [...times].sort((a, b) => a - b)
  return {
    samples: xs.length,
    undersampled: xs.length < 20,
    minMs: xs[0],
    medianMs: xs.length ? (xs[Math.floor((xs.length - 1) / 2)] + xs[Math.floor(xs.length / 2)]) / 2 : undefined,
    p95Ms: xs[Math.ceil(0.95 * xs.length) - 1],
    maxMs: xs.at(-1),
  }
}
async function modelIdentity(spec: string) {
  const path = statSync(spec).isDirectory() ? resolve(spec, 'model.safetensors') : spec
  const weights = await digest(path)
  const fd = openSync(path, 'r')
  try {
    const prefix = Buffer.alloc(9)
    if (readSync(fd, prefix) !== 9 || prefix[8] !== 123) return weights
    const length = Number(prefix.readBigUInt64LE())
    if (length > 64 * 1024 * 1024 || length + 8 > statSync(path).size) throw new Error('Invalid tensor header')
    const raw = Buffer.alloc(length)
    if (readSync(fd, raw, 0, length, 8) !== length) throw new Error('Incomplete tensor header')
    // Mirror isMoonshineSafetensors, including Hugging Face's model. prefix.
    const entries = JSON.parse(raw.toString())
    const has = (key: string) => key in entries || 'model.' + key in entries
    const moon = has('encoder.conv1.weight') && has('encoder.conv3.weight')
    const side = (name: string) => resolve(dirname(path), name)
    const vocab = moon && existsSync(side('tokenizer.json')) ? 'tokenizer.json' : 'vocab.json'
    return fingerprint([
      weights,
      vocab,
      await digest(side(vocab)),
      moon && existsSync(side('config.json')) ? await digest(side('config.json')) : null,
    ])
  } finally {
    closeSync(fd)
  }
}
const modelHash = await modelIdentity(model)
const binaryHash = await digest(Bun.which(asr) ?? asr)
function run(args: string[]) {
  const result = Bun.spawnSync([asr, ...args], { timeout: 180000 })
  if (result.exitCode !== 0)
    throw new Error(
      result.signalCode
        ? 'Recognizer stopped or timed out (' + result.signalCode + ')'
        : result.stderr.toString().slice(0, 150) || 'Recognizer failed'
    )
  return JSON.parse(result.stdout.toString())
}
type Stats = {
  clips: number
  failed: number
  empty: number
  falseSpeech: number
  words: number
  edits: number
  characters: number
  charEdits: number
  wallMs: number[]
  primary?: 'wer' | 'cer'
  p95Ms?: number
  wer?: number | null
  cer?: number | null
}
type Item = {
  id: string
  row: number
  language: string
  duration?: number
  failed: boolean
  empty: boolean
  falseSpeech: boolean
  edits: number
  charEdits: number
  words: number
  characters: number
  wallMs: number[]
  expandedPasses?: number
  recognizedLanguage?: string
  recovery?: Record<string, number>
  observationCount?: number
  zeroLengthWords?: number
  hypothesisWords?: number
  turns?: typeof referenceTurns
  boundaryWords?: number
  unknownWords?: number
  annotationHash?: string
  controlHash?: string
  segmentsWithWords?: number
  missingWordLabels?: number
  timedWords?: number
  labelledWords?: number
  coveredLabels?: number
  duplicates?: number
  overlaps?: number
  fullContext?: { wallMs: number[]; edits: number; delta: number; elapsedMs: number; addedMs: number }
}
const validLabel = (s: string) => /[^\s\p{Cf}\p{Cc}]/u.test(s)
function validRecovery(value: any): boolean {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false
  if (!Object.entries(value).every(([key,v]) => /^(joint_|expanded_|.*_retries$|low_confidence_windows$)/.test(key) && count(v))) return false
  const {joint_searches: searches, joint_beam_size: beam, expanded_beam_size: expanded} = value
  return (searches === undefined && beam === undefined || count(searches) && count(beam) && (searches > 0) === (beam > 0) && beam <= 8)
    && (expanded === undefined || expanded <= 8)
}
type Segment = {
  redaction_continuation?: boolean
  display_end_ms?: number
  text?: string
  confidence_logprob?: number | null
  tokens?: number[]
  speaker?: string
  start?: number
  end?: number
  words?: { start: number; end: number; word?: string; probability?: number; approximate?: boolean }[]
}
let boundaryWords = 0
let unknownWords = 0
// Optional fourth column is a JSON array of [startSeconds,endSeconds,speaker].
type Turn = [number, number, string]
const referenceTurns = {
  intervals: 0,
  words: 0,
  errors: 0,
  changes: 0,
  missed: 0,
  spurious: 0,
  uncovered: 0,
  assignmentErrors: 0,
}
function parseTurns(raw?: string): Turn[] {
  if (raw === undefined) return []
  const turns = JSON.parse(raw)
  let end = 0
  if (speakers === undefined || !Array.isArray(turns) || !turns.length)
    throw new Error('Expected reference intervals with ASR_SPEAKERS')
  for (const turn of turns) {
    if (
      !Array.isArray(turn) ||
      turn.length !== 3 ||
      !duration(turn[0]) ||
      !duration(turn[1]) ||
      turn[0] < end ||
      turn[0] >= turn[1] ||
      typeof turn[2] !== 'string' ||
      !validLabel(turn[2])
    )
      throw new Error('Invalid speaker interval')
    turn[2] = turn[2].trim()
    end = turn[1]
  }
  return turns
}
// Maximum-weight one-to-one overlap via a rectangular assignment. Keep the
// smaller set as rows and assign surplus identities zero credit.
function matched(pairs: Map<string, Map<string, number>>) {
  const groups = [...pairs.values()]
  const names = [...new Set(groups.flatMap(row => [...row.keys()]))]
  const n = Math.min(groups.length, names.length),
    m = Math.max(groups.length, names.length)
  const u = new Float64Array(n + 1),
    v = new Float64Array(m + 1)
  const p = new Int32Array(m + 1),
    way = new Int32Array(m + 1)
  for (let i = 1; i <= n; i++) {
    p[0] = i
    const cost = new Float64Array(m + 1).fill(Infinity),
      seen = new Uint8Array(m + 1)
    let j = 0
    do {
      seen[j] = 1
      const r = p[j]
      let delta = Infinity,
        next = 0
      for (let k = 1; k <= m; k++)
        if (!seen[k]) {
          const weight = groups.length === n ? groups[r - 1].get(names[k - 1]) : groups[k - 1].get(names[r - 1])
          const candidate = -(weight ?? 0) - u[r] - v[k]
          if (candidate < cost[k]) {
            cost[k] = candidate
            way[k] = j
          }
          if (cost[k] < delta) {
            delta = cost[k]
            next = k
          }
        }
      for (let k = 0; k <= m; k++) {
        if (seen[k]) {
          u[p[k]] += delta
          v[k] -= delta
        } else cost[k] -= delta
      }
      j = next
    } while (p[j])
    do {
      const k = way[j]
      p[j] = p[k]
      j = k
    } while (j)
  }
  return v[0]
}
function measureBoundaries(segments: Segment[], turns: Turn[], clip: number, item: Item) {
  const observations = segments.flatMap(s => (s.words ?? []).map(w => ({ ...w, speaker: s.speaker })))
  item.segmentsWithWords = segments.filter(s => s.words?.length).length
  item.missingWordLabels = observations.filter(w => w.word === undefined).length
  item.observationCount = observations.length
  item.zeroLengthWords = 0
  item.overlaps = 0
  item.duplicates = 0
  let maximumEnd = 0
  const labels = new Map<string, string | undefined>()
  const intervals = new Map<string, string | undefined>()
  const words = observations.filter((w, index) => {
    if (w.start === w.end) { item.zeroLengthWords!++; return false }
    const key = w.start + '/' + w.end
    if (intervals.has(key)) {
      if (labels.get(key) !== w.word) throw new Error('Conflicting text on duplicate word interval ' + (index + 1))
      item.duplicates!++
      if (intervals.get(key) !== w.speaker) throw new Error('Conflicting speakers on duplicate word interval ' + (index + 1))
      return false
    }
    if (w.start < maximumEnd) item.overlaps!++
    maximumEnd = Math.max(maximumEnd, w.end)
    labels.set(key, w.word)
    intervals.set(key, w.speaker)
    return true
  })
  item.timedWords = words.length
  item.labelledWords = words.filter(w => w.speaker).length
  item.coveredLabels = 0
  if (words.length && !item.labelledWords) throw new Error('No speaker labels on timed words')
  const totals = {
    intervals: turns.length,
    words: 0,
    errors: 0,
    changes: 0,
    missed: 0,
    spurious: 0,
    uncovered: 0,
    assignmentErrors: 0,
  }
  if (turns.some(t => t[1] > clip + 0.002)) throw new Error('Reference interval outside clip')
  const pairs = new Map<string, Map<string, number>>()
  const first = new Map<number, string | undefined>(),
    last = new Map<number, string | undefined>()
  let cursor = 0,
    prior = -1
  for (const [index, word] of words.entries()) {
    const center = (word.start + word.end) / 2
    if (
      !duration(word.start) ||
      !duration(word.end) ||
      word.end < word.start ||
      word.end > clip + 0.002 ||
      center < prior
    )
      throw new Error('Invalid word timing at word ' + (index + 1))
    prior = center
    while (cursor < turns.length && center >= turns[cursor][1]) cursor++
    if (cursor === turns.length || center < turns[cursor][0]) continue
    const ref = turns[cursor][2]
    totals.words++
    if (!first.has(cursor)) first.set(cursor, word.speaker)
    else if (last.get(cursor) && word.speaker && last.get(cursor) !== word.speaker) totals.spurious++
    last.set(cursor, word.speaker)
    if (!word.speaker) {
      totals.errors++
      continue
    }
    item.coveredLabels++
    const row = pairs.get(word.speaker) ?? new Map<string, number>()
    row.set(ref, (row.get(ref) ?? 0) + 1)
    pairs.set(word.speaker, row)
  }
  if (totals.words && !item.coveredLabels) throw new Error('No labelled words in reference turns')
  if (turns.length && !totals.words) throw new Error('No timed words in reference intervals')
  totals.uncovered = turns.length - first.size
  for (let i = 1; i < turns.length; i++) {
    const detected = last.get(i - 1) && first.get(i) && last.get(i - 1) !== first.get(i)
    if (turns[i - 1][2] !== turns[i][2]) {
      totals.changes++
      if (!detected) totals.missed++
    } else if (detected) totals.spurious++
  }
  for (const row of pairs.values())
    totals.errors += [...row.values()].reduce((a, b) => a + b, 0) - Math.max(...row.values())
  totals.assignmentErrors = totals.words - matched(pairs)
  item.turns = totals
  for (const key of Object.keys(totals) as (keyof typeof totals)[]) referenceTurns[key] += totals[key]
  const prevWords = boundaryWords,
    prevUnknown = unknownWords
  let start = 0
  for (let i = 0; i < words.length; i++) {
    const word = words[i]
    if (i + 1 < words.length && words[i + 1].start - word.end < 0.5) continue
    for (let j = i; j >= start && words[j].end > word.end - 0.5; j--) {
      boundaryWords++
      if (!words[j].speaker) unknownWords++
    }
    start = i + 1
  }
  item.boundaryWords = boundaryWords - prevWords
  item.unknownWords = unknownWords - prevUnknown
}
const controls = { wins: 0, ties: 0, losses: 0 }
const rows = readFileSync(manifest, 'utf8').split(/\r?\n/)
const languages = new Map<string, Stats>()
const controlFailures: { row: number; error: string }[] = []
const controlRegressions: string[] = []
let priorControls: { advisory: boolean; failures: number; regressions: number } | undefined
const failures = []
const items: Item[] = []
const occurrences = new Map<string, number>()
for (const [index, line] of rows.entries()) {
  if (!line.trim() || line.trimStart().startsWith('#')) continue
  const [rawFile, rawReference, tag, intervals, extra] = line.split('\t')
  const file = rawFile.trim(),
    reference = rawReference?.trim()
  let language: string
  try {
    language = canonical(tag ?? '')
  } catch (e) {
    failures.push({ row: index + 1, error: String(e) })
    continue
  }
  const stats: Stats = languages.get(language) ?? {
    clips: 0,
    failed: 0,
    empty: 0,
    falseSpeech: 0,
    words: 0,
    edits: 0,
    characters: 0,
    charEdits: 0,
    wallMs: [],
  }
  languages.set(language, stats)
  stats.clips++
  const item: Item = {
    id: '',
    row: index + 1,
    language,
    failed: false,
    empty: false,
    falseSpeech: false,
    words: 0,
    characters: 0,
    edits: 0,
    charEdits: 0,
    wallMs: [],
  }
  items.push(item)
  try {
    if (!language || !file || extra !== undefined) throw new Error('Invalid manifest row')
    const audio = resolve(dirname(manifest), file)
    const turns = parseTurns(intervals)
    const hash = fingerprint([file, await digest(audio), reference, language, turns])
    const occurrence = occurrences.get(hash) ?? 0
    occurrences.set(hash, occurrence + 1)
    item.id = hash + '-' + occurrence
    const prompt = config.language === 'reference' && language !== 'und' ? ['-l', language] : []
    const hypotheses: (string | undefined)[] = []
    const controlTimes: number[] = []
    let controlError: unknown, controlDuration: number | undefined
    function trial(control: boolean) {
      const started = performance.now()
      const result = run([
        'transcribe',
        '-m',
        model,
        ...prompt,
        '-t',
        String(config.threads),
        '-f',
        config.format,
        ...speakerArgs,
        ...(control ? ['--no-dynamic-ctx'] : []),
        audio,
      ])
      const times = control ? controlTimes : item.wallMs
      times.push(performance.now() - started)
      if (typeof result?.text !== 'string' || !duration(result.duration))
        throw new Error('Missing transcript or duration')
      const compact = (s: string) => s.normalize('NFC').replace(/\s+/gu, '')
      const text = compact(result.text)
      let segmentStart = 0, segmentEnd = 0
      const segments: Segment[] = result.segments ?? []
      if (!Array.isArray(segments)) throw new Error('Invalid segments')
      if (result.language !== undefined && result.language !== 'und' && !languageNames.some(pair => pair[0] === result.language))
        throw new Error('Invalid detected language')
      const prob = result.language_probability
      if (prob !== undefined && (!Number.isFinite(prob) || prob < 0 || prob > 1)) throw new Error('Invalid language probability')
      if (result.timings !== undefined && (!result.timings || typeof result.timings !== 'object' || Array.isArray(result.timings)))
        throw new Error('Invalid timings')
      const labels: string[] = []
      // Word and segment annotations can complement each other. Retain
      // boundaries between lexical tokens in space-delimited languages.
      const lexical = (s: string) => /^(zh|ja|th|lo|my|yue|km)$/.test(language)
        ? compact(s)
        : s.normalize('NFC').replace(/([\p{L}\p{N}])\s+(?=[\p{L}\p{N}])/gu, '$1\u0000').replace(/\s+/gu,'')
      const recovery: Record<string, number> = {}
      for (const [name, value] of Object.entries(result.timings ?? {}).sort(([a],[b]) => a < b ? -1 : a > b ? 1 : 0)) {
        if (name.endsWith('_ms')) {
          if (!duration(value)) throw new Error('Invalid timing ' + name)
        } else if (/^(joint_|expanded_|.*_retries$|low_confidence_windows$)/.test(name)) {
          if (!count(value)) throw new Error('Invalid search measurement ' + name)
          recovery[name] = Number(value)
        }
      }
      if (!validRecovery(recovery)) throw new Error('Inconsistent search metadata')
      for (const segment of segments) {
        if (segment.tokens !== undefined && (!Array.isArray(segment.tokens) || !segment.tokens.every(t => count(t) && t <= 0xffffffff)))
          throw new Error('Invalid token id')
        if (segment.words !== undefined && !Array.isArray(segment.words)) throw new Error('Invalid segment words')
        if (typeof segment.speaker === 'string' && segment.speaker && !validLabel(segment.speaker)) throw new Error('Invisible speaker label')
        if (segment.speaker != null && typeof segment.speaker !== 'string') throw new Error('Invalid speaker label')
        segment.speaker = segment.speaker?.trim() || undefined
        if (segment.start !== undefined && segment.end !== undefined) {
          if (segment.start < segmentStart || segment.end < segmentEnd) throw new Error('Reversed segment order')
          segmentStart = segment.start
          segmentEnd = segment.end
        }
        if (segment.confidence_logprob != null && (!Number.isFinite(segment.confidence_logprob) || segment.confidence_logprob > 0))
          throw new Error('Invalid segment confidence')
        if (segment.text !== undefined) {
          if (typeof segment.text !== 'string' || !text.includes(compact(segment.text)))
            throw new Error('Segment transcript disagrees with text')
        }
        if (segment.redaction_continuation !== undefined && typeof segment.redaction_continuation !== 'boolean')
          throw new Error('Invalid continuation marker')
        if ((segment.start !== undefined || segment.end !== undefined) &&
            (!duration(segment.start) || !duration(segment.end) ||
             segment.start > segment.end || segment.end > result.duration + 0.002))
          throw new Error('Invalid segment bounds')
        if (segment.display_end_ms !== undefined &&
            (!count(segment.display_end_ms) || segment.end === undefined ||
             segment.display_end_ms < segment.end * 1000 - 1 || segment.display_end_ms > result.duration * 1000 + 2))
          throw new Error('Invalid redaction display bound')
        if (segment.redaction_continuation && !segment.text && !segment.words?.length) continue
        if (speakers !== undefined && !segment.words?.length &&
            (segment.text?.trim() || segment.speaker)) throw new Error('Empty speaker word annotations')
        const local: string[] = []
        let complete = !!segment.words?.length
        for (const w of segment.words ?? []) {
          if (w.word !== undefined) {
            if (typeof w.word !== 'string' || !w.word.trim() || !text.includes(compact(w.word)))
              throw new Error('Empty or inconsistent word label')
            const continued = segment.redaction_continuation && w === segment.words?.[0] && /^\[REDACTED:[A-Z]+\]$/.test(w.word)
            if (!continued) local.push(w.word)
          } else {
            if (speakers !== undefined && !allowUnlabeledWords)
              throw new Error('Missing word label. Only legacy timings may use ASR_ALLOW_UNLABELED_WORDS=1')
            complete = false

          }
          if ((w.word !== undefined && typeof w.word !== 'string') ||
              (w.approximate !== undefined && typeof w.approximate !== 'boolean') ||
              !duration(w.start) || !duration(w.end) || w.end < w.start || w.end > result.duration + 0.002)
            throw new Error('Invalid aligned word')
        }
        if (complete && segment.text !== undefined && lexical(segment.text) !== lexical(local.join(" ")))
          throw new Error('Segment and aligned words disagree')
        const label = segment.text ?? (complete ? local.join(' ') : undefined)
        if (label?.trim()) labels.push(label)
        else if (segment.redaction_continuation && !local.length && complete) continue
        else if (segment.words?.length && !allowUnlabeledWords) throw new Error('Incomplete annotations')
      }
      if (segments.length && lexical(labels.join(' ')) !== lexical(result.text))
        throw new Error('Transcript and annotations disagree')
      if (speakers !== undefined && text && !segments.some(s => s.words?.some(w => w.end > w.start && s.speaker)))
        throw new Error('No usable speaker annotations')
      const annotation = fingerprint([
        result.language, result.language_probability, recovery,
        result.segments?.map((s: Segment) => [s.start, s.end, s.speaker, s.text, s.confidence_logprob, s.tokens, ...(s.redaction_continuation ? [true] : []), ...(s.display_end_ms === undefined ? [] : [s.display_end_ms]), s.words?.map(w => {
          if ((s.start !== undefined && w.start < s.start - 0.002) ||
              (s.end !== undefined && w.end > s.end + 0.002))
            throw new Error('Word outside segment')
          if (w.probability !== undefined && (!Number.isFinite(w.probability) || w.probability < 0 || w.probability > 1))
            throw new Error('Invalid word probability')
          return [w.word, w.start, w.end, w.approximate, w.probability?.toFixed(4)]
        })]),
      ])
      if (result.timings?.expanded_passes !== undefined && !count(result.timings.expanded_passes))
        throw new Error('Invalid expanded pass count')
      if (control) {
        if (item.controlHash && item.controlHash !== annotation) throw new Error('Control annotations changed across repeats')
        item.controlHash = annotation
        if (controlDuration !== undefined && controlDuration !== result.duration)
          throw new Error('Control duration changed')
        controlDuration = result.duration
      } else {
        if (item.duration !== undefined && item.duration !== result.duration) throw new Error('Duration changed')
        item.duration = result.duration
        if (item.annotationHash && item.annotationHash !== annotation)
          throw new Error('Annotations changed across repeats')
        item.annotationHash = annotation
      }
      if (times.length > 1 && hypotheses[+control] !== result.text)
        throw new Error('Transcript changed across repeats')
      hypotheses[+control] = result.text
      if (!control && times.length === 1) {
        item.recognizedLanguage = result.language
        item.recovery = recovery
        item.expandedPasses = result.timings?.expanded_passes
        if (speakers !== undefined) measureBoundaries(result.segments, turns, result.duration, item)
      }
    }
    for (let i = 0; i < repeats; i++) {
      for (const control of (index + i) % 2 ? [true, false] : [false, true]) {
        if (!control) trial(false)
        else if (compareContext && !controlError)
          try {
            trial(true)
          } catch (e) {
            controlError = e
          }
      }
    }
    const hyp = hypotheses[0]!
    Object.assign(item, score(reference, hyp, language))
    item.empty = item.hypothesisWords === 0 && item.words > 0
    item.falseSpeech = item.hypothesisWords! > 0 && item.words === 0
    stats.empty += Number(item.empty)
    stats.falseSpeech += Number(item.falseSpeech)
    for (const field of ['words', 'characters', 'edits', 'charEdits'] as const) stats[field] += item[field]
    stats.primary = metric(language)
    stats.wallMs.push(...item.wallMs)
    if (compareContext)
      try {
        if (controlError) throw controlError
        if (controlDuration !== item.duration) throw new Error('Control duration differs from primary')
        const full = score(reference, hypotheses[1]!, language)
        if (item.words !== full.words || item.characters !== full.characters)
          throw new Error('Control reference changed')
        const field = stats.primary === 'cer' ? 'charEdits' : 'edits'
        const edits = full[field]
        const delta = edits - item[field]
        const mean = (times: number[]) => times.reduce((a, b) => a + b, 0) / times.length
        const elapsedMs = mean(controlTimes)
        item.fullContext = { edits, delta, wallMs: controlTimes, elapsedMs, addedMs: elapsedMs - mean(item.wallMs) }
        controls[delta < 0 ? 'wins' : delta === 0 ? 'ties' : 'losses']++
      } catch (e) {
        controlFailures.push({ row: item.row, error: String(e) })
      }
  } catch (e) {
    stats.failed++
    item.failed = true
    failures.push({ row: item.row, error: String(e) })
  }
}
for (const stats of languages.values()) {
  stats.wallMs.sort((a, b) => a - b)
  Object.assign(stats, summary(stats.wallMs))
  if (stats.p95Ms !== undefined)
    Object.assign(stats, {
      p95Rows: items
        .filter(i => !i.failed && languages.get(i.language) === stats && i.wallMs.some(ms => ms >= stats.p95Ms!))
        .map(i => i.row),
    })
  stats.wer = stats.words ? stats.edits / stats.words : null
  stats.cer = stats.characters ? stats.charEdits / stats.characters : null
}
const annotationChanges: number[] = [], controlChanges: number[] = [], expansionChanges: number[] = []
const identity = fingerprint([config, modelHash, items.map(item => item.id).sort()])
const regressions: string[] = []
const improved: number[] = []
const regressed: number[] = []
if (baselinePath) {
  const base = JSON.parse(readFileSync(baselinePath, 'utf8'))
  const previous = new Map<string, Stats>(Object.entries(base.languages ?? {}))
  if (
    !base.runner ||
    typeof base.runner !== 'object' || Array.isArray(base.runner) ||
    !['platform','arch','release','cpu','bun','label'].every(k => typeof base.runner[k] === 'string') ||
    !count(base.runner.cores) || base.runner.cores < 1 ||
    typeof base.binaryHash !== 'string' ||
    !/^[a-f0-9]{64}$/.test(base.binaryHash)
  )
    regressions.push('Missing baseline runner or binary identity')
  if (!['check','measure'].includes(base.mode) || !Array.isArray(base.regressions) ||
      base.regressions.length || !Array.isArray(base.regressed) || base.regressed.length)
    regressions.push('Measure a clean baseline before promotion')
  if (compareContext && base.fullContext) {
    priorControls = {
      advisory: base.fullContext.advisory === true,
      failures: base.fullContext.controlFailures?.length ?? 0,
      regressions: base.fullContext.controlRegressions?.length ?? 0,
    }
  }
  if (compareContext && (base.fullContext?.advisory !== advisory ||
      !Array.isArray(base.fullContext?.controlRegressions) || base.fullContext.controlRegressions.length))
    controlRegressions.push('Changed control policy or prior control regressions')
  if (
    compareContext &&
    (!base.fullContext ||
      !Array.isArray(base.fullContext.controlFailures) ||
      base.fullContext.controlFailures.length ||
      !['wins', 'ties', 'losses'].every(key => count(base.fullContext[key])) ||
      base.fullContext.wins + base.fullContext.ties + base.fullContext.losses !== base.total)
  )
    controlRegressions.push('Incomplete full-context baseline summary')
  if (
    base.config?.version !== config.version ||
    fingerprint(base.config) !== fingerprint(config) ||
    base.modelHash !== modelHash ||
    !count(base.repeats) ||
    !base.repeats ||
    !Array.isArray(base.failures) ||
    base.failures.length
  )
    regressions.push('Incomplete baseline metadata or incompatible configuration')
  if (!Array.isArray(base.items)) {
    regressions.push('Missing baseline items')
    base.items = []
  }
  if (!Array.isArray(base.improved) || base.improved.some((n: number) => !base.items.some((x: Item) => x?.row === n)) ||
      new Set(base.improved).size !== base.improved.length ||
      (base.budget !== null && (!Number.isFinite(base.budget) || base.budget < 1 || base.repeats < 3 || base.mode !== 'check')) ||
      (base.mode === 'measure' && base.improved.length) ||
      (base.p95Ms !== undefined && !duration(base.p95Ms)))
    regressions.push('Invalid baseline promotion metadata')
  const measured = base.items.filter((i: Item) => i?.expandedPasses !== undefined)
  if (base.expansionMeasuredClips !== measured.length || base.expandedClips !== measured.filter((i: Item) => i.expandedPasses! > 0).length)
    regressions.push('Inconsistent expansion summary')
  const overall = summary(base.items.flatMap((i: Item) => Array.isArray(i?.wallMs) ? i.wallMs : []))
  if (base.p95Ms !== undefined && overall.p95Ms !== base.p95Ms) regressions.push('Inconsistent overall p95')
  const ids = new Set<string>(),
    sourceLines = new Set<number>()
  const outcomes = { wins: 0, ties: 0, losses: 0 }
  const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length
  const validTimes = (xs: number[], n: number) => Array.isArray(xs) && xs.length === n && xs.every(duration)
  for (const item of base.items) {
    const label = 'Baseline row ' + item?.row
    if (!item?.id || ids.has(item.id)) regressions.push(label + ' missing or duplicate ID')
    if (!item) continue
    if ((item.recovery !== undefined && !validRecovery(item.recovery)) || item.expandedPasses !== item.recovery?.expanded_passes)
      regressions.push(label + ' inconsistent recovery metadata')
    if (typeof item.annotationHash !== 'string' || !/^[a-f0-9]{64}$/.test(item.annotationHash ?? '') ||
        (item.expandedPasses !== undefined && !count(item.expandedPasses)))
      regressions.push(label + ' invalid annotation or expansion metadata')
    if ((compareContext || item.controlHash !== undefined) && (typeof item.controlHash !== 'string' || !/^[a-f0-9]{64}$/.test(item.controlHash ?? '')))
      regressions.push(label + ' missing or malformed control fingerprint')
    ids.add(item.id)
    if (!count(item.row) || !item.row || sourceLines.has(item.row)) regressions.push(label + ' invalid source line')
    sourceLines.add(item.row)
    if (
      item.failed ||
      !count(item.hypothesisWords) ||
      Math.abs(item.words - item.hypothesisWords) > item.edits ||
      item.empty !== (item.hypothesisWords === 0 && item.words > 0) ||
      item.falseSpeech !== (item.hypothesisWords > 0 && item.words === 0)
    )
      regressions.push(label + ' invalid outcome flags')
    if (speakers !== undefined) {
      const t = item.turns
      if (
        !t ||
        !Object.keys(referenceTurns).every(k => count(t[k])) ||
        !count(item.duplicates) || !count(item.overlaps) ||
        !count(item.observationCount) || !count(item.zeroLengthWords) ||
        !count(item.segmentsWithWords) || item.segmentsWithWords > item.observationCount || (!allowUnlabeledWords && item.missingWordLabels !== 0) || !count(item.missingWordLabels) || item.missingWordLabels > item.observationCount ||
        item.observationCount !== item.timedWords + item.duplicates + item.zeroLengthWords ||
        item.overlaps > Math.max(0, item.timedWords - 1) ||
        !count(item.timedWords) || !count(item.labelledWords) || !count(item.coveredLabels) ||
        item.labelledWords > item.timedWords || item.coveredLabels > item.labelledWords ||
        item.coveredLabels > t.words || t.words > item.timedWords ||
        (item.timedWords > 0 && item.labelledWords === 0) ||
        t.errors < t.words - item.coveredLabels || t.errors > t.assignmentErrors ||
        (item.coveredLabels > 0 && t.assignmentErrors >= t.words) ||
        t.intervals - t.uncovered > t.words ||
        t.changes - t.missed > Math.max(0, t.intervals - t.uncovered - 1) ||
        t.spurious > t.words - (t.intervals - t.uncovered) + Math.max(0,t.intervals - 1 - t.changes) ||
        t.errors > t.words ||
        t.assignmentErrors > t.words ||
        t.missed > t.changes ||
        t.uncovered > t.intervals ||
        t.changes >= Math.max(1, t.intervals) ||
        !count(item.unknownWords) ||
        !count(item.boundaryWords) ||
        item.unknownWords > item.boundaryWords
      )
        regressions.push(label + ' invalid speaker counts')
    }
    for (const key of ['row', 'words', 'characters', 'edits', 'charEdits'])
      if (!count(item[key])) regressions.push(label + ' invalid ' + key)
    for (const key of ['failed', 'empty', 'falseSpeech'])
      if (typeof item[key] !== 'boolean') regressions.push(label + ' invalid ' + key)
    if (!duration(item.duration) || !validTimes(item.wallMs, base.repeats) || !previous.has(item.language))
      regressions.push(label + ' invalid timing or language')
    const full = item.fullContext
    if (compareContext && validTimes(full?.wallMs, base.repeats) && validTimes(item.wallMs, base.repeats)) {
      const expected = mean(full.wallMs)
      if (Math.abs(expected - full.elapsedMs) > 1e-6 || Math.abs(expected - mean(item.wallMs) - full.addedMs) > 1e-6)
        regressions.push(label + ' inconsistent control times')
      outcomes[full.delta < 0 ? 'wins' : full.delta === 0 ? 'ties' : 'losses']++
    }
    if (
      compareContext &&
      (!count(full?.edits) ||
        !validTimes(full?.wallMs, base.repeats) ||
        !duration(full?.elapsedMs) ||
        !Number.isFinite(full?.addedMs) ||
        full?.delta !== full?.edits - item[metric(item.language) === 'cer' ? 'charEdits' : 'edits'])
    )
      regressions.push(label + ' incomplete control')
  }
  if (
    compareContext &&
    (Object.keys(outcomes) as (keyof typeof outcomes)[]).some(k => outcomes[k] !== base.fullContext?.[k])
  )
    regressions.push('Invalid full-context outcomes')
  if (
    base.total !== items.length ||
    base.items.length !== items.length ||
    ids.size !== items.length ||
    items.some(item => !ids.has(item.id))
  )
    regressions.push('Baseline ID set changed')
  if (speakers !== undefined) {
    const old = base.turnEnds
    if (
      old?.proxy !== 'pause-or-end' || old?.pauseSeconds !== 0.5 ||
      !count(old?.boundaryWords) ||
      !count(old?.unknownWords) ||
      old.unknownWords > old.boundaryWords ||
      old.unknownRate !== (old.boundaryWords ? old.unknownWords / old.boundaryWords : null) ||
      old.boundaryWords !== boundaryWords ||
      unknownWords > old.unknownWords
    )
      regressions.push('Pause-end coverage changed')
    for (const key of ['boundaryWords', 'unknownWords'] as const)
      if (base.items.reduce((n: number, x: Item) => n + Number(x?.[key]), 0) !== old?.[key])
        regressions.push('Inconsistent ' + key)
    for (const field of Object.keys(referenceTurns) as (keyof typeof referenceTurns)[]) {
      if (
        base.items.reduce((n: number, x: Item) => n + Number(x?.turns?.[field]), 0) !== base.referenceTurns?.[field]
      )
        regressions.push('Inconsistent speaker ' + field)
      const prior = base.referenceTurns?.[field]
      if (
        !count(prior) ||
        (['words', 'changes', 'intervals'].includes(field)
          ? prior !== referenceTurns[field]
          : prior < referenceTurns[field])
      )
        regressions.push('Reference turn ' + field + ' changed')
    }
  }
  if (identity !== base.identity)
    regressions.push('Corpus, model or scoring configuration changed. Measure a new baseline')
  const comparable = fingerprint(base.runner ?? null) === fingerprint(runner) && base.repeats === repeats
  if (budget !== null && !comparable) regressions.push('Latency baseline needs the same runner and repeats')
  for (const lang of new Set([...previous.keys(), ...languages.keys()])) {
    const current = languages.get(lang)
    const old = previous.get(lang)
    if (
      !old ||
      !current ||
      current.clips !== old.clips ||
      current.words !== old.words ||
      current.characters !== old.characters ||
      current.primary !== old.primary
    ) {
      regressions.push(lang + ' coverage changed')
      continue
    }
    const group = base.items.filter((item: Item) => item?.language === lang)
    for (const field of [
      'clips',
      'words',
      'characters',
      'failed',
      'empty',
      'falseSpeech',
      'edits',
      'charEdits',
    ] as const) {
      const sum =
        field === 'clips' ? group.length : group.reduce((n: number, item: Item) => n + Number(item[field]), 0)
      if (!count(old[field]) || sum !== old[field]) regressions.push(lang + ' invalid baseline ' + field)
    }
    const samples = group
      .flatMap((i: Item) => i.wallMs ?? [])
      .filter(duration)
      .sort((a: number, b: number) => a - b)
    const checked = summary(samples)
    const tail = group
      .filter((i: Item) => Array.isArray(i.wallMs) && i.wallMs.some(ms => ms >= checked.p95Ms))
      .map((i: Item) => i.row)
    if (fingerprint(tail) !== fingerprint((old as any).p95Rows ?? null))
      regressions.push(lang + ' inconsistent p95 rows')
    if (
      !validTimes(old.wallMs, old.clips * base.repeats) ||
      fingerprint(old.wallMs) !== fingerprint(samples) ||
      Object.entries(checked).some(([field, value]) => old[field as keyof Stats] !== value) ||
      old.wer !== (old.words ? old.edits / old.words : null) ||
      old.cer !== (old.characters ? old.charEdits / old.characters : null)
    )
      regressions.push(lang + ' invalid baseline rates or timing')
    if (budget !== null && current.wallMs.length < 20) regressions.push(lang + ' needs 20 samples for a p95 gate')
    const edits = old.primary === 'cer' ? 'charEdits' : 'edits'
    for (const field of [edits, 'failed', 'empty', 'falseSpeech'] as const)
      if (current[field] > old[field]) regressions.push(lang + ' increased ' + field)
    if (budget !== null && comparable && (!old.p95Ms || !current.p95Ms || current.p95Ms > old.p95Ms * budget))
      regressions.push(lang + ' exceeded p95 latency budget')
  }
  const prior = new Map<string, Item>(base.items.filter(Boolean).map((item: Item) => [item.id, item]))
  for (const item of items) {
    const old = prior.get(item.id)
    if (!old) {
      if (identity === base.identity) regressions.push('Missing baseline row ' + item.row)
      continue
    }
    if (old.annotationHash !== item.annotationHash) annotationChanges.push(item.row)
    if (compareContext && old.controlHash !== item.controlHash) controlChanges.push(item.row)
    if (old.expandedPasses !== item.expandedPasses) expansionChanges.push(item.row)
    if (speakers !== undefined && item.turns && old.turns) {
      for (const key of ['duplicates','overlaps','zeroLengthWords'] as const)
        if (item[key]! > old[key]!) regressions.push('Row ' + item.row + ' increased ' + key)
      const allowance = Math.abs(item.hypothesisWords! - old.hypothesisWords!)
      if (Math.abs(item.turns.words - old.turns.words) > allowance ||
          Math.abs(item.timedWords! - old.timedWords!) > allowance ||
          Math.abs(item.boundaryWords! - old.boundaryWords!) > allowance ||
          item.labelledWords! + allowance < old.labelledWords! ||
          item.coveredLabels! + allowance < old.coveredLabels!)
        regressions.push('Row ' + item.row + ' changed timed word coverage')
      for (const k of ['errors', 'missed', 'spurious', 'assignmentErrors', 'uncovered'] as const)
        if (item.turns[k] > old.turns[k]) regressions.push('Row ' + item.row + ' increased ' + k)
      if (item.unknownWords! > old.unknownWords!) regressions.push('Row ' + item.row + ' lost speaker coverage')
    }
    if (old.row !== item.row) regressions.push('Baseline source line changed at row ' + item.row)
    if (
      old.duration !== item.duration ||
      old.language !== item.language ||
      old.words !== item.words ||
      old.characters !== item.characters
    )
      regressions.push('Baseline reference changed at row ' + item.row)
    if (compareContext && item.fullContext && old.fullContext && item.fullContext.edits > old.fullContext.edits)
      controlRegressions.push('Full context regressed at row ' + item.row)
    const field = languages.get(item.language)?.primary === 'cer' ? 'charEdits' : 'edits'
    const delta =
      Number(item.failed) - Number(old.failed) ||
      Number(item.empty) - Number(old.empty) ||
      Number(item.falseSpeech) - Number(old.falseSpeech) ||
      item[field] - old[field]
    if (delta > 0) regressed.push(item.row)
    if (delta < 0) improved.push(item.row)
  }
  if (regressed.length) regressions.push(regressed.length + ' individual clips regressed')
}
console.log(
  JSON.stringify(
    {
      mode: baselinePath ? 'check' : 'measure',
      manifest,
      total: items.length,
      p95Ms: summary(items.flatMap(i => i.wallMs)).p95Ms,
      identity,
      modelHash,
      binaryHash,
      config,
      runner,
      repeats,
      budget,
      failures,
      regressions,
      improved,
      annotationChanges, controlChanges, expansionChanges,
      expansionMeasuredClips: items.filter(item => item.expandedPasses !== undefined).length,
      expandedClips: items.filter(item => (item.expandedPasses ?? 0) > 0).length,
      fullContext: compareContext ? { ...controls, advisory, controlFailures, controlRegressions, priorControls } : undefined,
      referenceTurns: speakers === undefined ? undefined : referenceTurns,
      turnEnds:
        speakers === undefined
          ? undefined
          : {
              proxy: 'pause-or-end',
              pauseSeconds: 0.5,
              boundaryWords,
              unknownWords,
              unknownRate: boundaryWords ? unknownWords / boundaryWords : null,
            },
      regressed,
      items,
      languages: Object.fromEntries(languages),
    },
    null,
    2
  )
)
if (
  !items.length ||
  failures.length ||
  regressions.length ||
  (!advisory && (controlFailures.length || controlRegressions.length))
)
  process.exitCode = 1
