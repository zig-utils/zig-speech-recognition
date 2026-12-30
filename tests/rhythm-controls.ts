// Optional macOS real-model sweep. Run with the same model as speech-controls.ts.
// Set ASR_RHYTHM_STRICT=1 to fail on lexical errors as well as cap violations.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { SpeechModel } from '../ts/index.ts'

const path = process.argv[2]
if (!path) throw new Error('Pass a path to the tiny.en Q8 model')
const modelHash = new Bun.CryptoHasher('sha256').update(await Bun.file(path).arrayBuffer()).digest('hex')
function toggle(name: string) {
  const v = process.env[name] ?? '0'
  if (!['0','1'].includes(v)) throw new Error(name + ' must be 0 or 1')
  return v === '1'
}
const strict = toggle('ASR_RHYTHM_STRICT')
const extended = toggle('ASR_RHYTHM_EXTENDED')
function align(reference: string[], actual: string[]) {
  type Cost = { edits:number, substitutions:number, insertions:number, deletions:number }
  const zero = { edits:0, substitutions:0, insertions:0, deletions:0 }
  const add = (a:Cost,k:Exclude<keyof Cost,'edits'>):Cost => ({...a, edits:a.edits+1,[k]:a[k]+1})
  let row = Array.from({length:actual.length+1},(_,n) => ({...zero,edits:n,insertions:n}))
  for (const word of reference) {
    const next = [add(row[0], 'deletions')]
    for (const [i,got] of actual.entries()) {
      const choices = [word === got ? row[i] : add(row[i],'substitutions'),add(row[i+1],'deletions'),add(next[i],'insertions')]
      next.push(choices.sort((a,b) => a.edits-b.edits)[0])
    }
    row = next
  }
  return row[actual.length]
}
function measure(word:string,count:number,instruction:string,words:string[]) {
  const tail = normalize(instruction)
  const head = Array(count).fill(normalize(word)[0])
  const choices = Array.from({length:words.length+1},(_,i) => {
    const prefix = align(head,words.slice(0,i))
    const closing = align(tail,words.slice(i))
    return {prefix,closing,i,edits:prefix.edits+closing.edits}
  })
  return choices.sort((a,b) => a.edits-b.edits || a.closing.edits-b.closing.edits || Math.abs(a.i-count)-Math.abs(b.i-count))[0]
}
const normalize = (s: string) => (s.toLowerCase().replace(/[’']/g, '').match(/[a-z]+|[0-9]+/g) ?? []).map(w => w === '5' ? 'five' : w)
const threshold = (key: string) => {
  const raw = process.env[key] ?? '0'
  if (!/^\d+$/.test(raw)) throw new Error('Invalid ' + key)
  const value = Number(raw)
  if (!Number.isSafeInteger(value) || value < 0) throw new Error(key + ' must be a nonnegative integer')
  return value
}
const limits = { ordinary: threshold('ASR_RHYTHM_ORDINARY_LIMIT'), stress: threshold('ASR_RHYTHM_STRESS_LIMIT') }
const misses = { ordinary: 0, stress: 0 }
const baseline = process.env.ASR_RHYTHM_BASELINE
const expected = new Map<string, {pcmHash:string, edits:number, text:string}>()
const key = (r: any) => JSON.stringify([r.voice, r.word, r.count, r.tempo, r.gain, r.pad, r.cap])
if (baseline) {
  for (const line of (await Bun.file(baseline).text()).trim().split('\n')) {
    const row = JSON.parse(line)
    if (row.modelHash !== modelHash) throw new Error('Rhythm baseline uses a different model')
    if (expected.has(key(row)) || typeof row.exact !== 'boolean') throw new Error('Invalid rhythm baseline')
    if (typeof row.pcmHash !== 'string' || !/^[a-f0-9]{64}$/.test(row.pcmHash) || !Number.isSafeInteger(row.edits) || row.edits < 0 || typeof row.text !== 'string' || row.exact !== (row.edits === 0)) throw new Error('Regenerate baseline with PCM identity and edit counts')
    expected.set(key(row), row)
  }
}
const vocabulary = ['Wait', 'Stop', 'Go', 'No', 'Yes', 'Right', 'Left', 'Red', 'Five', 'Don’t']
using model = SpeechModel.loadFile(path)
const tmp = mkdtempSync(join(tmpdir(), 'speech-rhythm-'))
const file = join(tmp, 'voice.aiff')
function run(cmd: string[]) {
  const result = Bun.spawnSync(cmd)
  if (result.exitCode !== 0) throw new Error(result.stderr.toString())
  return result.stdout
}

try {
  for (const voice of ['Samantha', 'Karen', 'Daniel']) {
    for (const word of vocabulary) for (const count of (word === 'Wait' ? [2, 3, 4, 5, 6] : [4])) {
      const instruction = word === 'Wait' ? 'I said go' : 'Please listen'
      const phrase = Array(count).fill(word).join(', ') + '. ' + instruction + '.'
      run(['say', '-o', file, '-r', '175', '-v', voice, phrase])
      const settings = [[1, 1, 0, 0]]
      if (count === 4 && word === "Wait") settings.push([1, 1, 0, 1], [1, 1, 80, 0], [1, 0.2, 0, 0], [0.9, 1, 0, 0], [1.1, 1, 0, 0])
      if (extended && (count === 4 || count === 5)) {
        if (word !== 'Wait' || count !== 4) settings.push([1,1,0,1], [1,1,80,0], [0.9,1,0,0], [1.1,1,0,0])
        settings.push([1,1,0,2],[1,1,0,3])
      }
      for (const [tempo, gain, pad, cap] of settings) {
        const bytes = run(['ffmpeg', '-v', 'error', '-i', file, ...(tempo === 1 && gain === 1 ? [] : ['-af', 'atempo=' + tempo + ',volume=' + gain]),
          '-ar', '16000', '-ac', '1', '-f', 's16le', '-'])
        const samples = new Int16Array(bytes.length / 2 + 32 * pad)
        samples.set(new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2), pad * 16)
        const pcmHash = new Bun.CryptoHasher('sha256').update(new Uint8Array(samples.buffer)).digest('hex')
        const { text, timings } = model.transcribePcmS16(samples, 16000, 1, {
          wordTimestamps: true, threads: 4, beamSize: cap || undefined,
        })
        const words = normalize(text)
        const error = words.filter(w => w === normalize(word)[0]).length - count
        const commands = words.join(' ').split(instruction.toLowerCase()).length - 1
        const exact = words.join(' ') === normalize(phrase).join(' ')
        const group = tempo === 1 && gain === 1 && !pad && !cap ? 'ordinary' : 'stress'
        const id = key({ voice, word, count, tempo, gain, pad, cap })
        if (baseline && !expected.has(id)) throw new Error('Missing rhythm baseline row ' + id)
        const {prefix,closing,i,edits} = measure(word,count,instruction,words)
        const prior = expected.get(id)
        if (prior && (prior.pcmHash !== pcmHash || prior.edits !== measure(word,count,instruction,normalize(prior.text)).edits))
          throw new Error('Different audio or inconsistent baseline for ' + id)
        const regression = prior ? edits > prior.edits : !exact
        expected.delete(id)
        if (regression) misses[group]++
        const beam = timings?.joint_beam_size
        const expandedBeam = timings?.expanded_beam_size
        const target = normalize(word)[0]
        console.log(JSON.stringify({ modelHash, pcmHash, voice, word, count, tempo, gain, pad, cap, error, commands, exact, text,
          group, regression, ...prefix, edits, instructionEdits:closing.edits, prefixEdits:prefix.edits,
          otherWords:words.slice(0,i).filter(w => w !== target), instructionWords:words.slice(i),
          expandedBeam, expandedPasses:timings?.expanded_passes, expandedMs:timings?.expanded_ms,
          lowConfidence:timings?.low_confidence_windows, missedByConfidence: !exact && timings?.low_confidence_windows === 0,
          searches: timings?.joint_searches, beam }))
        if (cap && (beam === undefined || beam > cap || expandedBeam === undefined || expandedBeam > cap)) throw new Error('Exceeded explicit beam cap')
      }
    }
  }
  if (expected.size) throw new Error('Unexpected extra rhythm baseline rows')
  console.error(JSON.stringify({ misses, limits, strict }))
  if (strict && (misses.ordinary > limits.ordinary || misses.stress > limits.stress)) process.exitCode = 1
} finally {
  rmSync(tmp, { recursive: true, force: true })
}
