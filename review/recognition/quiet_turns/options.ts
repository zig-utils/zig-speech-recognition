// Use the 4-3-42 soft opening from turns.py. Loading a single model also
// checks that one call's gain and options do not leak into the next call.
import assert from 'node:assert/strict'
import { SpeechModel, type TranscribeOptions } from '../../../ts/index.ts'

const [checkpoint, wav] = process.argv.slice(2)
if (!checkpoint || !wav) throw new Error('Expected MODEL and soft/4-3-42.wav')
using model = SpeechModel.loadFile(checkpoint)
const cases: TranscribeOptions[] = [
  { beamSize: 1 },
  { beamSize: 2 },
  { temperatureFallback: false },
  { prompt: 'A reading.' },
  { hotwords: ['Sit'] },
  { withoutTimestamps: true },
  { useVad: false },
  { vadSpeechPadMs: 160 },
  { diarize: true },
]
for (const options of [{}, ...cases, {}]) {
  const expected = Object.keys(options).length ? 0 : 1
  const result = model.transcribeFile(wav, { ...options, threads: 4 })
  const counters = result.timings?.windows
  assert.ok(counters)
  assert.equal(counters.quiet_regions, expected, JSON.stringify(options))
  assert.equal(counters.level_scratch_bytes > 0, Boolean(expected), JSON.stringify(options))
  if (expected) assert.match(result.text, /^sit\b/i)
}
console.log(`Passed ${cases.length} explicit settings and both automatic readings`)
