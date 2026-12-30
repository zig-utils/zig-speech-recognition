// The unedited recording also appears in the constructed two-speaker clips.
import assert from 'node:assert/strict'
import { SpeechModel, type TranscribeOptions } from '../../../ts/index.ts'

const [checkpoint, wav] = process.argv.slice(2)
if (!checkpoint || !wav) throw new Error('Expected MODEL and short/6829-68769-0013.wav')
using model = SpeechModel.loadFile(checkpoint)
const cases: TranscribeOptions[] = [
  { beamSize: 1 },
  { beamSize: 3 },
  { temperatureFallback: false },
  { prompt: 'A reading.' },
  { hotwords: ['Kenneth'] },
  { dynamicAudioCtx: false },
  { withoutTimestamps: true },
  { diarize: true },
]
for (const options of [{}, ...cases, {}]) {
  const automatic = Object.keys(options).length === 0
  const result = model.transcribeFile(wav, { ...options, threads: 4 })
  const counters = result.timings?.windows
  assert.ok(counters)
  assert.equal(counters.context_revisions, Number(automatic), JSON.stringify(options))
  if (automatic) {
    assert.match(result.text, /\bgates at once\b/i)
    assert.equal(counters.context_checks, 1)
  }
}
console.log(`Passed ${cases.length} explicit settings and both automatic readings`)
