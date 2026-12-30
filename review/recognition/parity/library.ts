// Read one manifest at a time. Raw transcripts stay in the local scoring pipeline.
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { SpeechModel } from '../../../ts/index.ts'

const [path, manifest] = process.argv.slice(2)
if (!path || !manifest) throw new Error('Expected MODEL MANIFEST.tsv')
const sha = (file: string) => new Bun.CryptoHasher('sha256').update(readFileSync(file)).digest('hex')
const modelHash = sha(path)
using model = SpeechModel.loadFile(path)
for (const line of readFileSync(manifest, 'utf8').trimEnd().split('\n')) {
  const id = line.split('\t')[0]
  if (!/^\d+-\d+-\d+$/.test(id)) throw new Error('Invalid utterance ID')
  const audio = join(dirname(manifest), id + '.wav')
  const hash = sha(audio)
  const result = model.transcribeFile(audio, { threads: 4 })
  console.log(JSON.stringify({ id, modelHash, hash, result }))
}
