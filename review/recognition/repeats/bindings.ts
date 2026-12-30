// Run on the canonical PCM WAVs written by pairs.py. One push and flush
// per stream isolates finalization from incremental chunk scheduling.
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { SpeechError, SpeechModel, Status } from '../../../ts/index.ts'

const [path, dir, liveOnly, stride] = process.argv.slice(2)
const block = Number(stride ?? 0)
if ((liveOnly && liveOnly !== '--live') || !Number.isSafeInteger(block) || block < 0)
  throw new Error('Expected MODEL AUDIO [--live [BLOCK_SAMPLES]]')
if (!path || !dir) throw new Error('Expected MODEL AUDIO')
const sha = (data: Uint8Array) => new Bun.CryptoHasher('sha256').update(data).digest('hex')
const modelHash = sha(readFileSync(path))
using model = SpeechModel.loadFile(path)
const opts = { threads: 4 }
for (const name of readdirSync(dir).filter(n => n.endsWith('.wav')).sort()) {
  const wav = readFileSync(join(dir, name))
  if (wav.toString('ascii', 0, 4) !== 'RIFF' || wav.toString('ascii', 8, 16) !== 'WAVEfmt ' ||
      wav.readUInt32LE(16) !== 16 || wav.readUInt16LE(20) !== 1 || wav.readUInt16LE(22) !== 1 ||
      wav.readUInt32LE(24) !== 16000 || wav.readUInt16LE(34) !== 16 ||
      wav.toString('ascii', 36, 40) !== 'data' || wav.readUInt32LE(40) !== wav.length - 44 ||
      wav.length <= 44 || wav.length % 2 !== 0) throw new Error('Unexpected WAV header for ' + name)
  const pcm = wav.subarray(44)
  const pcmHash = sha(pcm)
  const samples = new Int16Array(pcm.buffer, pcm.byteOffset, pcm.byteLength / 2)
  const offline = liveOnly ? undefined : model.transcribePcmS16(samples, 16000, 1, opts).text
  using session = model.createStream(opts)
  let prefix = ''
  const step = block || samples.length
  let live = ''
  let failure: string | undefined
  try {
    for (let start = 0; start < samples.length; start += step) {
      prefix += session.pushPcmS16(samples.subarray(start, start + step), 16000, 1).confirmedText
    }
    live = prefix + session.flush().confirmedText
  } catch (err) {
    if (!liveOnly || !(err instanceof SpeechError) || err.status !== Status.recognitionFailed) throw err
    failure = err.message.split(': ').at(-1)
    live = prefix
  }
  console.log(JSON.stringify({ name, pcmHash, modelHash, offline, live, failure, prefix: liveOnly ? prefix : undefined }))
}
