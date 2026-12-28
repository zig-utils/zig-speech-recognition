import { SpeechModel, type StreamSession } from './index.ts'

let model: SpeechModel | undefined
let stream: StreamSession | undefined

function handle(op: string, args: any[]) {
  if (op === 'init') {
    model = args[0] === undefined ? SpeechModel.synthetic() : SpeechModel.loadFile(args[0])
    return
  }
  if (!model) throw new Error('No loaded model')
  switch (op) {
    case 'file': return model.transcribeFile(args[0], args[1])
    case 'bytes': return model.transcribeBytes(args[0], args[1])
    case 'pcm': return model.transcribePcm(args[0], args[1], args[2], args[3])
    case 'stream': {
      const next = model.createStream(args[0])
      stream?.free()
      stream = next
      return
    }
  }
  if (!stream) throw new Error('Create a stream before pushing audio')
  switch (op) {
    case 'push': return stream.pushPcm(args[0])
    case 'push16': return stream.pushPcmS16(args[0], args[1], args[2])
    case 'flush': return stream.flush()
    case 'reset': return stream.reset()
    default: throw new Error('Unknown worker operation')
  }
}

self.onmessage = ({ data }) => {
  if (data.op === 'close') {
    stream?.free()
    model?.free()
    self.postMessage({ closed: true })
    return
  }
  try { self.postMessage({ value: handle(data.op, data.args) }) }
  catch (e) { self.postMessage({ error: String(e) }) }
}
