import { SpeechModel, type StreamSession, type WorkerRequest, type WorkerResponse } from './index.ts'

let model: SpeechModel | undefined
let buffered = false
let stream: StreamSession | undefined

function handle({op,args}:WorkerRequest) {
  if (op === 'init') {
    model = args[0] === undefined ? SpeechModel.synthetic() : SpeechModel.loadFile(args[0])
    return model.info()
  }
  if (!model) throw new Error('No loaded model')
  if (op === 'file' || op === 'bytes' || op === 'pcm' || op === 'pcm16') {
    const options = op === 'file' || op === 'bytes' ? args[1] : args[3]
    if (options?.hotwords?.length || options?.prompt?.trim())
      model.preflight(options, op === 'file' || op === 'bytes' ? 'container' : 'pcm')
  }
  switch (op) {
    case 'info': return model.info()
    case 'preflight': return model.preflight(args[0],args[1])
    case 'detect': return model.detectLanguage(args[0], args[1])
    case 'adapter': {
      if (buffered) throw Object.assign(new Error('Flush or reset buffered speech before attaching an adapter'),{code:'StreamBusy'})
      const count = model.attachLoraFile(args[0])
      stream?.reset()
      return count
    }
    case 'file': return model.transcribeFile(args[0], args[1])
    case 'bytes': return model.transcribeBytes(args[0], args[1])
    case 'pcm': return model.transcribePcm(args[0], args[1], args[2], args[3])
    case 'pcm16': return model.transcribePcmS16(args[0], args[1], args[2], args[3])
    case 'stream': {
      if (buffered) throw Object.assign(new Error('Flush or reset buffered speech before replacing the stream'),{code:'StreamBusy'})
      const next = model.createStream(args[0])
      stream?.free()
      stream = next
      return
    }
  }
  if (!stream) throw Object.assign(new Error('Create a stream before '+op),{code:'StreamNotCreated'})
  switch (op) {
    case 'push':
    case 'push16': {
      const result = op === 'push' ? stream.pushPcm(args[0]) : stream.pushPcmS16(args[0], args[1], args[2])
      buffered = result.pendingTail
      return result
    }
    case 'flush':
    case 'reset': {
      const result = op === 'flush' ? stream.flush() : stream.reset()
      buffered = false
      return result
    }
    default: {const missing:never=op;throw new Error('Unknown worker operation '+missing)}
  }
}

function send(response:WorkerResponse){ self.postMessage(response) }
self.onmessage = ({ data }: MessageEvent<WorkerRequest | {op:'close'}>) => {
  if (data.op === 'close') {
    stream?.free()
    model?.free()
    send({ closed: true })
    return
  }
  try { send({ value: handle(data) }) }
  catch (e: any) {
    send({ error: { name: e?.name ?? 'Error', message: e?.message ?? String(e), stack: e?.stack, code: e?.code, status: e?.status } })
  }
}
