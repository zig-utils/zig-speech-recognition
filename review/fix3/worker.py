from pathlib import Path
p=Path("ts/index.ts")
s=p.read_text()+'''
type WorkerOptions = Omit<TranscribeOptions, 'draftModel'>

/** One worker owns its model and live session. Await each operation before
 * submitting the next chunk. Overlapping submissions fail before copying PCM. */
export class SpeechWorker {
  private readonly worker = new Worker(new URL('./worker.ts', import.meta.url))
  private pending?: { resolve: (result: any) => void, reject: (error: Error) => void }
  private closing?: Promise<void>
  private finishClose?: () => void
  private stopped = false

  private constructor() {
    this.worker.onmessage = ({ data }) => {
      const call = this.pending
      this.pending = undefined
      if (data.closed) this.stop()
      else if (data.error !== undefined) call?.reject(new Error(data.error))
      else call?.resolve(data.value)
      if (this.closing && !this.stopped) this.worker.postMessage({ op: 'close' })
    }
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
      await client.call('init', path)
      return client
    }
    catch (e) {
      await client.close()
      throw e
    }
  }

  private call<T>(op: string, ...args: unknown[]): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      if (this.closing || this.stopped) throw new Error('Speech worker is closed')
      if (this.pending) throw new Error('Speech worker is busy, await the previous operation')
      this.worker.postMessage({ op, args })
      this.pending = { resolve, reject }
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

  createStream(opts?: StreamOptions): Promise<void> {
    return this.call('stream', opts)
  }

  pushPcm(samples16k: Float32Array): Promise<StreamUpdate> {
    return this.call('push', samples16k)
  }

  pushPcmS16(samples: Int16Array, rate = 16000, channels = 1): Promise<StreamUpdate> {
    return this.call('push16', samples, rate, channels)
  }

  flush(): Promise<StreamUpdate> { return this.call('flush') }
  reset(): Promise<void> { return this.call('reset') }

  private stop(): void {
    this.stopped = true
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
'''
p.write_text(s)
Path("ts/worker.ts").write_text('''import { SpeechModel, type StreamSession } from './index.ts'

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
''')
p=Path("ts/index.test.ts")
s=p.read_text().replace('import { SpeechModel, version }','import { SpeechModel, SpeechWorker, version }')+'''
test('worker keeps the event loop responsive, bounds pending work and drains on close', async () => {
  const worker = await SpeechWorker.synthetic()
  try {
    await worker.createStream({ stepMs: 200, threads: 1 })
    const pcm = new Float32Array(32000)
    for (let i = 0; i < pcm.length; i++) pcm[i] = 0.25 * Math.sin(i * 0.1)
    let ticks = 0
    const timer = setInterval(() => ticks++, 1)
    try {
      const pending = worker.pushPcm(pcm)
      await expect(worker.pushPcm(pcm)).rejects.toThrow('busy')
      const update = await pending
      expect(update.audioCursorMs).toBe(2000)
      expect(ticks).toBeGreaterThan(0)
    }
    finally { clearInterval(timer) }
    const final = worker.flush()
    await worker.close()
    await final
    await expect(worker.reset()).rejects.toThrow('closed')
  }
  finally { await worker.close() }
})
'''
p.write_text(s)
p=Path('package.json')
p.write_text(p.read_text().replace('    "ts/index.ts"\n','    "ts/index.ts",\n    "ts/worker.ts"\n'))
