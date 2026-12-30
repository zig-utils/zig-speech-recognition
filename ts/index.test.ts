import { describe, expect, test } from 'bun:test'
import { SpeechModel, SpeechWorker, recognitionLanguage, version } from './index.ts'

describe('zig-speech-recognition Bun FFI', () => {
  test('reports library version >= 0.1.0', () => {
    expect(version()).toBeGreaterThanOrEqual(100)
  })

  test('loads synthetic model, transcribes PCM, and runs streaming session', () => {
    using model = SpeechModel.synthetic()
    const info = model.info()
    expect(info.n_mels).toBe(80)
    expect(info.n_audio_layer).toBe(1)

    const pcm = new Float32Array(4000)
    for (let i = 0; i < pcm.length; i++) {
      pcm[i] = 0.2 * Math.sin((2 * Math.PI * 440 * i) / 16000)
    }

    const tr = model.transcribePcm(pcm, 16000, 1, {
      useVad: false,
      threads: 1,
      wordTimestamps: true,
      format: 'vtt',
    })
    expect(tr.duration).toBeCloseTo(0.25, 2)
    expect(Array.isArray(tr.segments)).toBe(true)
    expect(tr.formatted?.startsWith('WEBVTT')).toBe(true)

    const pcmS16 = new Int16Array(pcm.length)
    for (let i = 0; i < pcm.length; i++) pcmS16[i] = Math.round(pcm[i]! * 32767)
    const trS16 = model.transcribePcmS16(pcmS16, 16000, 1, { useVad: false, threads: 1 })
    expect(trS16.duration).toBeCloseTo(0.25, 2)

    using stream = model.createStream(500)
    const u1 = stream.pushPcm(pcm)
    expect(u1.audioCursorMs).toBe(250)
    const u1b = stream.pushPcmS16(pcmS16, 16000, 1)
    expect(u1b.audioCursorMs).toBe(500)
    const u2 = stream.flush()
    expect(typeof u2.confirmedText).toBe('string')
  })
})

test('stream retains its model beyond the owner disposal scope', () => {
  function makeStream() {
    using model = SpeechModel.synthetic()
    return model.createStream({ stepMs: 200, threads: 1 })
  }
  using stream = makeStream()
  expect(stream.pushPcm(new Float32Array(3200).fill(0.1)).audioCursorMs).toBe(200)
  expect(stream.flush().audioCursorMs).toBe(200)
})

test('rejects unsupported search options and tasks and preserves verbose metadata', () => {
  using model = SpeechModel.synthetic()
  const pcm = new Float32Array(4000).fill(0.1)
  for (const opts of [{ beamSize: 9 }, { bestOf: 33 }, { patience: 0.5 }, { beamSize: 256 }, { threads: -1 }, { speakers: 1.5 }, { hotwordBoost: Infinity }, { temperature: NaN }])
    expect(() => model.transcribePcm(pcm, 16000, 1, opts)).toThrow(RangeError)
  expect(() => model.createStream({ agreementN: 9 })).toThrow(RangeError)
  expect(() => model.transcribePcm(pcm, 16000, 256)).toThrow(RangeError)
  expect(() => model.transcribePcm(pcm, 16000, 1, { task: 'translate' })).toThrow()
  expect(() => model.transcribePcm(pcm, 16000, 1, { language: 'invalid' })).toThrow()
  const tr = model.transcribePcm(pcm, 16000, 1, { task: 'transcribe', useVad: false, threads: 1, format: 'verbose_json' })
  const { formatted, ...original } = tr
  expect(JSON.parse(formatted!)).toEqual(original)
})

test('stream privacy, reset and change notifications share one lifetime', () => {
  using model = SpeechModel.synthetic()
  expect(() => model.createStream({ redact: ['not-a-category'] })).toThrow()
  using stream = model.createStream({ redact: ['phone', 'email'], changesOnly: true, stepMs: 500 })
  const block = new Float32Array(8000).fill(0.1)
  expect(stream.pushPcm(block).tentativeText).toEqual('')
  expect(stream.pushPcm(block.subarray(0, 320)).tentativeChanged).toEqual(false)
  stream.reset()
  expect(stream.pushPcm(block.subarray(0, 320)).audioCursorMs).toEqual(20)
  expect(stream.flush().tentativeText).toEqual('')
})

test('encoded readers handle short reads, trailing MP4 and callback cancellation', async () => {
  using model = SpeechModel.synthetic()
  for (const name of ['pulse.flac', 'late.m4a']) {
    const data = new Uint8Array(await Bun.file(new URL('../src/audio/fixtures/' + name, import.meta.url)).arrayBuffer())
    const opts = { useVad: false, threads: 1 }
    const expected = model.transcribeBytes(data, opts)
    let offset = 0
    const pull = (buf: Uint8Array) => {
      const n = Math.min(data.length - offset, buf.length, 37)
      buf.set(data.subarray(offset, offset + n))
      offset += n
      return n
    }
    const actual = model.transcribeReader(pull, opts)
    expect(actual.duration).toBe(expected.duration)
    expect(actual.text).toBe(expected.text)
    offset = 0
    const texts: string[] = []
    const summary = model.transcribeReader(pull, opts, seg => { texts.push(seg.text) })
    expect(texts).toEqual(expected.segments.map(seg => seg.text))
    expect(summary.segments.length).toBe(0)
    expect(summary.segment_count).toBe(texts.length)
    if (texts.length) {
      offset = 0
      expect(() => model.transcribeReader(pull, opts, (async () => false) as any)).toThrow('synchronously')
      offset = 0
      expect(() => model.transcribeReader(pull, opts, () => false)).toThrow('Cancelled')
    }
  }
  expect(() => model.transcribeReader(() => { throw new Error('cancel read') })).toThrow('cancel read')
})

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

test('accepts Philippine English spellings and rejects languages the model cannot decode', () => {
  using model = SpeechModel.synthetic()
  const pcm = new Float32Array(4000).fill(0.1)
  // The synthetic model is English-only: every English spelling works, Tagalog and Cebuano do not.
  for (const language of ['en', 'en-PH', 'en_PH', 'english', 'eng', 'auto']) {
    const tr = model.transcribePcm(pcm, 16000, 1, { language, useVad: false, threads: 1 })
    expect(typeof tr.language).toBe('string')
    using stream = model.createStream({ language, stepMs: 500, threads: 1 })
    expect(stream.pushPcm(pcm).audioCursorMs).toBe(250)
  }
  for (const language of ['fil', 'fil-PH', 'ceb', 'bisaya', 'tl,en', 'cebu'])
    expect(() => model.transcribePcm(pcm, 16000, 1, { language, useVad: false, threads: 1 })).toThrow()
})

test('invalid C strings, runtime options and synchronous callback failures', () => {
  using model = SpeechModel.synthetic()
  for (const options of [{ task: 'typo' }, { language: 'en\0fr' }, { hotwords: ['a\0b'] },
    { redact: ['phone\0,email'] }, { redact: ['   '] }, { prompt: 'x\0y' }, { repetitionPenalty: .8 }]) {
    expect(() => model.transcribeReader(() => 0, options as any)).toThrow(RangeError)
    expect(() => model.transcribePcm(new Float32Array(100), 16000, 1, options as any)).toThrow(RangeError)
    expect(() => model.transcribeBytes(new Uint8Array(100), options as any)).toThrow(RangeError)
  }
  expect(() => model.createStream({ language: 'en\0fr' })).toThrow(RangeError)
  expect(() => model.transcribeReader((async () => 0) as any)).toThrow('synchronously')
  for (const reason of [undefined, null, 'stop', new Error('stop')]) {
    let caught = false
    try { model.transcribeReader(() => { throw reason }) }
    catch (e) { caught = true; expect(e).toBe(reason) }
    expect(caught).toBe(true)
  }
})

test('worker preserves errors, pending speech and transfer ownership', async () => {
  const worker = await SpeechWorker.synthetic()
  try {
    const taskError = await worker.transcribeBytes(new Uint8Array(4), { task: 'other' } as any).catch(e => e)
    expect(taskError).toBeInstanceOf(RangeError)
    await worker.createStream({ threads: 1 })
    const full = new Float32Array(320)
    await worker.pushPcm(full, { transfer: true })
    expect(full.byteLength).toBe(0)
    const replacement = await worker.createStream().catch(e => e)
    expect(replacement.message).toContain('Flush or reset')
    const shared = new Float32Array(640)
    expect((await worker.pushPcm(shared.subarray(0, 320), { transfer: true })).audioCursorMs).toBe(40)
    expect(shared.length).toBe(640)
    await worker.reset()
    await worker.createStream()
  } finally { await worker.close() }
})

test('validate before detaching and preserve empty stream cursors', async () => {
  using model = SpeechModel.synthetic()
  using stream = model.createStream()
  expect(() => model.transcribeFile('')).toThrow(RangeError)
  expect(() => model.transcribeBytes(new Uint8Array())).toThrow(RangeError)
  let reads = 0
  expect(() => model.transcribeReader(() => ++reads, { format: 'invalid' as any })).toThrow(RangeError)
  expect(reads).toBe(0)
  const samples = new Float32Array(320)
  stream.pushPcm(samples)
  expect(stream.pushPcmS16(new Int16Array()).audioCursorMs).toBe(20)
  for (const opts of [{ threads: 999 }, { speakers: 1025 }, { format: 'bad' }, { maxLineWidth: 4097 },
    { maxWordsPerCue: 4097 }, { format: 'ass', maxLineWidth: 12 }])
    expect(() => model.transcribePcm(samples, 16000, 1, opts as any)).toThrow(RangeError)
  await using w = await SpeechWorker.synthetic()
  expect((await w.info()).n_mels).toBe(80)
  await expect(w.transcribePcm(samples, 16000, 1, { transfer: true, threads: 0 })).rejects.toThrow()
  await expect(w.pushPcm(samples, { transfer: true })).rejects.toThrow()
  expect(samples.byteLength).toBe(1280)
  await expect(w.detectLanguage(new Uint8Array())).rejects.toThrow()
  expect(await w.attachLoraFile('').catch(e => e)).toBeInstanceOf(RangeError)
  await w.createStream()
  await w.pushPcm(samples.subarray(0), { transfer: true })
  const blocked = await w.attachLoraFile('missing.safetensors').catch(e => e)
  expect(blocked.message).toContain('buffered')
  expect(samples.byteLength).toBe(0)
})

test('worker preflight keeps invalid inputs usable and resets stream format on flush', async () => {
  await using w = await SpeechWorker.synthetic()
  for (const opts of [{trackId: 1}, {task:'translate' as const}, {language:' '}, {language:'zzz'},
    {format:'txt' as const, maxWordsPerCue:1}, {hotwords:['one,two']}]) {
    const samples = new Float32Array(320)
    await expect(w.transcribePcm(samples,16000,1,{...opts,transfer:true})).rejects.toThrow()
    expect(samples.byteLength).toBe(1280)
  }
  await w.createStream({ endpoint:'fixed',silenceCommitMs:1200 })
  const frame = new Int16Array(320)
  await w.pushPcmS16(frame,16000)
  await expect(w.pushPcmS16(frame,48000,1,{transfer:true})).rejects.toThrow()
  expect(frame.byteLength).toBe(640)
  await w.flush()
  const slab = new Int16Array(1 << 20)
  const update = await w.pushPcmS16(slab.subarray(128,608),48000,1,{transfer:true})
  expect(update.audioCursorMs).toBeGreaterThan(0)
  expect(slab.byteLength).toBe(2 << 20)
})

test('preflight protects buffers and agrees with local validation', async () => {
  using local = SpeechModel.synthetic()
  await using worker = await SpeechWorker.synthetic()
  const pcm = new Float32Array(1600)
  for (const opts of [{language: ''}, {useVad: false, vadSpeechPadMs: 0}, {hotwordBoost: 2}, {diarize: false, speakers: 2}]) {
    expect(() => local.transcribePcm(pcm, 16000, 1, opts)).toThrow()
    await expect(worker.transcribePcm(pcm, 16000, 1, { ...opts, transfer: true })).rejects.toThrow()
  }
  await worker.preflight({})
  const options = { hotwords: ['one', 'two'] }
  expect(() => local.preflight(options)).toThrow()
  expect(await worker.preflight(options).catch(e => e)).toBeInstanceOf(Error)
  expect(await worker.transcribePcm(pcm, 16000, 1, { ...options, transfer: true }).catch(e => e)).toBeInstanceOf(Error)
  expect(pcm.byteLength).toBe(6400)
  const result = local.transcribePcm(pcm, 16000, 1, {format:'HTM', maxLineWidth:18, seed:0x8000000000000001n})
  expect(result.formatted).toContain('<html')
})

test('unexpected worker exit rejects the outstanding call and settles close', async () => {
  const worker = await SpeechWorker.synthetic()
  const pending = worker.info().catch(e => e)
  const closing = worker.close()
  const underlying = (worker as unknown as { worker: Worker }).worker
  underlying.dispatchEvent(new Event('close'))
  expect((await pending).message).toContain('exited')
  await closing
  await worker.close()
})

// This function is type-checked only. Conditional delivery can return a summary.
function checkReaderTypes(model: SpeechModel, emit: (() => void) | undefined) {
  const read = () => 0
  const maybe = model.transcribeReader(read, {}, emit)
  // @ts-expect-error Conditional delivery may return a summary without a formatted export.
  maybe.formatted
  model.transcribeReader(read, { format: 'htm' }).segments
  model.transcribeReader(read, { format: 'html' }).segments
  // @ts-expect-error Callback-only readers cannot produce a formatted transcript.
  model.transcribeReader(read, { format: 'srt' }, () => {})
  // @ts-expect-error Unknown aliases are excluded by the generated catalog.
  model.transcribeReader(read, { format: 'html5' })
}
void checkReaderTypes

test('silent formats, typed PCM and input-aware checks agree before transfer', async () => {
  using model = SpeechModel.synthetic()
  await using worker = await SpeechWorker.synthetic()
  for (const format of ['jsonl','ndjson','srt','lrc'] as const) {
    const pcm = new Int16Array(6402)
    const part = pcm.subarray(1,6401)
    expect(model.transcribePcmS16(part,16000,1,{format}).formatted).toBe('')
    expect((await worker.transcribePcmS16(part,16000,1,{format,transfer:true})).formatted).toBe('')
    expect(pcm.byteLength).toBe(12804)
  }
  for (const opts of [{trackId:1},{temperature:1e-52,bestOf:2,temperatureFallback:false}]) {
    const audio = new Float32Array(6400)
    expect(() => model.preflight(opts,'pcm')).toThrow()
    await expect(worker.preflight(opts,'pcm')).rejects.toThrow()
    await expect(worker.transcribePcm(audio,16000,1,{...opts,transfer:true})).rejects.toThrow()
    expect(audio.byteLength).toBe(25600)
  }
})

test('worker and local model report stable option codes and detection scan details', async () => {
  using model = SpeechModel.synthetic()
  await using worker = await SpeechWorker.synthetic()
  for (const [opts, code] of [
    [{ trackId: 1 }, 'TrackNotFound'],
    [{ task: 'translate' }, 'UnsupportedTask'],
    [{ language: 'zz' }, 'UnsupportedLanguage'],
  ] as const) {
    let localCode
    try { model.preflight(opts, 'pcm') } catch (err) { localCode = (err as any).code }
    expect(localCode).toBe(code)
    expect((await worker.preflight(opts, 'pcm').catch(err => err))?.code).toBe(code)
    const audio = new Int16Array(8000)
    const err = await worker.transcribePcmS16(audio, 16000, 1, { ...opts, transfer: true }).catch(e => e)
    expect(err.code).toBe(code)
    expect(audio.byteLength).toBe(16000)
  }
  const wav = Buffer.concat([
    Buffer.from('524946460000000057415645666d74201000000001000100803e0000007d0000020010006461746100000000', 'hex'),
    Buffer.alloc(16000),
  ])
  wav.writeUInt32LE(wav.length - 8, 4)
  wav.writeUInt32LE(16000, 40)
  const detection = model.detectLanguage(wav)
  expect(detection.reason).toBe('silence')
  expect(detection.scannedMs).toBe(500)
  expect(await worker.detectLanguage(wav)).toEqual(detection)
})


test('validate search precision, stream recovery and mixed-case formats', () => {
  using model = SpeechModel.synthetic()
  const pcm = new Int16Array(3200)
  for (const options of [{ temperature: 2.00000001 }, { patience: 1.00000001 },
    { temperature: 1e-50 }, { wordTimestamps: false, maxWordsPerCue: 1, format: 'SrT' as const }])
    expect(() => model.transcribePcmS16(pcm, 16000, 1, options)).toThrow()
  expect(model.transcribePcmS16(pcm, 16000, 1, { format: 'VtT', maxLineWidth: 0 }).formatted).toStartWith('WEBVTT')
  for (const options of [{ language: '  ' }, { language: 'zzz' }, { silenceRmsThreshold: 1.00000001 }])
    expect(() => model.createStream(options)).toThrow()
  for (const stepMs of [1, 9, 10, 199]) {
    using session = model.createStream({ language: ' English ', stepMs })
    session.pushPcmS16(new Int16Array(1), 16000, 2)
    expect(() => session.flush()).toThrow(expect.objectContaining({ code: 'TruncatedPcmFrame' }))
    expect(() => session.pushPcmS16(new Int16Array(1), 8000, 2)).toThrow(expect.objectContaining({ code: 'StreamFormatChanged' }))
    session.pushPcmS16(new Int16Array(1), 16000, 2)
    expect(() => session.flush()).not.toThrow()
  }
})

test('extended options validate before transfer and preserve explicit zeros', async () => {
  using local = SpeechModel.synthetic()
  await using worker = await SpeechWorker.synthetic()
  const settings = { noSpeechThreshold: 0, logprobThreshold: 0, compressionRatioThreshold: 2.4,
    redact: ['\u00a0card '], redactCardCodes: true, redactSpokenDigits: true, strictWave: true }
  local.preflight(settings)
  await worker.preflight(settings)
  for (const bad of [{temperatureFallback: 0, bestOf: 2}, {diarize: 'false'}, {hotwords: 'foo'},
    {noSpeechThreshold: 1.1}, {logprobThreshold: 0.1}, {compressionRatioThreshold: 0},
    {redact: ['phone'], redactCardCodes:true}, {format:'txt',maxLineWidth:0}]) {
    const input = new Float32Array(400)
    expect(() => local.preflight(bad as any)).toThrow()
    await expect(worker.transcribePcm(input,16000,1,{...bad, transfer:true} as any)).rejects.toThrow()
    expect(input.byteLength).toBe(1600)
  }
  expect(() => local.preflight({},'frames' as any)).toThrow()
  const input = new Float32Array(400)
  await expect(worker.transcribePcm(input,16000,1,{...settings,transfer:true})).rejects.toThrow('strictWave')
  expect(input.byteLength).toBe(1600)
  await worker.transcribePcm(input,16000,1,{...settings, strictWave:false, prompt:'  ', transfer:true})
  expect(input.byteLength).toBe(0)
  using stream = local.createStream({redact:['card'],redactCardCodes:true})
  stream.pushPcmS16(new Int16Array(100),8000,1)
  expect(() => stream.pushPcm(new Float32Array(100))).toThrow(/8000\/1.*16000\/1/)
})

test('native language, policy and stream metadata agree before and after flush', async () => {
  using model = SpeechModel.synthetic()
  expect(recognitionLanguage('English').code).toBe('en')
  expect(recognitionLanguage('EN_us').regionIgnored).toBe(true)
  expect(() => recognitionLanguage('en-US', true)).toThrow()
  const policies = { redact: ['card','ssn','ip','email','dob'], redactPartialSsn:true,
    redactPartialCard:true, redactInternalMailboxes:true, redactBirthCuesOnly:true, redactPreserveQuantities:true }
  model.preflight(policies)
  for (const opts of [{ redact:['phone'], redactPartalSsn:true }, { temperature:1e-40 }, { logprobThreshold:-1e-40 }])
    expect(() => model.preflight(opts as any)).toThrow()
  for (const channels of [2,6]) {
    using stream = model.createStream({...policies,silenceCommitMs:1})
    expect(stream.silenceCommitMs).toBe(125)
    expect(stream.pendingTail).toBe(false)
    const first = stream.pushPcmS16(new Int16Array(1),16000,channels)
    expect(first.remainingFrameSamples).toBe(channels-1)
    expect(first.pendingTail).toBe(true)
    expect(first.reason).toBe('buffering')
    expect(first.spanStartMs).toBe(0)
    stream.pushPcmS16(new Int16Array(channels-1),16000,channels)
    expect(stream.remainingFrameSamples).toBe(0)
    stream.flush()
    expect(stream.pendingTail).toBe(false)
  }
  using disabled = model.createStream({silenceCommitMs:0})
  expect(disabled.endpointActive).toBe(false)
})

test('worker cancellation drains, preserves input on refused transfer and accepts the next job', async () => {
  await using worker = await SpeechWorker.synthetic()
  expect(worker.ready).toBe(true)
  const data = new Float32Array(3200)
  await expect(worker.transcribePcm(data.subarray(1),16000,1,{requireTransfer:true})).rejects.toThrow(/whole/)
  await expect(worker.transcribePcm(new Int16Array(40) as any)).rejects.toThrow()
  expect(data.byteLength).toBe(12800)
  const job = worker.transcribePcm(data,16000,1,{requireTransfer:true})
  expect(data.byteLength).toBe(0)
  expect(worker.busy).toBe(true)
  const idle=worker.whenIdle()
  expect(worker.cancelPending()).toBe(true)
  expect(worker.cancelPending()).toBe(false)
  await expect(job).rejects.toThrow(/cancelled/)
  await idle
  expect(worker.ready).toBe(true)
  await worker.preflight({},'pcm')
  await expect(worker.preflight({trackId:2},'pcm')).rejects.toThrow()
})

test('runtime options fail before transferring PCM or opening streams',async()=>{
  using model=SpeechModel.synthetic()
  await using worker=await SpeechWorker.synthetic()
  for(const bad of [{mask:['email']},{beam_size:0},{beamSize:null},{strictLanguage:true,language:'en-US'}])
    expect(()=>model.preflight(bad as any)).toThrow()
  for(const bad of [{groupRedactions:true,redact:['email']},{mask:['phone']},{prompt:'hello'},{stepMs:null}])
    expect(()=>model.createStream(bad as any)).toThrow()
  const pcm=new Int16Array(1600).fill(37)
  for(const opts of [{transfer:false,requireTransfer:true},{transfer:true,mask:['email']}]) {
    await expect(worker.transcribePcmS16(pcm,16000,1,opts)).rejects.toThrow()
    expect(pcm.byteLength).toBe(3200)
    expect(pcm[1599]).toBe(37)
  }
  using stream=model.createStream({endpoint:'adaptive',silenceCommitMs:0})
  expect(stream.endpoint).toBe('disabled')
  expect(stream.pushPcmS16(new Int16Array(1),44100,2).inputFormat).toBe('44100/2')
  expect(stream.pendingStage).toBe('frame')
  stream.reset()
  expect(stream.pushPcm(new Float32Array(0)).inputFormat).toBeUndefined()
})

test('preflight rejects invisible options without invoking getters or moving audio', async () => {
  using model = SpeechModel.synthetic()
  await using worker = await SpeechWorker.synthetic()
  let reads = 0
  const invisible = [
    new Map([['redact',['email']]]), new Date(0),
    Object.create({redact:['phone']}),
    Object.defineProperty({},'redact',{ value:['email'] }),
    Object.defineProperty({},'redact',{ enumerable:true, get() { reads++; return ['phone'] } }),
  ]
  for (const opts of invisible) {
    expect(() => model.preflight(opts,'pcm')).toThrow()
    expect(() => model.createStream(opts)).toThrow()
  }
  expect(reads).toBe(0)
  for (const opt of [{strictWave:true},{prompt:'\uD800'},{hotwords:['\u200b','one']}]) {
    const pcm = new Int16Array(1600)
    try {
      await worker.transcribePcmS16(pcm,16000,1,{...opt,transfer:true})
      throw new Error('unexpected recognition')
    } catch (err:any) {
      expect(err.code).toBeTruthy()
      if ('hotwords' in opt) expect(err.message).toContain('index 0')
    }
    expect(pcm.byteLength).toBe(3200)
  }
})

test('stream generations, clamp and packets before the first decode', () => {
  using model = SpeechModel.synthetic()
  for (const n of [0,1,124,125,126]) {
    using stream = model.createStream({stepMs:100,silenceCommitMs:n})
    const d = stream.diagnostics
    expect(d.requestedSilenceMs).toBe(n)
    expect(d.effectiveSilenceMs).toBe(n ? Math.max(125,n) : 0)
    expect(d.silenceClamped).toBe(n>0 && n<125)
    expect(stream.pushPcm(new Float32Array(99*16)).reason).toBe('buffering')
    expect(stream.pushPcm(new Float32Array(16)).audioCursorMs).toBe(100)
    expect(stream.pushPcm(new Float32Array(16)).audioCursorMs).toBe(101)
    expect(stream.flush().generation).toBe(0)
    expect(stream.flush().generation).toBe(1)
    stream.reset()
    expect(stream.diagnostics.generation).toBe(3)
  }
  for (const n of [NaN, Infinity, -Infinity])
    expect(() => model.createStream({ stepMs:n })).toThrow(String(n))
})

test('required ownership is rejected on paths, local detection and model-dependent preflight', async () => {
  using model = SpeechModel.synthetic()
  await using worker = await SpeechWorker.synthetic()
  expect(() => model.detectLanguage(new Uint8Array(16),{transfer:true} as any)).toThrow(/Worker/)
  await expect(worker.transcribeFile('file.wav',{requireTransfer:true})).rejects.toThrow(/buffer/)
  await expect(worker.preflight({requireTransfer:true, prompt:'test'},'pcm')).rejects.toThrow(/transfer/i)
  await worker.preflight({requireTransfer:true},'pcm')
})

test('language hints accept the native aliases and candidate lists', () => {
  using model = SpeechModel.synthetic()
  for (const [tag, code] of [['fil-PH','tl'],['Taglish','tl'],['ceb_PH','ceb'],['bisaya','ceb'],['eng','en'],['en-PH','en']] as const)
    expect(recognitionLanguage(tag).code).toBe(code)
  for (const tag of ['fil-','filipino-PH','cebu','tl,en','']) expect(() => recognitionLanguage(tag)).toThrow()
  const pcm = new Float32Array(1600)
  // Lists reach the native check. This English-only model rejects Tagalog, not English.
  expect(typeof model.transcribePcm(pcm, 16000, 1, { language: 'en,en-PH', threads: 1 }).language).toBe('string')
  for (const language of ['auto,en', 'en,', 'tl,en'])
    expect(() => model.transcribePcm(pcm, 16000, 1, { language, threads: 1 })).toThrow()
})
