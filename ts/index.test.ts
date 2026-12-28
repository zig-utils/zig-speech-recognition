import { describe, expect, test } from 'bun:test'
import { SpeechModel, SpeechWorker, version } from './index.ts'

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
