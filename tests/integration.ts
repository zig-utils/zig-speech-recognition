import assert from 'node:assert/strict'
import { createConnection } from 'node:net'
import { mkdtempSync, readdirSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { SpeechModel } from '../ts/index.ts'

const dir = mkdtempSync(join(tmpdir(), 'zsr-integration-'))
const asr = process.env.ASR_BIN ?? join(import.meta.dir, '../zig-out/bin', process.platform === 'win32' ? 'asr.exe' : 'asr')
const model = join(dir, 'fixture.bin')
const pcm = Buffer.alloc(16000)
for (let i = 0; i < pcm.length / 2; i++) pcm.writeInt16LE(Math.round(8000 * Math.sin(i * 0.1)), i * 2)
const wav = Buffer.concat([Buffer.from('524946460000000057415645666d74201000000001000100803e0000007d0000020010006461746100000000', 'hex'), pcm])
wav.writeUInt32LE(wav.length - 8, 4)
wav.writeUInt32LE(pcm.length, 40)

function cli(args: string[], stdin: Buffer = Buffer.alloc(0)) {
  const result = Bun.spawnSync([asr, ...args], { stdin, timeout: 15000 })
  return { code: result.exitCode, out: result.stdout.toString(), err: result.stderr.toString() }
}

async function trailingIndex() {
  const scratch = mkdtempSync(join(dir, 'mp4-'))
  const path = join(import.meta.dir, '../src/audio/fixtures/late.m4a')
  const bytes = Buffer.from(await Bun.file(path).arrayBuffer())
  const index = bytes.indexOf('moov') - 4
  assert.ok(index > bytes.indexOf('mdat'))
  const args = ['transcribe', '-m', model, '-t', '1', '--no-vad', '-f', 'verbose_json']
  const reference = cli([...args, path])
  assert.equal(reference.code, 0, reference.err)

  async function pipe(data: Buffer, temp = scratch) {
    const child = Bun.spawn([asr, ...args, '-'], {
      stdin: 'pipe', stdout: 'pipe', stderr: 'pipe', env: { ...process.env, TMPDIR: temp },
    })
    const timeout = setTimeout(() => child.kill(), 15000)
    try {
      child.stdin.write(data)
      await child.stdin.end()
      const [code, out, err] = await Promise.all([
        child.exited, new Response(child.stdout).text(), new Response(child.stderr).text(),
      ])
      assert.deepEqual(readdirSync(scratch), [])
      return { code, out, err }
    } finally {
      clearTimeout(timeout)
      if (child.exitCode === null) child.kill()
      await child.exited
    }
  }

  const result = await pipe(bytes)
  assert.equal(result.code, 0, result.err)
  const expected = JSON.parse(reference.out)
  const actual = JSON.parse(result.out)
  assert.equal(actual.duration, expected.duration)
  assert.deepEqual(actual.segments, expected.segments)
  assert.notEqual((await pipe(bytes.subarray(0, index + 10))).code, 0)
  const unavailable = await pipe(bytes.subarray(0, 64), join(scratch, 'missing'))
  assert.notEqual(unavailable.code, 0)
  assert.match(unavailable.err, /temporary storage/)
  const noDisk = await pipe(wav, join(scratch, 'missing'))
  assert.equal(noDisk.code, 0, noDisk.err)
}

async function compressedBeforeEof() {
  const bytes = await Bun.file(join(import.meta.dir, '../src/audio/fixtures/live.flac')).bytes()
  const child = Bun.spawn([asr, 'transcribe', '-m', model, '--no-vad', '--live', '-t', '1', '-'], {
    stdin: 'pipe', stdout: 'pipe', stderr: 'pipe',
  })
  const timeout = setTimeout(() => child.kill(), 30000)
  try {
    const reader = child.stdout.getReader()
    for (let i = 0; i < bytes.length - 1; i += 137) {
      child.stdin.write(bytes.subarray(i, Math.min(i + 137, bytes.length - 1)))
    }
    await child.stdin.flush()
    const first = await reader.read()
    assert.ok(!first.done && first.value.length > 0, 'expected live text before the final FLAC byte')
    assert.equal(child.exitCode, null)
    child.stdin.write(bytes.subarray(-1))
    await child.stdin.end()
    while (!(await reader.read()).done) { /* drain remaining segments */ }
    assert.equal(await child.exited, 0, await new Response(child.stderr).text())
  } finally {
    clearTimeout(timeout)
    if (child.exitCode === null) child.kill()
    await child.exited
  }
}

async function streamUpload(url: string) {
  await new Promise<void>((resolve, reject) => {
    const sock = createConnection(Number(new URL(url).port), '127.0.0.1')
    let sentEnd = false
    let response = ''
    const timer = setTimeout(() => sock.destroy(new Error('No SSE delta before upload completion')), 12000)
    sock.on('error', reject)
    sock.on('close', () => clearTimeout(timer))
    sock.on('connect', () => {
      sock.write('POST /v1/audio/transcriptions?stream=true&delta_only=true HTTP/1.1\r\nHost: localhost\r\nContent-Type: audio/pcm\r\nTransfer-Encoding: chunked\r\n\r\n')
      for (let i = 0; i < 8; i++) {
        sock.write(pcm.length.toString(16) + '\r\n')
        sock.write(pcm)
        sock.write('\r\n')
      }
    })
    sock.on('data', (bytes) => {
      response += bytes.toString()
      if (!sentEnd && response.includes('event: transcript.text.delta')) {
        sentEnd = true
        sock.write('0\r\n\r\n')
      }
    })
    sock.on('end', () => {
      try {
        assert.ok(sentEnd, response)
        assert.match(response, /event: transcript.text.done/)
        assert.match(response, /"segment_count":[1-9]/)
        assert.doesNotMatch(response, /"segments":/)
        resolve()
      } catch (error) { reject(error) }
    })
  })
}

async function serve() {
  const server = Bun.spawn([asr, 'serve', '--model', model, '--port', '0', '--threads', '1'], { stderr: 'pipe' })
  const timeout = setTimeout(() => server.kill(), 30000)
  try {
    let log = ''
    for await (const chunk of server.stderr) {
      log += new TextDecoder().decode(chunk)
      if (log.includes('GET  /health')) break
    }
    const url = log.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0]
    assert.ok(url, log)
    const post = (body: BodyInit, query = '', headers?: HeadersInit) =>
      fetch(url + '/v1/audio/transcriptions' + query, { method: 'POST', body, headers, signal: AbortSignal.timeout(10000) })
    const headers = { 'Content-Type': 'audio/pcm' }
    await streamUpload(url)
    const encoded = await post(wav, '', { 'Content-Type': 'audio/wav' })
    assert.equal(encoded.status, 200, await encoded.clone().text())
    const raw = await post(pcm, '?rate=16000', headers)
    assert.equal(raw.status, 200, await raw.clone().text())
    assert.equal(typeof (await raw.json()).text, 'string')
    for (const query of ['?rate=bad', '?channels=0', '?redact=emali', '?diarize=maybe']) {
      const res = await post(pcm, query, headers)
      assert.equal(res.status, 400)
      assert.ok((await res.json()).error)
    }
    const form = new FormData()
    form.set('file', new Blob([wav], { type: 'audio/wav' }), 'test.wav')
    form.set('temperature', 'NaN')
    assert.equal((await post(form)).status, 400)
    form.delete('temperature')
    form.set('no_vad', 'true')
    form.set('diarize', 'true')
    form.set('stream', 'true')
    form.set('file', new Blob(['invalid']), 'bad.wav')
    const invalid = await post(form)
    assert.equal(invalid.status, 400)
    assert.ok((await invalid.json()).error)
    form.set('file', new Blob([wav], { type: 'audio/wav' }), 'test.wav')
    const stream = await post(form)
    assert.match(stream.headers.get('content-type') ?? '', /event-stream/)
    const events = (await stream.text()).split('\n').filter(line => line.startsWith('data: ')).map(line => JSON.parse(line.slice(6)))
    const done = events.at(-1)
    assert.equal(done.type, 'transcript.text.done')
    assert.equal(events.filter(e => e.type === done.type).length, 1)
    assert.equal(events.slice(0, -1).map(e => e.delta).join(''), done.text)
    assert.ok(done.segments.every((s: any) => s.speaker !== undefined))
    assert.ok((await fetch(url + '/health')).ok)
  } finally {
    clearTimeout(timeout)
    server.kill()
    await server.exited
  }
}

try {
  using fixture = SpeechModel.synthetic()
  fixture.save(model, 'f32')
  const recording = join(dir, 'repeat.wav')
  const manifest = join(dir, 'repeat.tsv')
  const report = join(dir, 'scores.jsonl')
  await Bun.write(recording, wav)
  const transcribe = ['transcribe', '-m', model, '--no-vad', '-f', 'verbose_json']
  const fromFile = cli([...transcribe, recording])
  const fromPipe = cli([...transcribe, '-'], wav)
  assert.equal(fromFile.code, 0, fromFile.err)
  assert.equal(fromPipe.code, 0, fromPipe.err)
  const result = JSON.parse(fromPipe.out)
  assert.deepEqual(result.segments, JSON.parse(fromFile.out).segments)
  assert.notEqual(cli([...transcribe, '-'], wav.subarray(0, -1)).code, 0)
  const openEnded = Buffer.from(wav)
  openEnded.writeUInt32LE(0xffffffff, 4)
  openEnded.writeUInt32LE(0xffffffff, 40)
  const unknownSize = cli([...transcribe, '-'], openEnded)
  assert.equal(unknownSize.code, 0, unknownSize.err)
  assert.deepEqual(JSON.parse(unknownSize.out).segments, result.segments)
  assert.notEqual(cli([...transcribe, '-'], openEnded.subarray(0, -1)).code, 0)

  for (const [name, duration] of [['pulse.flac', 2], ['stereo.mp3', 0.45]] as const) {
    const path = join(import.meta.dir, '../src/audio/fixtures', name)
    const bytes = Buffer.from(await Bun.file(path).arrayBuffer())
    const file = cli([...transcribe, path])
    const piped = cli([...transcribe, '-'], bytes)
    assert.equal(file.code, 0, file.err)
    assert.equal(piped.code, 0, piped.err)
    const decoded = JSON.parse(piped.out)
    assert.equal(decoded.duration, duration)
    assert.deepEqual(decoded.segments, JSON.parse(file.out).segments)
    assert.notEqual(cli([...transcribe, '-'], bytes.subarray(0, -1)).code, 0)
  }

  await Bun.write(manifest, (recording + '\t"hello"\n').repeat(2))
  const evaluation = cli(['eval', '-m', model, '--manifest', manifest, '--report', report, '--beam-size', '2', '--no-vad', '--json'])
  assert.equal(evaluation.code, 0, evaluation.err)
  assert.equal(JSON.parse(evaluation.out).files, 2)
  const rows = (await Bun.file(report).text()).trim().split('\n').map(line => JSON.parse(line))
  assert.deepEqual(rows.map(row => row.line), [1, 2])
  assert.equal(rows[0].reference, '"hello"')
  assert.equal(rows[0].settings.beam_size, 2)
  assert.equal(rows[0].settings.use_vad, false)
  assert.equal(rows[0].model, model)
  assert.equal(typeof rows[0].timings.decode_ms, 'number')
  assert.deepEqual(rows[0].score, rows[1].score)

  const args = ['stream', '-m', model, '--json']
  for (const input of [Buffer.alloc(0), Buffer.alloc(8000), pcm]) {
    const result = cli(args, input)
    assert.equal(result.code, 0, result.err)
    const events = result.out.trim().split('\n').map(line => JSON.parse(line))
    assert.equal(events.filter(e => e.final).length, 1)
    assert.equal(events.at(-1).cursor_ms, input.length / 32)
  }
  assert.notEqual(cli(args, Buffer.alloc(3)).code, 0)
  for (const jobs of ['1', '2']) {
    const res = cli(['transcribe', '-m', model, '--jobs', jobs, '--output-dir', dir, 'a/take.wav', 'b/take.mp3'])
    assert.notEqual(res.code, 0)
    assert.match(res.err + res.out, /stem|ConflictingOutputs/)
  }
  await trailingIndex()
  await compressedBeforeEof()
  await serve()
  console.log('CLI, PCM uploads, multipart validation and SSE passed')
} finally {
  rmSync(dir, { recursive: true, force: true })
}
