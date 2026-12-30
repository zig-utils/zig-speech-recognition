import assert from 'node:assert/strict'
import { createConnection } from 'node:net'
import { linkSync, mkdtempSync, readdirSync, rmSync, symlinkSync } from 'node:fs'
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

async function halfClosed(url: string, stream: boolean, missing: number) {
  return new Promise<string>((resolve, reject) => {
    const sock = createConnection(Number(new URL(url).port), '127.0.0.1')
    let response = ''
    sock.setTimeout(10000, () => sock.destroy(new Error('No response after upload FIN')))
    sock.on('error', reject)
    sock.on('data', bytes => { response += bytes.toString() })
    sock.on('end', () => resolve(response))
    sock.on('connect', () => {
      const head = 'POST /v1/audio/transcriptions?stream=' + stream +
        ' HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: audio/wav\r\nContent-Length: ' +
        (wav.length + missing) + '\r\n\r\n'
      sock.end(Buffer.concat([Buffer.from(head), wav]))
    })
  })
}

async function serve() {
  const server = Bun.spawn([asr, 'serve', '--model', model, '--port', '0', '--threads', '1', '--model-name', 'Lab Voice'], { stderr: 'pipe' })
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
    const initial = await (await fetch(url + '/metrics')).json()
    assert.equal(initial.mean_rtf_valid,false)
    assert.equal(initial.transcribe_requests_total,0)
    assert.ok(initial.queue_capacity > 0)
    await streamUpload(url)
    for (const media of ['audio/L16;format=s16le', 'audio/pcm;format=s16be', 'audio/pcm;rate=16_000'])
      assert.equal((await post(pcm, '', { 'Content-Type': media })).status, 400)
    for (const query of ['?temperature=2.00000001', '?temperature=1e-50', '?patience=1.00000001',
      '?track_id=1', '?strict_wave=true', '?channels=%2B1'])
      assert.equal((await post(pcm, query, headers)).status, 400, query)
    const inconsistent = Buffer.from(wav)
    inconsistent.writeUInt32LE(100, 28)
    for (const bytes of [wav, inconsistent]) {
      const status = bytes === wav ? 200 : 400
      const upload = new FormData()
      upload.set('file', new Blob([bytes], { type: 'audio/wav' }), 'audio.wav')
      upload.set('strict_wave', 'true')
      assert.equal((await post(upload)).status, status)
      assert.equal((await post(bytes, '?strict_wave=true', { 'Content-Type': 'audio/wav' })).status, status)
    }
    const priorStreams = await (await fetch(url + '/metrics')).json()
    for (const suffix of ['', '&delta_only=true']) {
      const early = await post(Buffer.alloc(1), '?stream=true' + suffix, headers)
      assert.equal(early.status, 400)
      assert.match((await early.json()).error.message, /TruncatedPcmFrame/)
      const late = await post(Buffer.alloc(3), '?stream=true' + suffix, headers)
      assert.equal(late.status, 200)
      assert.match(late.headers.get('content-type') ?? '', /^text\/event-stream/)
      const events = await late.text()
      assert.equal(events.match(/^event:/gm)?.length, 1)
      assert.match(events, /^event: transcript\.text\.error/m)
      assert.match(events, /TruncatedPcmFrame/)
      assert.doesNotMatch(events, /transcript\.text\.done/)
    }
    const afterStreams = await (await fetch(url + '/metrics')).json()
    assert.equal(afterStreams.streams_failed, priorStreams.streams_failed + 2)
    assert.equal(afterStreams.streams_delivered, priorStreams.streams_delivered)
    // Reuse one multipart connection. Check a second sequential response
    // on that exact socket so a transparent reconnect cannot pass this test.
    await new Promise<void>((resolve,reject)=>{
      const socket=createConnection(Number(new URL(url).port),'127.0.0.1')
      const payload=Buffer.concat([Buffer.from('--audio\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'),wav,Buffer.from('\r\n--audio--\r\n')])
      const request=Buffer.concat([Buffer.from('POST /v1/audio/transcriptions?language=en&language=English&format=text&response_format=txt HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary=audio\r\nContent-Length: '+payload.length+'\r\n\r\n'),payload])
      let bytes=Buffer.alloc(0), count=0
      socket.setTimeout(8000,()=>socket.destroy(new Error('keep-alive timeout')))
      socket.on('error',reject)
      socket.on('close',()=>{ if(count<2) reject(new Error('connection closed early')) })
      socket.on('connect',()=>socket.write(request))
      socket.on('data',chunk=>{
        bytes=Buffer.concat([bytes,chunk])
        const end=bytes.indexOf('\r\n\r\n')
        if(end<0) return
        const head=bytes.subarray(0,end).toString()
        const size=Number(head.match(/Content-Length: (\d+)/i)?.[1])
        if(!/^HTTP\/1\.1 200/.test(head)||!Number.isFinite(size)||!/Connection: keep-alive/i.test(head))
          return socket.destroy(new Error(head))
        if(bytes.length<end+4+size) return
        bytes=bytes.subarray(end+4+size)
        if(++count===2){ socket.destroy(); resolve() } else socket.write(request)
      })
    })
    for (const stream of [true, false]) {
      const result = await halfClosed(url, stream, 0)
      assert.match(result, /^HTTP\/1\.1 200/)
      assert.match(result, stream ? /transcript\.text\.done/ : /"text"/)
      const short = await halfClosed(url, stream, 10)
      assert.doesNotMatch(short, /transcript\.text\.done/)
      assert.match(short, /HTTP\/1\.1 400|transcript\.text\.error/)
    }
    for (const [query, accept, status, mime] of [
      ['', 'text/plain;version=1.0.0', 406, 'application/json'],
      ['', 'text/plain;version=1.0.0,application/json;q=0.3', 200, 'application/json'],
      ['', 'text/plain; q = 0,application/json;q=0.3', 200, 'application/json'],
      ['', 'text/plain;charset=utf-8;charset=utf-8', 406, 'application/json'],
      ['', 'text/plain;q=1e0', 406, 'application/json'],
      ['', 'text/plain;q=0.1234', 406, 'application/json'],
      ['', 'text/plain;charset="utf-8', 406, 'application/json'],
      ['', 'text/plain;version=0.0.4;q=0,text/plain;q=1', 406, 'application/json'],
      ['', 'text/plain;q=0;q=1', 406, 'application/json'],
      ['?format=prom', 'application/json', 200, 'text/plain'],
      ['?format=json', 'text/plain', 200, 'application/json'],
      ['?format=prom&format=json', '*/*', 400, 'application/json'],
      ['?format=unknown', '*/*', 400, 'application/json'],
    ] as const) {
      const response = await fetch(url + '/metrics' + query, { headers: { Accept: accept } })
      assert.equal(response.status, status)
      assert.ok(response.headers.get('content-type')?.startsWith(mime))
      assert.match(response.headers.get('vary') ?? '', /accept/i)
      await response.text()
    }
    const unknown = await post(pcm, '?language=en&unknown_option=private', headers)
    const reason = (await unknown.json()).error
    assert.equal(reason.type, 'invalid_request_error')
    assert.match(reason.message, /transcribe.*unknown_option/)
    assert.doesNotMatch(reason.message,/private/)
    const warn = await post(pcm,'?format=txt&word_timestamps=true&diarize=true&timestamp_granularities%5B%5D=segment',headers)
    assert.match(warn.headers.get('x-annotation-warning') ?? '', /word_timestamps segment_timestamps speakers/)
    assert.match(warn.headers.get('access-control-expose-headers') ?? '',/X-Annotation-Warning/i)
    await warn.text()
    const metrics = await (await fetch(url + '/metrics')).json()
    assert.ok(metrics.queue_wait_ms_le['+Inf'] >= 1)
    assert.equal(metrics.queue_depth, 0)
    assert.equal(metrics.mean_rtf_valid,true)
    assert.ok(metrics.transcribe_requests_total > 0)
    for (const ms of [250,500,1000,2000,5000]) assert.ok(Number.isInteger(metrics.queue_wait_ms_le[ms]))
    assert.ok(Number.isInteger(metrics.cancelled_compute_waits) && metrics.cancelled_compute_wait_ms >= 0)
    for (const ms of [250,500,1000,2000,5000]) assert.ok(Number.isInteger(metrics.compute_wait_ms_le[ms]))
    const prom = await (await fetch(url + '/metrics?format=prom')).text()
    const types = [...prom.matchAll(/^# TYPE (zsr_\w+) /gm)].map(m=>m[1])
    assert.equal(new Set(types).size,types.length)
    for (const line of prom.split('\n')) {
      const name = /^(zsr_\w+)/.exec(line)?.[1]
      if (name) assert.ok(types.includes(name) || types.includes(name.replace(/_(bucket|count|sum)$/,'')),name)
    }
    assert.ok(metrics.responses_buffered >= 2)
    assert.ok(metrics.peak_compute > 0 && metrics.peak_compute <= metrics.compute_slots)
    assert.equal(metrics.inference_waiters, 0)
    assert.match(await (await fetch(url + '/metrics?format=prom')).text(), /zsr_queue_wait_ms_count \d+/)
    assert.match(await (await fetch(url + '/metrics?format=prom')).text(), /zsr_compute_wait_ms_count \d+/)
    assert.equal((await fetch(url + '/v1/models/Lab%20Voice')).status, 200)
    assert.equal((await fetch(url + '/v1/audio/detect?diarize=true', { method: 'POST', body: pcm, headers })).status, 400)
    const detail = await post(pcm, '?format=json&word_timestamps=true&redact%5B%5D=email', headers)
    assert.ok(Array.isArray((await detail.json()).segments))
    const detect = await fetch(url + '/v1/audio/detect', { method: 'POST', body: Buffer.alloc(pcm.length), headers })
    assert.equal(detect.headers.get('x-scan-reason'), 'silence')
    assert.equal(detect.headers.get('x-scan-ms'), '500')
    assert.equal((await detect.json()).languages[0].code, 'und')
    assert.equal((await fetch(url + '/v1/models/nonexistent')).status, 404)
    assert.equal((await post(wav, '', { 'Content-Type': 'text/plain; name=audio/pcm' })).status, 415)
    for (const query of ['?unknown=true', '?redact%5B%5D=mistake', '?no_vad=true&vad_filter=true',
      '?vad_threshold=1.1', '?no_vad=true&vad_threshold=0.0001',
      '?format=ass&max_line_width=14', '?delta_only=true', '?redact=email&redact=', '?temperature=nan', '?stream=true&format=srt', '?repetition_penalty=0.5'])
      assert.equal((await post(pcm, query, headers)).status, 400)
    assert.equal((await post(pcm, '?rate=8000', { 'Content-Type': 'audio/pcm; rate=16000' })).status, 400)
    const l16 = await post(Buffer.from(pcm).swap16(), '?format=verbose_json', { 'Content-Type': 'Audio/L16; rate=8000; channels=1' })
    assert.equal((await l16.json()).duration, 1)
    assert.equal((await post(wav, '?track_id=2', { 'Content-Type': 'audio/wav' })).status, 400)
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
    form.append('file', new Blob([wav], { type: 'audio/wav' }), 'other.wav')
    assert.equal((await post(form)).status, 400)
    form.set('file', new Blob([pcm], { type: 'audio/pcm' }), 'test.pcm')
    assert.equal((await post(form, '?sample_rate=16000')).status, 200)
    form.set('file', new Blob([wav], { type: 'audio/wav' }), 'test.wav')
    form.set('redact', 'email')
    assert.equal((await post(form, '?redact=invalid')).status, 400)
    form.set('redact', 'invalid')
    assert.equal((await post(form, '?redact=email')).status, 400)
    form.delete('redact')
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
    form.set('word_timestamps', 'true')
    const stream = await post(form)
    assert.match(stream.headers.get('content-type') ?? '', /event-stream/)
    assert.match(stream.headers.get("x-request-id") ?? "", /^zsr-/)
    const events = (await stream.text()).split('\n').filter(line => line.startsWith('data: ')).map(line => JSON.parse(line.slice(6)))
    const done = events.at(-1)
    assert.equal(done.type, 'transcript.text.done')
    assert.equal(events.filter(e => e.type === done.type).length, 1)
    assert.equal(events.slice(0, -1).map(e => e.delta).join(''), done.text)
    assert.ok(done.segments.every((s: any) => s.speaker !== undefined))
    assert.ok(events.slice(0, -1).every(e => e.segment === undefined))
    assert.ok(done.segments.some((s: any) => s.words?.length))
    form.set('delta_only', 'true')
    const compact = (await (await post(form)).text()).split('\n')
      .filter(line => line.startsWith('data: ')).map(line => JSON.parse(line.slice(6)))
    assert.ok(compact.slice(0, -1).some(e => e.segment?.words?.length))
    assert.equal(compact.at(-1).type, 'transcript.text.done')
    assert.equal(compact.at(-1).segments, undefined)
    form.delete('diarize')
    form.delete('word_timestamps')
    for (const deltaOnly of [true, false]) {
      form.set('delta_only', String(deltaOnly))
      const plain = (await (await post(form)).text()).split('\n')
        .filter(line => line.startsWith('data: ')).map(line => JSON.parse(line.slice(6)))
      const end = plain.at(-1)
      assert.equal(end.type, 'transcript.text.done')
      assert.ok(plain.slice(0,-1).every(e => typeof e.delta === 'string' && e.segment === undefined))
      assert.equal(Array.isArray(end.segments), !deltaOnly)
      if (deltaOnly) assert.equal(end.segment_count, plain.length - 1)
      else assert.equal(plain.slice(0,-1).map(e => e.delta).join(''), end.text)
    }
    assert.ok((await fetch(url + '/health')).ok)
  } finally {
    clearTimeout(timeout)
    server.kill()
    const forced = setTimeout(() => { if (server.exitCode === null) server.kill('SIGKILL') }, 10000)
    try {
      const exit = await server.exited
      if (process.platform !== 'win32') assert.equal(exit, 0, 'SIGTERM should drain and close the server')
    } finally {
      clearTimeout(forced)
    }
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
  for (const extra of [['--manifest', manifest],['--report',report],['-m',model],['--threads','2']]) {
    const conflict = cli(['eval','--ref','hello','--hyp','hello','--json', ...extra])
    assert.notEqual(conflict.code,0)
    assert.match(conflict.err,/manifest/)
  }
  for (const extra of [['--json','-f','srt'],['-f','txt','-f','json'],['--hotword','a,,b']])
    assert.notEqual(cli(['transcribe','-m',model,recording,...extra]).code,0)
  const live = cli(['transcribe','-m',model,'--live','-f','json','-'],Buffer.concat([wav.subarray(0,44),Buffer.alloc(pcm.length)]))
  assert.equal(live.code,0,live.err)
  assert.equal(JSON.parse(live.out).segment_count,0)
  const active = cli([...transcribe,'--live',recording])
  const records = active.out.trim().split('\n').map(line => JSON.parse(line))
  assert.equal(records.at(-1).type,'done')
  assert.equal(records.at(-1).segment_count,records.length-1)
  const alias = join(dir, 'alias.wav')
  linkSync(recording, alias)
  const destinations = [recording, alias, dir + '/./repeat.wav', model]
  if (process.platform !== 'win32') {
    const symbolic = join(dir, 'symbolic.wav')
    symlinkSync(recording, symbolic)
    destinations.push(symbolic)
  }
  for (const dest of destinations) {
    assert.notEqual(cli([...transcribe, recording, '-o', dest]).code, 0)
    assert.deepEqual(await Bun.file(recording).bytes(), new Uint8Array(wav))
  }
  for (const flags of [['--speakers', '-1'], ['--threads', '0'], ['--max-line-width', '-1'], ['--no-speech-threshold', '2'], ['--redact', '  ']])
    assert.notEqual(cli([...transcribe, ...flags, recording]).code, 0)
  const dash = join(dir,'-')
  await Bun.write(dash,wav)
  await Bun.write(join(dir,'dash.tsv'),'-\tvoice\ten\n')
  const aliasCheck=Bun.spawnSync([asr,'eval','-m',model,'--manifest','dash.tsv','--report','-','--json'],{cwd:dir})
  assert.notEqual(aliasCheck.exitCode,0)
  assert.equal(JSON.parse(aliasCheck.stderr.toString()).error.kind,'OutputAliasesInput')
  assert.deepEqual(await Bun.file(dash).bytes(),new Uint8Array(wav))
  const mismatch=cli(['models','verify',model,'--sha256','0'.repeat(64)])
  assert.notEqual(mismatch.code,0)
  assert.match(mismatch.out,/FAILED/)
  assert.match(cli(['eval','--ref','','--hyp','one two three']).out,/WER: N\/A.*CER: N\/A.*I=3/)
  for (const flags of [
    ['--no-vad','--vad-min-silence-ms','0'], ['--hotword-boost','2'],
    ['--no-vad','--vad-threshold','0.0001'], ['--vad-threshold','1.1'],
    ['--vad-threshold','-0.01'], ['--vad-threshold','nan'],
    ['--vad-threshold','0.1','--vad-threshold','0.2'],
  ])
    assert.notEqual(cli(['transcribe','-m',model,...flags,recording]).code,0)
  const threshold = cli(['transcribe', '-m', model, '--vad-threshold', '0.1', '--vad-threshold', '0.10',
    '-f', 'verbose_json', recording])
  assert.equal(threshold.code, 0, threshold.err)
  assert.equal(JSON.parse(threshold.out).timings.windows.faint_frames, 0)
  const saved = join(dir, 'existing.json')
  await Bun.write(saved, 'previous result')
  assert.notEqual(cli([...transcribe, '-o', saved, '-'], wav.subarray(0, -1)).code, 0)
  assert.equal(await Bun.file(saved).text(), 'previous result')
  const fromFile = cli([...transcribe, recording])
  const fromPipe = cli([...transcribe, '-'], wav)
  assert.equal(fromFile.code, 0, fromFile.err)
  assert.equal(fromPipe.code, 0, fromPipe.err)
  const result = JSON.parse(fromPipe.out)
  const viewer = cli(['transcribe', '-m', model, '-f', 'html', recording])
  assert.equal(viewer.code, 0, viewer.err)
  // Exercise the viewer script with a numeric lyric and an annotation absent from speech.
  const script = viewer.out.match(/<script>([\s\S]*?)<\/script>/)?.[1]
  assert.ok(script)
  const controls: Record<string, any> = { q: { value: '' }, count: {}, status: {} }
  const cue = '1\n00:00:00,001 --> 00:00:01,000\n88\n00:12\n\n'
  const speech = 'one two café Straße κόσμος'
  const body = { childNodes: [{ nodeType: 3, data: 'one ' }, { nodeType: 1, lastChild: { textContent: speech.slice(4) } }] }
  const article = { querySelector: (tag: string) => tag === 'bdi' ? body : null,
    dataset: { srt: cue + cue }, textContent: 'Estimated timing', style: { display: '' } }
  const button = { disabled:false,dataset:{} }
  const doc = {
    getElementById: (id: string) => controls[id],
    querySelector: () => ({ dataset: { text: '  ' + speech + '  ' } }),
    querySelectorAll: (selector:string) => selector==='.seg' ? [article] : [button],
  }
  let download = ''
  const nav: any = {}
  const api = new Function('document', 'navigator', 'save', script + '\ndl = save; return { flt, text, downloadSrt, copyTranscript }')(
    doc, nav, (_name: string, body: string) => { download = body })
  assert.equal(api.text(), '  ' + speech + '  ')
  api.downloadSrt()
  assert.equal(download, cue + cue.replace(/^1/, '2'))
  controls.q.value = 'estimated'
  api.flt()
  assert.equal(article.style.display, 'none')
  assert.equal(button.disabled,true)
  controls.q.value = 'CAFE\u0301'
  api.flt()
  assert.equal(article.style.display, '')
  assert.equal(button.disabled,false)
  for (const query of ['STRASSE', 'ΚΌΣΜΟΣ', 'one two']) {
    controls.q.value = query
    api.flt()
    assert.equal(article.style.display, '')
  }
  assert.equal(article.style.display, '')
  await api.copyTranscript(button)
  assert.match(controls.status.textContent, /Unable/)
  nav.clipboard = { writeText: async () => { throw new Error('unavailable') } }
  await api.copyTranscript(button)
  assert.match(controls.status.textContent, /Unable/)
  nav.clipboard = { writeText: async (text: string) => assert.equal(text, '  ' + speech + '  ') }
  await api.copyTranscript(button)
  assert.equal(controls.status.textContent, 'Copied')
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
    assert.notEqual(cli([...transcribe, '--track-id', '2', path]).code, 0)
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
  for (const dest of [manifest, recording, alias, model]) {
    assert.notEqual(cli(['eval', '-m', model, '--manifest', manifest, '--report', dest]).code, 0)
  }
  assert.deepEqual(await Bun.file(recording).bytes(), new Uint8Array(wav))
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

  await Bun.write(manifest, 'repeat.wav\thello\ten-US\nrepeat.wav\t你好\tzh-Hans\n')
  const multilingual = cli(['eval', '-m', model, '--manifest', manifest, '--json'])
  assert.equal(multilingual.code, 0, multilingual.err)
  assert.equal(JSON.parse(multilingual.out).files, 2)
  assert.equal(JSON.parse(multilingual.out).repeated_clips,1)
  assert.equal(JSON.parse(multilingual.out).conflicting_references,1)
  assert.equal(JSON.parse(multilingual.out).conflicting_languages,1)
  await Bun.write(manifest, 'repeat.wav\thello\ten\n./repeat.wav\tother\ten\n')
  const equivalent = cli(['eval', '-m', model, '--manifest', manifest, '--json'])
  assert.equal(equivalent.code, 0, equivalent.err)
  assert.equal(JSON.parse(equivalent.out).repeated_clips, 1)
  assert.equal(JSON.parse(equivalent.out).conflicting_references, 1)
  const tagged = cli(['eval', '--ref', '[breathing] hello', '--hyp', 'hello', '--sound-tag', 'breathing', '--json'])
  assert.equal(tagged.code, 0, tagged.err)
  assert.equal(JSON.parse(tagged.out).deletions, 0)
  for (const settings of [['--seed','1','--seed','2'], ['--patience','1.00000001'],
    ['--temperature','1e-500'], ['--redact','email','--redact-card-codes'],
    ['--redact','url','--redact-spoken-digits'], ['--redact','phone','--redact-internal-mailboxes'],
    ['--redact','phone,,email'], ['--temperature','1e-50']])
    assert.notEqual(cli(['transcribe', '-m', model, ...settings, recording]).code, 0)

  await Bun.write(manifest,'\ufeffrepeat.wav\ttest\t\n')
  const bom = cli(['eval','-m',model,'--manifest',manifest,'--json'])
  assert.equal(bom.code,0,bom.err)
  const help = cli(['transcribe', '--help'])
  for (const option of ['max-line-width', 'max-words-per-cue'])
    assert.match(help.out + help.err, new RegExp(option + '[^]*?HTML'))
  const args = ['stream', '-m', model, '--json']
  assert.match(cli(args,wav).err,/ExpectedRawPcm/)
  assert.equal(cli([...args,'--force-raw'],wav).code,0)
  assert.notEqual(cli([...args,'--step-ms','0','-'],pcm).code,0)
  for (const step of [1,50,199,200,201]) {
    const result=cli([...args,'--step-ms',String(step),'-'],pcm)
    assert.equal(result.code,0,result.err)
    assert.equal(JSON.parse(result.out.trim().split('\n').at(-1)!).cursor_ms,pcm.length/32)
  }
  const pipe = cli([...args, '--step-ms', '200', '-'], pcm)
  assert.equal(pipe.code, 0, pipe.err)
  assert.ok(pipe.out.split('\n').some(line => line && JSON.parse(line).cursor_ms === 200))
  for (const input of [Buffer.alloc(0), Buffer.alloc(8000), pcm]) {
    const result = cli(args, input)
    assert.equal(result.code, 0, result.err)
    const events = result.out.trim().split('\n').map(line => JSON.parse(line))
    assert.equal(events.filter(e => e.final).length, 1)
    assert.equal(events.at(-1).cursor_ms, input.length / 32)
    assert.equal(events.at(-1).reason, 'flush')
    for (const event of events) {
      assert.ok(event.span_start_ms <= event.cursor_ms)
      assert.ok(Number.isInteger(event.replay_from_ms) && event.replay_from_ms >= 0 && event.replay_from_ms <= event.cursor_ms)
      if (event.final) assert.equal(event.replay_from_ms, event.cursor_ms)
      if (event.first_confirmation_ms === null) assert.equal(event.first_confirmation_wall_ms, null)
      else assert.ok(Number.isInteger(event.first_confirmation_wall_ms) && event.first_confirmation_wall_ms >= 0)
      assert.ok(event.first_confirmation_ms === null || event.first_confirmation_ms <= event.cursor_ms)
    }
  }
  const truncated = cli(args, Buffer.alloc(3))
  assert.notEqual(truncated.code, 0)
  assert.match(truncated.err, /finish_pcm.*sample 1.*Last successful output at 0 ms.*Replay from 0 ms/)
  for (const action of ['bench','detect']) {
    const conflict = cli([action, '-m', model, '--threads', '1', '-t', '2', recording])
    assert.notEqual(conflict.code, 0)
    assert.match(conflict.err, /Conflicting values for --threads/)
  }
  for (const action of ['transcribe','translate','stream']) {
    const help = cli([action,'--help']).out
    assert.ok(help.includes('Repeated single values must agree'))
    assert.ok(help.split('\n').filter(s=>s.includes('--')).every(s=>s.length<=80))
    assert.doesNotMatch(help,/--threads.*repeatable/)
  }
  const textArgs=['transcribe','-m',model]
  const combined=join(dir,'combined.txt')
  const silent=join(dir,'silent.wav')
  const silentWav=Buffer.from(wav)
  silentWav.fill(0,44)
  await Bun.write(silent,silentWav)
  const paths=[recording,silent,recording]
  const bare=cli([...textArgs,...paths])
  assert.equal(bare.code,0,bare.err)
  const combinedResult=cli([...textArgs,'--combined','-o',combined,...paths])
  assert.equal(combinedResult.code,0,combinedResult.err)
  assert.equal(await Bun.file(combined).text(),bare.out)
  assert.notEqual(cli([...textArgs,'--combined','-o',combined,recording,join(dir,'missing.wav')]).code,0)
  assert.equal(await Bun.file(combined).text(),bare.out)
  assert.equal(cli([...textArgs,'-f','jsonl',silent]).out,'')
  const batch=cli([...textArgs,'-f','jsonl','--jsonl-envelope',...paths])
  assert.equal(batch.code,0,batch.err)
  const rowsByInput=batch.out.trim().split('\n').map(line=>JSON.parse(line))
  assert.deepEqual(rowsByInput.filter(x=>x.type==='done').map(x=>x.input),paths)
  assert.deepEqual(rowsByInput.filter(x=>x.index===1),[{type:'done',index:1,input:silent,segment_count:0}])
  for (const entry of rowsByInput.filter(x=>x.type==='done'))
    assert.equal(entry.segment_count, rowsByInput.filter(x=>x.index===entry.index && x.type==='segment').length)
  assert.equal(cli([...textArgs,'-l','English','--language','en',silent]).code,0)
  assert.notEqual(cli([...textArgs,'-l','en-US','-l','en-GB',silent]).code,0)
  assert.match(cli([...textArgs,'-j','4','-t','2','--stats',silent]).err,/jobs=1 requested=4 threads_per_job=2/)
  for (const jobs of ['1', '2']) {
    const batch=join(dir,'batch'+jobs)
    const second=join(dir,'after.wav')
    await Bun.write(second,wav)
    const partial=cli(['transcribe','-m',model,'--jobs',jobs,'--stats','-t','1','--output-dir',batch,recording,join(dir,'missing.wav'),second])
    assert.notEqual(partial.code,0)
    assert.match(partial.err,/jobs=1/)
    assert.ok(await Bun.file(join(batch,'after.txt')).exists())
    const res = cli(['transcribe', '-m', model, '--jobs', jobs, '--output-dir', dir, 'a/take.wav', 'b/take.mp3'])
    assert.notEqual(res.code, 0)
    assert.match(res.err + res.out, /stem|ConflictingOutputs/)
  }
  // Exercise the real CLI and the corpus comparison gate together.
  await Bun.write(manifest, '# comment\n\nrepeat.wav\tvalid\ten\nrepeat.wav\tinvalid\tzzz\n')
  const badLanguage = cli(['eval','-m',join(dir,'missing-model.bin'),'--manifest',manifest,'--json'])
  assert.notEqual(badLanguage.code,0)
  const diagnostic = JSON.parse(badLanguage.err).error
  assert.equal(diagnostic.line,4)
  assert.equal(diagnostic.manifest,manifest)
  assert.equal(diagnostic.kind,'UnsupportedLanguage')
  const empty = JSON.parse(cli(['eval','--ref','','--hyp','voice','--json']).out)
  assert.equal(empty.wer,null)
  assert.equal(empty.cer,null)
  assert.equal(empty.insertions,1)
  assert.equal(empty.false_speech,true)
  const baseline = join(dir, 'baseline.json')
  const corpus = (compare = false, latency = false) => {
    const proc = Bun.spawnSync([process.execPath, 'scripts/corpus.ts', manifest, model, ...(compare ? [baseline] : [])],
      { env: { ...process.env, ASR_BIN: asr, ASR_REPEATS: '3', ASR_P95_BUDGET: latency ? '1000' : undefined } })
    assert.ok(proc.stdout.byteLength, proc.stderr.toString())
    return { status: proc.exitCode, report: JSON.parse(proc.stdout.toString()) }
  }
  await Bun.write(manifest, '# Test\n\nrepeat.wav\talpha\ten\nrepeat.wav\tbeta\ten\n')
  const measurement = corpus()
  assert.equal(measurement.status, 0, JSON.stringify(measurement.report.failures))
  const original = measurement.report
  assert.equal(original.items[0].row, 3)
  await Bun.write(baseline, JSON.stringify(original))
  assert.equal(corpus(true).status, 0)
  assert.equal(original.languages.en.undersampled, true)
  assert.equal(original.items[0].wallMs.length, 3)
  assert.match(corpus(true,true).report.regressions.join(' '),/20 samples/)
  const incomplete = structuredClone(original)
  delete incomplete.languages.en.edits
  incomplete.items.push(incomplete.items[0])
  await Bun.write(baseline, JSON.stringify(incomplete))
  const invalid = corpus(true)
  assert.equal(invalid.status,1)
  assert.match(invalid.report.regressions.join(' '),/duplicate ID/)
  assert.match(invalid.report.regressions.join(' '),/invalid baseline edits/)
  const swapped = structuredClone(original)
  swapped.items[0].edits++
  swapped.items[1].edits--
  await Bun.write(baseline, JSON.stringify(swapped))
  const delta = corpus(true)
  assert.equal(delta.status, 1)
  assert.deepEqual(delta.report.improved, [3])
  assert.deepEqual(delta.report.regressed, [4])
  const slow = structuredClone(original)
  slow.languages.en.p95Ms = 0.000001
  await Bun.write(baseline, JSON.stringify(slow))
  assert.match(corpus(true,true).report.regressions.join(' '), /latency/)
  await Bun.write(baseline, JSON.stringify(original))
  await Bun.write(manifest, '# Test\n\nrepeat.wav\tgamma\ten\nrepeat.wav\tbeta\ten\nrepeat.wav\toui\tfr\n')
  const changed = corpus(true)
  assert.match(changed.report.regressions.join(' '), /configuration changed/)
  assert.match(changed.report.regressions.join(' '), /fr coverage changed/)
  await Bun.write(manifest, '# Test\n\nmissing.wav\talpha\ten\n')
  assert.equal(corpus().report.failures[0].row, 3)
  const cache = mkdtempSync(join(dir, 'cache-'))
  const base = 'ggml-tiny.en-q8_0.bin'
  const abandoned = base + '.' + 'a'.repeat(32) + '.part'
  const unrelated = [base + '.part', base + '.' + 'z'.repeat(32) + '.part', 'other.' + 'a'.repeat(32) + '.part']
  for (const file of [...unrelated, abandoned]) await Bun.write(join(cache, file), 'test')
  const preview=Bun.spawnSync([asr,'models','clean','--dry-run','--preset','tiny.en-q8_0','--json'],{env:{...process.env,ZSR_CACHE_DIR:cache}})
  assert.equal(preview.exitCode,0,preview.stderr.toString())
  assert.equal(JSON.parse(preview.stdout.toString()).matched_files,1)
  assert.equal(await Bun.file(join(cache,abandoned)).exists(),true)
  const clean = Bun.spawnSync([asr, 'models', 'clean', '--json'], { env: { ...process.env, ZSR_CACHE_DIR: cache } })
  assert.equal(clean.exitCode, 0, clean.stderr.toString())
  assert.equal(JSON.parse(clean.stdout.toString()).removed_files, 1)
  assert.equal(JSON.parse(clean.stdout.toString()).failed_files, 0)
  assert.equal(JSON.parse(clean.stdout.toString()).busy_files, 0)
  assert.notEqual(cli(['models', 'get', 'tiny.en-q8_0', '--cache', '-o', cache]).code, 0)
  assert.equal(await Bun.file(join(cache, abandoned)).exists(), false)
  for (const file of unrelated) assert.ok(await Bun.file(join(cache, file)).exists())
  await Bun.write(join(cache, base), 'bad preset')
  const broken = Bun.spawnSync([asr, 'transcribe', '-m', 'tiny.en-q8_0', recording],
    { env: { ...process.env, ZSR_CACHE_DIR: cache } })
  assert.notEqual(broken.exitCode, 0)
  assert.ok(broken.stderr.toString().includes(join(cache, base)))
  assert.match(broken.stderr.toString(), /models get tiny.en-q8_0 --cache/)
  await trailingIndex()
  await compressedBeforeEof()
  await serve()
  console.log('CLI, PCM uploads, multipart validation and SSE passed')
} finally {
  rmSync(dir, { recursive: true, force: true })
}
