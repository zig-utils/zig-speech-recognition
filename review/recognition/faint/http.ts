// Compare the CLI with the local transcription endpoint on the same signed PCM.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const [exe, model, path] = process.argv.slice(2)
if (!path) throw new Error('Expected ASR MODEL QUIET_WAV')
const server = Bun.spawn([exe, 'serve', '-m', model, '--host', '127.0.0.1', '--port', '0', '-t', '4'],
  { stderr: 'pipe' })
const timeout = setTimeout(() => server.kill(), 90000)

try {
  let log = ''
  for await (const chunk of server.stderr) {
    log += new TextDecoder().decode(chunk)
    if (log.includes('GET  /health')) break
  }
  const url = log.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0]
  assert.ok(url, log)
  for (const fixed of [false, true]) {
    const command = Bun.spawnSync([exe, 'transcribe', '-m', model, '-t', '4', '-f', 'verbose_json',
      '--word-timestamps', ...(fixed ? ['--vad-threshold', '0.0001'] : []), path])
    assert.equal(command.exitCode, 0, command.stderr.toString())
    const expected = JSON.parse(command.stdout.toString())
    const params = new URLSearchParams({ format: 'verbose_json', word_timestamps: 'true' })
    if (fixed) params.set('vad_threshold', '0.0001')
    const response = await fetch(url + '/v1/audio/transcriptions?' + params, {
      method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: readFileSync(path),
      signal: AbortSignal.timeout(30000),
    })
    assert.equal(response.status, 200)
    const got = await response.json()
    assert.equal(got.text, expected.text)
    assert.deepEqual(got.segments, expected.segments)
    const windows = got.timings.windows
    for (const key of ['active_frames', 'faint_frames', 'quiet_regions', 'decoded_samples'])
      assert.equal(windows[key], expected.timings.windows[key])
    assert.ok(fixed ? windows.faint_frames === 0 : windows.faint_frames > 0)
    console.log(JSON.stringify({ fixed, recovered: windows.faint_frames }))
  }
} finally {
  clearTimeout(timeout)
  server.kill()
  await server.exited
}
