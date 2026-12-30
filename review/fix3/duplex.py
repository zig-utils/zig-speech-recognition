from pathlib import Path

p=Path('tests/integration.ts')
s=p.read_text().replace("import assert from 'node:assert/strict'", "import assert from 'node:assert/strict'\nimport { createConnection } from 'node:net'")
i=s.index('async function serve()')
s=s[:i]+r'''async function streamUpload(url: string) {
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

'''+s[i:]
s=s.replace('    const raw = await post(pcm,', '''    await streamUpload(url)
    const encoded = await post(wav, '', { 'Content-Type': 'audio/wav' })
    assert.equal(encoded.status, 200, await encoded.clone().text())
    const raw = await post(pcm,''')
p.write_text(s)

