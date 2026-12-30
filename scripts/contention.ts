// Compare independent serial recognizers with the shared compute pool.
// Usage: bun scripts/contention.ts model.bin clip.wav [rounds] [cores]
import { distribution, ReferenceCheck } from './contention-analysis.ts'
const [, , model, path, iterations = '5', budget = '4'] = process.argv
if (
  !model ||
  !path ||
  !Number.isSafeInteger(Number(iterations)) ||
  !Number.isSafeInteger(Number(budget)) ||
  Number(iterations) < 1 ||
  Number(budget) < 4
)
  throw new Error('Expected model, WAV, positive rounds and at least four cores')
// This benchmark can also run without the Bun native binding.
const maxThreads = Number(process.env.ASR_MAX_THREADS ?? 8)
if (!Number.isSafeInteger(maxThreads) || maxThreads < 1) throw new Error('Invalid thread ceiling')
const wav = await Bun.file(path).bytes()
const binary = process.env.ASR_BIN ?? 'zig-out/bin/asr'
const mode = process.env.ASR_LOAD_MODE ?? 'burst'
const wantWords = process.env.ASR_EXPECT_WORDS === '1'
if (!['burst','sustained'].includes(mode) || !['0','1'].includes(process.env.ASR_EXPECT_WORDS ?? '0')) throw new Error('Invalid load mode or word expectation')
const wantSpeech = process.env.ASR_EXPECT_SPEECH === '1'
const wantSilence = process.env.ASR_EXPECT_SILENCE === '1'
const expectedDuration = process.env.ASR_EXPECT_DURATION
const durationTarget = expectedDuration === undefined ? undefined : Number(expectedDuration)
const durationTolerance = Number(process.env.ASR_DURATION_TOLERANCE ?? 0.02)
if ((wantSpeech && wantSilence) || (durationTarget !== undefined && (!expectedDuration?.trim() || !Number.isFinite(durationTarget) || durationTarget < 0)) ||
    !Number.isFinite(durationTolerance) || durationTolerance < 0 ||
    [process.env.ASR_EXPECT_SPEECH, process.env.ASR_EXPECT_SILENCE].some(x => x !== undefined && !['0','1'].includes(x)))
  throw new Error('Invalid speech or duration expectation')
// Optional externally supplied verbatim reference, including an empty string for silence.
const referenceText = process.env.ASR_REFERENCE_TEXT
const reference = new ReferenceCheck(referenceText, durationTarget, durationTolerance)
const profileCount = maxThreads === 1 ? 6 : 12
async function profile(clients: number, threads: number, stream: boolean) {
  const server = Bun.spawn([binary, 'serve', '-m', model, '-t', String(threads), '--port', '0'], { stderr: 'pipe' })
  let timer: ReturnType<typeof setTimeout> | undefined
  let log = ''
  const ready = Promise.withResolvers<void>()
  const drain = (async () => {
    const decoder = new TextDecoder()
    for await (const chunk of server.stderr) {
      if (log.includes('GET  /health')) continue
      log = (log + decoder.decode(chunk, { stream: true })).slice(-32768)
      if (log.includes('GET  /health')) ready.resolve()
    }
    ready.reject(new Error('Server closed stderr during startup ' + log))
  })().catch(error => ready.reject(error))
  try {
    await Promise.race([
      ready.promise,
      server.exited.then(code => {
        throw new Error('Server exited ' + code + ' ' + log)
      }),
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error('Server startup timeout ' + log)), 30000)
      }),
    ])
    clearTimeout(timer)
    const origin = log.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0]
    if (!origin) throw new Error('Server address missing from startup output')
    class RequestFailure extends Error {
      constructor(public kind: 'http' | 'timeout' | 'transport' | 'parse', message: string) { super(message) }
    }
    const request = async (warming: boolean) => {
      const start = performance.now()
      let result: any
      let firstDeltaMs: number | undefined, lastDeltaMs: number | undefined, maxDeltaGapMs = 0
      const signal = AbortSignal.timeout(120000)
      try {
        const response = await fetch(origin + '/v1/audio/transcriptions?format=verbose_json&stream=' + stream + (wantWords ? '&word_timestamps=true' : ''), {
          method: 'POST', body: wav, headers: { 'Content-Type': 'audio/wav' }, signal,
        })
        if (!response.ok) {
          await response.body?.cancel()
          throw new RequestFailure('http', 'HTTP ' + response.status)
        }
        const mime = response.headers.get('content-type')?.split(';')[0].trim().toLowerCase()
        if (mime !== (stream ? 'text/event-stream' : 'application/json'))
          throw new RequestFailure('parse', 'Unexpected recognition media type ' + mime)
        if (!stream) {
          try { result = await response.json() } catch { throw new RequestFailure('parse','Malformed JSON') }
        } else {
          const decoder = new TextDecoder('utf-8', {fatal: true})
          let pending = '', transcript = '', deltas = 0, lastStart = 0, lastEnd = 0
          function decode(bytes?: Uint8Array) {
            try { return decoder.decode(bytes, {stream: bytes !== undefined}) }
            catch { throw new RequestFailure('parse','Invalid UTF-8 in SSE data') }
          }
          function event(frame: string) {
            const lines = frame.split(/\r?\n/).filter(line => line.startsWith('data:'))
            if (!lines.length) return
            if (result) throw new RequestFailure('parse','Unexpected event after terminal response')
            let payload
            try { payload = JSON.parse(lines.map(line => line.slice(5).trimStart()).join('\n')) }
            catch { throw new RequestFailure('parse', 'Invalid SSE data') }
            const name = frame.split('\n').filter(line => line.startsWith('event:')).at(-1)?.slice(6).trim()
            if (name !== undefined && name !== payload?.type) throw new RequestFailure('parse', 'Conflicting SSE event name')
            if (payload?.type === 'transcript.text.done') {
              if ((payload.segment_count !== undefined && payload.segment_count !== deltas) || lastEnd > payload.duration + 0.002)
                throw new RequestFailure('parse','Inconsistent terminal metadata')
              result = payload
              return
            }
            if (payload?.type !== 'transcript.text.delta' || typeof payload.delta !== 'string' ||
                (payload.id !== undefined && (!Number.isSafeInteger(payload.id) || payload.id < 0)))
              throw new RequestFailure('parse','Invalid delta')
            if (payload.start !== undefined || payload.end !== undefined) {
              if (![payload.start,payload.end].every(Number.isFinite) || payload.start < lastStart || payload.end < lastEnd || payload.start > payload.end)
                throw new RequestFailure('parse','Invalid delta interval')
              lastStart = payload.start
              lastEnd = payload.end
            }
            deltas++
            transcript += payload.delta
            if (!payload.delta.length) return
            const now = performance.now() - start
            firstDeltaMs ??= now
            if (lastDeltaMs !== undefined) maxDeltaGapMs = Math.max(maxDeltaGapMs, now - lastDeltaMs)
            lastDeltaMs = now
          }
          if (!response.body) throw new RequestFailure('parse', 'Missing SSE body')
          let afterCR = false
          function consume(chunk: string) {
            if (!chunk) return
            if (afterCR && chunk.startsWith('\n')) chunk = chunk.slice(1)
            afterCR = chunk.endsWith('\r')
            const frames = (pending + chunk.replace(/\r\n?/g, '\n')).split('\n\n')
            pending = frames.pop()!
            for (const frame of frames) event(frame)
          }
          for await (const chunk of response.body) consume(decode(chunk))
          consume(decode())
          if (pending.trim() || !result || transcript !== result.text)
            throw new RequestFailure('parse','Incomplete stream or inconsistent final text')
        }
      } catch (err) {
        if (err instanceof RequestFailure) throw err
        throw new RequestFailure(signal.aborted ? 'timeout' : 'transport', String(err))
      }
      const elapsed = performance.now() - start
      const { timings, text, duration } = result ?? {}
      if (typeof text !== 'string' || !Number.isFinite(duration) || duration <= 0)
        throw new Error('Missing recognition result')
      function verifyWords(words: any, expected: string, start = 0, end = duration) {
        if (words === undefined && !wantWords) return
        if (typeof expected !== 'string' || ![start,end].every(Number.isFinite) || start < 0 || end < start || end > duration + 0.002 ||
            (wantWords && expected.trim() && !words?.length)) throw new RequestFailure('parse','Missing words or invalid bounds')
        if (!Array.isArray(words) || words.some((w, i) => typeof w?.word !== 'string' || !w.word.trim() ||
            ![w.start,w.end].every(Number.isFinite) || w.start < Math.max(0,start - 0.002) || w.start > w.end || w.end > end + 0.002 ||
            (i && (w.start < words[i-1].start || w.end < words[i-1].end || w.start < words[i-1].end - 0.002)) ||
            (w.probability !== undefined && (!Number.isFinite(w.probability) || w.probability < 0 || w.probability > 1))))
          throw new RequestFailure('parse','Invalid word annotations')
        const joined = (s: string) => s.normalize('NFC').replace(/\s+/gu,'')
        if (words.length && joined(words.map(w => w.word).join('')) !== joined(expected)) throw new RequestFailure('parse','Word transcript disagrees')
      }
      const segments = result.segments ?? []
      if (result.words !== undefined || !segments.length) verifyWords(result.words, text)
      for (const segment of segments) {
        if ((segment.words !== undefined || (wantWords && result.words === undefined))) {
          if (![segment.start,segment.end].every(Number.isFinite)) throw new RequestFailure('parse','Missing segment bounds')
          verifyWords(segment.words, segment.text, segment.start,segment.end)
        }
      }
      const { queue_ms: queued, dispatch_ms: dispatch, reacquire_ms: reacquire, inference_ms: processing } = timings
      if (
        ![queued, dispatch, reacquire, processing].every(n => Number.isFinite(n) && n >= 0) ||
        dispatch + reacquire > queued + 0.02 || processing > elapsed + 5 || queued > elapsed + 5
      )
        throw new Error('Invalid queue accounting')
      const { matched, exactRepeat, durationMatched, transcriptMatched } = reference.compare(
        text, duration, warming, (!wantSpeech || !!text.trim()) && (!wantSilence || !text.trim())
      )
      if (!matched) process.exitCode = 1
      return {
        elapsed, firstDeltaMs, lastDeltaMs, completionTailMs: lastDeltaMs === undefined ? undefined : elapsed - lastDeltaMs, maxDeltaGapMs: firstDeltaMs === undefined ? undefined : maxDeltaGapMs,
        duration, transcriptHash: Bun.hash(text).toString(),
        queued,
        dispatch,
        computeWait: Math.max(0, queued - dispatch - reacquire),
        reacquire,
        processing,
        matched, exactRepeat, durationMatched, transcriptMatched,
      }
    }
    const errors = { http: 0, timeout: 0, parse: 0, transport: 0, mismatch: 0 }
    async function attempt(warming = false) {
      try {
        const result = await request(warming)
        if (!warming && !result.matched) errors.mismatch++
        return result
      } catch (error) {
        process.exitCode = 1
        const key = error instanceof RequestFailure ? error.kind : 'parse'
        if (!warming) errors[key]++
        return { error: key, detail: String(error), matched: false }
      }
    }
    async function counters() {
      const response = await fetch(origin + '/metrics', {signal: AbortSignal.timeout(5000)})
      if (!response.ok) throw new Error('Metrics HTTP ' + response.status)
      const values = await response.json() as Record<string,number>
      // JSON numbers above the safe integer bound lose unit precision, including ns.
      for (const name of ['compute_slots','peak_compute','peak_kernel_workers','kernel_peak_waiters','kernel_capacity',
        'kernel_directed_handoffs','kernel_reduced_dispatches','kernel_spawn_failures','kernel_ticket_wait_ns','kernel_ticket_wakeups','kernel_broadcasts']) {
        const x = values[name]
        if (x !== undefined && (!Number.isSafeInteger(x) || x < 0)) throw new Error('Invalid counter ' + name)
      }
      return values
    }
    const warmup = await attempt(true)
    let baselineError: string | undefined
    const before = await counters().catch(e => { baselineError = String(e); return undefined })
    const start = performance.now()
    const runs: Awaited<ReturnType<typeof attempt>>[] = []
    let active = 0
    const activity: { ms: number; active: number }[] = []
    async function measured() {
      activity.push({ms: performance.now()-start,active: ++active})
      try { return await attempt() }
      finally { activity.push({ms: performance.now()-start,active: --active}) }
    }
    if (mode === 'sustained') {
      const loops = await Promise.all(Array.from({length: clients}, async () => {
        const own = []
        for (let i=0; i<Number(iterations); i++) own.push(await measured())
        return own
      }))
      runs.push(...loops.flat())
    } else {
      for (let i = 0; i < Number(iterations); i++)
        runs.push(...(await Promise.all(Array.from({ length: clients }, measured))))
    }
    const elapsed = performance.now() - start
    let concurrency = {}
    let metricsError: string | undefined
    try {
      const after = await counters()
      if (!before) throw new Error(baselineError)
      const {compute_slots: slots, peak_compute: peak, peak_kernel_workers: workers,
        kernel_peak_waiters: peakWaiters, kernel_capacity: capacity} = after
      const delta = (name:string) => {
        if (before[name] === undefined || after[name] === undefined) return undefined
        if (before[name] > after[name]) throw new Error('Counter decreased ' + name)
        return after[name] - before[name]
      }
      const directedHandoffs = delta('kernel_directed_handoffs'), reducedDispatches = delta('kernel_reduced_dispatches'),
        spawnFailures = delta('kernel_spawn_failures'), ticketWaitNs = delta('kernel_ticket_wait_ns'),
        ticketWakeups = delta('kernel_ticket_wakeups'), handoffBroadcasts = delta('kernel_broadcasts')
      if (!Number.isInteger(slots) || slots < 1 || !Number.isInteger(peak) || peak < 0 || peak > Math.min(slots, clients) ||
          (peak === 0 && runs.some(r => !('error' in r))) ||
          !Number.isInteger(workers) || workers < 0 || workers > peak * threads) throw new Error('Missing concurrency data')
      const peakWorkers = threads === 1 ? peak : workers
      const transfers = handoffBroadcasts === undefined || directedHandoffs === undefined ? undefined : handoffBroadcasts + directedHandoffs
      if (transfers !== undefined && !Number.isSafeInteger(transfers)) throw new Error('Imprecise transfer count')
      concurrency = {capacity, reducedDispatches, peakWaiters, directedHandoffs, spawnFailures, ticketWaitNs, ticketWakeups, handoffBroadcasts,
        wakesPerHandoff: transfers && ticketWakeups !== undefined ? ticketWakeups / transfers : undefined, peakKernelWorkers: workers, peakWorkers, computeSlots: slots, peakCompute: peak,
        workerUpperBound: peak * threads, oversubscribed: peakWorkers > Number(budget)}
    } catch (e) {
      metricsError = String(e)
      process.exitCode = 1
    }
    const summarize = (matchedOnly: boolean) => Object.fromEntries(
      (['elapsed', 'queued', 'dispatch', 'computeWait', 'reacquire', 'processing','firstDeltaMs','maxDeltaGapMs','completionTailMs'] as const).map(key => [
        key, distribution(runs.flatMap(r => ('error' in r || (matchedOnly && !r.matched) || r[key] === undefined ? [] : [r[key]!]))),
      ])
    )
    const timings = summarize(true)
    return {
      errors, mode, activity, elapsedMs: elapsed, peakScope: 'process', counterScope: 'after warmup',
      completedPerSecond: 1000 * runs.filter(r => !('error' in r)).length / elapsed,
      matchedPerSecond: 1000 * runs.filter(r => r.matched).length / elapsed,
      profileCount, collapsedProfiles: 12 - profileCount,
      stream,
      ...concurrency, metricsError, maxThreads, warmup,
      completedTimings: summarize(false),
      profile: threads === 1 ? 'serial' : 'shared',
      clients,
      threads,
      warmupMatched: warmup.matched,
      warmupError: 'error' in warmup ? warmup.error : warmup.matched ? null : 'mismatch',
      referenceSource: reference.source,
      repeatable: runs.filter(r => !('error' in r) && r.exactRepeat).length,
      budget: Number(budget),
      requests: runs.length,
      failed: runs.filter(r => !r.matched).length,
      perSecond: (1000 * runs.filter(r => r.matched).length) / elapsed,
      p95Ms: timings.elapsed.p95,
      p95Samples: timings.elapsed.samples,
      p95Undersampled: timings.elapsed.undersampled,
      p95QueueMs: timings.queued.p95,
      timings,
      runs,
    }
  } finally {
    clearTimeout(timer)
    if (server.exitCode === null) server.kill()
    const force = setTimeout(() => {
      if (server.exitCode === null) server.kill('SIGKILL')
    }, 2000)
    try {
      await Promise.all([server.exited, drain])
    } finally {
      clearTimeout(force)
    }
  }
}
for (const clients of [1, 2, 4]) {
  for (const threads of new Set([1, Math.min(maxThreads, Math.max(2, Math.floor(Number(budget) / clients)))]))
    for (const stream of [false, true])
      try {
        console.log(JSON.stringify(await profile(clients, threads, stream)))
      } catch (error) {
        process.exitCode = 1
        console.log(JSON.stringify({ clients, threads, stream, error: String(error) }))
      }
}
