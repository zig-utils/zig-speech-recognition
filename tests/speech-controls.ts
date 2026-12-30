// Optional real-model regression checks on macOS. Run with a native library,
// ffmpeg and a local tiny.en Q8 model. Voice data stays in a temporary directory.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { SpeechModel, type Transcript } from '../ts/index.ts'

const modelPath = process.argv[2]
if (!modelPath) throw new Error('Usage: bun tests/speech-controls.ts path/to/ggml-tiny.en-q8_0.bin')
using model = SpeechModel.loadFile(modelPath)
const tmp = mkdtempSync(join(tmpdir(), 'speech-controls-'))
function run(cmd: string[]) {
  const result = Bun.spawnSync(cmd)
  if (result.exitCode !== 0) throw new Error(result.stderr.toString())
  return result.stdout
}
function say(voice: string, text: string) {
  const file = join(tmp, 'spoken.aiff')
  run(['say', '-o', file, '-r', '175', '-v', voice, text])
  const bytes = run(['ffmpeg', '-v', 'error', '-i', file, '-ar', '16000', '-ac', '1', '-f', 's16le', '-'])
  return new Int16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2)
}
function concat(...parts: Int16Array[]) {
  const pcm = new Int16Array(parts.reduce((sum, part) => sum + part.length, 0))
  let offset = 0
  for (const part of parts) {
    pcm.set(part, offset)
    offset += part.length
  }
  return pcm
}
function check(name: string, ok: boolean, text: string) {
  console.log(JSON.stringify({ name, ok, text }))
  if (!ok) process.exitCode = 1
}
const opts = { threads: 4, wordTimestamps: true }
try {
  for (const voice of ['Samantha', 'Karen', 'Daniel']) {
    const pcm = say(voice, 'No, no, no. I said now, now, now.')
    const { text } = model.transcribePcmS16(pcm, 16000, 1, opts)
    const words = text.toLowerCase().match(/[a-z]+|[0-9]+/g) ?? []
    for (const word of ['no', 'now']) {
      const delta = words.filter(w => w === word).length - 3
      console.log(JSON.stringify({ voice, word, insertions: Math.max(0, delta), deletions: Math.max(0, -delta) }))
    }
    check(voice, words.join(' ') === 'no no no i said now now now', text)
  }
  const question = 'Before we begin, could you turn the air conditioner off?'
  for (const count of [0, 1]) {
    const pcm = say('Samantha', question + (count ? ' Thank you.' : ''))
    const { text } = model.transcribePcmS16(pcm, 16000, 1, { ...opts, dynamicAudioCtx: false })
    check(
      'closing ' + count,
      /air conditioner off/i.test(text) && (text.match(/thank you/gi) ?? []).length === count,
      text
    )
  }
  const a = say('Samantha', 'The train to Oxford leaves at noon from platform nine.')
  const b = say('Daniel', 'Please bring the green bag, the green bag, and the blue one.')
  if (process.env.ASR_EXTENDED_CONTROLS === '1') {
    const silence = (ms: number) => new Int16Array(ms * 16)
    const pause = new Int16Array(4800)
    const yes = say('Samantha', 'Yes.')
    const no = say('Daniel', 'No.')
    const stop = say('Karen', 'Stop.')
    const words = (text: string) =>
      (text.toLowerCase().match(/[a-z]+|[0-9]+/g) ?? []).map(w => (w === 'nine' ? '9' : w)).join(' ')
    const quietTrain = a.map(x => Math.round(x * .01))
    const quietCopy = quietTrain.slice()
    const quietResult = model.transcribePcmS16(quietTrain, 16000, 1, opts)
    const stats = quietResult.timings?.windows
    check('quiet speech',
      words(quietResult.text) === 'the train to oxford leaves at noon from platform 9' &&
      stats?.quiet_regions === 1 && stats.level_scratch_bytes >= 16000 * 4 &&
      quietTrain.every((v, i) => v === quietCopy[i]), quietResult.text)
    const faintTrain = a.map(x => Math.round(x * 10 ** (-58 / 20)))
    const faint = model.transcribePcmS16(faintTrain, 16000, 1, opts)
    const recovered = faint.timings?.windows
    check('faint speech with weak frames',
      words(faint.text) === 'the train to oxford leaves at noon from platform 9' &&
      !!recovered && recovered.faint_frames > 0 && recovered.faint_frames < recovered.active_frames,
      faint.text)
    const lowest = a.map(x => Math.round(x * 10 ** (-62 / 20)))
    const copy = lowest.slice()
    const detected = model.transcribePcmS16(lowest, 16000, 1, opts)
    check('default very faint speech',
      words(detected.text) === 'the train to oxford leaves at noon from platform 9' &&
      !!detected.timings?.windows?.quiet_regions && lowest.every((v, i) => v === copy[i]),
      detected.text)
    const leveled = model.transcribePcmS16(lowest, 16000, 1, { ...opts, normalize: true })
    check('normalize faint speech',
      words(leveled.text) === 'the train to oxford leaves at noon from platform 9' &&
      lowest.every((v, i) => v === copy[i]), leveled.text)
    for (const mode of [{ useVad: false }, { diarize: true }]) {
      const result = model.transcribePcmS16(quietTrain, 16000, 1, { ...opts, ...mode })
      const counters = result.timings?.windows
      check('quiet bypass ' + JSON.stringify(mode),
        counters?.quiet_regions === 0 && counters.level_scratch_bytes === 0 && counters.faint_frames === 0, result.text)
    }
    let seed = 17
    for (const [name, pcm] of [
      ['silence', silence(2000)],
      ['faint tone', silence(2000).map((_, i) => Math.round(32 * Math.sin(2 * Math.PI * 440 * i / 16000)))],
      ['faint click', silence(2000).map((_, i) => i === 8000 ? 32 : 0)],
      ['click', silence(2000).map((_, i) => i === 8000 ? 300 : 0)],
      ['tone', silence(2000).map((_, i) => Math.round(200 * Math.sin(2 * Math.PI * 440 * i / 16000)))],
      ['hiss', silence(2000).map(() => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
        return (seed >>> 24) - 128
      })],
    ] as const) {
      const result = model.transcribePcmS16(pcm, 16000, 1, opts)
      check('quiet ' + name, !result.text.trim() && result.timings?.windows?.quiet_regions === 0 &&
        result.timings.windows.faint_frames === 0, result.text)
    }
    for (const [name, pcm] of [
      ['silence', silence(2000)],
      ['low tone', silence(2000).map((_, i) => Math.round(4 * Math.sin(2 * Math.PI * 440 * i / 16000)))],
      ['impulse', silence(2000).map((_, i) => i === 8000 ? 128 : 0)],
      ['low hiss', silence(2000).map(() => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
        return Math.round(((seed >>> 24) - 128) / 30)
      })],
    ] as const) {
      const result = model.transcribePcmS16(pcm, 16000, 1, { ...opts, normalize: true })
      check('normalize ' + name, !result.text.trim() && result.timings?.windows?.decoded_samples === 0,
        result.text)
    }
    const chord = silence(4000).map((_, i) => {
      const t = 2 * Math.PI * (i % 1600) / 16000
      return Math.round(3200 * (Math.sin(220 * t) + Math.sin(330 * t) + Math.sin(440 * t)))
    })
    const prompted = model.transcribePcmS16(chord, 16000, 1, { ...opts, prompt: 'A reading.' })
    check('prompted digital chord', !prompted.text.trim() && !prompted.segments.length &&
      prompted.timings?.windows?.stationary_samples === chord.length &&
      prompted.timings.windows.decoded_samples === 0, prompted.text)
    const bypass = model.transcribePcmS16(chord, 16000, 1, { ...opts, useVad: false })
    check('digital chord with VAD disabled', bypass.timings?.windows?.stationary_samples === 0 &&
      bypass.timings.windows.decoded_samples >= chord.length, bypass.text)
    const mixed = a.map((x, i) => Math.max(-32768, Math.min(32767, x + Math.round(chord[i % chord.length] / 32))))
    const overTone = model.transcribePcmS16(mixed, 16000, 1, opts)
    check('speech over digital chord', words(overTone.text) === 'the train to oxford leaves at noon from platform 9' &&
      overTone.timings?.windows?.stationary_samples === 0, overTone.text)
    {
      using stream = model.createStream({ threads: 4, stepMs: 1200 })
      let heard = ''
      for (let i = 0; i < chord.length; i += 997) {
        const update = stream.pushPcmS16(chord.subarray(i, i + 997))
        heard += update.confirmedText + update.tentativeText
      }
      const end = stream.flush()
      heard += end.confirmedText + end.tentativeText
      check('streamed digital chord', !heard.trim(), heard)
    }
    const modulated = silence(3000).map((_, i) => {
      const t = 2 * Math.PI * i / 16000
      return Math.round(16 * Math.sin(250 * t) * Math.sin(1.6 * t) ** 4)
    })
    const rejected = model.transcribePcmS16(modulated, 16000, 1, opts)
    check('quantized pulsing tone', !rejected.text.trim() &&
      rejected.timings?.windows?.decoded_samples === 0, rejected.text)
    // Varying harmonics in the attack can fool a pitch test on a single frame.
    const bell = silence(3000).map((_, i) => {
      const t = 2 * Math.PI * i / 16000
      return Math.round(16 * (1 - (i % 5600) / 5600) ** 6 *
        (Math.sin(487 * t) + 0.6 * Math.sin(733 * t)))
    })
    const strikes = model.transcribePcmS16(bell, 16000, 1, opts)
    check('quiet repeated bell strikes', !strikes.text.trim() &&
      strikes.timings?.windows?.decoded_samples === 0, strikes.text)
    for (const gapMs of [0, 100, 175, 250, 350, 500, 800, 1200]) {
      const gap = new Int16Array(16 * gapMs)
      const input = concat(yes, gap, no, gap, yes)
      const result = model.transcribePcmS16(input, 16000, 1, { ...opts, diarize: true })
      const ids = result.segments.map(s => s.speaker).filter((id, i, all) => i === 0 || id !== all[i - 1])
      check('response gap ' + gapMs, words(result.text) === 'yes no yes' && ids.length === 3 &&
        ids.every(Boolean) && ids[0] === ids[2] && ids[0] !== ids[1], JSON.stringify({ ids, text: result.text }))
    }
    const opening = model.transcribePcmS16(concat(stop, a), 16000, 1, opts)
    check('opening command', words(opening.text).startsWith('stop the train'), opening.text)
    const tailClip = concat(a, b, stop)
    for (const chunk of [1600, 8191, tailClip.length]) {
      using session = model.createStream({ threads: 4, stepMs: 1700 })
      let text = ''
      for (let i = 0; i < tailClip.length; i += chunk)
        text += session.pushPcmS16(tailClip.subarray(i, i + chunk), 16000, 1).confirmedText
      text += session.flush().confirmedText
      check('final consonant ' + chunk, words(text).endsWith('blue one stop'), text)
    }
    for (const [label, tail] of [
      ['stop', stop],
      ['no', no],
      ['yes', yes],
    ] as const) {
      const single = model.transcribePcmS16(tail, 16000, 1, opts)
      const pair = model.transcribePcmS16(concat(a, tail), 16000, 1, opts)
      check(
        'isolated and trailing ' + label,
        words(single.text) === label && words(pair.text).endsWith(' ' + label),
        JSON.stringify({ single: single.text, pair: pair.text })
      )
    }
    for (const [voice, phrase] of [
      ['Samantha', 'Noah.'],
      ['Karen', 'Noah.'],
      ['Daniel', 'Noah is coming tomorrow.'],
    ]) {
      const result = model.transcribePcmS16(say(voice, phrase), 16000, 1, opts)
      check(voice + ' name', words(result.text) === words(phrase), result.text)
    }
    for (const [label, input, expected] of [
      ['three returning voices', concat(yes, no, stop, yes, no, stop), '012012'],
      ['short and long turns', concat(a, no, yes, b), '0101'],
      ['relative gain', concat(yes.map(x => x * .01), pause, no, pause, yes.map(x => x * .01)), '010'],
    ] as const) {
      const result = model.transcribePcmS16(input, 16000, 1, { ...opts, diarize: true })
      const labels = result.segments.map(s => s.speaker)
      const pattern = labels.map(s => [...new Set(labels)].indexOf(s)).join('')
      check(label, labels.every(Boolean) && pattern === expected, JSON.stringify({ labels, stats: result.speaker_stats }))
    }
    for (const [voice, label] of [['Daniel', 'Help'], ['Daniel', 'Cancel'], ['Karen', 'Pause']]) {
      const clip = say(voice, label + '.')
      const result = model.transcribePcmS16(clip, 16000, 1, opts)
      check('isolated ' + label, words(result.text) === label.toLowerCase(), result.text)
    }
    const spokenCount = 'One, two, three, four.'
    const repeatedTurn = 'Turn right. Turn right.'
    for (const [label, clip, speakerCount] of [
      ['count with one voice', say('Samantha', spokenCount + ' ' + repeatedTurn), 1],
      ['count with handoff', concat(say('Samantha', spokenCount), say('Daniel', repeatedTurn)), 2],
    ] as const) {
      const result = model.transcribePcmS16(clip, 16000, 1, { ...opts, diarize: true })
      const ids = result.segments.map(s => s.speaker).filter((id, i, all) => i === 0 || id !== all[i - 1])
      check(label, ids.every(Boolean) && ids.length === speakerCount &&
        /^(?:one two three four|1 2 3 4) turn right turn right$/.test(words(result.text)),
        JSON.stringify({ ids, text: result.text }))
    }
    function wordAlignment(transcript: Transcript, clip: Int16Array) {
      const timed = transcript.segments.flatMap(s => s.words ?? [])
      const timedText = words(timed.map(w => w.word).join(' '))
      const ordered = timed.every((w, i) =>
        w.start >= (i ? timed[i - 1].end : 0) && w.end >= w.start && w.end <= clip.length / 16000 + 0.001
      )
      return { timedText, ordered }
    }
    // Check the file decoder with and without alignment. An accepted
    // correction still represents two conflicting model readings.
    for (const [voice, word] of [['Karen', 'Right'], ['Daniel', 'Stop']] as const) {
      const phrase = Array(4).fill(word).join(', ') + '. Please listen.'
      const clip = say(voice, phrase)
      const result = model.transcribePcmS16(clip, 16000, 1, opts)
      const plain = model.transcribePcmS16(clip, 16000, 1, { threads: 4 })
      const { timedText, ordered } = wordAlignment(result, clip)
      const warned = (result.timings?.low_confidence_windows ?? 0) > 0
      check('repeated ' + word,
        [words(result.text), words(plain.text), timedText].every(text => text === words(phrase)) && ordered && warned,
        JSON.stringify({ text: result.text, plain: plain.text, timedText, ordered, warned }))
    }
    for (const [label, clip, expected] of [
      ['direction change', say('Samantha', 'Left, left, left, left. Right. Please listen.'), 'left left left left right please listen'],
      ['genuine still', say('Karen', 'Still, still.'), 'still still'],
      ['double no', concat(no, silence(200), no), 'no no'],
    ] as const) {
      const offline = model.transcribePcmS16(clip, 16000, 1, opts)
      using session = model.createStream({ threads: 4 })
      const live = session.pushPcmS16(clip, 16000, 1).confirmedText + session.flush().confirmedText
      const { timedText, ordered } = wordAlignment(offline, clip)
      check(label, words(offline.text) === expected && words(live) === expected && timedText === expected && ordered,
        JSON.stringify({ offline: offline.text, live, timedText, ordered }))
    }
    // An adaptive endpoint can separate the opening from the closing
    // phrase. The connected six-word run exercises loop recovery on flush.
    // Include every confirmed prefix once across packet boundaries.
    for (const [voice, phrase] of [
      ['Flo (English (UK))', 'Left, Left, Left, Left. Check the time.'],
      ['Grandpa (English (UK))', 'Go, Go, Go, Go. Start now.'],
      ['Aman', 'Last, last, last, last, last, last. Please listen.'],
    ] as const) {
      const clip = say(voice, phrase)
      const readings: string[] = []
      for (const block of [clip.length, 1601]) {
        using session = model.createStream({ threads: 4 })
        let live = ''
        for (let i = 0; i < clip.length; i += block) {
          live += session.pushPcmS16(clip.subarray(i, i + block), 16000, 1).confirmedText
        }
        readings.push(live + session.flush().confirmedText)
      }
      check('live repeated command ' + voice,
        readings[0] === readings[1] && words(readings[0]!) === words(phrase), JSON.stringify(readings))
    }
    const name = say('Daniel', 'Noah.')
    for (const beamSize of [undefined, 3]) {
      const { text } = model.transcribePcmS16(name, 16000, 1, { ...opts, beamSize })
      check('isolated name ' + (beamSize ?? 'auto'), words(text) === 'noah', text)
    }
    const pair = concat(yes, silence(800), no, silence(800))
    for (const endpoint of ['fixed', 'adaptive'] as const) {
      for (const [label, clip, expected] of [
        ['pairs', concat(pair, pair, pair), 'yes no yes no yes no'],
        ['opening', concat(stop, silence(100), stop, silence(100), a), 'stop stop the train to oxford leaves at noon from platform 9'],
        ['closing', concat(a, stop, stop), 'the train to oxford leaves at noon from platform 9 stop stop'],
      ] as const) {
        using session = model.createStream({ threads: 4, endpoint, stepMs: 1000 })
        let text = ''
        let firstConfirmationMs: number | null = null
        let lastConfirmationMs = 0, largestUnconfirmedMs = 0
        for (let i = 0; i < clip.length; i += 1600) {
          const delta = session.pushPcmS16(clip.subarray(i, i + 1600), 16000, 1).confirmedText
          text += delta
          const elapsed = Math.min(clip.length, i + 1600) / 16
          largestUnconfirmedMs = Math.max(largestUnconfirmedMs, elapsed - lastConfirmationMs)
          if (delta.trim()) {
            firstConfirmationMs ??= elapsed
            lastConfirmationMs = elapsed
          }
        }
        const firstAtFlush = !text.trim()
        text += session.flush().confirmedText
        if (text.trim()) firstConfirmationMs ??= clip.length / 16
        check(label + ' ' + endpoint, words(text) === expected, JSON.stringify({ firstConfirmationMs, firstAtFlush, largestUnconfirmedMs, text }))
      }
    }
    const list = model.transcribePcmS16(say('Samantha', 'One, two, three, four. Turn right.'), 16000, 1, opts)
    const counted = /^(?:one two three four|1 2 3 4) turn right$/
    const timed = list.segments.flatMap(s => s.words ?? []).map(w => w.word).join(' ')
    check('ordered list with one instruction', counted.test(words(list.text)) && counted.test(words(timed)), list.text)
    for (const speakers of [0, 2]) {
      for (const [name, input] of [
        ['short', concat(yes, pause, no, pause, yes)],
        ['interruption', concat(a, pause, no, pause, a)],
        ['return', concat(a, b, stop, a)],
      ] as const) {
        const result = model.transcribePcmS16(input, 16000, 1, { ...opts, diarize: true, speakers })
        const ids = result.segments.map(s => s.speaker).filter((id, i, all) => i === 0 || id !== all[i - 1])
        const distinct = new Set(ids).size
        const ok =
          name === 'return'
            ? speakers === 2
              ? distinct === 2 && ids.length >= 3
              : distinct === 3 && ids.length === 4
            : distinct === 2 && ids.length === 3
        const transcript = words(result.text)
        check(
          name + ' speakers ' + speakers,
          ok && ids.every(Boolean) && ids[0] === ids.at(-1) &&
            (name !== 'short' || transcript === 'yes no yes') &&
            (name !== 'interruption' || /platform 9 no .*platform 9$/.test(transcript)),
          JSON.stringify({ ids, transcript })
        )
      }
    }
    const repeated = model.transcribePcmS16(concat(yes, pause, yes), 16000, 1, { ...opts, diarize: true })
    check('repeated answer', words(repeated.text) === 'yes yes', repeated.text)
    const twice = say('Daniel', 'Turn left.')
    const instructions = model.transcribePcmS16(concat(twice, pause, twice), 16000, 1, { ...opts, diarize: true })
    check('two instructions', words(instructions.text) === 'turn left turn left', instructions.text)
    for (const voice of ['Daniel', 'Karen']) {
      for (const [word, following] of [
        ['Wait', 'I said go.'],
        ['Now', 'Turn left.'],
      ]) {
        const text = [word, word, word, word].join(', ') + '. ' + following
        const result = model.transcribePcmS16(say(voice, text), 16000, 1, opts)
        const normalized = words(result.text)
        const count = normalized.split(' ').filter(w => w === word.toLowerCase()).length
        const commands = normalized.split(words(following)).length - 1
        console.log(
          JSON.stringify({
            voice,
            word,
            commands,
            insertions: Math.max(0, count - 4),
            deletions: Math.max(0, 4 - count),
          })
        )
        check(voice + ' four ' + word, normalized === words(text), result.text)
      }
    }
    for (const seed of [8, 17, 41]) {
      let random = seed
      const noisy = concat(a, b).map(x => {
        random = (Math.imul(random, 1664525) + 1013904223) >>> 0
        return Math.max(-32768, Math.min(32767, x + (random % 161) - 80))
      })
      const offline = model.transcribePcmS16(noisy, 16000, 1, opts)
      const onset = offline.segments.flatMap(s => s.words ?? []).find(w => /please/i.test(w.word))?.start
      using stream = model.createStream({ threads: 4, stepMs: 1700 })
      let live = ''
      for (let p = 0; p < noisy.length; p += 1600)
        live += stream.pushPcmS16(noisy.subarray(p, p + 1600)).confirmedText
      live += stream.flush().confirmedText
      const onsetErrorMs = onset === undefined ? null : Math.round(onset * 1000 - a.length / 16)
      const offlineMiss = onset === undefined || !/please bring/i.test(offline.text)
      const liveMiss = !/please bring/i.test(live)
      console.log(JSON.stringify({ seed, offline: offline.text, live, onsetErrorMs, offlineMiss, liveMiss }))
      if (offlineMiss || liveMiss) process.exitCode = 1
    }
  }
  const gap = new Int16Array(22400)
  const aba = model.transcribePcmS16(concat(a, gap, b, gap, a), 16000, 1, { ...opts, diarize: true })
  const ids = aba.segments.map(s => s.speaker).filter((id, i, all) => i === 0 || id !== all[i - 1])
  check(
    'speakers',
    ids.length === 3 && ids.every(Boolean) && ids[0] === ids[2] && ids[0] !== ids[1],
    JSON.stringify(ids)
  )
  const pcm = concat(a, b)
  for (const silenceCommitMs of [0, 1199, 1200, 1201]) {
    using stream = model.createStream({ threads: 4, stepMs: 1700, silenceCommitMs })
    let text = ''
    for (let p = 0; p < pcm.length; p += 1600)
      text += stream.pushPcmS16(pcm.subarray(p, p + 1600), 16000, 1).confirmedText
    text += stream.flush().confirmedText
    check('stream ' + silenceCommitMs, /Oxford.*platform.*green bag.*green bag.*blue one/is.test(text), text)
  }
} finally {
  rmSync(tmp, { recursive: true, force: true })
}
