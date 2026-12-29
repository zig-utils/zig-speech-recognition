#!/usr/bin/env bun
// Philippine ASR benchmark: WER, CER, RTF and peak memory for Filipino,
// Cebuano, Philippine English, Taglish and your own clips across Whisper
// presets. Runs one model and one set at a time to stay within 16 GB of RAM.
//
//   bun scripts/ph-bench.ts prepare --download            # FLEURS fil_ph and ceb_ph test splits
//   bun scripts/ph-bench.ts prepare --fleurs ~/data/fleurs # already downloaded FLEURS
//   bun scripts/ph-bench.ts run --models small,medium,large-v3-turbo --limit 50
//   bun scripts/ph-bench.ts run --sets custom --custom my-clips.tsv --custom-language taglish
//
// Data and results stay under bench/ph/data and bench/ph/results, which git ignores.

import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { basename, join, resolve } from 'node:path'

const root = resolve(import.meta.dir, '..')
const dataDir = join(root, 'bench/ph/data')
const resultsDir = join(root, 'bench/ph/results')
const fleursBase = 'https://huggingface.co/datasets/google/fleurs/resolve/main/data'

interface BenchSet {
  name: string
  manifest: string
  language: string
}

interface Row {
  model: string
  set: string
  language: string
  files: number
  wer: number
  cer: number
  rtf: number
  substitutions: number
  insertions: number
  deletions: number
  ref_words: number
  duration_s: number
  processing_s: number
  peak_rss_mb: number | null
  wall_s: number
}

function parseArgs(argv: string[]): { command: string, flags: Map<string, string> } {
  const [command = 'help', ...rest] = argv
  const flags = new Map<string, string>()
  for (let i = 0; i < rest.length; i++) {
    const arg = rest[i]!
    if (!arg.startsWith('--'))
      throw new Error(`Unexpected argument: ${arg}`)
    const next = rest[i + 1]
    if (next === undefined || next.startsWith('--')) {
      flags.set(arg.slice(2), 'true')
    }
    else {
      flags.set(arg.slice(2), next)
      i++
    }
  }
  return { command, flags }
}

async function run(cmd: string[], opts: { cwd?: string } = {}): Promise<{ code: number, stdout: string, stderr: string }> {
  const proc = Bun.spawn(cmd, { cwd: opts.cwd ?? root, stdout: 'pipe', stderr: 'pipe' })
  const [stdout, stderr] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text()])
  const code = await proc.exited
  return { code, stdout, stderr }
}

/**
 * Fetch into `<dest>.part` and rename once complete, so an interrupted or
 * stalled download is resumed instead of being taken for a finished file.
 */
async function download(url: string, dest: string): Promise<void> {
  if (existsSync(dest))
    return
  console.error(`Downloading ${url}`)
  const part = `${dest}.part`
  const res = await run(['curl', '-fsSL', '--retry', '5', '--retry-all-errors', '--speed-limit', '1024', '--speed-time', '60', '-C', '-', '-o', part, url])
  if (res.code !== 0)
    throw new Error(`${url}: curl exited ${res.code}: ${res.stderr.trim()}`)
  renameSync(part, dest)
}

/** Turn a FLEURS split into an `asr eval` manifest of `<audio>\t<reference>` rows. */
function fleursManifest(fleursDir: string, config: string, split: string): string {
  const tsv = join(fleursDir, config, `${split}.tsv`)
  const audioDir = join(fleursDir, config, 'audio', split)
  if (!existsSync(tsv) || !existsSync(audioDir))
    throw new Error(`Missing ${tsv} or ${audioDir}. Extract audio/${split}.tar.gz into ${join(fleursDir, config, 'audio')}.`)
  const rows: string[] = [`# FLEURS ${config} ${split}: audio<TAB>raw transcription`]
  let tooLong = 0
  for (const line of readFileSync(tsv, 'utf8').split('\n')) {
    const cols = line.split('\t')
    if (cols.length < 3)
      continue
    // `asr train` takes at most one 30 s window per clip; column 6 is the
    // clip length in 16 kHz samples. Test clips stay, since eval chunks them.
    if (split !== 'test' && Number(cols[5]) > 30 * 16_000) {
      tooLong++
      continue
    }
    const audio = join(audioDir, cols[1]!)
    const text = cols[2]!.replace(/\s+/g, ' ').trim()
    if (text && existsSync(audio))
      rows.push(`${audio}\t${text}`)
  }
  // The test split keeps the plain name the benchmark sets read.
  const out = join(dataDir, split === 'test' ? `${config}.tsv` : `${config}.${split}.tsv`)
  writeFileSync(out, `${rows.join('\n')}\n`)
  console.error(`Wrote ${rows.length - 1} rows to ${out}${tooLong ? ` (skipped ${tooLong} clips over 30 s)` : ''}`)
  return out
}

async function prepare(flags: Map<string, string>): Promise<void> {
  mkdirSync(dataDir, { recursive: true })
  const split = flags.get('split') ?? 'test'
  const configs = (flags.get('configs') ?? 'fil_ph,ceb_ph').split(',')
  let fleursDir = flags.get('fleurs')
  if (flags.has('download')) {
    fleursDir = join(dataDir, 'fleurs')
    for (const config of configs) {
      const dir = join(fleursDir, config)
      mkdirSync(join(dir, 'audio'), { recursive: true })
      await download(`${fleursBase}/${config}/${split}.tsv`, join(dir, `${split}.tsv`))
      const archive = join(dir, 'audio', `${split}.tar.gz`)
      await download(`${fleursBase}/${config}/audio/${split}.tar.gz`, archive)
      if (!existsSync(join(dir, 'audio', split))) {
        const tar = await run(['tar', '-xzf', archive, '-C', join(dir, 'audio')])
        if (tar.code !== 0)
          throw new Error(`tar failed: ${tar.stderr}`)
      }
    }
  }
  if (!fleursDir)
    throw new Error('Pass --download, or --fleurs <dir> containing <config>/<split>.tsv and <config>/audio/<split>/')
  for (const config of configs)
    fleursManifest(resolve(fleursDir), config, split)
  console.error('PH English has no public FLEURS split. Put your own clips in bench/ph/data/en_ph.tsv (see bench/ph/custom.example.tsv).')
}

function limitManifest(set: BenchSet, limit: number, outDir: string): string {
  if (!Number.isFinite(limit) || limit <= 0)
    return set.manifest
  const rows = readFileSync(set.manifest, 'utf8').split('\n').filter(l => l.trim() && !l.startsWith('#'))
  const out = join(outDir, `${set.name}.limit${limit}.tsv`)
  writeFileSync(out, `${rows.slice(0, limit).join('\n')}\n`)
  return out
}

/** Peak resident memory from `/usr/bin/time` on macOS (bytes) or GNU time (kbytes). */
function peakRssMb(stderr: string): number | null {
  const mac = stderr.match(/(\d+)\s+maximum resident set size/)
  if (mac)
    return Number(mac[1]) / (1024 * 1024)
  const gnu = stderr.match(/Maximum resident set size \(kbytes\):\s*(\d+)/)
  if (gnu)
    return Number(gnu[1]) / 1024
  return null
}

async function build(flags: Map<string, string>): Promise<string> {
  if (flags.get('asr'))
    return resolve(flags.get('asr')!)
  const exe = join(root, 'zig-out/bin/asr')
  if (flags.has('no-build'))
    return exe
  const args = ['zig', 'build', '-Doptimize=fast']
  if (process.platform === 'darwin' && process.arch === 'arm64' && !flags.has('cpu-only'))
    args.push('-Daccelerate=true', '-Dmetal=true')
  console.error(`$ ${args.join(' ')}`)
  const res = await run(args)
  if (res.code !== 0)
    throw new Error(`Build failed:\n${res.stderr}`)
  return exe
}

function benchSets(flags: Map<string, string>): BenchSet[] {
  const known: Record<string, string> = { fil_ph: 'fil', ceb_ph: 'ceb', en_ph: 'en-PH', taglish: 'taglish', bislish: 'bislish' }
  const names = (flags.get('sets') ?? 'fil_ph,ceb_ph,en_ph,taglish,custom').split(',')
  const sets: BenchSet[] = []
  for (const name of names) {
    if (name === 'custom') {
      const manifest = flags.get('custom')
      if (manifest)
        sets.push({ name: basename(manifest).replace(/\.tsv$/, ''), manifest: resolve(manifest), language: flags.get('custom-language') ?? 'tl,en' })
      continue
    }
    const manifest = join(dataDir, `${name}.tsv`)
    if (!existsSync(manifest)) {
      console.error(`Skipping ${name}: ${manifest} not found`)
      continue
    }
    sets.push({ name, manifest, language: known[name] ?? flags.get('custom-language') ?? 'auto' })
  }
  return sets
}

function table(rows: Row[]): string {
  const pct = (x: number): string => `${(x * 100).toFixed(2)}%`
  const lines = [
    '| Model | Set | Language | Files | WER | CER | S/I/D | RTF | Peak RSS |',
    '| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |',
  ]
  for (const r of rows)
    lines.push(`| ${r.model} | ${r.set} | ${r.language} | ${r.files} | ${pct(r.wer)} | ${pct(r.cer)} | ${r.substitutions}/${r.insertions}/${r.deletions} | ${r.rtf.toFixed(3)} | ${r.peak_rss_mb === null ? 'n/a' : `${r.peak_rss_mb.toFixed(0)} MB`} |`)
  return `${lines.join('\n')}\n`
}

async function bench(flags: Map<string, string>): Promise<void> {
  const models = (flags.get('models') ?? 'small,medium,large-v3-turbo').split(',')
  const sets = benchSets(flags)
  if (sets.length === 0)
    throw new Error('No benchmark sets found. Run `bun scripts/ph-bench.ts prepare` or pass --sets custom --custom <tsv>.')
  const exe = await build(flags)
  const stamp = new Date().toISOString().replace(/[:.]/g, '-')
  const outDir = join(resultsDir, stamp)
  mkdirSync(outDir, { recursive: true })
  const threads = flags.get('threads') ?? '8'
  const limit = Number(flags.get('limit') ?? '0')
  const timeArgs = process.platform === 'darwin' ? ['/usr/bin/time', '-l'] : ['/usr/bin/time', '-v']
  const rows: Row[] = []
  for (const model of models) {
    for (const set of sets) {
      const manifest = limitManifest(set, limit, outDir)
      const report = join(outDir, `${model}.${set.name}.jsonl`)
      const cmd = [...timeArgs, exe, 'eval', '--json', '--manifest', manifest, '-m', model, '-l', set.language, '-t', threads, '--report', report]
      if (flags.get('lora'))
        cmd.push('--lora', flags.get('lora')!)
      if (flags.has('without-timestamps'))
        cmd.push('--without-timestamps')
      console.error(`$ ${cmd.slice(timeArgs.length).join(' ')}`)
      const started = performance.now()
      const res = await run(cmd)
      const wall = (performance.now() - started) / 1000
      if (res.code !== 0) {
        console.error(res.stderr)
        throw new Error(`${model} on ${set.name} failed with exit code ${res.code}`)
      }
      const summary = JSON.parse(res.stdout.trim().split('\n').pop()!)
      const row: Row = {
        model,
        set: set.name,
        language: set.language,
        files: summary.files,
        wer: summary.wer,
        cer: summary.cer,
        rtf: summary.rtf,
        substitutions: summary.substitutions,
        insertions: summary.insertions,
        deletions: summary.deletions,
        ref_words: summary.ref_words,
        duration_s: summary.duration_ms / 1000,
        processing_s: summary.processing_ms / 1000,
        peak_rss_mb: peakRssMb(res.stderr),
        wall_s: wall,
      }
      rows.push(row)
      console.error(`  WER ${(row.wer * 100).toFixed(2)}%  CER ${(row.cer * 100).toFixed(2)}%  RTF ${row.rtf.toFixed(3)}  peak ${row.peak_rss_mb?.toFixed(0) ?? 'n/a'} MB`)
    }
  }
  const host = { platform: process.platform, arch: process.arch, threads: Number(threads), limit: limit || null, without_timestamps: flags.has('without-timestamps'), accelerate: process.platform === 'darwin' && process.arch === 'arm64' && !flags.has('cpu-only') }
  writeFileSync(join(outDir, 'summary.json'), `${JSON.stringify({ host, rows }, null, 2)}\n`)
  writeFileSync(join(outDir, 'summary.md'), table(rows))
  process.stdout.write(table(rows))
  console.error(`Results in ${outDir}`)
}

function help(): void {
  process.stdout.write(`Usage:
  bun scripts/ph-bench.ts prepare (--download | --fleurs <dir>) [--configs fil_ph,ceb_ph] [--split test]
      (--split train or dev writes <config>.<split>.tsv, usable as an asr train manifest)
  bun scripts/ph-bench.ts run [--models small,medium,large-v3-turbo] [--sets fil_ph,ceb_ph,en_ph,taglish,custom]
                              [--custom <tsv> --custom-language <lang>] [--limit N] [--threads 8]
                              [--lora adapter.safetensors] [--without-timestamps]
                              [--no-build] [--cpu-only] [--asr <binary>]
  bun scripts/ph-bench.ts list
`)
}

const { command, flags } = parseArgs(Bun.argv.slice(2))
try {
  if (command === 'prepare')
    await prepare(flags)
  else if (command === 'run')
    await bench(flags)
  else if (command === 'list')
    for (const f of existsSync(dataDir) ? readdirSync(dataDir).filter(f => f.endsWith('.tsv')) : []) console.log(join(dataDir, f))
  else
    help()
}
catch (err) {
  console.error(err instanceof Error ? err.message : err)
  process.exit(1)
}
