// Fails when the Zig version pin disagrees between build.zig.zon, deps.yaml, CI and the README,
// or when package.json version disagrees with build.zig.zon.
import { readFileSync, statSync } from 'node:fs'

const read = (path: string) => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8')
const found: Record<string, string | undefined> = {
  'build.zig.zon': read('build.zig.zon').match(/minimum_zig_version = "([^"]+)"/)?.[1],
  'deps.yaml': read('deps.yaml').match(/^\s*zig:\s*(\S+)/m)?.[1],
  '.github/workflows/ci.yml': read('.github/workflows/ci.yml').match(/ZIG_VERSION:\s*'?([^'\s]+)/)?.[1],
  'README.md': read('README.md').match(/Zig `([^`]+)`/)?.[1],
}
const versions = new Set(Object.values(found))
if (versions.size !== 1 || versions.has(undefined)) {
  console.error('Zig pin mismatch:')
  for (const [file, version] of Object.entries(found)) console.error(`  ${file}: ${version ?? 'not found'}`)
  process.exit(1)
}
console.log(`Zig pin ${[...versions][0]} agrees across ${Object.keys(found).length} files`)

const zonVer = read('build.zig.zon').match(/\.version = "([^"]+)"/)?.[1]
const pkgVer = (JSON.parse(read('package.json')) as { version?: string }).version
if (!zonVer || !pkgVer || zonVer !== pkgVer) {
  console.error(`Package version mismatch: build.zig.zon=${zonVer ?? 'missing'} package.json=${pkgVer ?? 'missing'}`)
  process.exit(1)
}
console.log(`Package version ${zonVer} agrees across build.zig.zon and package.json`)

if (process.argv.includes('--compiler')) {
  const zig = Bun.spawnSync(['zig', 'version'])
  const version = zig.stdout.toString().trim()
  if (zig.exitCode || !versions.has(version)) throw new Error('Unexpected Zig compiler ' + version)
}

type Release = { target: string, slug: string, lib_dir: string, lib_file: string, bin_file: string }
const workflow = Bun.YAML.parse(read('.github/workflows/release.yml')) as {
  jobs: { build: { strategy: { matrix: { include: Release[] } } } }
}
const targets = [...read('build.zig').replace(/\/\/.*$/gm, '').matchAll(/\.query\s*=\s*"([^"]+)"\s*,\s*\.slug\s*=\s*"([^"]+)"/g)]
const release = workflow.jobs.build.strategy.matrix.include
function unique(values: string[], label: string) {
  if (!values.length || new Set(values).size !== values.length) throw new Error('Empty or duplicate ' + label)
}
unique(targets.map(r => r[1]), 'Zig target')
unique(targets.map(r => r[2]), 'Zig slug')
unique(release.map(r => r.target), 'release target')
unique(release.map(r => r.slug), 'release slug')
if (release.length !== targets.length) throw new Error('Release target count differs')
for (const file of ['bin/asr.ts', 'ts/index.ts']) {
  const source = read(file).replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, '')
  const body = source.match(/const (?:map|slugs): Record<string, string> = \{([^}]+)\}/)?.[1]
  if (!body) throw new Error('Missing platform map in ' + file)
  const entries = body.split(',').map(x => x.trim()).filter(Boolean).map(pair => {
    const match = pair.match(/^'([^']+)'\s*:\s*'([^']+)'$/)
    if (!match) throw new Error('Invalid mapping in ' + file)
    return [match[1], match[2]] as const
  })
  unique(entries.map(([key]) => key), file + ' key')
  const map = new Map(entries)
  if (map.size !== targets.length) throw new Error('Unexpected mappings in ' + file)
  for (const [, , slug] of targets)
    if (map.get(slug.replace('windows-', 'win32-')) !== slug) throw new Error('Wrong mapping for ' + slug + ' in ' + file)
}

function verifyArtifact(slug: string, name: string, library: boolean) {
  const path = 'prebuilt/' + slug + '/' + name
  const stat = statSync(path)
  const [os, arch] = slug.split('-')
  const arm = arch === 'arm64'
  if (!stat.isFile() || stat.size < 512 || !['x64', 'arm64'].includes(arch)) throw new Error('Invalid artifact ' + path)
  if (os !== 'windows' && !library && !(stat.mode & 0o111)) throw new Error('Missing execute permission ' + path)
  const bytes = readFileSync(path)
  const u16 = (offset: number) => bytes.readUInt16LE(offset)
  const u32 = (offset: number) => bytes.readUInt32LE(offset)
  let valid = false
  if (os === 'windows') {
    const pe = u32(60)
    valid = u16(0) === 0x5a4d && pe + 26 <= bytes.length && u32(pe) === 0x4550 &&
      u16(pe + 4) === (arm ? 0xaa64 : 0x8664) && u16(pe + 24) === 0x20b &&
      Boolean(u16(pe + 22) & 0x2000) === library
  } else if (os === 'darwin') {
    valid = u32(0) === 0xfeedfacf && u32(4) === (arm ? 0x100000c : 0x1000007) && u32(12) === (library ? 6 : 2)
  } else if (os === 'linux' || os === 'freebsd') {
    valid = u32(0) === 0x464c457f && bytes[4] === 2 && bytes[5] === 1 &&
      (os === 'freebsd' ? bytes[7] === 9 : [0, 3].includes(bytes[7])) &&
      u16(18) === (arm ? 183 : 62) && (u16(16) === 3 || (!library && u16(16) === 2))
    if (valid) {
      const offset = Number(bytes.readBigUInt64LE(32))
      let interpreter = false
      for (let i = 0; i < u16(56); i++) if (u32(offset + i * u16(54)) === 3) interpreter = true
      valid = library ? !interpreter : interpreter || bytes.readBigUInt64LE(24) !== 0n
    }
  }
  if (!valid) throw new Error('Wrong platform, architecture or artifact type ' + path)
}
for (const [, target, slug] of targets) {
  const windows = slug.startsWith('windows')
  const lib = windows ? 'zig-speech-recognition.dll' : 'libzig-speech-recognition.' + (slug.startsWith('darwin') ? 'dylib' : 'so')
  const bin = windows ? 'asr.exe' : 'asr'
  const row = release.find(r => r.target === target && r.slug === slug)
  if (!row || row.lib_dir !== (windows ? 'bin' : 'lib') || row.lib_file !== lib || row.bin_file !== bin)
    throw new Error('Release artifact mismatch for ' + slug)
  if (process.argv.includes('--artifacts')) {
    verifyArtifact(slug, lib, true)
    verifyArtifact(slug, bin, false)
  }
}
console.log('Checked ' + targets.length + ' distribution targets')
