// The renderer enum is the canonical list. Keep aliases out of public types.
const source = await Bun.file('src/export/formats.zig').text()
const fields = source.split('pub const OutputFormat = enum {')[1]?.split('pub fn')[0]
const names = Array.from((fields ?? '').matchAll(/^\s+(\w+),$/gm), m => m[1])
if (!names.length) throw new Error('Missing OutputFormat fields')
const check = Bun.argv.includes('--check')
async function update(path: string, pattern: RegExp, value: string) {
  const current = await Bun.file(path).text()
  if (!pattern.test(current)) throw new Error('Missing format list in ' + path)
  const next = current.replace(pattern, value)
  if (next === current) return
  if (check) throw new Error('Run bun scripts/formats.ts to update ' + path)
  await Bun.write(path, next)
}
await update('README.md', /<!-- formats -->.*<!-- \/formats -->/,
  '<!-- formats --> ' + names.map(n => '`' + n + '`').join(', ') + ' <!-- /formats -->')
await update('ts/index.ts', /^export type OutputFormat = .*$/m,
  'export type OutputFormat = ' + names.map(n => "'" + n + "'").join(' | '))
