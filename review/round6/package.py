import tarfile,subprocess,tempfile,re,json
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
 subprocess.run(['bun','pm','pack','--ignore-scripts','--destination',tmp],check=True,capture_output=True)
 with tarfile.open(next(Path(tmp).glob('*.tgz'))) as t:
  members={i.name.removeprefix('package/') for i in t}
  print('local archive entries',len(members),'excludes nonlocal CI prebuilt assets')
  for path in sorted(set(re.findall(r'b\.path\("([^"]+)"\)',Path('build.zig').read_text())) | {'ts/index.test.ts','ts/worker.ts','bin/asr.ts','scripts/check-pin.ts','tests/integration.ts'}):
   print('present' if path in members or any(n.startswith(path+'/')for n in members) else 'absent',path)
  data=json.load(t.extractfile('package/package.json'))
  print('packaged scripts',data.get('scripts'))
