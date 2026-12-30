"""Offline tests against temporary release archives and simulated registry responses."""
from pathlib import Path
import io, tarfile, json, tempfile, runpy, os
check = runpy.run_path('scripts/verify-published.py')
def pack(dest, files):
    with tarfile.open(dest, 'w:gz') as arc:
        for key, data, mode in files:
            item = tarfile.TarInfo(key)
            item.mode, item.size = mode, len(data)
            arc.addfile(item, io.BytesIO(data))
with tempfile.TemporaryDirectory() as tmp:
    staged = Path(tmp)/'staged.tgz'
    zig = Path(tmp)/'zig.tgz'
    files = [('build.zig.zon',b'baseline',0o644), ('src/lib.zig',b'reference',0o644)]
    package = json.loads(Path('package.json').read_text())
    pack(staged, [('package/'+name,data,mode) for name,data,mode in files] +
         [('package/package.json',json.dumps(package).encode(),0o644)] +
         [('package/ts/'+f+'.ts', b'stub',0o644) for f in ['index','worker','catalog']])
    for name,entries in [('control', files), ('extra',files+[('other.txt',b'extra',0o644)]),
                         ('duplicate',[('src/lib.zig',b'first',0o644)]+files),
                         ('different mode', [files[0],('src/lib.zig',b'reference',0o755)]),
                         ('missing', files[:1]), ('changed', [files[0],('src/lib.zig',b'other',0o644)])]:
        pack(zig,entries)
        try: check['verify_zig'](zig, check['inventory'](staged))
        except Exception as err: print(name, type(err).__name__)
        else: print(name, 'accepted')
    pack(zig,files)
    calls = []
    def local(url):
        if url.endswith('/tarball'): return zig.read_bytes()
        if url == 'local': return staged.read_bytes()
        calls.append('metadata')
        return json.dumps({'versions':{} if len(calls)==1 else {package['version']:{'dist':{'tarball':'local'}}}}).encode()
    check['check'].__globals__['download'] = local
    try: check['check'](staged)
    except Exception as err: print('delayed version', type(err).__name__, len(calls), 'metadata requests')
    print('integration included', 'tests/integration.ts' in package['files'], 'corpus included', 'scripts/corpus.ts' in package['files'] or 'scripts' in package['files'])
