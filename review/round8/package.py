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
    for label,mode in [('subset',0o644),('unreadable',0),('write only',0o200),('executable',0o755)]:
        pack(zig,[files[0],('src/lib.zig',b'reference',mode)])
        try:check['verify_zig'](zig,check['inventory'](staged))
        except Exception as e: print(label,type(e).__name__)
        else: print(label,'accepted')
    pack(zig,files)
    for label,entry in [('missing tarball',{'dist':{}}),('mismatched version',{'version':'0.0.1','dist':{'tarball':'stub'}}),('mismatched name',{'name':'unrelated','dist':{'tarball':'stub'}}),('wrong declared size',{'dist':{'tarball':'stub','unpackedSize':0}})]:
        calls=[]
        def download(url):
            if url.endswith('/tarball'):return zig.read_bytes()
            if url=='stub':return staged.read_bytes()
            calls.append(url)
            return json.dumps({'versions':{package['version']:entry}}).encode()
        check['check'].__globals__['download']=download
        try:check['check'](staged)
        except Exception as e:print(label,type(e).__name__,len(calls))
        else:print(label,'accepted',len(calls))
