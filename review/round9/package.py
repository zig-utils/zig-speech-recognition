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
    import contextlib
    pkg=json.loads(Path('package.json').read_text())
    paths=['build.zig','build.zig.zon','LICENSE','README.md','include/zig_speech_recognition.h','src/lib.zig','src/main.zig','tests/c/smoke.c','tools/fuzz.zig','bench/main.zig']
    scripts=['ts/index.ts','ts/worker.ts','ts/catalog.ts','bin/asr.ts','prebuilt/test/asr']
    g=check['check'].__globals__
    g['pause']=lambda delay:None
    for label in ['control','no binary','no wrapper','wrapper mode','no main','no smoke','no bench','staged wrong version','staged wrong name','absent remote name','registry bad root','missing file count','wrong file count','bad name','bad size','empty versions','versions not object','entry not object','dist not object','transient malformed json','no ts']:
        files=[(n,Path(n).read_bytes() if Path(n).is_file() else b'placeholder',0o644) for n in paths if not ((label=='no main' and n=='src/main.zig') or (label=='no smoke' and n=='tests/c/smoke.c') or (label=='no bench' and n=='bench/main.zig'))]
        pack(zig,files)
        manifest=pkg.copy()
        if label=='staged wrong version':manifest['version']='0.1.0'
        if label=='staged wrong name':manifest['name']='other'
        extra=[(n,b'mock',0o755 if (n.startswith('bin/') and label!='wrapper mode') or n.startswith('prebuilt/') else 0o644) for n in scripts if not ((label=='no wrapper' and n.startswith('bin/')) or (label=='no binary' and n.startswith('prebuilt/')) or (label=='no ts' and n.startswith('ts/')))]
        entries=files+extra+[('package.json',json.dumps(manifest).encode(),0o644)]
        pack(staged,[('package/'+k,v,mode) for k,v,mode in entries])
        calls=[]
        def download(url):
            if url.endswith('/tarball'):return zig.read_bytes()
            if url=='stub':return staged.read_bytes()
            calls.append(1)
            if label=='transient malformed json' and len(calls)==1:return b'{'
            dist=dict(tarball='stub',fileCount=len(entries),unpackedSize=sum(len(v) for _,v,_ in entries))
            entry=dict(name=pkg['name'],version=pkg['version'],dist=dist)
            if label=='bad name':entry['name']='other'
            if label=='absent remote name':del entry['name']
            if label=='bad size':dist['unpackedSize']=0
            if label=='wrong file count':dist['fileCount']=100
            if label=='missing file count':del dist['fileCount']
            if label=='dist not object':entry['dist']='test'
            if label=='entry not object':entry='test'
            versions={pkg['version']:entry}
            if label=='empty versions':versions={}
            if label=='versions not object':versions=['test']
            return json.dumps(dict(name='other' if label=='registry bad root' else pkg['name'],versions=versions)).encode()
        g['download']=download
        try:
            with contextlib.redirect_stdout(io.StringIO()):check['check'](staged)
        except Exception as e:print(label,type(e).__name__,len(calls),str(e)[:95])
        else:print(label,'accepted',len(calls))
