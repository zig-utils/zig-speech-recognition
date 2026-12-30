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
    import re
    zon=Path('build.zig.zon').read_text()
    roots=re.findall(r'"([^"]+)"', re.search(r'\.paths\s*=\s*\.\{([^}]*)\}', zon).group(1))
    paths=[str(p) for root in roots for p in ([Path(root)] if Path(root).is_file() else Path(root).rglob('*')) if p.is_file() and str(p)!='src/decode/Transcriber.zig']
    scripts=['ts/index.ts','ts/worker.ts','ts/catalog.ts','bin/asr.ts','prebuilt/test/asr']
    g=check['check'].__globals__
    g['pause']=lambda delay:None
    scripts=scripts[:-1]+['.github/workflows/ci.yml']
    for slug in re.findall(r'\.slug = "([^"]+)"',Path('build.zig').read_text()):
        folder="prebuilt/"+slug+"/"
        scripts.extend([folder+('asr.exe' if slug.startswith('windows') else 'asr'),folder+('zig-speech-recognition.dll' if slug.startswith('windows') else 'libzig-speech-recognition'+('.dylib' if slug.startswith('darwin') else '.so'))])
    for label in ['control','exports','module','type','files','license','wrong engine','no deps','no ts test','no pin','zero cli','zero library','empty worker','no transcriber','absent root name','bad filecount','string size','stub zone','duplicate description','no root release files']:
        files=[(n,Path(n).read_bytes() if Path(n).is_file() else b'placeholder',0o644) for n in paths if not ((label=='no main' and n=='src/main.zig') or (label=='no smoke' and n=='tests/c/smoke.c') or (label=='no bench' and n=='bench/main.zig'))]
        if label=='stub zone':files=[(n,b'.{ .version = "0.0.0" }' if n=='build.zig.zon' else content,mode) for n,content,mode in files]
        if label!='no transcriber':files.append(('src/decode/Transcriber.zig',Path('src/decode/Transcriber.zig').read_bytes(),0o644))
        pack(zig,files)
        manifest=pkg.copy()
        if label=='staged wrong version':manifest['version']='0.1.0'
        if label=='staged wrong name':manifest['name']='other'
        extra=[(n,Path(n).read_bytes() if not n.startswith('prebuilt/') else b'mock',0o755 if (n.startswith('bin/') and label!='wrapper mode') or n.startswith('prebuilt/') else 0o644) for n in scripts if not ((label=='no wrapper' and n.startswith('bin/')) or (label=='no binary' and n.startswith('prebuilt/')) or (label=='no ts' and n.startswith('ts/')))]
        if label=='exports':manifest['exports']={'.':'./missing.ts'}
        if label=='module':manifest['module']='missing.ts'
        if label=='type':manifest['type']='commonjs'
        if label=='files':manifest['files']=[]
        if label=='license':manifest['license']='UNLICENSED'
        if label=='wrong engine':manifest['engines']={'bun':'999.0.0'}
        if label=='duplicate description':manifest['description']='modified'
        for x,condition in [('deps.yaml','no deps'),('ts/index.test.ts','no ts test'),('scripts/check-pin.ts','no pin'),('.github/workflows/release.yml','no root release files')]:
            if label!=condition:extra.append((x,Path(x).read_bytes(),0o644))
        extra=[(n,b'' if (label=='zero cli' and n.endswith('/asr')) or (label=='zero library' and n.endswith('.so')) or (label=='empty worker' and n=='ts/worker.ts') else content,mode) for n,content,mode in extra]
        entries=files+extra+[('package.json',json.dumps(manifest).encode(),0o644)]
        pack(staged,[('package/'+k,v,mode) for k,v,mode in entries])
        calls=[]
        def download(url):
            if url.endswith('/tarball'):return zig.read_bytes()
            if url=='stub':return staged.read_bytes()
            calls.append(1)
            if label=='transient malformed json' and len(calls)==1:return b'{'
            dist=dict(tarball='stub',fileCount=len(entries),unpackedSize=sum(len(v) for _,v,_ in entries))
            if label=='bad filecount':dist['fileCount']=True
            if label=='string size':dist['unpackedSize']=str(dist['unpackedSize'])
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
            if label=='absent root name':return json.dumps(dict(versions=versions)).encode()
            return json.dumps(dict(name='other' if label=='registry bad root' else pkg['name'],versions=versions)).encode()
        g['download']=download
        try:
            with contextlib.redirect_stdout(io.StringIO()):check['check'](staged)
        except Exception as e:print(label,type(e).__name__,len(calls),str(e)[:95])
        else:print(label,'accepted',len(calls))
