"""Exercise opt-in CLI diagnostics and preservation of prior combined files."""
import json, os, subprocess, tempfile, wave
from pathlib import Path
cli=Path(os.environ['ASR']).resolve()
model=Path('zig-out/r9/synthetic.bin').resolve()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    with wave.open(str(root/'a.wav'),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','NONE'))
        f.writeframes(bytes(16000))
    def run(args,expected,ok=True):
        p=subprocess.run([cli,'transcribe','-m',model,*args],cwd=root,capture_output=True,text=True,timeout=60)
        err=p.stderr.replace(str(model),'MODEL').replace(tmp,'TMP')
        assert (p.returncode==0)==ok,(args,err)
        assert all(key in err for key in expected),(args,err)
        print(json.dumps(dict(args=args,exit=p.returncode,messages=[l for l in err.splitlines() if any(k in l for k in expected)])))
    run(['--stats','--prompt','  ','--speakers','0','--language','en-001','--jobs','4','a.wav'],
        ['ignored blank prompt','automatic speaker count','requested_language=en-001 effective_language=en','jobs=1 requested=4'])
    run(['--track-id','18446744073709551616','a.wav'],['track-id'],False)
    subprocess.run(['ffmpeg','-v','error','-i','a.wav','-c:a','aac','a.m4a'],cwd=root,check=True)
    run(['--track-id','1','a.m4a'],[])
    out=root/'combined.txt'
    out.write_text('keep this file')
    run(['--combined','-o',out.name,'a.wav','missing.wav'],['Input 2 of 2 (missing.wav)'],False)
    assert out.read_text()=='keep this file'

