import io,wave,subprocess as sp, selectors,os,time
from pathlib import Path
ref=Path('review/ms/ref.pcm').read_bytes()
model=Path(os.getenv('ZSR_CACHE_DIR',str(Path.home()/'.cache/zig-speech-recognition/models')))/'ggml-tiny.en-q8_0.bin'
for name,path,opts,ms in [('normal',model,[],9600),('redaction',model,['--redact','email'],9600),('noVad',model,['--no-vad'],31000),('moon',Path('review/ms/model.safetensors'),[],10900)]:
 out=io.BytesIO()
 with wave.open(out,'wb') as f:
  f.setparams((1,2,16000,0,'NONE','NONE'))
  f.writeframes(ref+bytes(32*(ms+500)-len(ref)))
 b=out.getvalue()
 proc=sp.Popen(['zig-out/bin/asr','transcribe','-m',path,'-t','4','--live',*opts,'-'],stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE)
 try:
  with selectors.DefaultSelector() as sel:
   sel.register(proc.stdout,selectors.EVENT_READ)
   start=time.monotonic()
   proc.stdin.write(b[:-16000]);proc.stdin.flush()
   ready=bool(sel.select(45))
   line=proc.stdout.readline() if ready else b''
   print(name,ms,round(time.monotonic()-start,3),'first while open',line,flush=True)
   print('after EOF',proc.communicate(b[-16000:],timeout=90),proc.returncode,flush=True)
 finally:
  if proc.poll() is None:proc.kill()
