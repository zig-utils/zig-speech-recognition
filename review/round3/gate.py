import os,selectors,subprocess as sp,tempfile,wave
from pathlib import Path
d=Path('review/round3')
ref=Path(os.getenv('PCM','review/ms/ref.pcm')).read_bytes()
model=Path(os.getenv('ZSR_CACHE_DIR',str(Path.home()/'.cache/zig-speech-recognition/models')))/'ggml-tiny.en-q8_0.bin'
with tempfile.TemporaryDirectory(dir=d) as t:
 p=Path(t)/'x.wav'
 with wave.open(str(p),'wb') as f:
  f.setparams((1,2,16000,0,'NONE','NONE'))
  f.writeframes(ref+bytes(32000*61-len(ref)))
 b=p.read_bytes()
 for extra in [[],['--no-vad'],['--redact','email']]:
  proc=sp.Popen(['zig-out/bin/asr','transcribe','-m',model,'-t','4','--live',*extra,'-'],stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE)
  try:
   with selectors.DefaultSelector() as sel:
    sel.register(proc.stdout,selectors.EVENT_READ)
    pos=0
    for sec,wait in [(29,1),(30,4),(31,1),(59,2),(60,10)]:
     high=44+32000*sec
     proc.stdin.write(b[pos:high]);proc.stdin.flush();pos=high
     ready=bool(sel.select(wait))
     print(extra,'fed seconds',sec,'timeout',wait,'readable',ready,flush=True)
     if ready:
      print('first',proc.stdout.readline())
      break
    print('EOF',proc.communicate(b[pos:],timeout=90),proc.returncode)
  finally:
   if proc.poll() is None:proc.kill()
