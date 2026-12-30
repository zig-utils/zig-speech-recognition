import json,os,subprocess as sp,selectors,time,tempfile,statistics,struct,wave
from pathlib import Path
d=Path('review/round3')
ref=Path(os.getenv('PCM','review/ms/ref.pcm')).read_bytes()
model=Path(os.getenv('ZSR_CACHE_DIR',str(Path.home()/'.cache/zig-speech-recognition/models')))/'ggml-tiny.en-q8_0.bin'
cmd=['zig-out/bin/asr','transcribe','-m',str(model)]
with tempfile.TemporaryDirectory(dir=d) as tmp:
 p=Path(tmp)/'speech.wav'
 with wave.open(str(p),'wb')as f:
  f.setparams((1,2,16000,0,'NONE','NONE'))
  f.writeframes(ref)
 for case,opts in [('plain',[]),('words',['--word-timestamps']),('beam',['--beam-size','3']),('full',['--no-dynamic-ctx']),('plain4',[])]:
  for turn in range(3):
   call=cmd+['-t','4' if case=='plain4' else '1','-f','verbose_json',*opts,str(p)]
   q=sp.run(call,capture_output=True,timeout=90)
   if q.returncode:
    print(case,q.stderr[:170]);break
   z=json.loads(q.stdout)
   print(case,turn,z['processing_ms'],z['timings'],z['text'],flush=True)
 for fmt in ['wav','alac']:
  path=p
  if fmt=='alac':
   path=p.with_suffix('.m4a')
   sp.check_call(['ffmpeg','-y','-v','error','-i',str(p),'-c:a','alac',str(path)])
  q=sp.run(cmd+['-t','1','-f','verbose_json','--without-timestamps',str(path)],capture_output=True,timeout=120)
  print(fmt,json.loads(q.stdout)['text'] if q.returncode==0 else q.stderr[:120],flush=True)
 for extra in [[],['--no-vad'],['--redact','email']]:
  with wave.open(str(p),'wb')as f:
   f.setparams((1,2,16000,0,'NONE','NONE'))
   f.writeframes(ref+bytes(32000*61-len(ref)))
  b=p.read_bytes()
  proc=sp.Popen(cmd+['-t','1','--live',*extra,'-'],stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE)
  sel=selectors.DefaultSelector()
  sel.register(proc.stdout,selectors.EVENT_READ)
  try:
   n=0
   for sec in [7,30,31,59,60]:
    end=44+sec*32000
    proc.stdin.write(b[n:end]);proc.stdin.flush();n=end
    if sel.select(1.5):
     print('pipe',extra,'first observed by',sec,proc.stdout.readline(),flush=True);break
   else:print('pipe',extra,'nothing observed before EOF',flush=True)
   print('end',proc.communicate(b[n:],timeout=120),proc.returncode,flush=True)
  finally:
   if proc.poll() is None:proc.kill()
   sel.close()
