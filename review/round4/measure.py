import re, os, sys, subprocess as sp, io, array, json, wave, random, time, statistics, math
from pathlib import Path
d=Path('review/round4')
cli=Path(os.getenv('ASR',d/'out/bin/asr'))
ref=Path('review/ms/ref.pcm').read_bytes()
model=Path(os.getenv('ZSR_CACHE_DIR',str(Path.home()/'.cache/zig-speech-recognition/models')))/'ggml-tiny.en-q8_0.bin'
moon=Path('review/ms/model.safetensors')
gold='the quick brown fox jumps over the lazy dog please call me back on friday morning'.split()
def words(s):return re.findall(r"[a-z0-9']+",s.lower())
def edit(a,b):
 row=list(range(len(b)+1))
 for i,x in enumerate(a):
  nxt=[i+1]
  for j,y in enumerate(b):nxt.append(min(nxt[-1]+1,row[j+1]+1,row[j]+(x!=y)))
  row=nxt
 return row[-1]
def scale(b,g):return array.array('h',(round(g*x) for x in array.array('h',b))).tobytes()
def silence(ms):return bytes(ms*32)
def wav(b):
 out=io.BytesIO()
 with wave.open(out,'wb') as f:
  f.setparams((1,2,16000,0,'NONE','NONE'));f.writeframes(b)
 return out.getvalue()
def run(mode,m,b,extra=[]):
 args=[cli,mode,'-m',m,'-t','1']+(['--json'] if mode=='stream' else ['-f','verbose_json'])+extra+([] if mode=='stream' else ['-'])
 t=time.monotonic()
 q=sp.run(args,input=b,capture_output=True,timeout=120)
 ms=round(1000*(time.monotonic()-t))
 if q.returncode:raise RuntimeError((q.returncode,q.stderr[:150]))
 if mode=='stream':return [json.loads(x) for x in q.stdout.splitlines()],ms
 return json.loads(q.stdout),ms
def stream(name,b,extra=[],rep=1,m=model):
 try:
  rows,ms=run('stream',m,b,extra)
  final=' '.join(x['confirmed'] for x in rows if x['confirmed'])
  first=next((x['cursor_ms'] for x in rows if x['confirmed']),None)
  print(name,len(rows),first,ms,'edits',edit(gold*rep,words(final)),repr(final),flush=True)
  with open(d/'updates.jsonl','a') as f:print(json.dumps([name,rows]),file=f)
 except Exception as e:print(name,e,flush=True)
def offline(name,b,m=model,extra=[],rep=1):
 try:
  z,ms=run('transcribe',m,wav(b),extra)
  print(name,z['duration'],len(z['segments']),ms,'edits',edit(gold*rep,words(z['text'])),repr(z['text']),flush=True)
  with open(d/'decoded.jsonl','a') as f:print(json.dumps([name,z]),file=f)
 except Exception as e:print(name,e,flush=True)
if __name__=='__main__':
 print('CLI',cli)
 for step in [1000,500,250,750,1250,1500,2000,3000,4970,5000,24000]:
  stream('step'+str(step),ref,['--step-ms',str(step)])
 for n in [2,3,4,8]:stream('agreement'+str(n),ref+ref,['--agreement-n',str(n)],2)
 for ms in [100,250,500,1000,1500,3000,5000,10000]:
  stream('lead'+str(ms),silence(ms)+ref)
 for ms in [50,150,250,400,600,800,1200,1500]:
  stream('commit'+str(ms),ref+silence(3000),['--silence-commit-ms',str(ms)])
 for gain in [0.1,0.01,0.005,0.002,0.001,0.0005]:
  b=scale(ref,gain)
  stream('liveGain'+str(gain),b)
  for label,m,opts in [('whisper',model,[]),('noVAD',model,['--no-vad']),('moon',moon,[])]:offline(label+str(gain),b,m,opts)
 for gain in [1,.01,.003,.001,.0005]:
  for label,m,opts in [('whisper',model,[]),('noVAD',model,['--no-vad']),('moon',moon,[])]:
   offline('pair'+label+str(gain),ref+silence(50)+scale(ref,gain),m,opts,2)
 for ms in [0,500,1500,2500,3500,4500,5000,5500,6000,7000,8000,9000,9500,9900,9999,10000,10500]:
  offline('moonSeam'+str(ms),silence(ms)+ref+silence(3500),moon)

