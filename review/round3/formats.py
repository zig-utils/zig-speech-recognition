from pathlib import Path
import subprocess as sp, array, math, tempfile,os
d=Path('review/round3')
ref=Path(os.getenv("PCM","review/ms/ref.pcm"))
def ff(*args):
 return sp.check_output(['ffmpeg','-nostdin','-v','error','-y',*map(str,args)])
def floats(b):return array.array('f',b)
def run(p):
 outputs=[]
 for mode in [str(p),'-','bytes']:
  q=sp.run([d/'ingress',mode]+([p] if mode=='bytes' else []),input=p.read_bytes() if mode=='-' else None,capture_output=True,timeout=45)
  outputs.append(q.stdout if q.returncode==0 else q.stderr.decode(errors='replace')[:50].strip())
 def describe(x):return len(x)//4 if isinstance(x,bytes) else x
 b=outputs[0]
 print(p.name,*map(describe,outputs),'identical',len(set(outputs))==1,end=' ')
 if isinstance(b,bytes) and len(b)>0:
  x=floats(b)
  y=floats(ff('-i',p,'-ar','16000','-ac','1','-f','f32le','-'))
  def cos(lag):
   lo=max(0,-lag)
   hi=min(len(y),len(x)-lag)
   l=x[lo+lag:hi+lag:8];r=y[lo:hi:8]
   return sum(a*b for a,b in zip(l,r))/max(1e-12,math.sqrt(sum(a*a for a in l)*sum(b*b for b in r)))
  shift=max(range(-960,961,4),key=cos)
  shift=max(range(shift-4,shift+5),key=cos)
  print('ref',len(y),'zero',round(cos(0),4),'best',round(cos(shift),4),'lag',shift,flush=True)
 else:print(flush=True)
with tempfile.TemporaryDirectory(dir=d) as tmp:
 t=Path(tmp)
 for ext,c in [('wav','pcm_s16le'),('flac','flac'),('aiff','pcm_s16be'),('mp3','libmp3lame'),('aac','aac'),('m4a','aac'),('ogg','vorbis'),('opus','libopus'),('webm','libopus'),('alac.m4a','alac')]:
  p=t/('ref.'+ext)
  def make(p):
   ff('-f','s16le','-ar',16000,'-ac',1,'-i',ref,'-ar',48000,'-ac',2,'-c:a',c,'-strict','experimental',p)
  make(p);run(p)
  if ext in ('opus','ogg'):
   p2=t/('other.'+ext);make(p2)
   q=t/('chain.'+ext);q.write_bytes(p.read_bytes()+p2.read_bytes());run(q)
  if ext=='m4a':
   q=t/'frag.m4a';ff('-i',p,'-map','0:a','-c:a','copy','-movflags','+empty_moov+default_base_moof','-frag_duration',70000,q);run(q)
   q=t/'edit.m4a';ff('-ss','0.75','-i',p,'-c:a','copy','-t','2',q);run(q)
 for p in sorted(Path('../zig-audio/src/fixtures').glob('tone.*')):run(p)
