from pathlib import Path
from subprocess import run,check_output
from array import array
import math,os,tempfile
d=Path("review/round3")
def ff(*args):return check_output(['ffmpeg','-nostdin','-v','error','-y',*map(str,args)])
def pcm(p):
 q=run([d/'ingress',p],capture_output=True)
 if q.returncode: print(p.name,'error',q.stderr[:80]);return ()
 return array('f',q.stdout)
def compare(p,y):
 x=pcm(p)
 if not x:return
 n=min(len(x),len(y))
 err=sum((u-v)**2 for u,v in zip(x,y))/n
 total=sum(u*u for u in y)/len(y)
 print(p.name,len(x),len(y),'first_diff',next((i for i,(u,v) in enumerate(zip(x,y)) if abs(u-v)>1e-6),'-'),'maxerr',round(max(abs(u-v) for u,v in zip(x,y)),6),'SNR dB',round(10*math.log10(total/max(1e-30,err)),2))
fixtures=Path('../zig-audio/src/fixtures')
compare(fixtures/'tone.alac.m4a',pcm(fixtures/'tone.flac'))
with tempfile.TemporaryDirectory(dir=d) as tmp:
 t=Path(tmp)
 for rate in [16000,48000]:
  for ch in [1,2]:
   for fmt in ['s16p','s32p']:
    p=t/f'ref-{rate}-{ch}-{fmt}.m4a'
    ff('-f','s16le','-ar',16000,'-ac',1,'-i',os.getenv('PCM','review/ms/ref.pcm'),'-ar',rate,'-ac',ch,'-sample_fmt',fmt,'-c:a','alac',p)
    q=p.with_suffix('.wav')
    ff('-i',p,'-c:a','pcm_f32le',q)
    compare(p,pcm(q))
