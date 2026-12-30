import sys,tempfile,os
sys.path.insert(0,'review/round4')
from measure import *
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 for s in ['A','B','out']: (root/s).mkdir()
 a=root/'A/Ä.wav';b=root/'B/ä.wav'
 a.write_bytes(wav(ref)); b.write_bytes(wav(silence(3000)))
 for jobs in [1,2]:
  p=sp.run([cli,'transcribe','-m',model,'--output-dir',root/'out','--jobs',str(jobs),a,b],capture_output=True,timeout=20)
  print('batch',jobs,p.returncode,[(f.name, f.stat().st_size)for f in (root/'out').iterdir()],flush=True)
 for n in [50, 200, 201, 500, 1000, 1500]:
  r,ms=run('stream',model,ref,['--step-ms',str(n)])
  print('step',n,'ms',ms,'first five',[v['cursor_ms']for v in r[:5]],'edits',edit(gold,words(''.join(v['confirmed']for v in r))),flush=True)
 for ext in ['flac','mp3','aac','opus']:
  p=root/('ref.'+ext)
  sp.run(['ffmpeg','-loglevel','error','-i','review/ms/ref.wav',p],check=True)
  x=sp.run([cli,'transcribe','-m',model,'--track-id','999',p],capture_output=True)
  print(ext,x.returncode,x.stderr[:100],x.stdout[:40],flush=True)
