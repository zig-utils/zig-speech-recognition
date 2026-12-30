"""Only touches generated copies in a temporary working directory."""
from pathlib import Path
import json,os,subprocess as sp, tempfile, wave, shutil
cli=Path(os.environ['ASR']).resolve()
root=Path.cwd()
moon=root/'review/ms'
m=Path('zig-out/r9/synthetic.bin').resolve()
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp)
 def call(name,*args):
  p=sp.run([cli,*args],capture_output=True,cwd=tmp,env={**os.environ,'ZSR_CACHE_DIR':tmp},timeout=40)
  def strip(b):return b.decode(errors='replace').replace(tmp,'TMP').replace(str(root),'ROOT').replace(str(Path.home()),'HOME').strip()
  print(json.dumps([name,p.returncode,strip(p.stdout)[:4200],strip(p.stderr)[:235]]),flush=True)
 for a in ['a.wav','b.wav','-']:
  with wave.open(str(d/a),'wb') as w:
   w.setparams((1,2,16000,0,'NONE','NONE')); w.writeframes(bytes(12800))
 for cmd in ['bench','detect']:
  for args in ['--threads 1 -t 2','-t 0 --threads 4','--threads 2 --threads 2','-t 3','-t 4','-t 5','-t 7']:
   call(cmd+' '+args,cmd,'--json','-m',m,*args.split(),*(['--iters','1'] if cmd=='bench' else []),'a.wav')
 for opts in ['--beam-size 0','--beam-size 9','--beam-size 1 --beam-size 3','--iters 2 --iters 1','--iters 0 --iters 1','--beam-size 1 --patience 1','--threads 5 --iters 2','--threads 2 --threads 3']:
  call(opts,'bench','--json','-m',m,*opts.split(),'a.wav')
 for n in [0,1,15,16,32,160,3200]:
  with wave.open(str(d/'tiny.wav'),'wb') as w:
   w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(bytes(n*2))
  call('samples '+str(n),'bench','--json','-m',m,'--iters','2','tiny.wav')
