import sys,tempfile,shutil
sys.path.insert(0,'review/round4')
from measure import *
with tempfile.TemporaryDirectory() as tmp:
 t=Path(tmp)
 src=t/'clip.wav';src.write_bytes(wav(ref))
 base=t/'weights.bin';shutil.copyfile(model,base)
 mf=t/'training.tsv';mf.write_text(f'{src}\tHello\ten\n')
 def train(label,*options):
  x=sp.run([cli,'train','-m',base,'--manifest',mf,'--no-spec-augment','--epochs','1','-t','1','-o',t/'a.safetensors',*options],capture_output=True)
  print(label,x.returncode,x.stdout[:115],x.stderr[:140],flush=True)
 ck=t/'epoch'
 train('baseline','--checkpoint',ck)
 train('complete','--resume',ck)
 src.write_bytes(wav(scale(ref,.6)))
 train('different recording','--resume',ck)
 src.write_bytes(wav(ref))
 shutil.copyfile(model.with_name('ggml-tiny.en-q5_1.bin'),base)
 train('different weights','--resume',ck)
 shutil.copyfile(model,base)
 ck.write_bytes(ck.read_bytes()[:-4]+b'\0\0\x80\x7f')
 train('invalid float','--resume',ck)
 ck.unlink()
 args=[cli,'train','-m',base,'--manifest',mf,'--no-spec-augment','--epochs','4','-t','1','-o',t/'a.safetensors']
 with sp.Popen(args+['--checkpoint',ck],stdout=sp.PIPE,stderr=sp.PIPE) as proc:
  while not ck.exists() and proc.poll()==None:time.sleep(.002)
  proc.terminate(); proc.communicate()
 print('interrupted after',int.from_bytes(ck.read_bytes()[17:25],'little'))
 for label in ['control','different audio','different weights']:
  src.write_bytes(wav(silence(2150) if label=='different audio' else ref))
  if label=='different weights':shutil.copyfile(model.with_name('ggml-tiny.en-q5_1.bin'),base)
  x=sp.run(args+['--resume',ck],capture_output=True)
  print('resumed',label,x.returncode,x.stdout[:159],x.stderr[:125])
