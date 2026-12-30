import sys,tempfile,struct,hashlib
sys.path.insert(0,'review/round4')
from measure import *
with tempfile.TemporaryDirectory() as tmp:
 t=Path(tmp)
 src=t/'clip.wav';src.write_bytes(wav(ref))
 mf=t/'training.tsv';mf.write_text(f'{src}\tHello\ten\n')
 ck=t/'epoch';out=t/'a.safetensors'
 def train(label,*options):
  x=sp.run([cli,'train','-m',model,'--manifest',mf,'--no-spec-augment','--epochs','1','-t','1','-o',out,*options],capture_output=True)
  print(label,x.returncode,x.stdout.replace(str(t).encode(),b'TMP')[:260],x.stderr[:143].replace(str(t).encode(),b'TMP'),hashlib.sha256(out.read_bytes()).hexdigest()[:14] if out.exists() else '-',flush=True)
 train('baseline','--checkpoint',ck)
 data=ck.read_bytes()
 for name,pos in [('original',None),('negative loss',25),('finite coefficient',33),('negative variance',len(data)-4)]:
  if pos is not None:ck.write_bytes(data[:pos]+struct.pack('<f',-1.0)+data[pos+4:])
  train(name,'--resume',ck)
 valid=t/'valid.tsv'
 valid.write_text(f'{src}\tHello\ten\n')
 train('same file','--validation',valid)
 alt=t/'second.wav'
 sp.run(['ffmpeg','-loglevel','error','-i',src,'-metadata','title=alternate',alt],check=True)
 with wave.open(str(alt),'rb') as f:assert f.readframes(f.getnframes())==ref
 valid.write_text(f'{alt}\tHello\ten\n')
 train('same samples, changed metadata','--validation',valid)
 mf.write_text(f'{src}\tHello\ten-US\n')
 train('regional')
 mf.write_text(f'{src}\tHello\ten\n')
 train('json','--json')
