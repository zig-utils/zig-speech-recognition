from pathlib import Path
import sys, tempfile, json,struct
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from measure import *
with tempfile.TemporaryDirectory() as td:
 p=Path(td)
 file=p/'input.wav'
 file.write_bytes(wav(ref))
 man=p/'train.tsv'
 man.write_text(str(file)+'\t'+' '.join(gold)+'\n')
 out=p/'one.safetensors'
 for flags in [[],['--lr','0'],['--threads','0']]:
  q=sp.run([cli,'train','-m',model,'--manifest',man,'-o',out,'--epochs','1','--no-spec-augment',*flags],capture_output=True,timeout=120)
  print('train',flags,q.returncode,q.stdout,q.stderr[:160],flush=True)
  if not q.returncode:
   buf=out.read_bytes();n=struct.unpack('<Q',buf[:8])[0];meta=json.loads(buf[8:8+n]);print(meta['__metadata__'])
   for k,x in meta.items():
    if k!='__metadata__':
     start,end=x['data_offsets'];vals=array.array('f',buf[8+n+start:8+n+end]);print(k,len(vals),min(vals),max(vals),sum(v!=0 for v in vals))
