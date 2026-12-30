"""Only touches generated copies in a temporary working directory."""
from pathlib import Path
import json,os,subprocess as sp, tempfile, wave, shutil
cli=Path(os.environ['ASR']).resolve()
root=Path.cwd()
moon=root/'review/ms'
m=Path('zig-out/r8/synthetic.bin').resolve()
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp)
 def call(name,*args):
  p=sp.run([cli,*args],capture_output=True,cwd=tmp,env={**os.environ,'ZSR_CACHE_DIR':tmp},timeout=40)
  def strip(b):return b.decode(errors='replace').replace(tmp,'TMP').replace(str(root),'ROOT').replace(str(Path.home()),'HOME').strip()
  print(json.dumps([name,p.returncode,strip(p.stdout)[:385],strip(p.stderr)[:235]]),flush=True)
 for a in ['a.wav','b.wav','-']:
  with wave.open(str(d/a),'wb') as w:
   w.setparams((1,2,16000,0,'NONE','NONE')); w.writeframes(bytes(12800))
 mf=d/'manifest.tsv'
 mf.write_text('a.wav\tTest\ten\n')
 for extra in [['--report','no.jsonl'],['-m','missing.bin'],['--beam-size','0'],['--hotword',''],['--threads','0'],['--manifest','manifest.tsv','-m',m],['--language','bad'],['--language','auto']]:
  call('literal '+str(extra).replace(str(m),'fixture'),'eval','--ref','one','--hyp','two','--json',*extra)
 print(json.dumps(['report exists',(d/'no.jsonl').exists()]))
 for extra in [['--json','-f','srt'],['--live','-f','json'],['--live','--stats'],['--live','-o','text.txt'],['--word-timestamps','--live','-f','jsonl'],['--beam-size','2','--best-of','3'],['--best-of','2','--temperature','0'],['--hotword','a,,b'],['--language',' auto '],['--no-vad','--vad-threshold','0'],['--redact','email','-f','txt'],['--speakers','0','-f','txt'],['--stats','--json'],['--output-dir','.','--jobs','4'],['--threads','0'],['-f','json','-f','txt']]:
  call('asr '+' '.join(extra),'transcribe','-m',m,*extra,'a.wav')
 for args in [['bench','--iters','0'],['bench','--iters','1','a.wav'],['detect','--json','a.wav'],['detect','--json','a.wav','b.wav'],['detect','--json','missing.wav'],['stream','--json','a.wav'],['eval','--json','--manifest','manifest.tsv','--report','nonexistent/sub/out.jsonl'],['eval','--json','--manifest','manifest.tsv','--language','zz'],['eval','--json','--manifest','manifest.tsv','--report','a.wav']]:
  call(' '.join(args),*args,'-m',m)
 for label,txt in [('blank',''),('comments','# empty\n'),('duplicate','a.wav\tone\ten\na.wav\ttwo\ten\n'),('BOM','\ufeffa.wav\tref\ten\n'),('blank field','a.wav\tref\t\n'),('extra field','a.wav\tref\ten\tignored\n')]:
  mf.write_text(txt);call(label,'eval','--json','--manifest','manifest.tsv','-m',m)
