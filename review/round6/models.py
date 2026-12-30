import sys,tempfile
sys.path.insert(0,'review/round4')
from measure import *
with tempfile.TemporaryDirectory() as tmp:
 t=Path(tmp)
 def run(*args):
  p=sp.run([cli,*args,'--json'],env={**os.environ,'ZSR_CACHE_DIR':tmp},capture_output=True,timeout=60)
  data=p.stdout.decode().replace(tmp,'TMP').replace(str(model),'Q8')
  try:
   obj=json.loads(data)
   if 'presets' in obj: data=str([r for r in obj['presets'] if r.get('cached')])
   elif 'segments' in obj:data=repr([obj.get(k) for k in ['language','text','timings']])
   elif 'timings' in obj:data=str(list(obj))+' '+str(obj['best_ms'])+'ms'
  except Exception:pass
  print(' '.join(map(str,args)).replace(tmp,'TMP').replace(str(model),'Q8')[:114],p.returncode,data.strip()[:410],p.stderr.decode().replace(tmp,'TMP').strip()[:117],flush=True)
 bad=t/model.name;bad.write_bytes(b'')
 run('models','list')
 run('models','info',model)
 run('models','info',moon.parent)
 for flags in [[],['-j','1'],['--max-words-per-cue','0'],['--speakers','0'],['-f','ass'],['-f','tsv_speakers']]:
  run('transcribe','-m',moon,'-t','1',*flags,'review/ms/ref.wav')
 run('transcribe','-m',moon.parent,'review/ms/ref.wav')
 mf=t/'eval.tsv';mf.write_text(f'{Path("review/ms/ref.wav").resolve()}\tHello\ten\n')
 run('eval','-m',moon,'--manifest',mf)
 for name in ['out.gguf','out.bin']:
  out=t/name
  run('models','quantize',model,out,'--type','q5_1')
  run('models','info',out)
  run('transcribe','-m',out,'-t','1','review/ms/ref.wav')
 run('bench','-m',model,'-t','1','--iters','2','review/ms/ref.wav')
 for opts in [[],['--no-vad'],['--word-timestamps']]:
  run('bench','-m',model,'-t','1','--iters','1',*opts)
