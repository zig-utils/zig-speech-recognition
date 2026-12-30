import sys,tempfile
sys.path.insert(0,'review/round4')
from measure import *
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp)
 path=d/'data.tsv';clip=d/'audio.wav';clip.write_bytes(wav(ref));base=d/'baseline.json'
 def run(name,lang='en',baseline=None,**kw):
  path.write_text(f'audio.wav\tHello\t{lang}\n')
  if baseline is not None:base.write_text(json.dumps(baseline))
  p=sp.run(['bun','scripts/corpus.ts',path,model]+([base] if baseline is not None else []),capture_output=True,env={**os.environ,**kw})
  if not p.stdout: print(name,p.returncode,p.stderr[:100]);return
  r=json.loads(p.stdout)
  print(name,p.returncode,r['regressions'],r['failures'],r['languages'],r.get('turnEnds'),flush=True)
  return r
 good=run('control')
 for field in ['edits','charEdits','failed']:
  good['languages']['en'].pop(field)
  good['items'][0].pop(field)
 run('incomplete metrics',baseline=good)
 good=run('duplicate item control')
 good['items'].append(good['items'][0])
 run('duplicate baseline item',baseline=good)
 good=run('speaker control',ASR_SPEAKERS='1')
 good['turnEnds']={'boundaryWords':50,'unknownWords':0,'unknownRate':0}
 run('changed coverage',baseline=good,ASR_SPEAKERS='1')
 good=run('context control',ASR_COMPARE_CONTEXT='1')
 good['items'][0]['fullContext']['edits']=0
 run('changed full context',baseline=good,ASR_COMPARE_CONTEXT='1')
 for lang in ['zh-Hant-TW','en_US',' en ','en-US','English']:run('tag '+lang,lang)
