"""Run scripts/corpus.ts against deterministic recognizer responses, no inference."""
import json, tempfile, os, subprocess as sp, copy
from pathlib import Path
with tempfile.TemporaryDirectory() as folder:
 t=Path(folder); m=t/'a.tsv';old=t/'old'; cli=t/'cli'
 (t/'clip').write_text('stub')
 cli.write_text("""#!/usr/bin/env python3
import os,sys,json
a=sys.argv
if a[1]=='eval':
 print(json.dumps(dict(language='en',primary_metric='wer',ref_words=2,ref_chars=10,substitutions=0,deletions=0,insertions=0,char_edits=0)))
else:
 result=json.loads(os.environ['RESULT'])
 if '--no-dynamic-ctx' in a:result['duration']=float(os.environ.get('CONTROL',result['duration']))
 print(json.dumps(result))
""")
 cli.chmod(0o700)
 turns=[[0,1,'A'],[1,2,'B']]
 def run(label,times=[.2,1.2],labels=['a','b'],base=None,control=2,comment=False):
  m.write_text(('# comment\n' if comment else '')+'clip\thello world\ten\t'+json.dumps(turns)+'\n')
  output=dict(text='hello world',duration=2,segments=[dict(speaker=l,words=[dict(start=x,end=x+.1)]) for x,l in zip(times,labels)])
  env={**os.environ,'ASR_BIN':str(cli),'ASR_SPEAKERS':'0','ASR_COMPARE_CONTEXT':'1','ASR_CONTEXT_ADVISORY':'1','RESULT':json.dumps(output),'CONTROL':str(control)}
  if base:old.write_text(json.dumps(base))
  p=sp.run(['bun','scripts/corpus.ts',m,t/'clip',*([old] if base else [])],env=env,capture_output=True)
  if p.stdout:
   x=json.loads(p.stdout)
   print(label,p.returncode,x['referenceTurns'],x['failures'],x['regressions'],x['fullContext']['controlFailures'])
   return x
  print(label,p.returncode,p.stderr.decode()[-180:])
 ref=run('valid')
 for name,mod in [('row zero',lambda x:x['items'][0].update(row=0)),('failed',lambda x:(x['items'][0].update(failed=True),x['languages']['en'].update(failed=1))),('missing speaker metadata',lambda x:x['referenceTurns'].update(errors=7,missed=8)),('impossible flags',lambda x:(x['items'][0].update(empty=True,falseSpeech=True),x['languages']['en'].update(empty=1,falseSpeech=1))),('wrong context mean',lambda x:x['items'][0]['fullContext'].update(elapsedMs=0,addedMs=999)),('wrong win count',lambda x:x['fullContext'].update(ties=0,wins=1)),('fake p95 rows',lambda x:x['languages']['en'].update(p95Rows=[99])),('null baseline item',lambda x:x.update(items=[None]))]:
  base=copy.deepcopy(ref);mod(base);run(name,base=base)
 run('out of clip',[2.1,3.1])
 run('backward',[1.2,0.2])
 run('missed B',[0.1,0.4],['a','a'])
 run('many to one',[.1,.4,1.2],['a','c','b'])
 run('advisory control first',control=3,comment=True)
 run('advisory primary first',control=3)
