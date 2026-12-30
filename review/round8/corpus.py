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
 mode=os.getenv("DRIFT","")
 if mode:
  import pathlib
  control='--no-dynamic-ctx' in a
  tmp=pathlib.Path(os.environ["COUNTER"]+str(control))
  if tmp.exists():
   s=result['segments'][0]
   if mode=='control' and control:s['speaker']='x'
   if mode=='primary' and not control:s['speaker']='x'
   if mode=='word':s['words'][0]['word']='changed'
   if mode=='bounds':s.update(start=.15,end=.85)
   if mode=='confidence':s['words'][0]['probability']=.01
   if mode=='approx':s['words'][0]['approximate']=True
  tmp.touch()
 print(json.dumps(result))
""")
 cli.chmod(0o700)
 turns=[[0,1,'A'],[1,2,'B']]
 def run(label,times=[.2,1.2],labels=['a','b'],base=None,control=2,comment=False,drift=""):
  m.write_text(('# comment\n' if comment else '')+'clip\thello world\ten\t'+json.dumps(turns)+'\n')
  output=dict(text='hello world',duration=2,segments=[dict(speaker=l,words=[dict(start=x,end=x+.1)]) for x,l in zip(times,labels)])
  env={**os.environ,'ASR_BIN':str(cli),'ASR_SPEAKERS':'0','ASR_COMPARE_CONTEXT':'1','ASR_CONTEXT_ADVISORY':'1','RESULT':json.dumps(output),'CONTROL':str(control)}
  env.update(ASR_REPEATS="2" if drift else "1",DRIFT=drift,COUNTER=str(t/drift))
  if base:old.write_text(json.dumps(base))
  p=sp.run(['bun','scripts/corpus.ts',m,t/'clip',*([old] if base else [])],env=env,capture_output=True)
  if p.stdout:
   x=json.loads(p.stdout)
   print(label,p.returncode,x["failures"],x["regressions"],x["fullContext"]["controlFailures"],x["fullContext"]["controlRegressions"], flush=True)
   return x
  print(label,p.returncode,p.stderr.decode()[-180:])
 ref=run('valid')
 def modify(name,fields,which='item'):
  b=copy.deepcopy(ref);item=b['items'][0]
  dest={'item':[item],'turn':[item['turns'],b['referenceTurns']],'root':[b],'lang':[b['languages']['en']],'ctx':[b['fullContext']],'end':[b['turnEnds']]}[which]
  for y in dest:
   for k,v in fields.items():
    if v==None:y.pop(k,None)
    else:y[k]=v
  run(name,base=b)
 modify('missing hash',dict(annotationHash=None))
 modify('bad hash',dict(annotationHash='wrong'))
 modify('missing turns',dict(turns=None))
 modify('less words',dict(hypothesisWords=1))
 modify('negative duration',dict(duration=-1))
 modify('zero duration',dict(duration=0))
 modify('false length',dict(duration=99))
 modify('wrong baseline text length',dict(hypothesisWords=9))
 modify('wrong samples',dict(samples=9),'lang')
 modify('wrong undersampled',dict(undersampled=False),'lang')
 modify('orphan timing',dict(wallMs=[1]),'lang')
 modify('wrong proxy',dict(proxy='other'),'end')
 modify('bad unknown rate',dict(unknownRate=.5),'end')
 modify('wrong change count',dict(changes=0),'turn')
 modify('too many intervals',dict(intervals=17),'turn')
 modify('purity only',dict(errors=1),'turn')
 modify('too many spurious',dict(spurious=1),'turn')
 modify('assignment both wrong',dict(assignmentErrors=2),'turn')
 modify('hidden missed',dict(uncovered=1),'turn')
 modify('regression',dict(controlRegressions=['bad']),'ctx')
 modify('failed control',dict(controlFailures=['bad']),'ctx')
 modify('wrong advisory',dict(advisory=False),'ctx')
 modify('bogus run',dict(mode='not a run'),'root')
 modify('previous regression',dict(regressions=['bad']),'root')
 modify('no binary',dict(binaryHash=None),'root')
 run('negative start',[-.01,1.2])
 run('overlap',[.98,1.01])
 run('duplicate',[.2,.2,1.2],['a','c','b'])
 run('missing segment label',[.2,1.2],['', 'b'])
 run('midpoint on boundary',[.95,1.2])
 run('no labels',[.2,1.2],[None,None])

 modify('negative passes',dict(expandedPasses=-7))
 modify('invalid runner',dict(runner=[]),'root')
 modify('control mode',dict(mode='measure',failures=[dict(row=1,error='x')]),'root')
 for mode in ['primary','control','word','bounds','confidence','approx']:run('drift '+mode,drift=mode)
