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
   if mode=='segtext': s['text']='different'
   if mode=='segscore':s['confidence_logprob']=-3
   if mode=='lang':result['language']='fr'
   if mode=='tokens':s['tokens']=[1]
   if mode=='speaker only control' and control:s['speaker']=''
   if mode=='reorder':result['timings']=dict(reversed(list(result['timings'].items())))
   if mode=='joint':result['timings']={'joint_beam_size':3}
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
 def run(label,times=[.2,1.2],labels=['a','b'],base=None,control=2,comment=False,drift="",case="",extra={}):
  m.write_text(('# comment\n' if comment else '')+'clip\thello world\ten\t'+json.dumps(turns)+'\n')
  output=dict(text='hello world',duration=2,segments=[dict(speaker=l,words=[dict(start=x,end=x+.1)]) for x,l in zip(times,labels)])
  segs=output["segments"]
  for i,seg in enumerate(segs):
   seg['text']=seg['words'][0]['word']=['hello','world'][i]
   seg['start']=i;seg['end']=i+1
  a,b=segs;w=a['words'][0]
  output.update(language='en',language_probability=.99,timings={'joint_searches':1,'joint_beam_size':2})
  if case in ('grouped','display overrun'):
   output['text']=a['text']=w['word']=b['words'][0]['word']='[REDACTED:CARD]'
   a['display_end_ms']=2000 if case=='grouped' else 2500
   b.update(text='',redaction_continuation=True)
  if case=='merged':a['text']=w['word']='hell';b['text']=b['words'][0]['word']='oworld'
  if case=='partial':a.pop('text');a['words']=[];a.pop('speaker');b['text']=b['words'][0]['word']='hello'
  if case=='zero':w['end']=w['start']
  if case=='nul':a['speaker']='\x00'
  if case=='negative':output['language_probability']=-1
  if case=='tokens':a['tokens']=['hello',-1]
  if case=='bad confidence':a['confidence_logprob']=99
  if case=='bad language':output['language']='not a language'
  if case=='bad timings':output['timings']='fast'
  if case=='searches':output['timings'].update(joint_searches=3,joint_beam_size=0)
  if case=='duration':output['duration']=20
  if case=='double':a['words']=[dict(w,word='he'),dict(w,word='llo')]
  if case=='speaker drift':a['speaker']='b'
  if case=='legacy':a['text']='world';b['text']='hello';w.pop('word');b['words'][0].pop('word')
  if case=="none":output["segments"]=[]
  if case=="blank":segs[0]['words'][0]['word']=''
  if case=="word disagreement":segs[0]['words'][0]['word']='incorrect'
  if case=="segment disagreement":segs[0]['text']='incorrect'
  if case=="zero duration":segs[0]['words'][0]['end']=times[0]
  if case=="reversed segments":
   segs.insert(0,dict(start=1.9,end=2,speaker='z',words=[]));segs[1].update(start=0,end=1)
  if case=="nonword":segs[0]['words']=[]
  if case=="overlap":segs[0]['words'][0]['end']=1.3
  if case=="nan speaker":segs[0]['speaker']=12
  if case=="timing":output['timings']={'inference_ms':-2,'joint_searches':-1}
  if case=="control no segments":pass
  env={**os.environ,'ASR_BIN':str(cli),'ASR_SPEAKERS':'0','ASR_COMPARE_CONTEXT':'1','ASR_CONTEXT_ADVISORY':'1','RESULT':json.dumps(output),'CONTROL':str(control)}
  env.update(ASR_REPEATS="2" if drift else "1",DRIFT=drift,COUNTER=str(t/drift))
  env.update(extra)
  if base:old.write_text(json.dumps(base))
  p=sp.run(['bun','scripts/corpus.ts',m,t/'clip',*([old] if base else [])],env=env,capture_output=True)
  if p.stdout:
   x=json.loads(p.stdout)
   print(label,p.returncode,x["failures"],x["regressions"],x.get("fullContext",{}).get("controlFailures"),x.get("fullContext",{}).get("controlRegressions"),str(x.get("items",[{}])[0].get("turns")) if case else "", flush=True)
   if label=='valid':print('schema',list(x),list(x['items'][0]))
   return x
  print(label,p.returncode,p.stderr.decode().split(' at /')[0][-140:].strip().replace(str(Path.cwd()),'ROOT').replace('\n',' '))
 ref=run('valid')
 run('reordered recovery',drift='reorder')
 run('grouped',case='grouped')
 run('display overrun',case='display overrun')
 def modify(name,fields,which='item'):
  b=copy.deepcopy(ref);item=b['items'][0]
  dest={'item':[item],'turn':[item['turns'],b['referenceTurns']],'root':[b],'lang':[b['languages']['en']],'ctx':[b['fullContext']],'end':[b['turnEnds']]}[which]
  for y in dest:
   for k,v in fields.items():
    if v==None:y.pop(k,None)
    else:y[k]=v
  run(name,base=b)


 run('unchanged',base=ref)
 for case in ['merged','partial','zero','nul','negative','tokens','bad confidence','bad language','bad timings','searches','duration','double','speaker drift','legacy']:
  run(case,case=case,extra={'ASR_ALLOW_UNLABELED_WORDS':'1'} if case=='legacy' else {})
 for k,v in [('segmentsWithWords',55),('missingWordLabels',1),('boundaryWords',23),('overlaps',1),('row',-2),('row',0.5),('annotationHash',['a'*64]),('controlHash',['a'*64]),('expandedPasses',50),('failed',0),('wallMs',[0]),('recovery',{'joint_searches':-3})]:
  modify(str((k,v)),{k:v})
 for k,v in [('p95Ms',100000000),('p95Ms',0),('binaryHash','1'*64),('runner',{}),('failures',{}),('budget',None)]:
  modify(str((k,v)),{k:v},'root')
 for case in ['negative','duration','merged','double','searches','zero']:run('against '+case,case=case,base=ref)
