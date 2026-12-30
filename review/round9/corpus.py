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
   print(label,p.returncode,x["failures"],x["regressions"],x.get("fullContext",{}).get("controlFailures"),x.get("fullContext",{}).get("controlRegressions"),x["config"] if extra else "", flush=True)
   if label=='valid':print('schema',list(x),list(x['items'][0]))
   return x
  print(label,p.returncode,p.stderr.decode().split(' at /')[0][-140:].strip().replace(str(Path.cwd()),'ROOT').replace('\n',' '))
 ref=run('valid')
 def modify(name,fields,which='item'):
  b=copy.deepcopy(ref);item=b['items'][0]
  dest={'item':[item],'turn':[item['turns'],b['referenceTurns']],'root':[b],'lang':[b['languages']['en']],'ctx':[b['fullContext']],'end':[b['turnEnds']]}[which]
  for y in dest:
   for k,v in fields.items():
    if v==None:y.pop(k,None)
    else:y[k]=v
  run(name,base=b)

 for case in ['none','blank','word disagreement','segment disagreement','zero duration','reversed segments','nonword','overlap','nan speaker','timing']:run(case,case=case)
 for drift in ['segtext','segscore','lang','tokens','joint']:run('drift '+drift,drift=drift)
 for case,fields in [('duplicates',dict(duplicates=1)),('overlaps',dict(overlaps=1)),('both counts',dict(overlaps=1,duplicates=1)),('expansion',dict(expandedPasses=100)),('new hash',dict(annotationHash='0'*64)),('control change',dict(controlHash='0'*64)),('null count',dict(timedWords=None)),('bad covered',dict(coveredLabels=1)),('too few labelled',dict(labelledWords=1)),('boundary extras',dict(boundaryWords=10)),('bad empty',dict(failed=0)),('bad id',dict(id=12)),('bad wall',dict(wallMs=[0]))]:
  modify(case,fields)
 for case,field in [('runner partial',dict(runner={})),('runner garbage',dict(runner={'cpu':'cpu'})),('invalid baseline mode',dict(mode='compare')),('change binary',dict(binaryHash='1'*64)),('hash type',dict(binaryHash=['a'*64])),('wrong overall p95',dict(p95Ms=-5)),('previous new failures',dict(failures=[{}])),('false improvement',dict(improved=[999])),('missing context',dict(fullContext=None)),('wrong budget',dict(budget=-1)),('malformed summary',dict(referenceTurns=None))]:modify(case,field,'root')
 for case,extra in [('fractional repeats',{'ASR_REPEATS':'1.5'}),('speakers blank',{'ASR_SPEAKERS':''}),('typo compare',{'ASR_COMPARE_CONTEXT':'true'}),('typo contextual',{'ASR_CONTEXTUAL':'true'}),('bad advisory',{'ASR_CONTEXT_ADVISORY':'on'})]:run(case,extra=extra)
 run('trim labels',[.1,.2,1.2],['a','a ','b'])
 run('duplicate with same label',[.1,.1,1.2],['a','a','b'])
 run('extra overlapping with baseline',[.9,1],base=ref,case='overlap')
 run('control duration',control=1.8)
 run('missing primary timing against baseline',base=ref,case='none')
