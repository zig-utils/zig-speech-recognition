"""Generate local controls using macOS speech and the Round 4 evaluation helpers."""
import sys,tempfile
sys.path.insert(0,'review/round4')
from measure import *
import voices
def test(name,pcm,kind,flags=[]):
 live=kind=='live'
 args=[cli,'stream' if live else 'transcribe','-m',moon if kind=='moon' else model,'-t','4',*(['--json'] if live else ['-f','verbose_json'] if kind=='moon' else ['-f','verbose_json','--word-timestamps']),*flags,'-']
 p=sp.run(args,input=pcm if live else wav(pcm),capture_output=True,timeout=200)
 row=[name,kind,' '.join(flags),round(len(pcm)/32000,3)]
 if p.returncode:row.extend([p.returncode,p.stderr.decode()[:140]])
 elif live:
  out=[json.loads(t) for t in p.stdout.splitlines()]
  row.extend([''.join(y['confirmed'] for y in out),out[-1]['cursor_ms'],len(out)])
 else:
  x=json.loads(p.stdout)
  row.extend([x['text'],[[s['start'],s['end'],s.get('speaker')] for s in x['segments']]])
 print(json.dumps(row),flush=True)
with tempfile.TemporaryDirectory() as tmp:
 voices.d=Path(tmp)
 a=voices.say(1,'Samantha','The train to Oxford leaves at noon from platform nine.')
 b=voices.say(2,'Daniel','Please bring the green bag, the green bag, and the blue one.')
 c=voices.say(3,'Karen','Stop.')
 d=voices.say(4,'Daniel','No.')
 e=voices.say(5,'Samantha','Yes.')
 for key,voice,phrase in [('left','Samantha','Left, left, left, left. Please listen.'),('red','Daniel','Red, red, red, red. Please listen.'),('right','Samantha','Right, right, right, right. Please listen.'),('dont','Samantha',"Don't, don't, don't, don't. Please listen."),('cancel','Daniel','Cancel.'),('help','Daniel','Help.'),('pause','Karen','Pause.'),('name','Daniel','Noah.'),('resume','Karen','Resume.'),('stop stop',None,None)]:
  x=voices.say(6,voice,phrase) if phrase else c+c+a
  for flags in [[],['--beam-size','1'],['--beam-size','3'],['--no-dynamic-ctx'],['--without-timestamps'],['--no-vad']]:
   test(key,x,'q8',flags)
  test(key,x,'live')
  test(key,x,'moon')
 for g in [1,.5,.2,.1,.05,.02,.01]:
  x=scale(e,g)+silence(300)+d+silence(300)+scale(e,g)
  for flags in [['--diarize'],['--speakers','2'],['--diarize','--normalize']]:test('gain '+str(g),x,'q8',flags)
 for gap in [0,100,250,500,1000]:
  for step in [500,1000,1700,3000]:
   test('opening gap '+str(gap),c+silence(gap)+c+silence(gap)+a,'live',['--step-ms',str(step)])
