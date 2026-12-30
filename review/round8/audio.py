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
 for gap in [0,100,175,250,350,500,800,1200]:
  clip=e+silence(gap)+d+silence(gap)+e
  for flags in [[],['--diarize'],['--speakers','1']]:test('yes-no-yes-'+str(gap),clip,'q8',flags)
  test('yes-no-yes-'+str(gap),clip,'live')
 for name,clip in [('front-stop',c+a),('middle-stop',a+c+b),('long-tail',a+b+c),('double-stop',a+c+c),('change',e+silence(500)+d+silence(500)+c),('gain',a+silence(500)+scale(a,.06))]:
  for kind in ['q8','live','moon']:test(name,clip,kind)
 for n in [2,3,4,5,6]:
  for voice in ['Samantha','Karen','Daniel']:
   phrase=', '.join(['Wait']*n)+'. I said go.'
   test(voice+' wait '+str(n),voices.say(7,voice,phrase),'q8')
 for v in ['Daniel','Samantha']:
  for phrase in ['Red, blue, green, white. Turn left.', 'One, two, three, four. Turn right.', 'Now, now, now, now. Turn left. Turn left.']:
   test(v+' '+phrase,voices.say(8,v,phrase),'q8')
 for factor in [0.01,0.02,0.05,0.1,1]:
  for key in ['moon','q8','live']:test('quiet-'+str(factor),scale(a,factor),key)
