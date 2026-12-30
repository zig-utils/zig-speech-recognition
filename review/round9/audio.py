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
 def synth(v,t):return voices.say(9,v,t)
 def group(name,clip,modes=('q8','live','moon','speakers')):
  for k in modes:test(name,clip,'q8' if k=='speakers' else k,['--diarize'] if k=='speakers' else [])
 for name,clip in [
  ('No Yes No',d+silence(250)+e+silence(250)+d),
  ('Stop No Stop',c+silence(600)+d+silence(600)+c),
  ('three voices',e+d+c+e+d+c),
  ('two conversations',(e+silence(300)+d+silence(300)+e+silence(400))*2),
  ('stop twice then train',c+c+a),('two trains',a+silence(250)+a),
  ('quiet objection',e+silence(300)+scale(d,.08)+silence(300)+e),
  ('loud objection',scale(e,.1)+silence(300)+d+silence(300)+scale(e,.1)),
  ('turns',a+d+e+b),('paired commands',c+silence(800)+d+silence(800)+b),
  ('interrupt',b+silence(200)+scale(c,.15)+silence(300)+a),
  ('count and repeat',synth('Samantha','One, two, three, four. Turn right. Turn right.')),
 ]:group(name,clip)
 for voice in ['Daniel','Karen','Samantha']:
  for phrase in ['Noah.', 'Go.', 'Wait.', 'Help.', 'Right.', 'Left.', 'Cancel.', 'Pause.', 'Resume.']:
   x=synth(voice,phrase)
   for k,clip in [('alone',x),('trailing',a+x),('leading',x+a)]:test(voice+' '+phrase+' '+k,clip,'q8')
 for word in ['Stop','Go','No','Yes','Right','Left','Red','Five','Don’t']:
  for voice in ['Daniel','Samantha','Karen']:
   phrase=', '.join([word]*4)+'. Please listen.'
   test(voice+' '+phrase,synth(voice,phrase),'q8')
 for gap in [75,300,800]:
  for repetitions in [3,6,9]:
   clip=(e+silence(gap)+d+silence(gap))*repetitions
   group('Yes No x'+str(repetitions)+' gap '+str(gap),clip)
