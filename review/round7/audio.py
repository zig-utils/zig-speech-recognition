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
 def noise(payload,k):
  r=random.Random(8)
  return array.array('h',[max(-32768,min(32767,x+r.randint(-k,k))) for x in array.array('h',payload)]).tobytes()
 for k in [0,6,12,24,80]:
  for key in ['q8','live']:
   test('noise'+str(k),noise(a+b,k),key)
 for x,name in [(c,'stop'),(d,'no'),(e,'yes')]:
  test(name,x,'q8')
  for key in ['q8','live']:test('tail-'+name,a+x,key)
 for name,x in [('short-aba',e+silence(300)+d+silence(300)+e),('abca',a+b+c+a),('a-short-a',a+silence(300)+d+silence(300)+a),('aa-different-gain',a+scale(a,.12)+a)]:
  for flags in [['--diarize'],['--speakers','2']]:test(name,x,'q8',flags)
 for name,x in [('dual',array.array('h',[int(2300*(math.sin(.4*i)+math.sin(.52*i))) for i in range(48000)]).tobytes()),('clicks', (array.array('h',[10000,-10000]).tobytes()+silence(200))*16),('fan',noise(silence(3000),900))]:
  for key in ['moon','q8','live']:test(name,x,key)
 for phrase in ['Wait, wait, wait, wait. I said go.','Now, now, now, now. Turn left.','Before we begin, could you turn the air conditioner off? Thank you.']:
  for voice in ['Daniel','Karen']:test(voice+' '+phrase,voices.say(6,voice,phrase),'q8')
