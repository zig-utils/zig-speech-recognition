"""Round 10 local file, PCM and live measurements. Temp audio only."""
import sys,tempfile
sys.path.insert(0,'review/round4')
from measure import *
import voices
def test(label,b,mode='q8',*flags):
 live=mode=='live'
 args=[cli,'stream' if live else 'transcribe','-m',moon if mode=='moon' else model,'-t','4',*(['--json'] if live else ['-f','verbose_json'] if mode=='moon' else ['-f','verbose_json','--word-timestamps']),*flags,'-']
 t=time.monotonic()
 p=sp.run(args,input=b if live else wav(b),capture_output=True,timeout=240)
 r=[label,mode,' '.join(flags),round(len(b)/32),round((time.monotonic()-t)*1000)]
 if p.returncode:r.extend([p.returncode,p.stderr.decode()[:160]])
 elif live:
  o=[json.loads(t) for t in p.stdout.splitlines()]
  r.extend([''.join(y['confirmed'] for y in o),[[e['span_start_ms'],e['cursor_ms'],e['reason'],e['confirmed']] for e in o if e['confirmed']],o[-1]['first_confirmation_ms'],o[-1]['cursor_ms']])
 else:
  x=json.loads(p.stdout)
  r.extend([x['text'],[[s['start'],s['end'],s.get('speaker')] for s in x['segments']],x.get('speaker_stats'),[x['timings'].get(k) for k in ('expanded_passes','joint_searches','joint_beam_size','expanded_beam_size','low_confidence_windows')] if x.get('timings') else None,[[w['word'],w['start'],w['end']] for s in x['segments'] for w in s.get('words',[])]])
 print(json.dumps(r,ensure_ascii=False),flush=True)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as tmp:
  voices.d=Path(tmp)
  S='Samantha';K='Karen';D='Daniel'
  def say(v,t):return voices.say(1,v,t)
  y,n,c,a,g,r=[say(v,t) for v,t in [(S,'Yes.'),(D,'No.'),(K,'Stop.'),(S,'The train to Oxford leaves at noon from platform nine.'),(S,'Go.'),(D,'Turn right. Turn right.')]]
  for text in ["Don't, don't, don't, don't. Please listen.","Don’t, don’t, don’t, don’t. Please listen.","Don't, don't. Please don't.","No, no, yes, yes. Please listen.","Left, right, left, right. Turn left.","Wait, wait, wait, wait. Wait for me.","Stop. Stop. Stop the car.","One, two, three. One, two, three.","Turn left. Turn left. Turn right. Turn right."]:
   x=say(S,text)
   for m in ['q8','live','moon']:test(text,x,m)
  for name,x in [('ynyn',y+n+y+n),('nnyy',n+n+y+y),('ynny',y+n+n+y),('stop go stop',c+g+c),('no after train',a+n+n),('no then train',n+n+a),('train x2',a+a),('mixed',y+c+n+g+c+y)]:
   test(name,x,'q8','--diarize')
   for step in [500,1700,3000]:test(name,x,'live','--step-ms',str(step))
  for voice in [S,D,K]:
   for s in ['One, two, three, four.', 'One, two, three, four, five.', 'One, two, three, four, five, six.']:
    lead=say(voice,s)
    for speaker in [S,D,K]:
     test(voice+' '+s+' '+speaker,lead+say(speaker,'Turn right. Turn right.'),'q8','--diarize')
  for name,x in [('Stop',c),('No',n),('Yes',y),('Resume',say(K,'Resume.')),('Fire',say(D,'Fire.')),('Cancel',say(D,'Cancel.')),('Help',say(D,'Help.'))]:
   for pad in [0,200,700,1200]:test(name+' pad '+str(pad),silence(pad)+x+silence(pad))
  for delay in [0,150,350,750,1250]:
   x=c+silence(delay)+n+silence(delay)+c
   for m in ['q8','live','moon']:test('Stop No Stop '+str(delay),x,m)
  for cmd in ['Right','Stop','Left','Go','Wait']:
   x=say(D,', '.join([cmd]*4)+'. Please listen.')
   for opts in [[],['--no-vad'],['--no-dynamic-ctx'],['--beam-size','2'],['--without-timestamps']]:test(cmd,x,'q8',*opts)
