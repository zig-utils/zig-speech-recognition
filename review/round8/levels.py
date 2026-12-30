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
def tone(freq,ms,vol):return array.array('h',(int(32767*vol*math.sin(2*math.pi*i*freq/16000)) for i in range(ms*16))).tobytes()
def detect(label,w):
 p=sp.run([cli,'detect','-m',model,'--json','-'],input=wav(w),capture_output=True,timeout=90)
 if p.returncode:print([label,p.stderr.decode()[:100]])
 else:
  x=json.loads(p.stdout)
  print(json.dumps([label,round(len(w)/32),x['reason'],x['scanned_ms'],x['languages'][0]]),flush=True)
for hz in [0,60,440,4000]:
 for level in [.01,.05,.5]:detect(str(hz)+'Hz-'+str(level),tone(hz,1200,level))
for gain in [.005,.01,.02,.05,.1,1]:
 for label,prefix in [('clean',b''),('silence',silence(600)),('hum',tone(60,600,.01))]:
  detect(label+str(gain),prefix+scale(ref,gain))
for g in [.01,.05,.1,1]:
 for label,prefix in [('silent',silence(500)),('click',array.array('h',[30000]).tobytes()+silence(500)[2:]),('beep',tone(440,60,.8)+silence(440))]:
  for kind in ['moon','q8']:test(label+str(g),prefix+scale(ref,g),kind)
