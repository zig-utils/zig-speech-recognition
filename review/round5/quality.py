import sys
sys.path.insert(0,'review/round4')
from measure import *
import voices
here=Path(__file__).parent
voices.d=here
q5=model.with_name("ggml-tiny.en-q5_1.bin")
def probe(label,pcm,expected,mode='q8',flags=[]):
 m={'moon':moon,'q5':q5}.get(mode,model)
 live=mode=='live'
 try:
  z,ms=run('stream' if live else 'transcribe',m,pcm if live else wav(pcm),flags)
  text=''.join(row['confirmed'] for row in z) if live else z['text']
  r=dict(case=label,mode=mode,flags=flags,seconds=round(len(pcm)/32000,3),edits=edit(words(text),expected),n=len(expected),ms=ms,text=text,data=z)
 except Exception as e:r=dict(case=label,mode=mode,flags=flags,error=str(e))
 print(json.dumps(r),flush=True)
for factor in [1,.05,.01,.003,.001]:
 for mode in ['q8','live','moon']:probe('gain'+str(factor),scale(ref,factor),gold,mode)
for gap in [0,80,500,1300]:
 b=ref+silence(gap)+scale(ref,.01)+silence(gap)+ref
 for mode in ['q8','live','moon']:probe('sandwich'+str(gap),b,gold*3,mode)
for n in [3,5,7]:
 for mode in ['q8','live','moon']:probe('repeat'+str(n),ref*n,gold*n,mode)
for name,pcm in [('hum',array.array('h',[int(250*math.sin(i*.0432)) for i in range(16000*5)]).tobytes()),('dc',b'\x00\x04'*80000),('hiss',random.Random(123).randbytes(160000))]:
 for mode in ['q8','live','moon']:probe(name,pcm,[],mode)
for name,txt in enumerate(['Please collect the six red folders and hand them to Lisa at the reception desk.', 'She knows which project is due before the end of next week.', 'The rainy season always starts a little earlier in the north.', 'Ready, set, go. Stop. Go. Wait. Stop. Go.', 'First, check the mirror. Next, turn left. Then wait for the light.', 'We need two more weeks to complete the repairs.','Was it blue? Was it blue? Was it blue?', 'The rehearsal begins in twenty minutes. Please take your seats.']):
 for v in ['Samantha','Daniel','Karen']:
  b=voices.say(name,v,txt)
  for mode in ['q8','q5','live','moon','full']:
   probe(v+str(name),b,words(txt),mode,['--no-dynamic-ctx'] if mode=='full' else [])
