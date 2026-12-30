import sys,tempfile
sys.path.insert(0,'review/round4')
from measure import *
import voices
for pad in [0,3000,4500,5000,7000]:
 b=silence(pad)+ref+silence(2500)
 z,ms=run('transcribe',moon,wav(b))
 print('moon',pad,edit(gold,words(z['text'])),[(seg['start'],seg['end'],seg['text'])for seg in z['segments']],flush=True)
with tempfile.TemporaryDirectory() as tmp:
 voices.d=Path(tmp)
 b=voices.say(1,'Daniel',' '.join(gold))
 for name,clip in [('single',ref),('single2',b),('two',ref+silence(500)+b),('rapid',ref[:64000]+b[:64000]+ref[64000:]+b[64000:])]:
  z,ms=run('transcribe',model,wav(clip),['--diarize','--word-timestamps'])
  print(name,z['duration'],[(seg.get('speaker'),seg['text']) for seg in z['segments']],flush=True)
