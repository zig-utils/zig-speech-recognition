"""Create ephemeral 16 kHz PCM clips using the same voices as Round 10."""
from pathlib import Path
import sys
sys.path.insert(0,'review/round10')
from speech import voices, wav
d=voices.d=Path('zig-out/r11/audio')
d.mkdir(exist_ok=True,parents=True)
for v in ['Samantha','Karen','Daniel']:
 for name,t in [('count'+str(n),', '.join('One two three four five six'.split()[:n])+'.') for n in [4,5,6]] + [('wait'+str(n),', '.join(['Wait']*n)+'. I said go.') for n in [4,5,6]] + [('request','Turn right. Turn right.'),('yes','Yes.'),('go','Go.'),('no','No.'),('stop','Stop.'),('dont',"Don't, don't, don't, don't. Please listen."),('do','Do, do, do, do. Please listen.'),('short',"Don't, don't. Please don't."),('enum','One, two, three. One, two, three.'),('resume','Resume.'),('ride','Ride.'),('right','Right.'),('museum','Museum.'),('stopcar','Stop. Stop. Stop the car.')]:
  p=d/(v[0]+name+'.pcm')
  if not p.exists():p.write_bytes(voices.say(1,v,t))
