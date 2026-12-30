from pathlib import Path
import sys, tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from voices import *
from collections import defaultdict
summaries=defaultdict(list)
with tempfile.TemporaryDirectory() as tmp:
 import voices
 voices.d=Path(tmp)
 for v in ['Samantha','Daniel','Karen']:
  for i,txt in enumerate(sentences):
   b=say(i,v,txt)
   for label,options in [('dynamic',[]),('full',['--no-dynamic-ctx'])]:
    z,ms=run('transcribe',model,wav(b),options)
    e=edit(words(txt),words(z['text']))
    summaries[label].append((e,ms,len(words(txt)),z['timings']['encode_ms']))
    print(label,v,i,e,ms,z['text'],flush=True)
for label,arr in summaries.items():
 e,t,n,enc=zip(*arr)
 print(label,len(arr),'errors',sum(e),'words',sum(n),'pct',round(100*sum(e)/sum(n),2),'median command ms',statistics.median(t),'median encode ms',statistics.median(enc))
