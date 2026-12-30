import wave,io,subprocess as sp,array, json, re
from pathlib import Path
ref=array.array('h',Path('review/ms/ref.pcm').read_bytes())
for gain,duration in [(1,11.4),(.01,11.4),(.01,5),(.0,21.4),(1,30.1)]:
 out=io.BytesIO()
 pcm=array.array('h',(round(x*gain) for x in ref)).tobytes()
 with wave.open(out,'wb') as f:
  f.setparams((1,2,16000,0,'NONE','NONE'))
  f.writeframes(pcm+bytes(round(duration*32000)-len(pcm)))
 data=sp.check_output(['zig-out/bin/asr','transcribe','-m','review/ms/model.safetensors','-t','4','-f','verbose_json','-'],input=out.getvalue(),timeout=90)
 result=json.loads(data)
 print(gain,duration,result['duration'],len(result['segments']),result['text'],flush=True)
 assert result['duration']==duration
 assert len(result['segments'])==(1 if gain else 0)
