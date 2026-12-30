import json,subprocess as sp
from pathlib import Path
for task,args in [('transcribe',[]),('translate',[]),('transcribe',['--word-timestamps','--diarize']),('transcribe',['-l','fr','--beam-size','3'])]:
 p=sp.run(['zig-out/bin/asr',task,'-m','review/ms/model.safetensors','-t','1','-f','verbose_json',*args,'review/ms/ref.wav'],capture_output=True,timeout=90)
 print(task,args,p.returncode,p.stderr[:80])
 if p.returncode==0:
  o=json.loads(p.stdout)
  print(o['task'],o['language'],o['language_probability'],o['text'],len(o.get('words',[])),[(len(seg.get('words',[])),seg.get('speaker')) for seg in o['segments']])
