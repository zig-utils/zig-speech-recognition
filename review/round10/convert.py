import json, os, subprocess as sp, tempfile, wave
from pathlib import Path
cli=os.environ['ASR']
root=Path.cwd()
m=Path.home()/'.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin'
pcm=Path('review/ms/ref.pcm').read_bytes()
with tempfile.TemporaryDirectory() as tmp:
 def run(*args):
  p=sp.run([cli,*args,'--json'],cwd=tmp,capture_output=True,timeout=180)
  if p.returncode:return [p.returncode,p.stderr.decode()[:180].strip().replace(tmp,'TMP').replace(str(Path.home()),'HOME')]
  try:return json.loads(p.stdout.decode().replace(str(Path.home()),'HOME').replace(tmp,'TMP'))
  except ValueError:return p.stdout.decode()[:120]
 with wave.open(tmp+'/test.wav','wb') as w:
  w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(pcm)
 def check(label,path):
  info=run('models','info',path)
  x=run('transcribe','-m',path,'-f','verbose_json','test.wav')
  print(json.dumps([label,info,[x.get('text'),x.get('duration')] if isinstance(x,dict) else x]),flush=True)
 check('base',m)
 for ext in ('bin','gguf'):
  for k in ('q8_0','f16','bf16','q5_1','q5_0','q4_1','q4_0','f32'):
   path='new.'+ext
   x=run('models','quantize',m,path,'--type',k)
   if Path(tmp,path).exists():check(x,path);Path(tmp,path).unlink()
   else:print(json.dumps(x))
 for args in [('x.bad',),('x.GGUF','--type','q4_0','--type','f16'),('x.bin','--type','unknown'),('.',)]:
  print(json.dumps([args,run('models','quantize',root/'zig-out/r9/synthetic.bin',*args)]))
