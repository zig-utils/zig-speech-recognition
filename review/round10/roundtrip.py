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
 import shutil
 for suffix in ('bin','safetensors','GGUF','weights'):
  dest='alias.'+suffix
  shutil.copyfile(root/'zig-out/r9/synthetic.bin',Path(tmp,dest))
  print(json.dumps([suffix,run('models','info',dest)]),flush=True)
 for ext in ['bin','gguf']:
  path='copy.'+ext
  run('models','quantize',m,path,'--type','q8_0')
  for i in range(3):check(ext+str(i),path)
  run('models','quantize',path,'second.'+ext,'--type','q8_0')
  check('second '+ext,'second.'+ext)
