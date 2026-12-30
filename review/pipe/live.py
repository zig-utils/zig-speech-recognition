from pathlib import Path
import subprocess,selectors,json,os
model=str(Path.home()/'.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin')
for ext in ['mp3','flac']:
 data=Path('review/streaming/stereo.'+ext).read_bytes()
 p=subprocess.Popen(['zig-out/bin/asr','transcribe','-m',model,'--live','-t','2','-l','en','-'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 try:
  cut=len(data)*3//4
  for i in range(0,cut,997):p.stdin.write(data[i:min(i+997,cut)])
  p.stdin.flush()
  sel=selectors.DefaultSelector()
  sel.register(p.stdout,selectors.EVENT_READ)
  assert sel.select(35),'no output until EOF'
  line=p.stdout.readline()
  print(ext,'BEFORE EOF',line,flush=True)
  assert line and p.poll() is None
  out,_=p.communicate(data[cut:],timeout=80)
  print(ext,'AFTER EOF',out,flush=True)
  assert p.returncode==0 and (line+out).count(b'Please call')==3
 finally:
  if p.poll() is None:p.kill()
