from pathlib import Path
import random, subprocess as sp, struct, threading, json,sys
directory=Path('review/pipe')
model=Path.home()/'.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin'
random.seed(709)
frame=bytearray()
for i in range(96000):
 a,b,c,d=[random.randint(-32767,32767) for _ in range(4)]
 frame.extend(struct.pack('<8h',a,-a,b,-b,c,-c,d,-d))
for seconds in (12,192):
 e=sp.Popen(['ffmpeg','-nostdin','-loglevel','error','-f','s16le','-ar','96000','-ac','8','-i','pipe:0','-c:a','flac','-compression_level','0','-f','flac','pipe:1'],stdin=sp.PIPE,stdout=sp.PIPE)
 def feed():
  for i in range(seconds): e.stdin.write(frame)
  e.stdin.close()
 t=threading.Thread(target=feed,daemon=True)
 t.start()
 with (directory/f'{seconds}.rss').open('wb') as metrics:
  r=sp.Popen(['/usr/bin/time','-l','zig-out/bin/asr','transcribe','-m',str(model),'-t','2','-l','en','-f','verbose_json','-'],stdin=sp.PIPE,stdout=sp.PIPE,stderr=metrics)
  n=0
  try:
   while data:=e.stdout.read(32761):
    r.stdin.write(data)
    n+=len(data)
   print('encoded',seconds,n,flush=True)
   r.stdin.close()
   out=r.stdout.read()
   assert r.wait()==0
   t.join()
   assert e.wait()==0
   result=json.loads(out)
   assert result['duration']==seconds and result['text']==''
   if seconds==192:assert n>256*1024**2
   print('full duration verified',result['duration'], (directory/f'{seconds}.rss').read_text().splitlines()[:2],flush=True)
  finally:
   if r.poll() is None:r.kill()
   if e.poll() is None:e.kill()
