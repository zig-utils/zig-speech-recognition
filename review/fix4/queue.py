import subprocess as sp,socket,re,os,time,urllib.request as ur,json
from pathlib import Path
m=Path.home()/'.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin'
proc=sp.Popen(['zig-out/bin/asr','serve','-m',str(m),'--port','0','--threads','1'],stderr=sp.PIPE)
peers=[]
try:
 for l in proc.stderr:
  if x:=re.search(b'127.0.0.1:(\d+)',l):port=int(x[1])
  if b'/health' in l:break
 base=f'http://127.0.0.1:{port}'
 def metrics():
  return json.load(ur.urlopen(base+'/metrics',timeout=3))
 for n in range(7):
  s=socket.create_connection(('127.0.0.1',port),timeout=5)
  peers.append(s)
  s.sendall(b'POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\nContent-Type: audio/pcm\r\nContent-Length: 999999\r\n\r\n'+bytes(20))
  time.sleep(.04)
 status=peers[-1].recv(1024).splitlines()[0]
 print(status,metrics(),flush=True)
 assert b'503' in status and metrics()['rejected_total']>=1
 body=b'--asr\r\nContent-Disposition: form-data; name="file"; filename="ref.wav"\r\nContent-Type: audio/wav\r\n\r\n'+Path('review/ms/ref.wav').read_bytes()+b'\r\n--asr--\r\n'
 r=ur.Request(base+'/v1/audio/transcriptions',data=body,headers={'Content-Type':'multipart/form-data; boundary=asr'})
 print(json.load(ur.urlopen(r,timeout=5)),flush=True)
finally:
 for s in peers:s.close()
 proc.terminate()
 proc.wait(timeout=2)
