import sys,http.client,urllib.parse
sys.path.insert(0,'review/round4')
from measure import *
from pathlib import Path
contact=Path('review/round4/contact.pcm').read_bytes()
p=sp.Popen([cli,'serve','-m',model,'--port','0','--model-name','Lab Voice','-t','1'],stderr=sp.PIPE,stdout=sp.DEVNULL)
try:
 for line in p.stderr:
  hit=re.search(rb'127\.0\.0\.1:(\d+)',line)
  if hit:port=int(hit[1]);break
 def send(label,qs='',data=wav(ref),ct='audio/wav',route='transcriptions',fields=None):
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=20)
  if fields is not None:
   ct='multipart/form-data; boundary=abc'
   raw=b''
   for k,v in fields:
    f='; filename="sample.wav"\r\nContent-Type: audio/wav' if k=='file' else ''
    raw+=f'--abc\r\nContent-Disposition: form-data; name="{k}"{f}\r\n\r\n'.encode()+v+b'\r\n'
   data=raw+b'--abc--\r\n'
  c.request('GET' if route.startswith('/') else 'POST',(route if route.startswith('/') else '/v1/audio/'+route)+('?' if qs else '')+qs,data if not route.startswith('/') else None,{'Content-Type':ct})
  resp=c.getresponse()
  raw=resp.read().decode(errors='replace')
  print(label,resp.status,resp.getheader('Content-Type'),resp.getheader('X-Request-Id'),repr(raw[:180]),'wordcount',raw.count('"word"'),'speaker',raw.count('speaker'),'cues',raw.count('-->'),flush=True)
  c.close()
 import struct,tempfile
 with tempfile.TemporaryDirectory() as tmp:
  for codec in ['pcm_mulaw','pcm_alaw','pcm_s16le','adpcm_ms']:
   path=Path(tmp)/'sample.wav'
   sp.run(['ffmpeg','-loglevel','error','-y','-i','review/ms/ref.wav','-ar','8000','-ac','1','-c:a',codec,path],check=True)
   send(codec,data=path.read_bytes())
 def chunk(kind,data):return kind+struct.pack('<I',len(data))+data
 container=chunk(b'RIFF',b'WAVE'+wav(ref)[12:36]+chunk(b'LIST',b'wavl'+chunk(b'data',ref)))
 send('wavl',data=container)
 send('wavl detect',data=container,route='detect')
 send('valid',data=wav(ref))
finally:
 p.terminate()
 p.wait(timeout=10)
