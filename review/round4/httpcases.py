from measure import *
import socket,http.client,selectors
p=sp.Popen([cli,'serve','-m',model,'--port','0','-t','1'],stderr=sp.PIPE,stdout=sp.DEVNULL)
try:
 for j in range(20):
  x=p.stderr.readline()
  if not x:raise RuntimeError(p.poll())
  hit=re.search(rb'127\.0\.0\.1:(\d+)',x)
  if hit:break
 port=int(hit[1])
 def send(name,b,ct,qs='',half=False,more=0,close=False):
  with socket.create_connection(('127.0.0.1',port),timeout=10) as s:
   header=f'POST /v1/audio/transcriptions?{qs} HTTP/1.1\r\nHost: localhost\r\nContent-Type: {ct}\r\nContent-Length: {len(b)+more}\r\nConnection: close\r\n\r\n'
   t=time.monotonic()
   s.sendall(header.encode()+b)
   if half:s.shutdown(socket.SHUT_WR)
   try:
    r=http.client.HTTPResponse(s);r.begin()
    body=r.read()
    if r.getheader('content-type','').startswith('text/event'):
     events=[json.loads(line[5:]) for line in body.splitlines() if line.startswith(b'data:')]
     msg=[list(ev.keys())[:6] for ev in events]
    else:
     try:
      v=json.loads(body);msg=(v.get('duration'),v.get('text'),v.get('error'),v.get('timings',{}).get('queue_ms'))
     except:msg=body[:90]
    print(name,r.status,round(time.monotonic()-t,3),msg,flush=True)
   except Exception as e:print(name,repr(e),flush=True)
 def form(**opts):
  v=b''
  for k,x in [('file',wav(ref)),*opts.items()]:
   v+=b'--abc\r\nContent-Disposition: form-data; name="'+k.encode()+b'"'+(b'; filename="ref.wav"\r\nContent-Type: audio/wav' if k=='file' else b'')+b'\r\n\r\n'+(x if type(x)==bytes else x.encode())+b'\r\n'
  return v+b'--abc--\r\n'
 pcm='audio/pcm';multi='multipart/form-data; boundary=abc';q='response_format=verbose_json'
 send('pcm',ref,pcm,q)
 send('halfClose',ref,pcm,q,True)
 send('halfSSE',ref,pcm,'stream=true',True)
 big=array.array('h',ref);big.byteswap()
 send('l16',big.tobytes(),'audio/L16; rate=16000; channels=1',q)
 send('headerRate',ref,'audio/pcm; rate=8000; channels=1',q)
 send('queryRate',ref,pcm,q+'&rate=8000')
 send('unknownTrack',Path('review/fix3/tracks.m4a').read_bytes(),'audio/mp4',q+'&track_id=829')
 send('streamCompact',ref,pcm,'stream=true&delta_only=true&diarize=true&word_timestamps=true')
 send('bodyShorterThanContentLength',wav(ref),'audio/wav',q,more=512)
 send('mpRedactInvalidQuery',form(),multi,'redact=invalid')
 send('mpRedactInvalidField',form(redact='invalid'),multi)
 send('mpQuery',form(),multi,'stream=true&delta_only=true')
 send('mpRawSearch',ref,pcm,q+'&beam_size=0&temperature=typo')
 send('mpTrack',form(language='en',track_id='2'),multi)
 send('invalidFmt',ref,pcm,'response_format=bad')
 send('truncated',ref[:-1],pcm,'stream=true')
 send('empty',b'',pcm,'stream=true')
 send('pcmNoSpeech',silence(2000),pcm,q)
 for i in range(3):
  c=socket.create_connection(('127.0.0.1',port),timeout=3)
  c.sendall(b'POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\nContent-Type: audio/pcm\r\nContent-Length: 160000\r\n\r\n'+ref[:1024])
  globals()['sock'+str(i)]=c
 time.sleep(.2)
 import threading
 t=threading.Timer(2,lambda:[globals()['sock'+str(i)].close() for i in range(3)]);t.start()
 send('shortBehindUploads',ref,pcm,q)
 t.join()
finally:
 p.terminate();p.wait(timeout=10)

