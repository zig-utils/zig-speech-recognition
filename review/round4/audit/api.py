from pathlib import Path
import sys,subprocess as sp,re,json,http.client,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from measure import ref,wav,silence,cli,moon,model,d
with tempfile.TemporaryDirectory() as tmp:
 path=Path(tmp)/'asr "copy".bin'
 path.symlink_to(model)
 for sub in ['info','verify']:
  r=sp.run([cli,'models',sub,path,'--json'],capture_output=True)
  try:json.loads(r.stdout);valid=True
  except ValueError:valid=False
  print(sub,'exit',r.returncode,'valid',valid,r.stdout[:190],r.stderr[:80])
 for sub in ['info','verify']:
  r=sp.run([cli,'models',sub,moon,'--json'],capture_output=True)
  print('Moonshine',sub,r.returncode,r.stdout[:90],r.stderr[:160])
p=sp.Popen([cli,'serve','-m',model,'--port','0','-t','1'],stderr=sp.PIPE,stdout=sp.DEVNULL)
try:
 for j in range(20):
  x=p.stderr.readline()
  if not x:raise RuntimeError(p.poll())
  hit=re.search(rb'127\.0\.0\.1:(\d+)',x)
  if hit:break
 port=int(hit[1])
 def send(label,opts=None,qs='',route='/v1/audio/transcriptions',data=wav(ref),ct='audio/wav'):
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=15)
  if opts is not None:
   ct='multipart/form-data; boundary=abc'
   data=b'--abc\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\nContent-Type: audio/wav\r\n\r\n'+data+b'\r\n'
   for k,v in opts:
    data+=f'--abc\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
   data+=b'--abc--\r\n'
  get=route.startswith('/v1/models')
  c.request('GET' if get else 'POST',route+'?'+qs,None if get else data,{'Content-Type':ct})
  r=c.getresponse();b=r.read();print(label,r.status,r.getheader('content-type'),r.getheader('x-request-id'),b[:340],flush=True);c.close()
 send('unknownID',route='/v1/models/no-such-model')
 send('unknownChoice',[('model','no-such-model')])
 send('detectRaw',route='/v1/audio/detect')
 send('detectMulti',[],route='/v1/audio/detect')
 send('rawFmt',qs='response_format=srt&max_words_per_cue=3')
 send('formFmt',[('response_format','srt'),('max_words_per_cue',3)])
 send('formGran',[('response_format','srt'),('max_words_per_cue',3),('timestamp_granularities[]','word')])
 send('asText',ct='text/plain')
 send('deltaOnly',qs='delta_only=true')
 send('live',qs='stream=true&response_format=srt')
 send('badLang',[],qs='language=fr')
 send('badLangField',[('language','fr')])
 contact=wav((d/'contact.pcm').read_bytes())
 for label,opts,q in [('control',[('redact','phone')],''),('query',[],'redact=phone'),('duplicate',[('redact','email'),('redact','phone')],''),('two',None,'redact=phone&redact=email'),('csv',None,'redact=phone,email')]:
  send(label,opts,q,data=contact)
finally:
 p.terminate();p.wait(timeout=10)
