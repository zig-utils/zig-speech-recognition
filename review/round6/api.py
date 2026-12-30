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
 for q in ['format=tsv_speakers','format=tsv_speakers&diarize=true','format=srt&word_timestamps=1','format=srt&max_words_per_cue=2&without_timestamps=1','format=verbose_json&without_timestamps=1&diarize=1','format=csv&word_timestamps=true','format=txt&word_timestamps=true','format=ass&word_timestamps=true','format=txt&diarize=1','format=md&word_timestamps=1','language=EN&language=en','language=en-US','language=english&language=en','temperature=0&temperature=0.0','response_format=text&format=txt','stream=0&delta_only=1','stream=1&format=verbose_json','stream=1&format=txt','stream=1&format=srt','stream=1&diarize=1&delta_only=1','stream=1&redact=phone&delta_only=1','stream=1&without_timestamps=1','format=json&without_timestamps=1','format=json&timestamp_granularities[]=segment','format=json&timestamp_granularities[]=word','timestamp_granularities[]=word&timestamp_granularities[]=segment&format=verbose_json','redact=phone,email&redact=email,phone','redact=email&redact=email','model=Lab+Voice&format=json']:
  send(q,q,wav(contact) if 'redact' in q else wav(ref))
 for k,v in [('language','en'),('format','text'),('temperature','0.00'),('redact','email'),('model','Lab Voice')]:
  send('multipart '+k,k+'='+{'language':'EN','format':'txt','temperature':'0','redact':'phone','model':'Lab+Voice'}[k],fields=[(k,v.encode()),('file',wav(ref))])
 send('detect',route='detect')
 send('translate',route='translations')
 send('metrics',route='/metrics')
finally:
 p.terminate()
 p.wait(timeout=10)
