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
 send('models',route='/v1/models')
 send('lookup',route='/v1/models/Lab%20Voice')
 for q in ['model=Lab%20Voice','model=Lab+Voice','response_format=json&word_timestamps=true&diarize=true','timestamp_granularities%5B%5D=word&format=verbose_json','timestamp_granularities=word&format=verbose_json','max_words_per_cue=2&format=srt','max_words_per_cue=2&format=srt&word_timestamps=true','max_line_width=0&format=vtt','no_vad=true&vad_filter=true','no_vad=1&no_vad=true','language=auto','prompt=abc&prompt=abc','format=txt&diarize=true','word_timestamps=true&without_timestamps=true&format=verbose_json','format=jsonl&speakers=1','foo=bar','no_speech_threshold=banana','redact=email%2Cphone','redact[]=email&redact[]=phone','redact=email+%2C+phone','redact%5B%5D=email','redact=phone&redact=email']:
  send(q,q,wav(contact) if 'redact' in q else wav(ref))
 for q in ['response_format=srt','language=nonsense','temperature=no','word_timestamps=true','track_id=1','redact=blah']:
  send('detect '+q,q,route='detect')
 for f in ['word_timestamps=1&diarize=1','format=verbose_json&word_timestamps=true','format=verbose_json&delta_only=1']:
  send('sse '+f,'stream=1&'+f)
 send('mp two files',fields=[('file',wav(silence(1500))),('file',wav(ref))])
 send('mp raw bytes',fields=[('file',ref),('sample_rate',b'16000')])
 send('mismatch',ct='audio/mpeg')
 send('pcm track','track_id=1',ref,ct='audio/pcm')
 send('two-ch','format=verbose_json',sp.check_output(['ffmpeg','-v','error','-i','review/ms/ref.wav','-ar','48000','-ac','2','-f','s16be','-']),ct='audio/l16;rate=48000;channels=2')
 send('raw too short','stream=1',ref+b'0','audio/pcm')
 send('zero-pcm','',b'','audio/pcm')
 send('blank-detect','',b'','audio/pcm',route='detect')
 send('stats',route='/metrics')
finally:p.terminate();p.wait()
