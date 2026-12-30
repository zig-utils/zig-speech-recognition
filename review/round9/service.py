"""Isolated local application contract checks using the synthetic fixture."""
import os,subprocess as sp,http.client,re,json,math,struct
from pathlib import Path
cli=os.environ['ASR']; m=Path('zig-out/r9/synthetic.bin')
p=sp.Popen([cli,'serve','-m',m,'--port','0','-t','2'],stderr=sp.PIPE,stdout=sp.DEVNULL)
try:
 for line in p.stderr:
  match=re.search(rb'127.0.0.1:(\d+)',line)
  if match:break
 port=int(match[1])
 data=b''.join(struct.pack('<h',int(7500*math.sin(i*.1))) for i in range(6400))
 def post(q='',ct='audio/pcm',endpoint='transcriptions',payload=data):
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=15)
  c.request('POST','/v1/audio/'+endpoint+'?'+q,body=payload,headers={'Content-Type':ct})
  r=c.getresponse()
  body=r.read().decode(); c.close()
  result=[q,ct,endpoint,r.status,r.getheader('X-Annotation-Warning'),r.getheader('Access-Control-Expose-Headers'),r.getheader('Content-Type'),body[:105]]
  if 'event-stream' in str(result[-2]):
   events=[json.loads(s[5:]) for s in body.splitlines() if s.startswith('data:')]
   result.extend([len(events),sorted(events[0]) if events else [],sorted(events[-1]) if events else []])
  print(json.dumps(result),flush=True)
 for ct in ['audio/L16','audio/L16;format=s16be','audio/L16;format=s16le','audio/L16;bit_depth=16','audio/pcm;format=s16be','audio/pcm;format=s16le','audio/L16;rate=16000;channels=1','audio/pcm;channels=0','audio/pcm;rate=16000;','audio/pcm;rate=16_000','audio/pcm;rate=+16000','audio/pcm;rate=08000','audio/pcm;rate=8000;sample_rate=16000','audio/pcm;rate=16000;channels=1;bit_depth=16;format=s16le']:
  post('format=verbose_json',ct)
 for q in ['word_timestamps=false&timestamp_granularities[]=word','word_timestamps=false&max_words_per_cue=2&format=srt','format=html&max_words_per_cue=1&word_timestamps=false','diarize=false&speakers=1','format=json&timestamp_granularities[]=segment','format=tsv_speakers&word_timestamps=true','format=tsv_speakers&speakers=1','format=ass&max_line_width=0','format=txt&max_line_width=42','format=html&max_line_width=18','format=txt&max_words_per_cue=0','format=csv&word_timestamps=true','format=verbose_json&without_timestamps=true&word_timestamps=true','format=srt&without_timestamps=true','delta_only=true&stream=true&timestamp_granularities[]=word','format=json&stream=true&timestamp_granularities[]=segment&delta_only=true','diarize=true&stream=true&format=txt','format=lrc&diarize=true&word_timestamps=true','format=md&word_timestamps=true&diarize=true','model=x&model=y','language=ENGLISH&language=en_US','timestamp_granularities[]=Word','language=%20','redact=phone,','redact=ip,,phone','redact=phone%3Bssn','prompt=%20%20','hotword_boost=0','hotword_boost=100.000001&hotwords=test','temperature=2.000000001','temperature=-1e-60','temperature=1e-60','beam_size=2&best_of=2','patience=1.00000001','patience=2','logprob_threshold=0','no_speech_threshold=0.6','strict_wave=true','track_id=1','format=json&track_id=4294967296','seed=1_000','speakers=1&speaker=1','stream=yes','format=invalid','response_format=verbose_json&model=','timestamp_granularities[]=word&timestamp_granularities[]=word','max_words_per_cue=4097&format=vtt']:
  post(q)
 for q in ['format=json','response_format=json','model=wrong','track_id=1','normalize=1','stream=false','word_timestamps=0','sample_rate=0','redact=phone']:
  post(q,endpoint='detect')
 for q in ['','stream=true','format=verbose_json','stream=true&delta_only=true']:
  for b in [b'',data[:1],data[:3]]:post(q,payload=b)
 for accept in ['text/plain;q=1e-1','text/plain;q=0.12345','text/plain;q=1.00000001','text/plain;q=+1','text/plain;q=.5','text/plain;q="1','text/plain;q=1"','text/plain;version="0.0.4','text/plain;charset=utf-8;charset=utf-8','text/plain;version=0.0.4;q=0,text/plain;q=1','application/json;charset=utf-8;q=0,application/json;q=1','text/plain;version=0.0.4;q=0.1,text/plain;q=1,application/json;q=0.5','text/plain;q=bogus,*/*;q=0.9','text/plain;version=1,*/*;q=0.7','text/plain;version=0.0.4,application/json','text/plain;q=0.5,application/json;q=0.5','text/plain; charset=utf-8;q=0,text/*;q=0.8','text/plain;q=1;extension=x','text/plain;version=0.0.4; charset="utf-8"']:
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=10);c.request('GET','/metrics',headers={'Accept':accept});r=c.getresponse();r.read();c.close()
  print(json.dumps([accept,r.status,r.getheader('Content-Type'),r.getheader('Vary')]))
 for path in ['/metrics?format=prom&format=text','/metrics?format=prom&format=prometheus','/metrics?format=JSON','/metrics?format=','/metrics?FORMAT=prom','/metrics?format=prom&other=x','/health','/v1/models']:
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=10);c.request('GET',path);r=c.getresponse();r.read();c.close()
  print(json.dumps([path,r.status,r.getheader('Content-Type'),r.getheader('Vary'),bool(r.getheader('X-Request-Id'))]))
finally:
 p.terminate();p.wait(timeout=10)
