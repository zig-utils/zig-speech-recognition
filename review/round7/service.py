"""Isolated local application contract checks using the synthetic fixture."""
import os,subprocess as sp,http.client,re,json,math,struct
from pathlib import Path
cli=os.environ['ASR']; m=Path('zig-out/round7/synthetic.bin')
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
   result.extend([len(events),sorted(events[0]),sorted(events[-1])])
  print(json.dumps(result),flush=True)
 for q in ['','track_id=1','format=txt&timestamp_granularities[]=segment','format=txt&timestamp_granularities[]=word','word_timestamps=false&timestamp_granularities[]=word','diarize=false&speakers=2','hotwords=,','hotword_boost=12','no_vad=true&vad_min_silence_ms=600','stream=true&delta_only=true&word_timestamps=true','stream=true&word_timestamps=true','language=en-US&language=English','language=auto&language=%20auto%20','language=en-test','format=tsv_speakers','format=abc','format=html&max_words_per_cue=1','format=srt&max_words_per_cue=1','format=ass']:
  post(q)
 for option in [';rate=8000',';rate=8000;format=f32le',';bit_depth=24',';rate=16000;channels=1;',';foo=bar',';rate="16000"',';rate=16000;rate=32000']:
  post('',ct='audio/pcm'+option)
 for q in ['track_id=1','format=json','format=verbose_json']:post(q,endpoint='detect')
 post('',payload=b'')
 post('',payload=data[:1])
 for accept in ['application/json','text/plain;q=0, application/json']:
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=15);c.request('GET','/metrics',headers={'Accept':accept});r=c.getresponse();b=r.read();c.close()
  print(json.dumps([accept,r.status,r.getheader('Content-Type'),json.loads(b) if b.startswith(b'{') else b[:40].decode()]))
finally:
 p.terminate();p.wait(timeout=10)
