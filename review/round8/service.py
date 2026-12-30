"""Isolated local application contract checks using the synthetic fixture."""
import os,subprocess as sp,http.client,re,json,math,struct
from pathlib import Path
cli=os.environ['ASR']; m=Path('zig-out/r8/synthetic.bin')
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
 for q in ['word_timestamps=true&format=tsv','format=tsv_speakers&diarize=false','timestamp_granularities[]=segment&format=lrc','timestamp_granularities[]=segment&format=md','timestamp_granularities[]=word&timestamp_granularities[]=segment&format=txt','timestamp_granularities=word','timestamp_granularities[]=word,segment','language=%20auto%20','language=EN-us','language=','language=und','format=htm&response_format=html','format=JSON&response_format=json','format=txt&response_format=json','format=verbose_json&stream=true&word_timestamps=true','format=verbose_json&stream=true&delta_only=true','format=json&stream=true&delta_only=true&word_timestamps=true','stream=true&delta_only=true&timestamp_granularities[]=segment','format=json&stream=false&delta_only=false','diarize=false&speakers=0','word_timestamps=false&max_words_per_cue=0&format=srt','no_vad=false&vad_filter=false','vad_filter=false&vad_speech_pad_ms=0','best_of=2&temperature=0','prompt=','model=other','hotwords=one,,two','hotwords=,,%20','redact=phone&redact=ssn','redact=phone,ssn','redact=phone&redact[]=ssn','format=csv&diarize=true','format=txt&diarize=true','format=json&seed=18446744073709551615','channels=2&sample_rate=8000']:
  post(q)
 for opt in [';rate=16000;channels=2',';codec=pcm_f32le',';encoding=unsigned',';bits=24',';sample_format=float32',';rate=16000;rate=16000',';endian=big',';bitdepth=24',';rate=16000;channels=1;channels=2','; format=S16LE',';rate=0',';rate=8000.0']:
  post('',ct='audio/pcm'+opt)
 for opt in ['sample_rate=16000','rate=16000','channels=2']:post(opt,ct='audio/pcm;rate=8000;channels=1')
 for q in ['language=en','format=json','format=txt','temperature=0','threads=1','max_line_width=32','redact=email','response_format=verbose_json','track_id=2']:
  post(q,endpoint='detect')
 for accept in ['text/*','*/*','text/plain;q=0.5,*/*;q=0.8','text/plain;q=0,application/json;q=0','application/xml','text/plain;q=0.5,application/*;q=0.9','TEXT/PLAIN;Q=0.0,application/json;q=1','text/plain;version=1.0.0','text/plain;q=1.5','text/plain;q=abc','text/plain;q=0,*/*;q=1','application/json;q=0,*/*;q=1','application/json;q=0.3,application/json;q=0.9,text/plain;q=0.7']:
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=15);c.request('GET','/metrics',headers={'Accept':accept});r=c.getresponse();b=r.read();c.close()
  print(json.dumps([accept,r.status,r.getheader('Content-Type'),r.getheader('Vary'),b[:52].decode()]))
 for path,accept in [('/metrics?format=prom','application/json'),('/metrics?format=json','text/plain'),('/metrics?format=other','*/*'),('/metrics?format=text&format=json','*/*'),('/metrics?format=prom','application/xml'),('/metrics','text/plain;q=0; q=1'),('/metrics','application/json;q=0, text/plain;q=0.1'),('/metrics','text/plain; q = 0,application/json;q=0.5')]:
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=15);c.request('GET',path,headers={'Accept':accept});r=c.getresponse();b=r.read();c.close()
  print(json.dumps([path,accept,r.status,r.getheader('Content-Type'),r.getheader('Vary'),b[:52].decode()]))
 for query in ['prompt=Hello','hotwords=one','hotwords=,one,','prompt=Hello&stream=true','language=auto&language=en','format=srt&timestamp_granularities[]=word','format=jsonl&timestamp_granularities[]=word','format=html&max_words_per_cue=1','word_timestamps=false&format=ass','word_timestamps=false&format=html','stream=false&delta_only=true','format=tsv&word_timestamps=true&diarize=true','format=json&speakers=1&word_timestamps=true','stream=true&delta_only=true&diarize=true','format=verbose_json&stream=true&diarize=true','model=','threads=1&threads=2']:
  post(query)
 for ct in ['audio/pcm;sample-rate=8000','audio/pcm;sampling_rate=8000','audio/pcm;sampleRate=8000','audio/pcm;channel_count=2','audio/pcm;sample-size=8','audio/pcm;endianness=big','audio/pcm;bits_per_sample=8','audio/pcm;rate="8000"','audio/pcm;rate=8000','audio/pcm;channels=2']:
  post('format=verbose_json',ct=ct)
finally:
 p.terminate();p.wait(timeout=10)
