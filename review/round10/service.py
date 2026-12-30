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
 for q in ['temperature=1&temperature=1.0','temperature=0&temperature=0.000000001','temperature=1e-500','temperature=-1e-500','no_speech_threshold=-1e-500','logprob_threshold=1e-500','compression_ratio_threshold=1e-39','logprob_threshold=-1e-39','no_speech_threshold=0.1&no_speech_threshold=.1','temperature=0.100000001&temperature=0.1','temperature=1_0e-1','temperature=%2B1','temperature=1.','temperature=1e0','hotwords=abc&hotwords=def','hotwords=foo%3Bbar','hotwords=foo%2Cfoo','hotwords=foo&hotword_boost=0','redact=phone&redact=','redact=&redact=phone','redact=phone&redact=phone','redact=phone&redact_spoken_digits=true','redact=card&redact_card_codes=1','redact=email&group_redactions=true','format=txt&response_format=text','language=en-GB&language=en-US','language=en&language=English','model=%20%20','format=JSON','diarize=%20true%20','no_vad=1&vad_filter=false','no_vad=1&vad_filter=true','strict_wave=false','strict_wave=1','format=verbose_json&stream=1&diarize=1&word_timestamps=true','format=verbose_json&stream=1&diarize=1&word_timestamps=true&delta_only=1','format=txt&word_timestamps=true','format=csv&diarize=true','format=lrc&diarize=true','format=json&diarize=true','format=srt&diarize=true','format=html&diarize=true','format=json&word_timestamps=true','format=json&without_timestamps=true&diarize=true','format=tsv_speakers&without_timestamps=true','prompt=%20%20foo%20&prompt=foo','beam_size=02&beam_size=2','temperature=0.1&best_of=3','temperature=0.1&beam_size=3','temperature=0&best_of=3','patience=2&beam_size=2&temperature=0.5','vad_threshold=0.1','vad_min_silence_ms=100','vad_speech_pad_ms=50']:
  post(q)
 for ct in ['audio/pcm; rate=16000;rate=16000','audio/pcm;channels=01;channels=1','audio/pcm;rate="16000"','audio/pcm;rate=16000.0','audio/pcm;rate=16e3','audio/pcm;rate=8000; sample_rate=8000','audio/L16;rate=16000;format=S16BE','audio/pcm; bits=16','audio/pcm;bit_depth=16;bits_per_sample=16','audio/pcm;encoding=signed-integer','audio/pcm;endianness=little','audio/pcm;format=s16','audio/pcm; rate=16000; format="s16le"','audio/pcm;rate=16000;channels=1; foo=bar']:
  post('',ct)
 for accept in ['application/json;q=0, */*;q=1','text/plain; charset=utf-8;q=0,text/plain;version=0.0.4;q=1','text/plain;version=0.0.4;q=1,text/plain;charset=utf-8;q=0','text/plain;q=0,text/plain;q=1','text/plain;q=1,text/plain;q=0','application/*;charset=utf-8;q=0,application/json;q=1','text/*;q=0.8,application/*;q=0.8','text/plain;version=0.0.4;version=0.0.4','text/plain;q=0.5;q=0.9','application/json;q="0.8"','text/plain;q=1.','text/plain;q=0.','text/plain;q=1;ext','text/plain;q=1;foo=bar','text/plain;foo=bar;q=1','text/plain;version="0.0.4";q=0.9','text/plain;q=0.2;version=2','application/json;q=0.5;text="a,b"','text/plain;q=0.5;extra="foo;bar"','text/plain; version = 0.0.4','application/json;charset=UTF-8','text/*;version=0.0.4']:
  c=http.client.HTTPConnection('127.0.0.1',port,timeout=10);c.request('GET','/metrics',headers={'Accept':accept});r=c.getresponse();r.read();c.close()
  print(json.dumps([accept,r.status,r.getheader('Content-Type'),r.getheader('Vary')]))
finally:
 p.terminate();p.wait(timeout=10)
