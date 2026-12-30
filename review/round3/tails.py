from pathlib import Path
import wave,subprocess as sp,json,os,tempfile
d=Path('review/round3')
ref=Path(os.getenv('PCM','review/ms/ref.pcm')).read_bytes()
model=Path(os.getenv('ZSR_CACHE_DIR',str(Path.home()/'.cache/zig-speech-recognition/models')))/'ggml-tiny.en-q8_0.bin'
cmd=['zig-out/bin/asr','transcribe','-m',str(model),'-t','1','-f','verbose_json']
with tempfile.TemporaryDirectory(dir=d) as tmp:
 for sec in [5,10,30,31,60,61]:
  p=Path(tmp)/'speech.wav'
  with wave.open(str(p),'wb')as f:
   f.setparams((1,2,16000,0,'NONE','NONE'))
   f.writeframes(ref+bytes(32000*sec-len(ref)))
  for extra in [[],['--no-vad'],['--no-vad','--no-condition-on-prev']]:
   out=json.loads(sp.check_output(cmd+extra+[str(p)],timeout=120))
   print(sec,extra,out['processing_ms'],out['timings']['encode_ms'],out['text'],[(z['start'],z['end']) for z in out['segments']],flush=True)
