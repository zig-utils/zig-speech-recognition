"""Only touches generated copies in a temporary working directory."""
from pathlib import Path
import json,os,subprocess as sp, tempfile, wave, shutil
cli=Path(os.environ['ASR']).resolve()
root=Path.cwd()
moon=root/'review/ms'
m=Path('zig-out/r9/synthetic.bin').resolve()
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp)
 def call(name,*args):
  p=sp.run([cli,*args],capture_output=True,cwd=tmp,env={**os.environ,'ZSR_CACHE_DIR':tmp},timeout=40)
  def strip(b):return b.decode(errors='replace').replace(tmp,'TMP').replace(str(root),'ROOT').replace(str(Path.home()),'HOME').strip()
  print(json.dumps([name,p.returncode,strip(p.stdout)[:245],strip(p.stderr)[:235]]),flush=True)
 for a in ['a.wav','b.wav','-']:
  with wave.open(str(d/a),'wb') as w:
   w.setparams((1,2,16000,0,'NONE','NONE')); w.writeframes(bytes(12800))
 mf=d/'manifest.tsv'
 mf.write_text('a.wav\tTest\ten\n')
 for args in ['--max-line-width 0','--max-line-width 42','--max-words-per-cue 0','--max-words-per-cue 2 -f html','--max-line-width 10 -f html','-f ass --max-line-width 0','--live -f srt','--live --json -f jsonl','--live --word-timestamps','--live --diarize','--live --speakers 1','--live -f verbose_json','--live --stats -f jsonl','--stats --live --json','-f json --diarize','-f txt --word-timestamps','--jobs 2','--jobs 17 --output-dir .','--output-dir nope/sub','-o .','-o missing/file','-o -','--track-id 1','--beam-size 1 --beam-size 3','--seed 1 --seed 2','-l en -l xx','--redact phone,','--redact email,,phone','--redact phone;ssn','--redact foo','-f text -f txt','--prompt ""','--hotword-boost 0','--hotword-boost 101 --hotword a','--vad-speech-pad-ms 60001','--no-vad --vad-min-silence-ms 0','--temperature 0.000000000000000000000000000000000000000000000000001','--strict-wave -f verbose_json','-f tsv_speakers','--live --stats -f verbose_json']:
  import shlex
  call(args,'transcribe','-m',m,*shlex.split(args),'a.wav')
 for args in ['-o merged.txt','--live','--jobs 2 --output-dir .','--output-dir . -f jsonl','--stats','--output-dir . --json']:
  call('multi '+args,'transcribe','-m',m,*args.split(),'a.wav','b.wav')
 for args in ['--language auto','--language en-US','--language en','--language zz','--threads 1','--redact phone,','--endpoint adaptive --silence-commit-ms 0','--silence-commit-ms 1','--silence-commit-ms 60001','--step-ms 199','--rate 500','--rate 768000','--step-ms 24000','--lock-language','--silence-commit-ms 0']:
  (d/'silence.pcm').write_bytes(bytes(3200))
  call('stream '+args,'stream','--json','-m',m,*args.split(),'silence.pcm')
 for data in ['a.wav\tOne\ten\na.wav\tOne\tfr\n','a.wav\tOne\ten\n./a.wav\tTwo\ten\n','a.wav\tOne\ten\na.wav\tTwo\ten\na.wav\tTwo\ten\n','a.wav\t \ten\n','a.wav\t[noise]\ten\n','a.wav\t...\ten\n','a.wav\t\ten\n','a.wav\t\tfr\n','a.wav\tHello\ten-GB\n','a.wav\tHello\tunknown\n','a.wav\tHello\ten\na.wav\tHello\t\n']:
  mf.write_text(data)
  call(data,'eval','--json','--ignore-sound-tags','--manifest','manifest.tsv','-m',m)
 for args in ['--format ass','--format tsv_speakers','--live -f verbose_json','--max-line-width 14 -f html','--strict-wave','--word-timestamps','--jobs 2 --output-dir .','--live --stats']:
  call('moon '+args,'transcribe','-m',moon/'model.safetensors',*args.split(),'a.wav')
