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
 for arg in ['temperature','logprob-threshold','no-speech-threshold','compression-ratio-threshold','repetition-penalty']:
  for v in ['1e-500','-1e-500','1_0e-1','1e-39']:
   call(arg+v,'transcribe','-m',m,'--'+arg,v,'a.wav')
 for opts in ['--redact phone --redact-card-codes','--redact url --redact-spoken-digits','--redact email --group-redactions','--threads 1 -t 2','--threads 01 -t 1','--temperature 1 --temperature 1.0','--jobs 1 --jobs 2','--jobs 30','--no-vad --vad-speech-pad-ms 0','--temperature 0 --best-of 2','--format txt --format text','--format txt --format txt','--format json --format verbose_json','--format txt --format srt -o out.txt','--max-words-per-cue 1 --format tsv_speakers','--diarize --without-timestamps','--strict-wave --stats']:
  call(opts,'transcribe','-m',m,*opts.split(),'a.wav')
 for s in ['music','MUSIC',' music ','[music]','music,noise','music  playing','music playing','músic','音楽']:
  call('tag '+s,'eval','--json','--ref','['+('music playing' if 'playing' in s else s if s in ['músic','音楽'] else 'music')+'] hi','--hyp','hi','--sound-tag',s)
 for opts in ['--ignore-sound-tags','--sound-tag noise','--sound-tag noise --ignore-sound-tags','--sound-tag music --sound-tag noise','--sound-tag music --sound-tag music','--contextual','--language auto','--language en-IN']:
  call(opts,'eval','--json','--ref','[music] hello','--hyp','hello',*opts.split())
 for name,r in [('two','a.wav\tHello\ten\na.wav\tBye\ten\n'),('language','a.wav\tHello\na.wav\tHello\tfr\n'),('norm','a.wav\t[music]\ten\n'),('space','a.wav\t\u00a0\ten\n'),('weights','a.wav\tHello\ten\nb.wav\tHello\ten\n')]:
  (d/'mf').write_text(r);call(name,'eval','--manifest','mf','-m',m,'--ignore-sound-tags','--json')
 for opts in ['--step-ms 200 --step-ms 300','--rate 1','--rate 4294967295','--silence-commit-ms 0 --endpoint adaptive','--endpoint auto','--endpoint fixed --agreement-n 2','--step-ms 201','--rate 44100','--threads 1 -t 2']:
  (d/'data').write_bytes(bytes(2 if 'rate 1' in opts else 1600))
  call(opts,'stream','-m',m,'--json',*opts.split(),'data')
