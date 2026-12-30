"""Only touches generated copies in a temporary working directory."""
from pathlib import Path
import json,os,subprocess as sp, tempfile, wave, shutil
cli=Path(os.environ['ASR']).resolve()
root=Path.cwd()
moon=root/'review/ms'
m=Path('zig-out/round7/synthetic.bin').resolve()
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp)
 def call(name,*args):
  p=sp.run([cli,*args],capture_output=True,cwd=tmp,env={**os.environ,'ZSR_CACHE_DIR':tmp},timeout=40)
  def strip(b):return b.decode(errors='replace').replace(tmp,'TMP').replace(str(root),'ROOT').replace(str(Path.home()),'HOME').strip()
  print(json.dumps([name,p.returncode,strip(p.stdout)[:385],strip(p.stderr)[:235]]),flush=True)
 for a in ['a.wav','b.wav','-']:
  with wave.open(str(d/a),'wb') as w:
   w.setparams((1,2,16000,0,'NONE','NONE')); w.writeframes(bytes(12800))
 mf=d/'manifest.tsv'
 for name,row in [('bad row','a.wav\tref\nnonexistent.wav\tref\tzz\n'),('no file','a.wav\tref\nmissing.wav\ttwo\ten\n'),('spaced',' a.wav \tref\ten-US\n'),('und','a.wav\tno\tund\n'),('silent','a.wav\t\ten\n'),('hyphen','-\t\ten\n')]:
  mf.write_text(row)
  call('manifest '+name,'eval','--manifest','manifest.tsv','-m',m,'--report','-' if name=='hyphen' else 'rows.jsonl','--json')
 print(json.dumps(['hyphen initial header after report',(d/'-').read_bytes()[:14].decode(errors='replace')]))
 for args in [['--language','und'],['--language','auto'],['--language','en','--ignore-sound-tags']]:
  call('literal '+str(args),'eval','--ref','[music]','--hyp','go',*args,'--json')
 call('empty text','eval','--ref','','--hyp','one two three')
 call('tags json','eval','--ref','[music]','--hyp','voice','--ignore-sound-tags','--json')
 for flags in [['-f','json','--live'],['-f','jsonl','--live'],['-f','verbose_json','--live'],['-f','txt','--live','--word-timestamps'],['--json','-f','txt'],['--jobs','4','--output-dir','o','-t','1','b.wav'],['--no-vad','--vad-speech-pad-ms','55'],['--hotword-boost','8'],['-f','json','--speakers','0'],['-f','srt','--max-words-per-cue','1'],['-f','ass'],['--redact',''],['--language','en-12345678']]:
  call('transcribe '+str(flags),'transcribe','-m',m,*flags,'a.wav')
 for command in [['verify',m,'--sha256','ABC'],['quantize',m,'copy.safetensors','--type','f32'],['info','copy.safetensors'],['info',moon],['verify',moon],['verify',m,'--sha256','ABC','--json']]:
  call('models '+' '.join('MODEL' if isinstance(x,Path) else x for x in command),'models',*command)
 mf.write_text('a.wav\t\ten\n')
 for flags in [['--seed','4'],['--best-of','3'],['--no-vad'],['--no-dynamic-ctx'],['--without-timestamps'],['--vad-speech-pad-ms','1']]:
  call('moon-eval '+flags[0],'eval','-m',moon,'--json','--manifest',mf,*flags)
 for flags in [['--seed','4'],['--best-of','3'],['--no-vad']]:
  call('moon-transcribe '+flags[0],'transcribe','-m',moon,'--json',*flags,'a.wav')
 for flags in [[],['--epochs','0'],['--rank','0']]:
  call('training '+str(flags),'train','-m',m,'--manifest',mf,'--json','-o','out.safetensors',*flags)
 call('bench','bench','-m',m,'--iters','2','--json','a.wav')
