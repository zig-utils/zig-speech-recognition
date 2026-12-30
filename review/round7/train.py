from pathlib import Path
import tempfile,subprocess as sp,os,json,wave
cli=Path(os.environ['ASR']).resolve()
model=Path.home()/'.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin'
pcm=Path('review/ms/ref.pcm').read_bytes()
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp)
 with wave.open(str(d/'a.wav'),'wb') as wav:
  wav.setparams((1,2,16000,0,'NONE','NONE'));wav.writeframes(pcm)
 mf=d/'train.tsv';mf.write_text('a.wav\tThe quick brown fox jumps over the lazy dog.\ten\n')
 (d/'valid.tsv').write_text('a.wav\tTest\ten\n')
 def test(name,*extra):
  p=sp.run([cli,'train','-m',model,'--manifest','train.tsv','--json','-o','adapter.safetensors','-t','4',*extra],cwd=d,timeout=180,capture_output=True)
  print(name,p.returncode,p.stdout.decode()[:410].strip(),p.stderr.decode()[:160].strip(),flush=True)
 test('zero epochs','--epochs','0')
 test('new directory','--epochs','1','--checkpoint','new/ck')
 test('same validation opt-in','--epochs','1','--checkpoint','a.ck','--validation','valid.tsv','--allow-validation-overlap')
 test('resume completed','--epochs','1','--resume','a.ck','--checkpoint','copy.ck')
 print('requested copy exists',(d/'copy.ck').exists(),flush=True)
 test('unused invalid default','--epochs','1','--resume','a.ck','--language','zz')
