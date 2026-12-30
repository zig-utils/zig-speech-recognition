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
 import shutil
 shutil.copy(d/'a.wav',d/'b.wav')
 for label,content in [('empty',''),('comment','# blank\n'),('copy','b.wav\tTest\ten\n'),('blank','b.wav\t\ten\n'),('unsupported','b.wav\tTest\tfr\n')]:
  (d/'valid.tsv').write_text(content)
  test(label,'--validation','valid.tsv','--epochs','1')
 for label,opt in [('zero lr',['--lr','0']),('neg lr',['--lr','-1']),('zero rank',['--rank','0']),('save',['--checkpoint','one.ck']),('completed with validation',['--resume','one.ck','--validation','valid.tsv']),('completed rate',['--resume','one.ck','--lr','0.05']),('completed rank',['--resume','one.ck','--rank','2']),('completed cache',['--resume','one.ck','--cache-mb','0'])]:
  test(label,'--epochs','1',*opt)
 for label,content in [('repeat','a.wav\tTest\ten\na.wav\tOther\ten\n'),('empty reference','a.wav\t\ten\n'),('wrong language','a.wav\tTest\tfr\n'),('auto','a.wav\tTest\tauto\n'),('alias','a.wav\tTest\ten-US\n')]:
  mf.write_text(content);test(label,'--epochs','1')
 mf.write_text('a.wav\tThe quick brown fox jumps over the lazy dog.\ten\n')
 for label,raw in [('padded',pcm+bytes(3200)),('shifted',bytes(3200)+pcm),('silence',bytes(32000))]:
  with wave.open(str(d/'b.wav'),'wb') as w:
   w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(raw)
  (d/'valid.tsv').write_text('b.wav\tThe quick brown fox jumps over the lazy dog.\ten\n')
  test(label,'--validation','valid.tsv','--epochs','1')
 test('overlap flag alone','--epochs','1','--allow-validation-overlap')
 test('invalid seed','--epochs','1','--shuffle-seed','-1')
 test('checkpoint failed path','--epochs','1','--checkpoint','a.wav/ck')
 test('completed cache disabled','--epochs','1','--no-spec-augment','--resume','one.ck')
