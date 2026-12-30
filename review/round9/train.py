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
  print(name,p.returncode,p.stdout.decode().strip(),p.stderr.decode()[:160].strip(),flush=True)
 import shutil
 row=mf.read_text()
 def write(name,raw):
  with wave.open(str(d/name),'wb') as w:
   w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(raw)
 write('b.wav',bytes(1600)+pcm)
 write('s.wav',bytes(32000))
 write('c.wav',pcm[:40000])
 for label,data in [('BOM','\ufeff'+row),('blank lang',row.replace('en\n','\n')),('silence','s.wav\tStop\ten\n'),('dup',row+row),('padded labels',row+'b.wav\tdifferent\ten\n'),('case',row+row.replace('fox','Fox')),('spaces',row+row.replace('fox',' fox')),('lang alias',row+row.replace('en\n','en-US\n')),('dot',row+'./a.wav\tother\ten\n'),('four columns',row.strip()+'\textra\n'),('malformed','a.wav\t \ten\n')]:
  mf.write_text(data);test(label,'--epochs','1')
 mf.write_text(row)
 for label,data in [('valid dup','c.wav\tTest\ten\n'*2),('valid conflict','c.wav\tTest\ten\nc.wav\tOther\ten\n'),('silence','s.wav\tStop\ten\n'),('padded','b.wav\tother\ten\n'),('conflict', 'a.wav\tother\ten\n'),('no overlap', 'c.wav\tTest\ten\n')]:
  (d/'valid.tsv').write_text(data)
  test(label,'--epochs','1','--validation','valid.tsv','--allow-validation-overlap')
 for label,args in [('alpha 0',['--alpha','0']),('ratesmall',['--lr','1e-50']),('negative seed',['--shuffle-seed','-2']),('huge seed',['--shuffle-seed','18446744073709551615']),('extra arg',['z']),('unknown suffix',['--checkpoint','save.safetensors']),('dir',['--checkpoint','.']),('same adapter',['--checkpoint','./adapter.safetensors']),('save',['--checkpoint','one.ck']),('resume save',['--resume','one.ck','--checkpoint','new.ck']),('resume different order',['--resume','one.ck','--shuffle-seed','0'])]:
  test(label,'--epochs','1',*args)
 print('new snapshot exists',(d/'new.ck').exists())
