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
 write('noise.wav',b'\x01\x00'*16000)
 write('click.wav',bytes(8000)+b'\xff\x4f'+bytes(8000))
 write('dc.wav',b'\x00\x10'*16000)
 for k,data in [('nbsp','a.wav\t\u00a0\ten\n'),('zwsp','a.wav\t\u200b\ten\n'),('mark','a.wav\t[music]\ten\n'),('nbspace',row+row.replace('quick brown','quick\u00a0brown')),('no lang',row+row.replace('\ten','')),('alias',row+row.replace('en\n','ENGLISH\n')),('auto',row.replace('en\n','auto\n')),('noise','noise.wav\tHello\ten\n'),('click','click.wav\tHello\ten\n'),('dc','dc.wav\tHello\ten\n')]:
  mf.write_text(data);test(k,'--epochs','1')
 mf.write_text('click.wav\tHello\ten\n');test('isolated','--min-active-frames','5','--epochs','1')
 mf.write_text(row);test('activity','--min-active-frames','5','--epochs','1')
 mf.write_text(row*2)
 for mel in ['0','1','64']:
  for enc in ['0','128']:
   (d/'valid.tsv').write_text('c.wav\tA\ten\n'*2)
   test('reuse'+mel+'-'+enc,'--no-spec-augment','--epochs','1','--mel-cache-mb',mel,'--cache-mb',enc,'--validation','valid.tsv')
 mf.write_text(row)
 for k,r in [('padded','b.wav\tHello\ten\n'),('padded same',row.replace('a.wav','b.wav')),('mixed',row+row.replace('a.wav','b.wav'))]:
  (d/'valid.tsv').write_text(r);test(k,'--epochs','1','--validation','valid.tsv','--allow-validation-overlap')
 test('save','--epochs','1','--checkpoint','one.ck')
 for k,args in [('completed',[]),('validation',['--validation','valid.tsv','--allow-validation-overlap']),('newck',['--checkpoint','second.ck']),('newrate',['--lr','0.001']),('badepoch',['--epochs','2'])]:
  test(k,'--epochs','1','--resume','one.ck',*args)
