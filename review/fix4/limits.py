from pathlib import Path
import subprocess as sp,wave,tempfile,os,json
model=Path.home()/'.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin'
with tempfile.TemporaryDirectory() as td:
 p=Path(td)
 clip=p/'input.wav'
 tsv=p/'training.tsv'
 tsv.write_text(str(clip)+'\tthe quick brown fox\ten\n')
 dest=p/'out.safetensors'
 for n in [480001,480000]:
  with wave.open(str(clip),'wb') as f:
   f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000)
   f.writeframes((Path('review/ms/ref.pcm').read_bytes()+bytes(2*n))[:2*n])
  x=sp.run(['zig-out/bin/asr','train','-m',model,'--manifest',tsv,'--epochs','1','--no-spec-augment','-t','1','-o',dest],capture_output=True,timeout=45)
  print(n,x.returncode,x.stderr[:180],dest.exists(),flush=True)
  assert (x.returncode==0)==(n==480000)
  assert dest.exists()==(n==480000)
 for n in [31,119,121]:
  with wave.open(str(clip),'wb') as f:
   f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000)
   f.writeframes(bytes(32000*n)+Path('review/ms/ref.pcm').read_bytes())
  x=sp.run(['zig-out/bin/asr','detect','-m',model,'--json',clip],capture_output=True,timeout=45)
  print(n,x.returncode,x.stdout[:155],x.stderr[:105],flush=True)
