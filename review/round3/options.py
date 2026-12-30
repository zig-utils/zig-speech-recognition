import subprocess as sp, os
from pathlib import Path
m=Path(os.getenv('ZSR_CACHE_DIR',str(Path.home()/'.cache/zig-speech-recognition/models')))/'ggml-tiny.en-q8_0.bin'
for args in [['-l','zz'],['--rate','0'],['-t','0'],['-t','nonsense'],['-l','fr']]:
 for b in [b'',bytes(32000)]:
  p=sp.run(['zig-out/bin/asr','stream','-m',m,*args],input=b,capture_output=True,timeout=30)
  print(args,len(b),p.returncode,p.stdout[:35],p.stderr[:80])
