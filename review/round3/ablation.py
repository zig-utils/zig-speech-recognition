"""Experiment on disposable copies only. Neither the source tree nor the package cache is edited."""
from pathlib import Path
import tempfile,shutil,re,subprocess,os
d=Path('review/round3')
pin=re.search(r'"(zig_audio-[^"]+)"',Path('build.zig.zon').read_text())[1]
with tempfile.TemporaryDirectory(dir=d) as tmp:
 t=Path(tmp)
 shutil.copytree(Path('zig-pkg')/pin/'src', t/'src')
 p=t/'src/codecs/aac_decoder.zig'
 original=p.read_text()
 build=(d/'run.zsh').read_text().replace('zig-pkg/$audio/src/audio.zig',str(t/'src/audio.zig')).replace('-femit-bin=$d/$1','-femit-bin='+str(t/'ingress'))
 (t/'compile.zsh').write_text(build)
 for mode in ('predictor','both'):
  code=original
  i=code.index('val -%= ((diff *% sgn)',code.index('while (j < num_active and val < 0)'))
  code=code[:i]+code[i:].replace('val -%= ((diff *% sgn) >> den_shift)', 'val -%= ((diff *% -sgn) >> den_shift)',1)
  if mode=='both':
   code=code.replace('if (run_len < max_run)', 'if (run_len < 65535)').replace('    max_run: u32,','    _: u32,')
  p.write_text(code)
  print('Testing',mode,flush=True)
  subprocess.run(['zsh',t/'compile.zsh','ingress'],env=dict(os.environ,OPT='debug'),check=True)
  exec((d/'lossless.py').read_text().replace("d=Path(\"review/round3\")",f"d=Path('{t}')"),{})
