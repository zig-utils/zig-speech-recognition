set -eu
dir=review/streaming
model=$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin
ffmpeg -loglevel error -y -i $dir/3600.wav -c:a flac $dir/3600.flac
for name in old new; do
 if [[ $name == old ]]; then bin=$dir/before; else bin=zig-out/bin/asr; fi
 for input in 120.wav 3600.wav 3600.flac 68.wav; do
    out=$dir/$name-$input
    /usr/bin/time -l $bin transcribe -m "$model" -t 2 -l en -f verbose_json "$dir/$input" >$out.json 2>$out.rss
 done
done
python3 - <<'PY'
import json,re
from pathlib import Path
d=Path('review/streaming')
for inp in ['120.wav','3600.wav','3600.flac','68.wav']:
 for name in ['old','new']:
  file=d/(name+'-'+inp)
  data=json.loads(Path(str(file)+'.json').read_text())
  rss=Path(str(file)+'.rss').read_text()
  print(name,inp,data['duration'],data['processing_ms'],round(int(re.search(r'(\d+)  maximum resident',rss)[1])/1048576,2),[(s['start'],s['end']) for s in data['segments']])
  assert int(data['duration'])==int(inp.split('.')[0])
  if name=='old': prior=data
  else: assert data['text']==prior['text']
PY
python3 review/streaming/pipe.pytest
