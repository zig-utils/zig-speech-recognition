set -eu
dir=review/streaming
model=$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin
for ext in mp3 flac; do
 ffmpeg -loglevel error -y -i $dir/68.wav -ar 44100 -ac 2 $dir/stereo.$ext
 for name in old new; do
  if [[ $name == old ]]; then bin=$dir/before; else bin=zig-out/bin/asr; fi
  out=$dir/$name-stereo.$ext
  /usr/bin/time -l $bin transcribe -m "$model" -t 2 -l en -f verbose_json "$dir/stereo.$ext" >$out.json 2>$out.rss
 done
done
python3 - <<'PY'
import json,re
from pathlib import Path
d=Path('review/streaming')
for ext in ['mp3','flac']:
 for name in ['old','new']:
  file=d/(name+'-stereo.'+ext)
  data=json.loads(Path(str(file)+'.json').read_text())
  rss=Path(str(file)+'.rss').read_text()
  print(name,ext,data['duration'],round(int(re.search(r'(\d+)  maximum resident',rss)[1])/1048576,2),[(s['start'],s['end']) for s in data['segments']])
  if name=='old': prior=data
  else:
   print('same duration',prior['duration']==data['duration'],'same text',prior['text']==data['text'])
   if data['text']!=prior['text']:print(prior['text'][:400],data['text'][:400])
PY
