set -eu
dir=review/streaming
model=$HOME/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin
ffmpeg -loglevel error -y -i review/ms/ref.wav -ar 16000 -ac 1 -c:a pcm_s16le "$dir/voice.wav"
python3 - <<'PY'
import wave,struct
from pathlib import Path
d=Path('review/streaming')
w=wave.open(str(d/'voice.wav'))
speech=w.readframes(w.getnframes())
for seconds in (68,120,3600):
 size=seconds*32000
 with (d/f'{seconds}.wav').open('wb') as f:
  f.write(struct.pack('<4sI4s4sIHHIIHH4sI',b'RIFF',size+36,b'WAVE',b'fmt ',16,1,1,16000,32000,2,16,b'data',size))
  f.truncate(44+size)
  if seconds==68:
   for t in (1,28,59):
    f.seek(44+t*32000)
    f.write(speech)
PY
for name in old new; do
 if [[ $name == old ]]; then bin=$dir/before; else bin=zig-out/bin/asr; fi
 for input in 120 3600 68; do
 /usr/bin/time -l $bin transcribe -m "$model" -t 2 -l en -f verbose_json "$dir/$input.wav" >"$dir/$name-$input.json" 2>"$dir/$name-$input.rss"
 grep -E 'maximum resident|real ' "$dir/$name-$input.rss"
 done
done
