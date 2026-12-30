"""Matched before/after end-to-end training observations, including process launch."""
import json, os, subprocess, tempfile, time, wave
from pathlib import Path
model=Path.home()/'.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin'
with tempfile.TemporaryDirectory() as folder:
    d=Path(folder)
    with wave.open(str(d/'voice.wav'),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','NONE'))
        f.writeframes(Path('review/ms/ref.pcm').read_bytes())
    (d/'rows.tsv').write_text('voice.wav\tThe quick brown fox jumps over the lazy dog.\ten\n')
    for i in range(3):
        for mode in (['before','after'] if i%2==0 else ['after','before']):
            exe=Path(os.environ['ASR_BEFORE' if mode=='before' else 'ASR']).resolve()
            start=time.monotonic()
            r=json.loads(subprocess.check_output([exe,'train','--manifest','rows.tsv','-m',model,'-t','4','--json','--rank','8','--epochs','4','--no-spec-augment','-o','model.safetensors'],cwd=d,timeout=180))
            print(json.dumps(dict(mode=mode,round=i,wall_ms=round((time.monotonic()-start)*1000,1),steps=4,rank=8,loss=r['online_token_loss'])),flush=True)
