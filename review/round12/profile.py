"""Run the existing warm profiling binary with the four ranked commands."""
import subprocess,sys
from pathlib import Path
sys.path.insert(0,'review/round11/completion')
from replay import cache, digest, model, say
args=[sys.argv[1],model,Path('zig-out/r11/audio/Senum.pcm')]
for voice,word in [('Samantha','May'),('Daniel','May'),('Karen','Light'),('Karen','Call')]:
    assert say(voice,word+'.')
    args.append(cache/(digest(f'{voice}|{word}.|175'.encode())+'.pcm'))
subprocess.run(args,check=True)
