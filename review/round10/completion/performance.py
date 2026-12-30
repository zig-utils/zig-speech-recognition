"""Measure the same PCM on two builds. Pass baseline and candidate executables."""
from pathlib import Path
import hashlib, json, subprocess, sys, time
sys.path.insert(0,'review/round10')
from speech import model, wav
d=Path('zig-out/r11/audio')
def mix(keys):
    return b''.join((d/(k+'.pcm')).read_bytes() for k in keys.split())
cases={'alternating':mix('Syes Dno Syes Dno'),'mixed':mix('Syes Kstop Dno Sgo Kstop Syes'),'list':mix('Senum')}
for name,b in cases.items():
    for i in range(3):
        for idx in ([0,1] if i%2==0 else [1,0]):
            file=name=='list'
            args=['transcribe','-f','verbose_json','--word-timestamps'] if file else ['stream','--json','--step-ms','500']
            t=time.monotonic()
            out=subprocess.check_output([sys.argv[1+idx],*args,'-m',model,'-t','4','-'],input=wav(b) if file else b,timeout=240)
            row=dict(build=['before','after'][idx],case=name,run=i,ms=round((time.monotonic()-t)*1000),duration_ms=len(b)/32,pcm=hashlib.sha256(b).hexdigest())
            if file:
                r=json.loads(out)
                row.update(text=r['text'],words=[[w['word'],w['start'],w['end']] for s in r['segments'] for w in s['words']],expanded=r['timings']['expanded_passes'],cost_ms=r['timings']['expanded_ms'])
            else:
                events=[json.loads(line) for line in out.splitlines()]
                row.update(text=''.join(s['confirmed'] for s in events),first_ms=events[-1]['first_confirmation_ms'],wall_ms=events[-1]['first_confirmation_wall_ms'])
            print(json.dumps(row),flush=True)
