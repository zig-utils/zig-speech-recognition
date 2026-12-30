"""Round 12 follow-up on frozen audio. Run from the project root."""
import sys, json, subprocess, os, re, hashlib
from pathlib import Path
sys.path.insert(0, 'review/round12')
from experiments import say, clip, cli, digest, wav, model, moon, tokens
before=Path('review/round12/after')
def emit(audio, engine, flags, **info):
    args=[cli,'transcribe','-m',moon if engine=='moon' else model,'-t','2','-f','verbose_json']
    if engine!='moon':args+=['--word-timestamps']
    raw=subprocess.run([*args,*flags,'-'],input=wav(audio),capture_output=True,timeout=180)
    if raw.returncode: raise RuntimeError((info,raw.stderr[:200]))
    data=json.loads(raw.stdout)
    got=data['text']
    stats=data['timings']
    print(json.dumps(dict(info,pcm=digest(audio),got=got,exact=tokens(got)==tokens(info['target']),
        warning=stats['low_confidence_windows'],windows={k:v for k,v in stats['windows'].items() if v},
        reasons=[s['warning_flags'] for s in data['segments']],spans=[[s['start'],s['end']] for s in data['segments']])),flush=True)
if __name__=='__main__':
    groups=sys.argv[1:]
    if 'silence' in groups:emit(bytes(32000),'moon',[],kind='silence',target='')
    if 'partition' in groups:
        for r in map(json.loads,(before/'experiments.jsonl').read_text().splitlines()):
            if r['group']!='partition':continue
            a=say(r['voice'],'Wait, wait, wait, wait. Wait for me.')
            if r['gap']: a+=bytes(32*r['gap'])+clip('Dno')
            assert digest(a)==r['sha']
            emit(a,'moon',[],kind='partition',voice=r['voice'],target=r['target'],gap=r['gap'],prior=r['got'])
    for i,r in enumerate(map(json.loads,(before/'speech.jsonl').read_text().splitlines()),1):
        if 'all' not in groups and r['kind'] not in groups:continue
        a=say(r['voice'],r['target'],r['rate'])
        if r['pad']: a=bytes(4800)+a+bytes(8000)
        assert digest(a)==r['pcm']
        emit(a,r['engine'],r['flags'],kind=r['kind'],voice=r['voice'],target=r['target'],row=i,prior=r['got'])

