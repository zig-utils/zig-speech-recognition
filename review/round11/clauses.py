"""Compare a full Moonshine command with independent decodes at its clause break."""
import hashlib, json, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0,'review/round10')
from speech import cli, moon, voices, wav

def decode(audio):
    command=[cli,'transcribe','-m',moon,'-f','verbose_json','-t','4','-']
    data=json.loads(subprocess.check_output(command,input=wav(audio),timeout=180))
    return data['text']

def spans(audio):
    pcm=memoryview(audio).cast('h')
    groups=[]
    for i in range(0,len(pcm)-159,160):
        f=pcm[i:i+160]
        if max(f)-min(f)<40: continue
        if not groups or i-groups[-1][1]>=1600:
            groups.append([i,i])
        groups[-1][1]=i+160
    return groups

with tempfile.TemporaryDirectory() as tmp:
    voices.d=Path(tmp)
    for speaker in ['Samantha','Daniel','Karen']:
        for n in (4,5):
            target='Wait'+', wait'*(n-1)+'. Wait for me.'
            audio=voices.say(1,speaker,target)
            groups=spans(audio)
            whole=decode(audio)
            parts=[]
            if len(groups)>=n+1:
                cut=(groups[n-1][1]+groups[n][0])//2
                parts=[decode(audio[:2*cut]),decode(audio[2*cut:])]
            tokens=lambda s:re.findall('[a-z]+',s.lower())
            print(json.dumps(dict(voice=speaker,target=target,pcm=hashlib.sha256(audio).hexdigest(),
                duration_ms=round(len(audio)/32),spans=groups,text=whole,parts=parts,
                exact=tokens(whole)==tokens(target),split_exact=tokens(' '.join(parts))==tokens(target))),flush=True)
