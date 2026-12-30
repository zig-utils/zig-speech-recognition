"""Freeze local PCM before comparing two builds. Invoke from the project root."""
import hashlib, json, os, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0,'review/round10')
from speech import cli, model, moon, wav
cache=Path(os.environ.get('ASR_FIXTURES','zig-out/r12/audio'))
cache.mkdir(exist_ok=True,parents=True)
def digest(audio): return hashlib.sha256(audio).hexdigest()
def say(voice,target,rate=175):
    key=f'{voice}|{target}|{rate}'
    path=cache/(digest(key.encode())+'.pcm')
    if not path.exists():
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'clip.aiff'
            for attempt in range(3):
                subprocess.run(['say','-o',p,'-r',str(rate),'-v',voice,target],check=True)
                audio=subprocess.check_output(['ffmpeg','-v','error','-i',p,'-ar','16000','-ac','1','-f','s16le','-'])
                samples=memoryview(audio).cast('h')
                if len(samples)>=2400 and sum(abs(x)>50 for x in samples)>=320:break
                print('Rejected insufficient audio',key,len(samples),file=sys.stderr,flush=True)
            else:return None
            path.write_bytes(audio)
    return path.read_bytes()
def tokens(text):return re.findall('[a-z0-9]+',text.lower().replace("'","").replace('’',''))
def run(voice,text,kind,flags=(),rate=175,pad=False,engine='tiny'):
    audio=say(voice,text,rate)
    row=dict(kind=kind,voice=voice,target=text,flags=flags,rate=rate,pad=pad,engine=engine)
    if audio is None:
        print(json.dumps(dict(row,invalid=True)),flush=True)
        return
    if pad:audio=bytes(4800)+audio+bytes(8000)
    args=[cli,'transcribe','-m',moon if engine=='moon' else model,'-t','4','-f','verbose_json']
    if engine=='tiny':args+=['--word-timestamps']
    raw=subprocess.run([*args,*flags,'-'],input=wav(audio),capture_output=True,timeout=180)
    if raw.returncode:
        print(json.dumps(dict(row,pcm=digest(audio),error=raw.stderr.decode()[:240])),flush=True)
        return
    data=json.loads(raw.stdout)
    got=data['text']
    t=data['timings']
    print(json.dumps(dict(row,pcm=digest(audio),samples=len(audio)//2,got=got,exact=tokens(text)==tokens(got),
        warning=t['low_confidence_windows'],disagree=t['search_disagreements'],scores=[s.get('confidence_logprob') for s in data['segments']],
        segments=len(data['segments']),passes=t['expanded_passes'],expanded=t['expanded_ms'],ms=data['processing_ms'])),flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        for v in ('Samantha','Daniel','Karen','Moira','Aman'):
            if mode=='single':
                for target in (['Stop','Stock','Ride','Right','Fire','Anna','Resume','Museum'] if v not in ('Moira','Aman') else ['Stock','Right','Ride','Stop','Alice','Anna','Maya']):
                    for flag in [(),('--beam-size','2'),('--hotword','stop,stock,right,ride')] if v not in ('Moira','Aman') else [(),('--hotword','right,ride,stop,stock')] if target in ('Ride','Right','Stock','Stop') else [()]:
                        run(v,target+'.',mode,flag)
            elif mode=='novel':
                for target in ['May','June','Light','Night','Turn','Burn','Left','Lift','End','Send','Play','Pause','Call','Save']:
                    run(v,target+'.',mode)
            elif mode=='clauses' and v in ('Samantha','Karen','Daniel'):
                for n in [4,5]:run(v,'Wait'+', wait'*(n-1)+'. Wait for me.',mode,engine='moon')
            elif mode=='polarity':
                for word in ("Don't","Do"):
                    for rate in (155,175,195):
                        for pad in (False,True):
                            run(v,', '.join([word]*4)+'. Please listen.',mode,rate=rate,pad=pad,engine='moon')
            elif mode=='prompt':
                for target,hint in [('Write.','Writing and spelling. Write.'),('Right.','Navigation. Turn right.')]:
                    run(v,target,mode,('--prompt',hint))
            elif mode=='pairs':
                for word in ('Stop','Stock','Go','Wait'):
                    run(v,', '.join([word]*4)+'. Please listen.',mode,('--beam-size','2'))
