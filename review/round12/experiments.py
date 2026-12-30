"""Matched controls on macOS. Run from the project root with ASR set."""
import array, json, random, re, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, 'review/round11/completion')
from replay import cli, digest, model, moon, say, tokens, wav

def emit(**report):
    print(json.dumps(report, ensure_ascii=False), flush=True)

def clip(name):
    return Path('zig-out/r11/audio', name+'.pcm').read_bytes()

def gain(audio, scale):
    return array.array('h', (max(-32768,min(32767,round(x*scale))) for x in memoryview(audio).cast('h'))).tobytes()

def check(group, voice, target, audio, *options, engine='tiny', **settings):
    args=[cli,'transcribe','-m',moon if engine=='moon' else model,'-t','4','-f','verbose_json']
    if engine!='moon': args += ['--word-timestamps']
    row=dict(group=group,voice=voice,target=target,engine=engine,samples=len(audio)//2,sha=digest(audio),options=options,**settings)
    p=subprocess.run([*args,*options,'-'],input=wav(audio),capture_output=True,timeout=120)
    if p.returncode: return emit(**row,error=p.stderr.decode()[:240])
    data=json.loads(p.stdout)
    t=data['timings']
    segs=data['segments']
    got=data['text']
    w=t['windows']
    emit(**row,got=got,exact=tokens(target)==tokens(got),ms=data['processing_ms'],expanded=t['expanded_ms'],
         flags=[s['warning_flags'] for s in segs],margins=[s['candidate_margin'] for s in segs],
         windows=t['low_confidence_windows'],stats={k:v for k,v in w.items() if v},
         words=[[x['word'],x['start'],x['end'],s.get('speaker')] for s in segs for x in s.get('words',[])])
    
def stream(label,audio,step,trial):
    args=[cli,'stream','-m',model,'-t','4','--json','--step-ms',str(step),'-']
    start=time.monotonic()
    updates=[json.loads(line) for line in subprocess.check_output(args,input=audio,timeout=120).splitlines()]
    elapsed=round(1000*(time.monotonic()-start))
    stable=''
    previous=[]
    changes=[]
    for u in updates:
        assert u['cursor_ms']>=u['span_start_ms']
        stable+=u['confirmed']
        now=tokens(stable+' '+u['tentative'])
        n=next((i for i,(x,y) in enumerate(zip(previous,now)) if x!=y),min(len(previous),len(now)))
        if n<len(previous): changes.append([u['cursor_ms'],n,previous[n:],now[n:]])
        previous=now
    emit(group='live',clip=label,step=step,trial=trial,ms=elapsed,got=stable,revisions=changes,
         tentative=next((u['cursor_ms'] for u in updates if u['tentative']),None),
         confirmations=[[u['cursor_ms'],u['confirmed']] for u in updates if u['confirmed']],
         work=[[u[k] for k in ('cursor_ms','decoded_samples','encoder_frames','cache_hits','deferred_samples','eligible_fragments')] for u in updates])

if __name__=='__main__':
    if 'repeats' in sys.argv:
        for voice in ['Karen','Moira','Daniel','Samantha','Aman']:
            for word in ['Wait','Stop','Stock','Go']:
                text=', '.join([word]*4)+'. Please listen.'
                check('pair',voice,text,say(voice,text),'--beam-size','2')
    if 'commands' in sys.argv:
        for voice in ['Daniel','Karen']:
            for word in 'Call Cool Burn Turn Then Bone Light Lights Night Knights End And Send Sand Save Safe'.split()+['See you']:
                a=say(voice,word+'.')
                for tail in (0,250,500):
                    check('contrast',voice,word,a+bytes(32*tail),tail=tail)
                if word in ('Burn','Turn','Then','Bone'):
                    for flag in ['--no-dynamic-ctx','--no-vad']: check('onset',voice,word,a,flag)
            for word,cues in [('June',['Calendar. June.','Names. Jane.']),('Jane',['Calendar. June.','Names. Jane.']),
                              ('Ride',['Navigation. Turn right.','Travel. Ride.']),('Right',['Navigation. Turn right.','Travel. Ride.']),
                              ('Write',['Navigation. Turn right.','Writing. Write.'])]:
                for prompt in ['',*cues]:
                    check('prompt',voice,word,say(voice,word+'.'),*(['--prompt',prompt] if prompt else []))
            for word in ['Stop','Stock']:
                phrase=', '.join([word]*4)+'. Please listen.'
                check('pair',voice,phrase,say(voice,phrase),'--beam-size','2')
                check('beat',voice,word,say(voice,word+'.'))
    if 'activity' in sys.argv:
        for voice in ('Samantha','Aman','Moira','Daniel'):
            for word in ('Lift','End','Play','Call'):
                a=say(voice,word+'.')
                for scale in [1,0.1,0.01]:
                    for flags in [[],['--no-vad']]:
                        check('activity',voice,word,gain(a,scale),*flags,gain=scale)
        rng=random.Random(12)
        for name,a in [('silence',bytes(16000)),('click',bytes(4000)+b'\xff\x7f'+bytes(11998)),
                        ('hiss',array.array('h',(rng.randrange(-1200,1201) for _ in range(8000))).tobytes()),
                        ('breath proxy',array.array('h',(int(rng.randrange(-1200,1201)*max(0,1-abs(i-4000)/1500)) for i in range(8000))).tobytes())]:
            check('noise','synthetic','',a)
        for n in (16799,16800,16801):
            for word in ('Stop','Lift'):
                a=say('Moira',word+'.')[:2*n].ljust(2*n,b'\0')
                check('cutoff','Moira',word,a)
                stream(word,a,500,n)
    if 'moon' in sys.argv:
        for voice in ('Daniel','Samantha','Karen'):
            for rate in [155,175,195]:
                for k in (4,5):
                    phrase=', '.join(['Do']*k)+'. Please listen.'
                    a=say(voice,phrase,rate)
                    for pad in (0,150):
                        check('rhythm',voice,phrase,bytes(32*pad)+a+bytes(32*pad),engine='moon',rate=rate,pad=pad,beats=k)
            phrase='Wait, wait, wait, wait. Wait for me.'
            a=say(voice,phrase)
            for gap in (None,399,400,401):
                b=a if gap is None else a+bytes(32*gap)+clip('Dno')
                check('partition',voice,phrase+(' No.' if gap else ''),b,engine='moon',gap=gap)
    if 'stream' in sys.argv:
        turns=clip('Syes')+clip('Dno')+clip('Kstop')+clip('Sgo')
        for trial in range(3):
            for step in [500,1000,1700][trial:]+[500,1000,1700][:trial]:
                stream('list',clip('Senum'),step,trial)
                stream('turns',turns,step,trial)
        for length in [14399,14400,14401]:
            pad=(16000-(len(clip('Syes'))+len(clip('Dno')))//2-length)%16000
            stream('fragment',bytes(2*pad)+turns,1000,length)
        for delay in [-100,0,100]:
            for scale in [1,0.5]:
                left=clip('Scount4')
                right=gain(clip('Drequest'),scale)
                i=len(left)//2+delay*16
                buf=array.array('h',left+bytes(max(0,i*2+len(right)-len(left))))
                for j,x in enumerate(memoryview(right).cast('h')):buf[i+j]=max(-32768,min(32767,buf[i+j]+x))
                check('splice','SD','One two three four. Turn right. Turn right.',buf.tobytes(),'--diarize',boundary=i/16,gain=scale)
    if 'budget' in sys.argv:
        for trial in range(4):
            for word in ['Call','Light','Lift','Stop','Play','Save','Right','June']:
                for width in ([1,0] if trial%2 else [0,1]):
                    check('budget','Daniel',word,say('Daniel',word+'.'),*(['--beam-size','1'] if width else []),trial=trial)

