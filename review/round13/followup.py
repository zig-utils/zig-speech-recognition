"""Paired diagnostic probes. Invoke at repo root with ASR set."""
import sys, array, math, random
sys.path.insert(0, 'review/round12')
from experiments import say, clip, check, gain

# Store frame-level reference measurements, never feed them to recognition.
def last_frames(audio):
    x=memoryview(audio).cast('h')
    end=max((i+1 for i,n in enumerate(x) if abs(n)>96),default=0)
    frames=[]
    for p in range(max(0,end-1600),end,160):
        b=x[p:p+160]
        frames.append([round(math.sqrt(sum(v*v for v in b)/len(b))),sum((v<0)!=(w<0) for v,w in zip(b,b[1:]))])
    return dict(end_sample=end,release_rms_zcr=frames)

def run(group,voice,target,*flags,release=0):
    x=say(voice,target)
    check(group,voice,target,x+bytes(release*32),*flags,release=release,**last_frames(x))

for voice in ['Karen','Daniel']:
    for word in ['Stock','Stop']:
        target=', '.join([word]*4)+'. Please listen.'
        for flags in [(),('--no-vad',),('--without-timestamps',)]:
            run('turns',voice,target,'--beam-size','2',*flags)
        run('release',voice,word+'.')
        run('release',voice,word+'.','--no-vad')
    for word,cue in [('Write','Writing and spelling. Write.'),('Right','Navigation. Turn right.'),('Ride','Transportation. Ride.')]:
        for flags in [(),('--prompt',cue)]:
            run('cue',voice,word+'.',*flags)
for voice in ['Samantha','Karen','Daniel','Moira']:
    for word in ['Lift','List','Left']:
        for ms in [0,120,320]:
            run('right',voice,word+'.',release=ms)
for voice,words in [('Daniel','Cool Call Cull'),('Karen','Cool Call Cull'),('Moira','Light Lights Night Nights')]:
    for word in words.split():
        for flags in [(),('--no-vad',)]:
            run('vowel' if voice!='Moira' else 'plural',voice,word+'.',*flags)
for target in ('End.','Send.','N.','S.','U.S.','Save.','Safe.','Save it.','Good bye.','May.'):
    for ms in [0,300]:
        run('fragment','Aman',target,release=ms)
for n in (4,5):
    for rate in (155,175,195):
        target=', '.join(['Do']*n)+'. Please listen.'
        check('interval','Aman',target,say('Aman',target,rate),engine='moon',rate=rate)
for word in ['Wait','Ways','Wakes']:
    for n in [3,4]:
        target=', '.join([word]*n)+'. Wait for me.'
        check('prefix','Daniel',target,say('Daniel',target),engine='moon')
random_source=random.Random(13)
def synth(f):
    return array.array('h',(round(f(i)) for i in range(8000))).tobytes()
click=synth(lambda i:20000 if i==100 else 0)
for label,audio in [('zero',bytes(16000)),('click',click),
                    ('pop',synth(lambda i:12000*math.sin(i*.08)*math.exp(-i/130))),
                    ('chord',synth(lambda i:sum(2300*math.sin(i*hz*math.pi/8000) for hz in (220,277,330))))]:
    for engine in ['tiny','moon']:
        check('nonvoice',label,'',audio,engine=engine)
for voice in ('Samantha','Karen'):
    target='Wait, wait, wait, wait. Wait for me.'
    x=say(voice,target)
    tail=bytes(16000)+clip('Dno')
    for scale in [1,.05]:
        for amplitude in [0,10,30]:
            y=gain(x+tail,scale)
            z=array.array('h',(min(32767,max(-32768,v+random_source.randint(-amplitude,amplitude))) for v in memoryview(y).cast('h'))).tobytes()
            check('floor',voice,target+' No.',z,engine='moon',scale=scale,noise=amplitude)
    check('later',voice,'No. '+target,clip('Dno')+bytes(16000)+x,engine='moon')
    for label,start,prefix in [('click',click,''),('voice',clip('Dno')+bytes(16000),'No. ')]:
        check('transient',label,prefix+'Yes.',start+clip('Syes'),engine='moon')

