"""Focused final checks after the onset and confidence adjustments."""
import array, random
from experiments import check, say, stream
for n in [16799,16800,16801]:
    for word in ['Stop','Lift']:
        a=say('Moira',word+'.')[:2*n].ljust(2*n,b'\0')
        check('cutoff','Moira',word,a)
        stream(word,a,500,n)
rng=random.Random(12)
for name,a in [('silence',bytes(16000)),('click',bytes(4000)+b'\xff\x7f'+bytes(11998)),
               ('hiss',array.array('h',(rng.randrange(-1200,1201) for _ in range(8000))).tobytes()),
               ('breath proxy',array.array('h',(int(rng.randrange(-1200,1201)*max(0,1-abs(i-4000)/1500)) for i in range(8000))).tobytes())]:
    check('noise','synthetic','',a,control=name)
for v,words in [('Samantha',['Lift']),('Moira',['Lift']),('Daniel',['End']),('Aman',['May','Turn','Left','Lift','End','Play'])]:
    for w in words:check('recovered',v,w,say(v,w+'.'))
for v in ['Daniel','Karen']:
    for w in ['Call','Cool','Right','Write','Ride']:
        check('vote',v,w,say(v,w+'.'),*(['--prompt','Navigation. Turn right.'] if w in ['Right','Write','Ride'] else []))
    for w in ['Stop','Stock']:
        # Preserve entire individual attacks up to the midpoint of each
        # intervening gap, independently of the model's transcript.
        phrase=', '.join([w]*4)+'. Please listen.'
        a=say(v,phrase)
        pcm=memoryview(a).cast('h')
        spans=[]
        for i in range(0,len(pcm)-159,160):
            frame=pcm[i:i+160]
            if max(frame)-min(frame)<40: continue
            if not spans or i-spans[-1][1]>=1440: spans.append([i,i+160])
            spans[-1][1]=i+160
        if len(spans)<5: raise ValueError((v,w,spans))
        for i,(begin,end) in enumerate(spans[:4]):
            left=(spans[i-1][1]+begin)//2 if i else 0
            right=(end+spans[i+1][0])//2
            check('isolated-beat',v,w,a[2*left:2*right],beat=i+1,start=left,end=right)

