"""Run from the repository root after fixtures.py. ASR selects the CLI."""
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,'review/round10')
from speech import voices, silence, test
tmp=tempfile.TemporaryDirectory()
voices.d=Path(tmp.name)
d=Path('zig-out/r11/audio')

def clip(key):
    return (d / (key + '.pcm')).read_bytes()

yes,no,stop,go=map(clip, ['Syes','Dno','Kstop','Sgo'])
dense={'ynyn':(yes+no)*2, 'mixed':yes+stop+no+go+stop+yes}
for suite in sys.argv[1:]:
    if suite=='pairs':
        for n in [6,5,4]:
            for v in 'SDK':
                lead=clip(v+'count'+str(n))
                for w in 'SDK':
                    test(f'{v}{n}{w} {len(lead)/32}',lead+clip(w+'request'),'q8','--diarize')
    elif suite=='return':
        for v in 'SDK':
            j,k='SDK'.replace(v,'')
            test(v+' return',clip(v+'yes')+clip(j+'no')+clip(k+'stop')+clip(v+'go'),'q8','--diarize')
        for key,x in dense.items():
            test(key,x,'q8','--diarize')
    elif suite=='moon':
        for v in 'SDK':
            for word in ['dont','short','do']:
                test(v+word,clip(v+word),'moon')
    elif suite=='commands':
        for word in ['Kresume','Kmuseum','Sride','Sright']:
            for pad in [0,200,700,1200]:
                test(f'{word} {pad}',silence(pad)+clip(word)+silence(pad))
    elif suite=='lists':
        for v in 'SDK':
            test(v+'enum',clip(v+'enum'))
    elif suite=='edges':
        for text in ["Don't, don't, don't, don't. Please listen.",'Wait, wait, wait, wait. Wait for me.', 'One, two, three. One, two, three.']:
            x=voices.say(1,'Samantha',text)
            for flags in [[],['--step-ms','500'],['--step-ms','5000']]:
                test(text,x,'live',*flags)
    elif suite=='live':
        for key,x in dense.items():
            test(key,x,'live','--step-ms','500')
    elif suite=='suffix':
        for cmd in ['Right','Stop','Left','Go','Wait']:
            text=', '.join([cmd]*4)+'. Please listen.'
            x=voices.say(1,'Daniel',text)
            for opts in [['--beam-size','2'],['--no-vad']]:
                test(text,x,'q8',*opts)
        for text in ['Turn left. Turn left. Turn right. Turn right.', 'Left, right, left, right. Turn left.', 'Wait, wait, wait, wait. Wait for me.', 'Stop. Stop. Stop the car.']:
            test(text,voices.say(1,'Samantha',text))
    else:
        raise ValueError(suite)
