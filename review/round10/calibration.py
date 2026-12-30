"""Voice-pair, confidence and repeated-request calibration using local voices."""
import argparse
import hashlib
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from speech import cli, model, voices, wav, silence, words, edit


def recognize(audio, *flags, live=False):
    start = time.monotonic()
    command = [cli, 'stream' if live else 'transcribe', '-m', model, '-t', '4']
    command += ['--json'] if live else ['-f', 'verbose_json', '--word-timestamps']
    output = subprocess.check_output([*command, *flags, '-'], input=audio if live else wav(audio), timeout=180)
    if live:
        events = [json.loads(line) for line in output.splitlines()]
        result = dict(text=''.join(e['confirmed'] for e in events), first_ms=events[-1]['first_confirmation_wall_ms'])
    else:
        result = json.loads(output)
    result['ms'] = (time.monotonic()-start)*1000
    return result


def report(kind, audio, **data):
    print(json.dumps(dict(kind=kind, pcm=hashlib.sha256(audio).hexdigest(), **data)), flush=True)


def lexical(audio, voice, target, *flags):
    r = recognize(audio, *flags)
    t = r['timings']
    errors = edit(words(target),words(r['text']))
    report('lexical', audio, voice=voice, target=target, flags=flags, got=r['text'], errors=errors,
           missed=bool(errors and not t['low_confidence_windows']), warnings=t['low_confidence_windows'],
           confidence=[s.get('confidence_logprob') for s in r['segments']], recovery=t['expanded_ms'],
           spans=[[s["start"],s["end"]] for s in r["segments"]], words=[s.get('words') for s in r['segments']])


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--commands-only', action='store_true', help='Run paired words on one voice for a quick check')
parser.add_argument('--screening', action='store_true', help='Test all command and phrase pairs without padding or diarization')
args = parser.parse_args()

with tempfile.TemporaryDirectory() as tmp:
    voices.d=Path(tmp)
    names=['Samantha','Daniel','Karen']
    def say(v,t):
        return voices.say(1,v,t)
    targets = ['Stop.', 'Stock.', 'Right.', 'Ride.', 'Resume.', 'Museum.', 'Fire.', 'Anna.']
    for v in (names[:1] if args.commands_only else names):
        for target in (targets[:6] if args.commands_only else targets):
            audio=say(v,target)
            for flags in [(),('--beam-size','2'),('--hotword','stop,stock,right,ride')]:
                lexical(audio,v,target,*flags)
            if args.commands_only or args.screening:
                continue
            for pad in [200,700,1200]:
                lexical(silence(pad)+audio+silence(pad),v,target)
        if args.commands_only:
            continue
        for text in ["Don't, don't, don't, don't. Please listen.", "Do, do, do, do. Please listen.",
                     "Write, write, write, write. Please listen.", "Turn right. Turn right.",
                     "One, two, three, four, five. Please listen."]:
            audio=say(v,text)
            for flags in [(),('--no-dynamic-ctx',),('--beam-size','1'),('--beam-size','3')]:
                lexical(audio,v,text,*flags)
        if args.screening:
            continue
        for other in names:
            for n in [4,5,6]:
                left=say(v,', '.join(['One','two','three','four','five','six'][:n])+'.')
                audio=left+say(other,'Turn right. Turn right.')
                result=recognize(audio,'--diarize')
                segments=result['segments']
                ids=[s.get('speaker') for s in segments]
                switches=[s['start'] for i,s in enumerate(segments) if i and ids[i]!=ids[i-1]]
                report('pair',audio,left=v,right=other,count=n,ids=ids,expected_cut=len(left)/32000,
                       switches=switches,cut_error_ms=round(switches[0]*1000-len(left)/32) if switches else None,
                       exact=len(set(ids)-{None})==1+(v!=other),stats=result.get('speaker_stats'),text=result['text'])
        others=[x for x in names if x!=v]
        audio=say(v,'Yes.')+say(others[0],'No.')+say(others[1],'Stop.')+say(v,'Go.')
        r=recognize(audio,'--diarize')
        report('return',audio,voice=v,segments=[(s['text'],s.get('speaker')) for s in r['segments']],stats=r.get('speaker_stats'))
        for step in (500,1700,3000):
            runs=[recognize(audio,'--step-ms',str(step),live=True) for _ in range(3)]
            report('live',audio,voice=v,step=step,median_ms=statistics.median(s['ms'] for s in runs),
                   texts=[s['text'] for s in runs],first_ms=[s['first_ms'] for s in runs])
