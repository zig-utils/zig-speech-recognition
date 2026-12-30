"""Run after round10/completion/fixtures.py. Set ASR to the CLI under test."""
import hashlib, itertools, json, statistics, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0,'review/round10')
from speech import cli, model, voices, wav, words, edit
d=Path('zig-out/r11/audio')
def clip(key):
    return (d/(key+'.pcm')).read_bytes()
def say(voice,text):
    return voices.say(1,voice,text)
def spoken(s):
    names='zero one two three four five six seven eight nine ten'.split()
    return [names[int(t)] if t in {str(i) for i in range(len(names))} else t for t in words(s)]
def pattern(ids):
    ids=[k for k,g in itertools.groupby(ids)]
    if None in ids: return None
    labels=list(dict.fromkeys(ids))
    return ''.join(chr(65+labels.index(x)) for x in ids)
def matches(ids,expected):
    return pattern(ids)==pattern(expected)
def cuts(pcm):
    v=memoryview(pcm).cast('h')
    spans=[]
    for i in range(0,len(v)-159,160):
        b=v[i:i+160]
        if max(b)-min(b)<40: continue
        if not spans or i//16-spans[-1][1]>=100: spans.append([i//16,0])
        spans[-1][1]=i//16+10
    return spans
def run(audio,target,*flags,kind,voice,live=False,**extras):
    start=time.monotonic()
    cmd=[cli,'stream' if live else 'transcribe','-m',model,'-t','4']
    cmd+=['--json'] if live else ['-f','verbose_json','--word-timestamps']
    data=subprocess.check_output([*cmd,*flags,'-'],input=audio if live else wav(audio),timeout=240)
    elapsed=round((time.monotonic()-start)*1000)
    if live:
        ev=[json.loads(line) for line in data.splitlines()]
        hyp=''.join(e['confirmed'] for e in ev)
        first=None
        confirmed=''
        last=[]
        revisions=0
        for e in ev:
            confirmed+=e['confirmed']
            partial=spoken(confirmed+' '+e.get('tentative',''))
            if last and partial[:len(last)]!=last: revisions+=1
            last=partial
            if first is None and spoken(confirmed) and spoken(target)[:len(spoken(confirmed))]==spoken(confirmed):
                first=e['cursor_ms']
        extras.update(first_correct_audio_ms=first,first_wall_ms=ev[-1]['first_confirmation_wall_ms'],
                      revisions=revisions,updates=len(ev),revision_rate=revisions/max(1,len(ev)-1))
    else:
        r=json.loads(data)
        hyp=r['text']
        t=r['timings']
        segs=r['segments']
        extras.update({key:t[key] for key in ['command_retries','search_disagreements','count_disagreements','uncertain_commands','expanded_passes','low_confidence_windows','encode_ms','decode_ms','expanded_ms',
            'expanded_encode_ms','expanded_decode_ms','joint_searches','early_boundary_retries',
            'implausible_text_retries','quality_retries','loop_retries','detached_tail_expansions','expanded_sampling_schedules']})
        extras['scores']=[s.get('confidence_logprob') for s in segs]
        if kind=='pair':
            ids=[s.get('speaker') for s in segs]
            times=[s['start']*1000 for i,s in enumerate(segs) if i and ids[i]!=ids[i-1]]
            expected=pattern(voice)
            correct=matches(ids,voice)
            switch_errors=[round(t-extras['boundary_ms']) for t in times]
            # Compare words by speaker under the best one-to-one label assignment.
            ref=[spoken(target)] if voice[0]==voice[1] else [spoken(target.split('.')[0]),spoken(target.split('.',1)[1])]
            groups=[spoken(' '.join(s['text'] for s in segs if s.get('speaker')==k)) for k in dict.fromkeys(ids)]
            n=max(len(groups),len(ref))
            groups+=[[]]*(n-len(groups))
            ref+=[[]]*(n-len(ref))
            # Only one or two non-empty reference tracks.
            k=1 if voice[0]==voice[1] else 2
            speaker_edits=min(sum(edit(ref[i],groups[j]) for i,j in enumerate(p))+sum(len(g) for j,g in enumerate(groups) if j not in p) for p in itertools.permutations(range(n),k))
            extras.update(expected=expected,pattern=pattern(ids),switches_ms=times,switch_errors_ms=switch_errors,
                          order_exact=correct,aligned=correct and all(abs(x)<=250 for x in switch_errors),
                          attributed_edits=speaker_edits,attributed_wer=speaker_edits/max(1,len(spoken(target))))
        if kind=='list':
            bounds=[[round(w['start']*1000),round(w['end']*1000)] for s in segs for w in s.get('words',[])]
            spans=cuts(audio)
            errors=[abs(i-j) for p,q in zip(bounds,spans) for i,j in zip(p,q)] if len(bounds)==len(spans)==6 and spoken(hyp)==spoken(target) else []
            extras.update(acoustic_spans_ms=spans,bounds_ms=bounds,median_error_ms=statistics.median(errors) if errors else None,max_error_ms=max(errors,default=None))
    print(json.dumps(dict(kind=kind,voice=voice,target=target,got=hyp,flags=flags,ms=elapsed,samples=len(audio)//2,
        literal_edits=edit(words(hyp),words(target)),spoken_edits=edit(spoken(hyp),spoken(target)),pcm=hashlib.sha256(audio).hexdigest(),**extras)),flush=True)
assert not matches(['a','b','a'],'AB')
assert matches([9,9,2,0,9],'ABCA')
assert not matches([9,2,None,9],'ABCA')
assert edit(spoken('2 1'),spoken('one two')) and edit(spoken('1'),spoken('one two'))
with tempfile.TemporaryDirectory() as temp:
    voices.d=Path(temp)
    for suite in sys.argv[1:]:
        if suite=='screen':
            for v in ['Samantha','Daniel','Karen']:
                for t in ['Stop.','Stock.','Right.','Ride.','Resume.','Museum.','Fire.','Anna.']:
                    a=say(v,t)
                    for flags in [(),('--beam-size','2'),('--hotword','stop,stock,right,ride')]:
                        run(a,t,*flags,kind='screen',voice=v)
                for t,key in [("Don't, don't, don't, don't. Please listen.",'dont'),('Do, do, do, do. Please listen.','do'),('Write, write, write, write. Please listen.',None),('Turn right. Turn right.','request'),('One, two, three, four, five. Please listen.',None)]:
                    a=clip(v[0]+key) if key else say(v,t)
                    for flags in [(),('--no-dynamic-ctx',),('--beam-size','1'),('--beam-size','3')]:
                        run(a,t,*flags,kind='screen',voice=v)
        elif suite=='extra':
            t='Wait, wait, wait, wait, wait. Wait for me.'
            a=say('Samantha',t)
            for step in [500,1000,5000]:
                run(a,t,'--step-ms',str(step),live=True,kind='six',voice='S')
            for t in ['Go, go, go, go. Please listen.', 'Wait, wait, wait, wait. Please listen.', 'Stop, stop, stop, stop. Please listen.', 'Stock, stock, stock, stock. Please listen.']:
                a=say('Daniel',t)
                for flags in [('--beam-size','2'),('--no-vad',)]:
                    run(a,t,*flags,kind='retry',voice='Daniel')
            for k in ['S','D','K']:
                commands=['yes','no','stop','go','yes','no']
                clips=[clip(k+x) for x in commands]
                width=max(map(len,clips))
                a=b''.join(x.ljust(width,bytes(1)) for x in clips)
                run(a,' '.join(commands),kind='equal-turns',voice=k)
            for speed in [155,195]:
                t='One, two, three. One, two, three.'
                p=voices.d/'list.aiff'
                subprocess.run(['say','-o',p,'-r',str(speed),'-v','Samantha',t],check=True)
                a=subprocess.check_output(['ffmpeg','-v','error','-i',p,'-ar','16000','-ac','1','-f','s16le','-'])
                run(a,t,kind='tempo',voice='S',speed=speed)
        elif suite=='pairs':
            for v in 'SDK':
                tail=clip(v+'request')
                run(tail,'Turn right. Turn right.',kind='standalone',voice=v)
                for n,w in itertools.product([4,5,6],'SDK'):
                    lead=clip(v+'count'+str(n))
                    target=' '.join('one two three four five six'.split()[:n])+'. Turn right. Turn right.'
                    run(lead+clip(w+'request'),target,'--diarize',kind='pair',voice=v+w,boundary_ms=len(lead)/32)
        elif suite=='timing':
            target='one two three one two three'
            for v in 'SDK': run(clip(v+'enum'),target,kind='list',voice=v)
            for step in [500,1000,1700]:
                for label,a,t in [('list-live',clip('Senum'),target),('turns',clip('Syes')+clip('Dno')+clip('Kstop')+clip('Sgo'),'yes no stop go')]:
                    run(a,t,'--step-ms',str(step),kind=label,voice='S' if label=='list-live' else 'SDKS',live=True)
            for length in [14399,14400,14401]:
                a=clip('Syes')+clip('Dno')
                # Complete the same input after a step with the requested tail length.
                pad=(16000-len(a)//2-length)%16000
                run(bytes(2*pad)+a+clip('Kstop')+clip('Sgo'),'yes no stop go','--step-ms','1000',kind='fragment',voice='SDKS',live=True,fragment=length)
        elif suite=='padding':
            for key in ['Kmuseum','Kresume']:
                a=clip(key)
                for total,off in [(len(a)//2,0),(63999,16000),(64000,16000),(64001,16000),*[(64000,n) for n in (1,79,159,161)]]:
                    run(bytes(2*off)+a+bytes(2*(total-off)-len(a)),key[1:],kind='padding',voice=key[0],offset=off)
        elif suite=='controls':
            for voice in ['Samantha','Daniel','Karen']:
                for target in ['Fire.','Fire. Fire.','Turn right. Turn right.','Turn right. Turn right. Turn right.', 'Wait, wait, wait, wait. Wait for me.', 'Wait, wait, wait, wait, wait. Wait for me.']:
                    args=['--beam-size','2'] if target.startswith('Fire') else ['--beam-size','3'] if target.startswith('Turn') else []
                    run(say(voice,target),target,*args,kind='control',voice=voice)
                for target in ['Write.','Right.']:
                    run(say(voice,target),target,'--prompt','Writing and spelling. Write.' if target=='Write.' else 'Navigation. Turn right.',kind='context',voice=voice)
        elif suite=='heldout':
            for voice in ['Aman','Moira']:
                for target in ['Alice.','Maya.','Anna.','Right.','Ride.','Stock.','Stop.',"Don't, don't, don't, don't. Please listen.",'Do, do, do, do. Please listen.']:
                    a=say(voice,target)
                    run(a,target,kind='heldout',voice=voice)
                    if target in ['Right.','Ride.','Stop.','Stock.']: run(a,target,'--hotword','right,ride,stop,stock',kind='heldout',voice=voice)
        else: raise ValueError(suite)
