"""Additional cross-channel regression checks. ASR must point to the built binary."""
import json, sys, subprocess, tempfile, os
from pathlib import Path
sys.path.insert(0,'review/round12')
from experiments import model, say, wav
cli=Path(os.environ['ASR']).resolve()
fixture=Path('zig-out/r9/synthetic.bin').resolve()
results={}
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    x=say('Samantha','Please listen.')
    (d/'a.wav').write_bytes(wav(x))
    def call(*args,ok=True,pcm=b''):
        p=subprocess.run([cli,*args],input=pcm,cwd=d,capture_output=True,timeout=90)
        assert (p.returncode==0)==ok,(args,p.returncode,p.stderr[:230])
        return p.stdout.decode(),p.stderr.decode()
    def lines(s):
        return list(map(json.loads,s.splitlines()))
    for words in (False,True):
        for suppressed in (False,True):
            flags=(['--word-timestamps'] if words else [])+(['--without-timestamps'] if suppressed else [])
            out,_=call('transcribe','-m',Path(model).resolve(),'-t','2','-f','verbose_json',*flags,'a.wav')
            segs=json.loads(out)['segments']
            assert segs and all(s['end']>s['start'] for s in segs)
            assert any(s.get('words') for s in segs)==words
            results[f'alignment {words} suppression {suppressed}']=[[s['start'],s['end'],len(s.get('words',[]))] for s in segs]
    base=['transcribe','-m',fixture]
    keep=d/'keep.jsonl'
    keep.write_text('original')
    out,err=call(*base,'-f','jsonl','--jsonl-envelope','-o',keep,'a.wav','bad.wav','a.wav','a.wav',ok=False)
    assert not out and keep.read_text()=='original'
    batch=lines(err)
    assert [r['index'] for r in batch if r['type']=='skipped']==[2,3] and batch[-1]['rolled_back']
    results['rollback']=batch
    out,err=call(*base,'--json','--jobs','3','--output-dir','out','bad.wav','a.wav','bad2.wav',ok=False)
    batch=lines(err)
    assert [r['index'] for r in batch if r['type']=='error']==[0,2] and batch[-1]['failed']==2
    results['parallel']=batch
    for seed in ['-1',str(2**64-1),str(2**64)]:
        ok=int(seed)==2**64-1
        for flags in [[],['--json']]:
            _,err=call(*base,*flags,'--seed',seed,'a.wav',ok=ok)
            if not ok:
                assert 'seed' in err
                if flags: lines(err)
        results['seed '+seed]=ok
    out,err=call(*base,'--stats','--jobs','17','--json','a.wav')
    results['serial']=lines(err)[0]
    assert results['serial']['limit']=='single_input'
    for endpoint in ['fixed','adaptive']:
        for level in ['0.00001','0.05']:
            pcm=bytes([16,0])*16000
            out,err=call('stream','-m',fixture,'--json','--endpoint',endpoint,'--step-ms','100','--silence-rms-threshold',level,'--silence-commit-ms','125','-',pcm=pcm)
            records=lines(out)
            assert records[-1]['cursor_ms']==1000
            results[endpoint+' '+level]=[v['reason'] for v in records]
        _,err=call('stream','-m',fixture,'--json','--endpoint',endpoint,'--silence-commit-ms','0','-',pcm=bytes(16000))
        assert lines(err)[0]['warning']['kind']=='EndpointsDisabled'
    for profile in ['technical','spoken','spoken_dmy']:
        out,_=call('eval','--json','--profile',profile,'--language','en','--ref','x != y','--hyp','x = y')
        results[profile]=json.loads(out)
print(json.dumps(results,indent=2,ensure_ascii=False))
