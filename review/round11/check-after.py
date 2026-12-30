"""Check evidence against Round 11. Run after the recorded probes and summarize.py."""
import csv, json, re
from pathlib import Path
root=Path(__file__).resolve().parents[2]
d=Path(__file__).resolve().parent
a=d/'after'
def rows(name):
    return [json.loads(line) for line in (a/(name+'.jsonl')).read_text().splitlines()]
findings=list(csv.reader((d/'findings.csv').open()))[1:]
assert [int(r[0]) for r in findings]==list(range(1,206))
out=(a/'probe.txt').read_text().splitlines()
policy=[r.split('\t') for r in (a/'policies.txt').read_text().splitlines()]
assert len(out)==252 and len(policy)==196
assert all(r[3].startswith('0/') for r in policy)
assert sum(int(r[3].split('/')[1]) for r in policy)==15622
for rank,_,area,title,_,ref,*_ in findings:
    if area not in ('Language','Scoring','Redaction'): continue
    i=int(re.search(r':(\d+)',ref)[1])
    fields=out[i-1].split('\t')
    if area in ('Language','Scoring'):
        different=i in {1,2,4,6,9,13,19,20,22,23,24,141}
        assert fields[5]==str(not different).lower(), (rank,title,fields)
    else:
        for j in ([i,231] if rank=='20' else [i]):
            expected=out[j-1].split('\t')
            for case in policy[(j-142)*2:(j-141)*2]:
                assert case[1]==expected[2]
                if rank in ('76','77','84'):
                    assert case[2].startswith(case[1]),case
                else:
                    assert '[REDACTED:'+expected[1].upper()+']' in case[2],case
                    assert re.findall(r'\d',case[2])==(['2'] if rank=='10' else []),case
            if rank not in ('76','77','79','82','84'):
                assert all('[REDACTED:' in x for x in expected[3:]),expected
assert len(rows('bindings'))==61 and len(rows('interfaces'))==103
assert len(rows('load'))==12
assert len(rows('parity'))==36
assert all(x['sameCount'] for x in rows('parity'))
assert len(rows('beats-final'))==18
for x in rows('beats-final'):
    assert not x['missed'] and (not x['cap'] or max(x['widths'])<=x['cap']),x
clauses=rows('clauses')
assert len(clauses)==6
assert len({(c['voice'],c['target']) for c in clauses})==6
original=next(c for c in clauses if c['voice']=='Samantha' and c['target'].lower().count('wait')==5)
assert original['exact'] and len(original['parts'])==2,original
sweep=rows('polarity')
assert len(sweep)==48 and all(r['exit_code']==0 and not r['opposite'] for r in sweep)
assert sum(r['exact'] for r in sweep)>=31
repeat=rows('polarity-repeat')
assert len(repeat)==len(sweep)
for before,after in zip(sweep,repeat):
    assert after['exit_code']==0
    assert all(before[k]==after[k] for k in ('voice','rate','lead','tail','target'))
    if before['pcm']==after['pcm']: assert after['exact'] or before['text']==after['text'],after
print('Repeated Moonshine sweep',sum(r['exact'] for r in repeat),'exact of',len(repeat),
      'with',sum(r['opposite'] for r in repeat),'containing an opposite token')
live=rows('replay-final')
assert len(live)==42
for r in live[:9]:
    tokens=re.findall("[a-z]+",r[5].lower().replace("'",""))
    if r[0].endswith('short'): assert tokens==['dont','dont','please','dont'],r
    if r[0].endswith('dont'): assert tokens==['dont']*4+['please','listen'],r
    if r[0].endswith('do'): assert tokens==['do']*4+['please','listen'],r
for r in live[9:15]:
    match='wait' if r[0].startswith('Wait') else 'dont'
    assert r[5].lower().replace("'","").count(match)==(5 if match=='wait' else 4),r
for r in live:
    if r[0].startswith('Stop,') and 'stock' in r[5].lower(): assert r[8][-1]>0,r
for x in rows('voice'):
    if x['kind'] in ['fragment','turns','list-live','list','control']: assert x['spoken_edits']==0,x
    if x['kind']=='list': assert x['median_error_ms'] is not None
assert len(rows('voice'))==108
assert sum(r['kind']=='control' for r in rows('voice'))==18
screen=rows('screen')
assert len(screen)==148,len(screen)
causes=['quality_retries','early_boundary_retries','implausible_text_retries','loop_retries','detached_tail_expansions']
for x in rows('voice')+screen:
    if 'expanded_passes' in x:
        assert sum(x[k] for k in causes)==x['expanded_passes'],x
        assert x['expanded_encode_ms']>=0 and x['expanded_decode_ms']>=0
for target in ['museum','resume']:
    padded=[x for x in rows('voice') if x['kind']=='padding' and x['target'].lower()==target]
    assert len(padded)==8 and len({x['got'] for x in padded})==1,padded

for target,count in [('Stock.',3),('Turn right. Turn right.',4)]:
    cases=[x for x in screen if x['voice']=='Karen' and x['target']==target]
    assert len(cases)==count
    for x in cases:
        if x['spoken_edits']: assert target=='Stock.' and x['low_confidence_windows'],x
repeated=[x for x in screen if x['target'].startswith('Stop, stop,')]
assert len(repeated)==2 and all(not x['spoken_edits'] or x['low_confidence_windows'] for x in repeated)
for x in screen:
    if x['kind']=='six': assert x['spoken_edits']==0
    if x['kind']=='screen' and x['voice']=='Daniel' and (x['target'].startswith("Don't") and x['flags'] in [[],['--no-dynamic-ctx']] or x['target'].startswith('Do,') and x['flags']==['--beam-size','1']):
        assert x['spoken_edits']==0,x
summary=json.loads((a/'summary.json').read_text())
assert summary['pairs']['total']==27 and len(summary['returns'])==5
runs=rows('optimizer')
assert len(runs)==6 and {(x['mode'],x['round']) for x in runs}=={(m,i) for m in ('before','after') for i in range(3)}
assert len({x['loss'] for x in runs})==1 and all(x['steps']==4 for x in runs)
training=(a/'train.txt').read_text().splitlines()
completed=json.loads(next(x for x in training if x.startswith('completed 0 ')).split(' ',2)[2])
assert completed['tokens_this_run']==0 and completed['cumulative_tokens']==completed['supervised_tokens']>0
table=list(csv.DictReader((d/'implementation.csv').open()))
assert len(table)==205
for finding,record in zip(findings,table):
    assert record['Rank']==finding[0] and record['Finding']==finding[3]
    for key in ['Source','Verification']:
        for name in record[key].split(' '):
            assert (root/name.split('#')[0]).is_file(), name
print('205 ranked records checked. All scored contrasts and equivalences, 196 masking cases and 15,622 chunk schedules passed.')
print('Speech controls, native input counts, queue accounting fixtures and completed checkpoint counters passed.')
