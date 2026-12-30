"""Check the saved completion captures and derive results.json without inference."""
import json
import re
from pathlib import Path

root = Path(__file__).parent / 'after'


def read(name, count):
    rows = [json.loads(line) for line in (root / (name + '.jsonl')).read_text().splitlines()]
    assert len(rows) == count, name
    return rows


def tokens(text):
    return re.findall('[a-z0-9]+', text.lower().replace("'", '').replace('’', ''))


def metrics(rows):
    good = [row for row in rows if row['exact']]
    bad = [row for row in rows if not row['exact']]
    return dict(total=len(rows), correct=len(good),
                warned_errors=sum(row['warning'] > 0 for row in bad),
                warned_matches=sum(row['warning'] > 0 for row in good),
                blank=sum(not row['got'].strip() for row in rows))


before, after = read('../../round11/completion/after', 260), read('speech', 260)
fields = 'kind voice target flags rate pad engine pcm samples'.split()
for a, b in zip(before, after):
    assert all(a[k] == b[k] for k in fields) and a['samples'] >= 2400
    assert re.fullmatch('[0-9a-f]{64}', a['pcm'])
    for row in (a, b):
        assert row['exact'] == (tokens(row['target']) == tokens(row['got']))
        assert len(row['scores']) == row['segments']

results = {}
for kind, n, floor in [('single', 94, 74), ('prompt', 10, 8), ('pairs', 20, 17),
                       ('clauses', 6, 4), ('polarity', 60, 39), ('novel', 70, 42)]:
    old, new = [[row for row in run if row['kind'] == kind] for run in (before, after)]
    assert len(new) == n
    results[kind] = dict(before=metrics(old), after=metrics(new))
    assert metrics(new)['correct'] >= max(floor, metrics(old)['correct'])
    assert all(b['exact'] for a, b in zip(old, new) if a['exact'])
    if kind == 'single':
        assert all(b['exact'] or b['warning'] for b in new)

reg = read('voice', 82)
for kind, n in [('pair', 27), ('control', 18), ('standalone', 3), ('list', 3),
                ('list-live', 3), ('turns', 3), ('fragment', 3), ('padding', 16), ('context', 6)]:
    subset = [x for x in reg if x['kind'] == kind]
    assert len(subset) == n
    if kind not in ('padding', 'context'):
        assert all(x['spoken_edits'] == 0 for x in subset)
    if kind == 'pair':
        assert all(x['aligned'] and x['order_exact'] and not x['attributed_edits'] for x in subset)
        assert max(abs(v) for x in subset for v in x['switch_errors_ms']) <= 10
    if kind == 'list':
        assert all(len(x['bounds_ms']) == 6 and x['max_error_ms'] <= 10 for x in subset)
    results[kind + '_controls'] = dict(total=n, correct=sum(not x['spoken_edits'] for x in subset))
previous = [json.loads(line) for line in (root.parent.parent / 'round11/completion/regression.jsonl').read_text().splitlines()]
for kind in ('pair', 'list', 'control', 'turns', 'list-live'):
    def keys(run):
        return [(x['target'], x['pcm'], x['flags']) for x in run if x['kind'] == kind]
    assert keys(previous) == keys(reg)
results['list_max_error_ms'] = [x['max_error_ms'] for x in reg if x['kind'] == 'list']
reference = read('reference', 42)
for row in reference[:9]:
    expected = next(text for tag, text in [('dont', 'dont dont dont dont please listen'),
        ('short', 'dont dont please dont'), ('do', 'do do do do please listen')] if row[0][1:] == tag)
    assert tokens(row[5]) == expected.split()
assert all(isinstance(row[5], str) for row in reference)
for row, pattern in zip(reference[23:28], ['ABCA'] * 3 + ['ABAB', 'ABCABA']):
    ids = [seg[2] for seg in row[6]]
    assert None not in ids
    speakers = list(dict.fromkeys(ids))
    assert ''.join(chr(65 + speakers.index(label)) for label in ids) == pattern

def spoken(text):
    names = {'1': 'one', '2': 'two', '3': 'three'}
    return [names.get(t, t) for t in tokens(text)]


expected = {'ynyn': 'Yes no yes no', 'mixed': 'Yes stop no go stop yes'}
for voice in 'SDK':
    expected[voice + ' return'] = 'Yes no stop go'
    expected[voice + 'enum'] = 'One two three one two three'
errors = [i for i, row in enumerate(reference[9:], 10)
          if spoken(row[5]) != spoken(expected.get(row[0], row[0]))]
assert set(errors) <= {31, 32}, errors
results['reference'] = dict(matches=len(reference) - len(errors), mismatched_rows=errors, speaker_patterns=5)
beats = read('beats', 18)
assert all(not row['missed'] and (not row['cap'] or max(row['widths']) <= row['cap']) for row in beats)
results['beat_matches'] = sum(row['edits'] == 0 for row in beats)
assert results['beat_matches'] >= 16
parity = read('parity', 36)
assert all(row['sameCount'] for row in parity)
assert len({(row['key'], row['input']) for row in parity}) == 36
assert len({row['key'] for row in parity}) == len({row['input'] for row in parity}) == 6
assert len({(row['key'], row['pcm']) for row in parity}) == 6

from statistics import median
from math import ceil

def summary(xs):
    xs=sorted(xs)
    return dict(count=len(xs),median=median(xs),p95=xs[ceil(len(xs)*.95)-1])

def by_group(rows, key):
    return [r for r in rows if r['group']==key]

extra=read('experiments',407)
assert not [r for r in extra if 'error' in r]
for key in ('contrast','prompt','activity','onset','partition','rhythm'):
    rows=by_group(extra,key)
    results[key+'_experiment']=dict(total=len(rows),correct=sum(x['exact'] for x in rows))
for key, expected in [('list','one two three one two three'),('turns','yes no stop go'),('fragment','yes no stop go')]:
    rows=[x for x in by_group(extra,'live') if x['clip']==key]
    assert len(rows)==(3 if key=='fragment' else 9)
    for row in rows:
        assert spoken(row['got'])==expected.split()
        committed=[]
        for timestamp,piece in row['confirmations']:
            committed.extend(spoken(piece))
            assert committed==expected.split()[:len(committed)]
    for step in sorted({x['step'] for x in rows}):
        tests=[x for x in rows if x['step']==step]
        results[key+str(step)]=dict(ms=summary([x['ms'] for x in tests]),
            frames=[sum(y[2] for y in x['work']) for x in tests],hits=[sum(y[3] for y in x['work']) for x in tests],
            first_tentative=[x['tentative'] for x in tests],first_confirmed=[x['confirmations'][0][0] for x in tests],
            revisions=[len(x['revisions']) for x in tests])
for k in (4,5):
    rows=[x for x in by_group(extra,'rhythm') if x['beats']==k]
    assert len(rows)==18
    results['rhythm'+str(k)]=dict(correct=sum(x['exact'] for x in rows),
        prefix=sum(tokens(x['got'])[:-2]==['do']*k for x in rows),
        closing=sum(tokens(x['got'])[-2:]==['please','listen'] for x in rows))
rows=by_group(extra,'splice')
assert len(rows)==6
results['splices']=[]
for row in rows:
    ws=row['words']
    labels=[w[-1] for w in ws]
    changes=[i for i in range(1,len(ws)) if labels[i]!=labels[i-1]]
    results['splices'].append(dict(boundary=row['boundary'],gain=row['gain'],switches=len(changes),
        correct_words=sum(v==('SPEAKER_00' if i<4 else 'SPEAKER_01') and tokens(w[0])==[expected]
                          for i,(w,v,expected) in enumerate(zip(ws,labels,'1 2 3 4 turn right turn right'.split()))),
        extra_words=max(len(ws)-8,0),
        first_change_ms=ws[changes[0]][1]*1000 if changes else None))
results['connected_lists']=[]
for row in read('boundaries',2):
    w=row['words']
    r=dict(voice=row['voice'],tokens=len(w))
    if len(w)==6:
        for key,k in [('onset',0),('offset',1)]:
            r[key]=summary([abs(round(x[1+k]*1000)-y[k]) for x,y in zip(w,row['labels_ms'])])
    results['connected_lists'].append(r)

profile=[line.split('\t') for line in (root/'profile.txt').read_text().splitlines()]
assert profile[0][0]=='hints' and profile[0][1]==profile[0][2]
results['short_step']=[]
for step in (500,1000,1700):
    for first in (300,step):
        rows=[r for r in profile if r[0] in ('step','flush') and r[1:3]==[str(step),str(first)]]
        results['short_step'].append(dict(first=first,step=step,tentative=next((int(x[3]) for x in rows if x[5]),None),
            confirmed=next((int(x[3]) for x in rows if x[4]),None),words=spoken(' '.join(x[4] for x in rows))))
runs={}
for setting in ['true','false']:
    rows=[r for r in profile if r[0]=='command' and r[2]!='0' and r[3]==setting]
    assert len(rows)==16
    times=[float(r[4]) for r in rows]
    runs[setting]=dict(ms=summary(times),total=sum(times),passes=sum(int(r[5]) for r in rows),
        correct=sum(tokens(r[6])==[['may'],['may'],['light'],['call']][int(r[1])-1] for r in rows))
delta=runs['true']['total']-runs['false']['total']
results['expansion']=dict(runs=runs,added_ms=delta,
    extra_correct_per_second=1000*(runs['true']['correct']-runs['false']['correct'])/delta if delta>0 else None)
repeats=read('repeats',20)
results['repetitions']=dict(windows=sum(r['windows'] for r in repeats), events=sum(r['stats'].get('warning_events',0) for r in repeats),
    wait_warned=sum(r['windows']>0 and r['target'].startswith('Wait') for r in repeats))
final=read('recheck',51)
assert all('error' not in x for x in final)
for word in ['Stop','Lift']:
    for kind in ('cutoff','live'):
        rows=[r for r in by_group(final,kind) if r.get('clip',r.get('target'))==word]
        assert len(rows)==3 and len({r['got'] for r in rows})==1
assert all(not r['got'] and not r['stats'].get('recovered_short') for r in by_group(final,'noise'))
for row in by_group(final,'recovered'):
    match=next(x for x in after if x['kind']=='novel' and x['pcm']==row['sha'])
    assert match['got']==row['got']
for name in ['Stop','Stock']:
    selected=[r for r in by_group(final,'isolated-beat') if r['target']==name]
    results['beat_'+name]=dict(total=len(selected),correct=sum(r['exact'] for r in selected))
(root/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
print('Verified speech replays, controls, paired profiles and recording identities.')
