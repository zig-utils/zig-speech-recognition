"""Cross-check the published observations against the saved responses."""
import collections
import json
import statistics
from pathlib import Path

d = Path(__file__).resolve().parent
root = d.parents[1]
rows = [line.split('|') for line in (d/'rows.txt').read_text().splitlines()]
assert all(len(row) == 6 for row in rows)
assert len(set(row[3] for row in rows)) == len(rows) == 138
assert collections.Counter(row[0][0] for row in rows) == {'0':1, '1':26, '2':100, '3':11}
assert len(set(row[0][2:] for row in rows)) == 22
assert sum(row[1] != '-' for row in rows) == 97
for key, log, refs, *_ in rows:
    if log != '-':
        assert (d/(log+'.txt')).stat().st_size > 0
    for loc in refs.split():
        path, n = loc.split(':')
        if '.' not in path:
            path = 'src/'+path+'.zig'
        assert (root/path).read_text().splitlines()[int(n)-1].strip(), loc

def responses(name, count):
    data = list(map(json.loads, (d/(name+'.jsonl')).read_text().splitlines()))
    assert len(data) == count and all('error' not in r for r in data)
    return data

speech = responses('speech',120)
for mode, edits, exact, median in [('q8',17,11,188),('q5',15,13,221.5),('full',16,15,1347),('live',19,14,423),('moon',13,16,133.5)]:
    subset = [r for r in speech if r['mode'] == mode]
    assert len(set(r['case'] for r in subset)) == 24
    assert sum(r['n'] for r in subset) == 237
    assert sum(r['edits'] for r in subset) == edits
    assert sum(r['edits']==0 for r in subset) == exact
    observed = statistics.median(r['ms'] for r in subset)
    if observed != median:
        print('Timing changed since review', mode, observed, 'ms')

turns = responses('turns',54)
assert sum(bool(r['text'].strip()) for r in turns if r['case'].startswith('tone')) == 7
words_checked = 0
for r in turns:
    if r['mode'] == 'live':
        continue
    for seg in r['data']['segments']:
        words = seg.get('words', [])
        if not words:
            continue
        assert all(seg['start'] <= w['start'] < w['end'] <= seg['end'] for w in words)
        assert ''.join(seg['text'].split()) == ''.join(''.join(w['word'] for w in words).split())
        words_checked += 1
assert words_checked == 60
endpoint = responses('endpoint',28)
ab = [r for r in endpoint if r['case']=='ab']
assert len(ab) == 16 and all(r['n']==22 for r in ab)
assert collections.Counter(r['edits'] for r in ab) == {13:12,6:4}
for r in ab:
    default = r['flags'][-1] == '1200'
    assert ('green' in r['text'].lower()) == default
    assert r['edits'] == (6 if default else 13)
assert all(r['edits']==1 for r in endpoint if r['case']!='ab')

wave = (d/'wave.txt').read_text().splitlines()
assert len(wave)==30
assert all(r.count(', 0.0)')==3 and '0 {"text":""}' in r for r in wave[:6])
assert all('0 {"text":"The quick' in r for r in wave[6:24])
assert all('InvalidAudio' in r for r in wave[24:])
assert 'after redirected b\'The quick-brown' in (d/'cli.txt').read_text()
train = (d/'train.txt').read_text().splitlines()
assert train[0].split()[-1] == train[1].split()[-1] != train[3].split()[-1]
assert train[5].startswith('same file 1') and train[6].startswith('same samples, changed metadata 0')
for name,n in [('score',80),('api',37),('media',7),('contact',52),('contention',6)]:
    assert len((d/(name+'.txt')).read_text().splitlines()) == n
print('Checked ranked inputs, source locations, evidence links and reported experiment totals.')
