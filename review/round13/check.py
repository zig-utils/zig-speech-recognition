"""Recreate the review from local captures. No speech models required."""
from collections import Counter
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import runpy
from urllib.parse import urlsplit

root = Path('review/round13')
old = root.parent/'round12'/'after'


def rows(name, count, directory=root):
    data = [json.loads(line) for line in (directory/(name+'.jsonl')).read_text().splitlines()]
    assert len(data) == count, (name, len(data))
    return data


def tokens(s):
    return re.findall('[a-z0-9]+', s.lower().replace("'", '').replace('’', ''))


def metrics(items):
    return dict(total=len(items), exact=sum(r['exact'] for r in items),
                prior_exact=sum(tokens(r['prior']) == tokens(r['target']) for r in items),
                warned_errors=sum(not r['exact'] and r['warning'] > 0 for r in items),
                warned_correct=sum(r['exact'] and r['warning'] > 0 for r in items),
                empty=sum(not r['got'].strip() for r in items))


silence, *data = rows('speech', 273)
assert silence['windows']['discards'] == [dict(start_sample=0, samples=16000, reason='silent')]
assert silence['got'] == '' and not silence['warning']
parts, main = data[:12], data[12:]
prior_parts = [r for r in rows('experiments',407,old) if r['group']=='partition']
assert len(prior_parts) == len(parts)
for before, after in zip(prior_parts, parts):
    assert [before[k] for k in ('sha','gap','voice','got','target')] == [after[k] for k in ('pcm','gap','voice','prior','target')]
for n, (before, after) in enumerate(zip(rows('speech',260,old), main),1):
    assert n == after['row'] and before['got']==after['prior']
    assert all(before[k] == after[k] for k in ('pcm','kind','voice','target'))
    assert after['exact'] or not before['exact'], n
for r in data:
    assert (tokens(r['target']) == tokens(r['got'])) == r['exact']
    assert all(0 <= a <= b for a,b in r['spans'])
    assert len(r['spans']) == len(r['reasons'])
    assert bool(r['warning']) == any(r['reasons'])
    w = r['windows']
    assert len(w.get('discards',[])) == min(8, w.get('discarded_windows',0))
results = dict(speech=metrics(main), boundaries=metrics(parts),
               groups={kind: metrics([r for r in main if r['kind']==kind]) for kind in sorted(set(r['kind'] for r in main))})
assert results['speech'] == dict(total=260, exact=190, prior_exact=189, warned_errors=69, warned_correct=137, empty=0)
assert results['boundaries']['exact'] == 8 and results['boundaries']['prior_exact'] == 2
assert [r['row'] for r in main if not r['exact'] and not r['warning']] == [114]
assert all(r['reasons']==[4] for r in main[185:190])
assert main[246]['windows']['retry_count']==1 and main[246]['reasons'][0] & 32
def speech_words(text):
    return [dict(zip('1234', ['one','two','three','four'])).get(t,t) for t in tokens(text)]


def stream_key(r):
    return r['clip'], r['step'], r['trial']


streams = rows('streams',27)
earlier = rows('experiments',407,old)
old_live = {stream_key(r):r for r in earlier if r['group']=='live'}
live = [r for r in streams if r['group']=='live']
assert len(live) == len(set(map(stream_key,live))) == 21
results['streaming'] = dict(trials=len(live), first_confirmation_changes=[], text_changes=[])
for r in live:
    key = stream_key(r)
    before = old_live[key]
    expected = ('one two three one two three' if r['clip']=='list' else 'yes no stop go').split()
    confirmed = []
    cursor = 0
    for when, text in r['confirmations']:
        assert when >= cursor
        cursor = when
        confirmed.extend(speech_words(text))
        assert confirmed == expected[:len(confirmed)]
    assert confirmed == speech_words(r['got']) == expected
    if before['got'] != r['got']:
        results['streaming']['text_changes'].append(key)
    if r['confirmations'][0][0] != before['confirmations'][0][0]:
        results['streaming']['first_confirmation_changes'].append(key)
    for field in ('tentative','confirmations','work'):
        assert r[field] == before[field], (key,field)
assert not results['streaming']['text_changes']
old_mixes = {r['sha']:r for r in earlier if r['group']=='splice'}
mixes = [r for r in streams if r['group']=='splice']
assert len(mixes) == len(old_mixes) == 6
results['mixed_turns'] = dict(matches=0, changed=0)
for r in mixes:
    before = old_mixes[r['sha']]
    results['mixed_turns']['matches'] += speech_words(r['got']) == speech_words(r['target'])
    results['mixed_turns']['changed'] += r['got'] != before['got']

assert results['mixed_turns'] == dict(matches=5, changed=0)
reference = rows('reference',42)
for before, after in zip(rows('reference',42,old),reference):
    assert before[:4] == after[:4] and before[5] == after[5]
for record, expected in zip(reference[23:28], ['ABCA'] * 3 + ['ABAB', 'ABCABA']):
    ids = [s[2] for s in record[6]]
    speakers = list(dict.fromkeys(ids))
    assert None not in ids and ''.join(chr(65+speakers.index(s)) for s in ids)==expected
results['reference'] = json.loads((old/'results.json').read_text())['reference']
beats = rows('beats',18)
for x,y in zip(beats,rows('beats',18,old)):
    assert x['pcm']==y['pcm'] and x['cap']==y['cap'] and not x['missed']
    assert not x['cap'] or max(x['widths']) <= x['cap']
assert sum(not r['edits'] for r in beats) == 16
results['beat_matches'] = 16
for name in ['probe','signals']:
    log = (root/(name+'.txt')).read_text().splitlines()
    if name == 'signals':
        assert len(log)==24
        for x,y in zip(log[-2:],(old/'signals.txt').read_text().splitlines()[-2:]):
            fields, prev = x.split(), y.split()
            assert fields[:3]==prev[:3] and int(fields[3])<int(prev[3])
            results['rapid' if fields[1]=='true' else 'continuous'] = dict(regions=int(fields[2]), before_bytes=int(prev[3]), after_bytes=int(fields[3]))
        continue
    assert len(log)==461
    for label, offset, count in [('score',0,268),('mask',268,180)]:
        inputs = (root/(label+'.tsv')).read_text().splitlines()
        assert len(inputs)==count
        for idx, line in enumerate(inputs,offset):
            assert log[idx].startswith(label+'\t'+line+'\t')
    for line in log[448:]:
        assert json.loads(line.split('\t',2)[2])
client = rows('client',139)
assert client[40][1]=='ok' and client[96][-1]==0 and client[92][-1]==4800
cli = rows('cli',60)
assert cli[34][1]==1 and 'BatchFailed' in cli[34][3]
assert json.loads(cli[32][2].splitlines()[-1])['skipped']==2

for script in ['findings','implementation','index']:
    runpy.run_path(str(root/(script+'.py')))
with (root/'findings.csv').open() as f:
    findings = list(csv.DictReader(f))
assert Counter(r['Priority'] for r in findings)==dict(P1=47,P2=79,P3=135)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if 'id' in props:
            assert props['id'] not in self.ids
            self.ids.add(props['id'])
        if 'href' in props:
            self.hrefs.append(urlsplit(props['href']))


page = Links()
page.feed((root/'index.html').read_text())
for link in page.hrefs:
    if link.path:
        assert (root/link.path).is_file(), link.path
    elif link.fragment:
        assert link.fragment in page.ids
(root/'results.json').write_text(json.dumps(results, indent=2)+'\n')
print('Verified',len(page.hrefs),'report links and',results['speech'])

