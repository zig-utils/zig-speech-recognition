"""Check the saved completion captures and derive results.json without inference."""
import json
import re
from pathlib import Path

root = Path(__file__).parent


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


before, after = read('before', 260), read('after', 260)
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

reg = read('regression', 82)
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
previous = [json.loads(line) for line in (root.parent / 'after/voice.jsonl').read_text().splitlines()]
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
(root / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
print('Verified matched inputs, transcript and warning counts, timing, speakers, beam limits and word counts.')
