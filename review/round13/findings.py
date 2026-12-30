"""Compile editorial notes and recorded examples into one ranked review."""
from pathlib import Path
import csv
from collections import Counter

here = Path(__file__).parent
rows = []
log = [line.split('\t') for line in (here/'probe.txt').read_text().splitlines()]


def notes(name):
    for line in (here/(name+'.psv')).read_text().splitlines():
        yield line.split('|')


def add(priority, area, evidence, location, title, impact, change):
    rows.append(['P'+priority, area, title, 'Probe' if evidence else 'Source',
                 evidence, impact, change, location])


def cases(ids, offset=0):
    indices = [offset+int(n) for n in ids.split(',')]
    return 'probe.txt:'+ ', '.join(map(str, indices)), [log[i-1] for i in indices]


for item in notes('interfaces'):
    add(*item)
for priority, indices, line, title, change in notes('masking'):
    evidence, records = cases(indices, 268)
    observations = []
    for kind, category, source, single, combined in records:
        assert kind == 'mask'
        if single == combined == source:
            observations.append(f'“{source}” survives both the {category} filter and the combined policy unchanged.')
        elif single == combined:
            observations.append(f'Both configurations turn “{source}” into “{combined}”.')
        else:
            observations.append(f'For “{source}” the {category} filter gives “{single}” and the combined policy gives “{combined}”.')
    add(priority, 'Redaction', evidence, 'src/decode/redact.zig:'+line, title, ' '.join(observations), change)
for item in notes('systems'):
    add(*item)
for indices, title, change in notes('scoring'):
    evidence, records = cases(indices)
    first = int(indices.split(',')[0])
    equal = first < 80
    assert all(r[0] == 'score' and r[5] == str(equal).lower() for r in records), indices
    pairs = ' and '.join(f'“{r[2]}” vs “{r[3]}” ({r[1]})' for r in records)
    if equal:
        finding = f'Contextual scoring reports zero primary edits for {pairs}. A literal technical comparison loses the distinction.'
        area = 'Technical scoring'
    else:
        finding = f'Contextual scoring reports a difference for {pairs}. This is a candidate for opt-in equivalence when evaluating speech.'
        area = 'Locale scoring' if first >= 206 else 'Spoken forms'
    loc = 'src/eval_forms.zig:65' if first < 206 else 'src/eval_forms.zig:213' if first >= 251 else 'src/eval_context.zig:211'
    add('2' if equal else '3', area, evidence, loc, title, finding, change)
rows.sort(key=lambda row: row[0])
assert len(set(row[2] for row in rows)) == len(rows)
with (here/'findings.csv').open('w', newline='') as f:
    output = csv.writer(f, lineterminator='\n')
    output.writerow(['Rank','Priority','Area','Finding','Evidence','Log','Observation and impact','Proposed change and acceptance test','Locations'])
    output.writerows([i, *row] for i, row in enumerate(rows, 1))
print(len(rows), *(Counter(r[k] for r in rows) for k in [0,1,3]))

