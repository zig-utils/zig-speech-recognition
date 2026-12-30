"""Verify the stored review, rebuild its index, and check relative links."""
import csv
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import runpy
from urllib.parse import urlsplit

root = Path('review/round12')
with (root / 'findings.csv').open(newline='') as source:
    findings = list(csv.DictReader(source))
assert Counter(x['Priority'] for x in findings) == {'P1': 27, 'P2': 92, 'P3': 113}
assert len(set(x['Area'] for x in findings)) == 21
assert len(set(x['Finding'].casefold() for x in findings)) == len(findings)
assert Counter(x['Log'].partition(':')[0] for x in findings).most_common(1) == [('probe.txt', 130)]


def lines(name):
    return (root / name).read_text().splitlines()


probe = [line.split('\t') for line in lines('probe.txt')]
assert len(probe) == 276
for offset, name, tag, length in [(0, 'score.tsv', 'score', 148), (148, 'mask.tsv', 'mask', 115)]:
    fixtures = lines(name)
    assert len(fixtures) == length
    for number, text in enumerate(fixtures, offset):
        row = probe[number]
        assert row[0] == tag and row[1:4 if tag == 'score' else 3] == text.split('\t')
        if tag == 'score':
            assert len(row) == 8 and all(v in ('true', 'false') for v in row[4:6])
        else:
            assert len(row) == 5
for tag, fmt, rendered in probe[263:]:
    assert tag == 'render' and isinstance(json.loads(rendered), str)
for finding in findings:
    if finding['Area'].endswith('coring'):
        row = probe[int(finding['Log'].split(':')[1]) - 1]
        assert row[0] == 'score' and (row[5] == 'true') == (finding['Priority'] == 'P2')
        assert all(value in finding['Observation and impact'] for value in row[2:4])
    if finding['Area'] == 'Redaction':
        row = probe[int(finding['Log'].split(':')[1]) - 1]
        assert row[0] == 'mask'
        for value in set(row[3:]) - {row[2]}:
            assert value in finding['Observation and impact']
for name, size in [('cli.jsonl', 67), ('client.jsonl', 71)]:
    records = [json.loads(line) for line in lines(name)]
    assert len(records) == size and all(isinstance(row, list) and len(row) >= 3 for row in records)

runpy.run_path(str(root / 'implementation.py'))
runpy.run_path(str(root / 'results.py'))
runpy.run_path(str(root / 'index.py'))


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if 'id' in attr:
            assert attr['id'] not in self.ids
            self.ids.add(attr['id'])
        if tag == 'a':
            self.links.append(attr['href'])


page = Links()
page.feed((root / 'index.html').read_text())
assert {f'r{i}' for i in range(1, len(findings) + 1)} <= page.ids


def check_link(base, href):
    ref = urlsplit(href)
    assert not ref.scheme
    if ref.path:
        assert (base / ref.path).is_file(), href
    if ref.fragment and (not ref.path or ref.path.endswith('index.html')):
        assert ref.fragment in page.ids, href


for url in page.links:
    check_link(root, url)
for path in (root / 'README.md', Path('docs/round12.md'), Path('docs/round12-implementation.md'), root.parent / 'round11/completion/README.md'):
    for url in re.findall(r'\]\(([^)]+)\)', path.read_text()):
        check_link(path.parent, url)
print(f"Verified {len(findings)} ranks, 414 probe records, source locations and {len(page.links)} HTML links.")
