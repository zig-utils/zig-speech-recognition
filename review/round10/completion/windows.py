"""Summarize the stderr trace and verbose JSON for each instrumented CLI."""
import json, sys
from pathlib import Path
for label, path in zip(['before','after'],sys.argv[1:], strict=True):
    d=Path(path)
    spans=[list(map(int,s.split()[1:])) for s in (d/'log').read_text().splitlines() if s.startswith('expanded ')]
    result=json.loads((d/'out').read_text())
    assert result['timings']['expanded_passes']==len(spans)
    print(json.dumps(dict(build=label, windows=spans, text=result['text'])))
