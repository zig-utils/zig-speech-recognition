from pathlib import Path
import json,statistics as st
p=Path(__file__).parent
for name in ['speech','turns','endpoint']:
 if not (p/(name+'.jsonl')).exists():continue
 rows=list(map(json.loads,(p/(name+'.jsonl')).read_text().splitlines()))
 with (p/(name+'.txt')).open('w') as f:
  for m in sorted(set(r['mode'] for r in rows)):
   sub=[r for r in rows if r['mode']==m]
   ok=[r for r in sub if 'edits'in r]
   if ok:print(m,len(ok),'of',len(sub),'edits',sum(r['edits']for r in ok),'of',sum(r['n'] for r in ok),'exact',sum(r['edits']==0 for r in ok),'median ms',st.median(r['ms']for r in ok),file=f)
  for r in rows:
   d=r.get('data',{})
   labels=[(s.get('speaker'),s.get('start'),s.get('end')) for s in d.get('segments',[])] if isinstance(d,dict) and '--word-timestamps' in r['flags'] else []
   events=[(s.get('cursor_ms'),s['confirmed'])for s in d if s['confirmed']]if isinstance(d,list)else []
   print(r['case'],r['mode'],','.join(r['flags']) or '-',r.get('edits','ERR'),r.get('text',r.get('error')),labels or events or '',file=f)
