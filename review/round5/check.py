from pathlib import Path
import statistics,json,collections,re
d=Path(__file__).resolve().parent
root=d.parents[1]
rows=[line.split('|') for line in (d/'rows.txt').read_text().splitlines()]
print(len(rows),collections.Counter(r[0][0] for r in rows),collections.Counter(r[1] for r in rows))
for i,(_,_,refs,*_) in enumerate(rows):
 for loc in refs.split():
  p,n=loc.split(':')
  if '.' not in p:p='src/'+p+'.zig'
  f=root/p
  if not f.exists():print('missing',i,loc);continue
  lines=f.read_text().splitlines()
  if int(n)>len(lines) or not lines[int(n)-1].strip():print('blank',i,loc,lines[int(n)][:68] if int(n)<len(lines) else '')
for stem in ['quality','extra']:
 data=[json.loads(line) for line in (d/(stem+'.jsonl')).read_text().splitlines()]
 with (d/(stem+'.txt')).open('w') as f:
  for r in data:
   print(r['case'],r['mode'],' '.join(r['flags']),r.get('ms','-'),'ms',r.get('edits','-'),'edits /',r.get('n','-'),'words',r.get('text',r.get('error')),file=f)
 if stem=='quality':
  allm={}
  for mode in ['q8','full','q5','moon','live']:
   s=[r for r in data if r['mode']==mode and re.match('(Karen|Samantha|Daniel)',r['case']) and 'edits'in r]
   print(mode,len(s),sum(r['edits'] for r in s),sum(r['n'] for r in s),statistics.median(r['ms']for r in s),sum(r['edits']==0 for r in s))
   allm[mode]=[r['edits'] for r in s]
  print('full wins',collections.Counter((x>y)-(x<y) for x,y in zip(allm['q8'],allm['full'])))
