import csv, html, re, subprocess
from pathlib import Path
from collections import Counter
d=Path(__file__).resolve().parent
root=d.parents[2]
head='720091a2ff3693c3f6ddf400749c90624c4814b2'
labels=['Critical','High','Medium','Lower']
files={}
def source(loc):
    path,num=loc.split(':')
    if '.' not in path:path='src/'+path+'.zig'
    if path not in files:files[path]=subprocess.check_output(['git','show',head+':'+path],cwd=root).decode().splitlines()
    assert int(num)>0 and files[path][int(num)-1].strip(),loc
    return path.removeprefix('src/')+'#L'+num, 'https://github.com/zig-utils/zig-speech-recognition/blob/'+head+'/'+path+'#L'+num
rows=[]
view=[]
md=[(d/'summary.md').read_text()]
e=html.escape
for i,line in enumerate((d/'rows.txt').read_text().splitlines(),1):
    p,area,test,refs,title,issue,fix=line.split('|')
    level='P'+p
    evidence='Source' if test=='-' else 'Lead' if test.endswith('?') else 'Prior' if test.startswith('../') else 'Probe'
    log='' if test=='-' else test.rstrip('?')+'.log'
    if log:assert (d/log).stat().st_size>0
    locs=[source(k) for k in refs.split()]
    if i==1 or level!=rows[-1][1]:md.append(f'## {level} · {labels[int(p)]}\n')
    links=' · '.join(f'[{n}]({u})' for n,u in locs)
    doc=f'[{evidence}]({log})' if log else evidence
    md.append(f'### {i:03} · {title}\n\n{area} · {doc} · {links}\n\n{issue}\n\n**Change and acceptance test** — {fix}\n')
    rows.append([i,level,labels[int(p)],area,title,evidence,log,issue,fix,' '.join(n for n,u in locs),' '.join(u for n,u in locs)])
    sources=''.join(f'<a href="{u}" target="_blank" rel="noopener">{n}</a>' for n,u in locs)
    detail=f'<a href="{log}">View {e(log)} ↗</a>' if log else ''
    view.append(f'''<details data-tier="{level}" data-area="{e(area)}" data-type="{evidence}" id="r{i}" {'open' if i<=2 else ''}>
<summary><span class="num">{i:03}</span><span class="badge {level}">{level}</span><strong>{e(title)}</strong><span class="group">{e(area)}</span><span class="evidence">{evidence}</span></summary>
<div class="body"><p>{e(issue)}</p><p class="next"><b>Change and acceptance test</b>{e(fix)}</p><div class="links"><a href="#r{i}">#{i}</a>{detail}{sources}</div></div></details>''')
assert len(rows)==len(set(r[4] for r in rows))==121
assert Counter(r[1] for r in rows)==dict(P0=2,P1=24,P2=80,P3=15)
assert Counter(r[5] for r in rows)==dict(Probe=61,Prior=16,Lead=4,Source=40)
(d/'README.md').write_text('\n'.join(md))
with (d/'findings.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['Rank','Priority','Severity','Area','Finding','Evidence','Log','Observation and impact','Proposed change and acceptance test','Locations','Permalinks'])
    w.writerows(rows)
opts=''.join(f'<option>{e(x)}</option>' for x in sorted({r[3] for r in rows}))
(d/'index.html').write_text((d/'template.html').read_text().replace('<!--AREAS-->',opts).replace('<!--ROWS-->','\n'.join(view)))
for name in ['README.md','experiments.md']:
    for link in re.findall(r'\]\(([^)]+)\)',(d/name).read_text()):
        assert link.startswith('https://') or (d/link).is_file(),link
assert len(list(csv.reader((d/'findings.csv').open())))==122
print('Validated',len(rows),'ranked findings and',sum(len(r[9].split()) for r in rows),'references in',len(files),'source files.')
