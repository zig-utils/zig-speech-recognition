import csv, html, re
from pathlib import Path
from collections import Counter
d=Path(__file__).resolve().parent
root=d.parents[1]
labels=['Critical','High','Medium','Lower']
e=html.escape
# Keys refer to the original input order, before severity sorting.
prior={1:'39',2:'39',6:'41',7:'5',8:'5',10:'42',11:'8',12:'38',13:'38',14:'9',15:'11 46',16:'46',17:'13',18:'14',19:'13',20:'15',21:'76',22:'76',23:'107',24:'10 19',25:'48',26:'30',27:'30',28:'79',29:'31',31:'27',32:'83',33:'81',35:'1',36:'1',37:'47',38:'78',39:'22',40:'22',41:'126',42:'55',43:'55',44:'31',47:'62',49:'62',50:'64 75',51:'64',52:'64',53:'64',54:'64',55:'68',56:'26',58:'23',59:'64',60:'93',61:'93',62:'93',63:'93',64:'94',65:'94',66:'89',68:'91',72:'32',73:'32',74:'124',76:'33',77:'33',78:'107',79:'48',80:'32',81:'31',84:'99',85:'107',86:'99',87:'103',88:'60',89:'99',90:'103',99:'1',103:'85',106:'85',109:'101',110:'101',112:'66',113:'111',114:'108',115:'108',116:'109',117:'110',119:'113',120:'127',121:'115',122:'114',123:'114',124:'1',125:'71',130:'105',131:'106',132:'106',133:'105',134:'104',135:'104',136:'125'}
files={}
def source(loc):
 path,num=loc.split(':')
 if '.' not in path:path='src/'+path+'.zig'
 if path not in files:files[path]=(root/path).read_text().splitlines()
 line=files[path][int(num)-1].strip()
 assert int(num)>0 and line,loc
 return path+'#L'+num,'../../'+path+'#L'+num,line[:220]
raw=[line.split('|') for line in (d/'rows.txt').read_text().splitlines()]
assert len(raw)==len(set(x[3] for x in raw))
order=[91,15,124,26,28,36,99,1,2,7,10,12,14,17,18,19,20,21,39,50,51,93,76,80,101,113]
assert set(order)=={i for i,r in enumerate(raw,1) if r[0][0]=='1'}
items=sorted(enumerate(raw,1),key=lambda item:(item[1][0][0],order.index(item[0]) if item[0] in order else item[0]))
rank={orig:i for i,(orig,_) in enumerate(items,1)}
areas=Counter(r[0][2:] for r in raw)
counts=Counter(r[0][0] for r in raw)
probes=sum(r[1]!='-' for r in raw)
n=len(raw)
def fill(s):
 return re.sub(r'@([0-9]+)@',lambda m:str(rank[int(m[1])]),s).replace('@@total@@',str(n)).replace('@@probes@@',str(probes)).replace('@@source@@',str(n-probes))
md=[fill((d/'summary.md').read_text())]
md.append('## Coverage by area\n\n| Area | P0 | P1 | P2 | P3 | Total |\n|---|---:|---:|---:|---:|---:|')
for area in sorted(areas):
 c=Counter(r[0][0] for r in raw if r[0][2:]==area)
 md.append('| '+area+' | '+' | '.join(str(c[str(p)]) for p in range(4))+' | '+str(areas[area])+' |')
md.append('')
view=[]
rows=[]
for i,(orig,(key,test,refs,title,issue,fix)) in enumerate(items,1):
 p,area=key.split(' ',1)
 level='P'+p
 evidence='Source' if test=='-' else 'Probe'
 log='' if test=='-' else test+'.txt'
 if log:assert (d/log).stat().st_size>0
 locs=[source(k) for k in refs.split()]
 if i==1 or level!=rows[-1][1]:md.append(f'## {level} · {labels[int(p)]}\n')
 links=' · '.join(f'[{n}]({u})' for n,u,_ in locs)
 doc=f'[{test}.txt]({log})' if log else 'Source review'
 earlier=prior.get(orig,'')
 related=' · [Earlier review '+earlier.replace(' ', ', ')+'](../../docs/round5.md)' if earlier else ''
 md.append(f'<a id="r{i}"></a>\n\n### {i:03} · {title}\n\n{area} · {doc} · {links}{related}\n\n{e(issue)}\n\n**Change and acceptance test** — {e(fix)}\n')
 rows.append([i,level,labels[int(p)],area,title,evidence,log,issue,fix,' '.join(n for n,u,_ in locs),earlier])
 sources=''.join(f'<a href="{u}" title="{e(line)}" target="_blank" rel="noopener">{n}</a>' for n,u,line in locs)
 detail=f'<a href="{log}">View {e(log)} ↗</a>' if log else ''
 if earlier:detail+=f'<a href="../../docs/round5.md">Earlier review {earlier.replace(" ",", ")}</a>'
 view.append(f'''<details data-tier="{level}" data-area="{e(area)}" data-type="{evidence}" id="r{i}" {'open' if i<=3 else ''}>
<summary><span class="num">{i:03}</span><span class="badge {level}">{level}</span><strong>{e(title)}</strong><span class="group">{e(area)}</span><span class="evidence">{evidence}</span></summary>
<div class="body"><p>{e(issue)}</p><p class="next"><b>Change and acceptance test</b>{e(fix)}</p><div class="links"><a href="#r{i}">#{i}</a>{detail}{sources}</div></div></details>''')
(d/'README.md').write_text('\n'.join(md))
with (d/'findings.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['Rank','Priority','Severity','Area','Finding','Evidence','Log','Observation and impact','Proposed change and acceptance test','Locations','Related round 5 IDs'])
 w.writerows(rows)
opts=''.join(f'<option value="{e(x)}">{e(x)} ({areas[x]})</option>' for x in sorted(areas))
base=(d/'../round4/audit/template.html').read_text()
head=base[:base.index('<header>')].replace('Ranked audit','Review 06')
cards=''.join(f'<button data-filter="P{p}" aria-pressed="false"><span class="P{p}">P{p}</span> {labels[p]}<b>{counts[str(p)]}</b></button>' for p in range(4))
body=fill('''<header><span>REVIEW 06 · WORKING TREE AFTER ROUND 5</span><nav><a href="README.md">Report</a><a href="experiments.md">Experiments</a><a href="findings.csv" download>CSV ↓</a></nav></header>
<h1>Speech recognition review</h1>
<p><b>Protect redirected audio first.</b> A successful command replaced a temporary recording with its transcript.<br>@@probes@@ findings with probe evidence · @@source@@ from source review · <a href="../../docs/round5.md">Earlier resolutions</a></p>
<aside><div><b>New speech sample</b><small>24 generated English clips · 237 words</small></div>
<div><small>Q8 default</small><b>17 edits · 188 ms</b></div><div><small>Q8 full context</small><b>16 edits · 1,347 ms</b></div>
<a href="#r@15@">Explore the live speech loss ↗</a></aside><small>Median wall time per command. These one-thread measurements cover generated voices only.</small>
<article aria-label="Filter by priority">''')+cards+'</article>'
controls=base[base.index('<section>'):base.index('<!--ROWS-->')].replace('<!--AREAS-->',opts)
controls=re.sub(r'<option value="Prior">.*?(?=<option value="Source")','',controls).replace('121 ranked',str(n)+' ranked')
footer='<footer>Working tree based on 720091a · Select a priority to filter. Hover over a source reference to preview the line as reviewed.</footer></main>'
script=base[base.index('<script>'):].replace('of 121 findings',f'of {n} findings')
(d/'index.html').write_text(head+body+controls+'\n'.join(view)+footer+script)
for name in ['README.md','experiments.md','index.html']:
 for link in re.findall(r'href="([^"]+)"' if name.endswith('html') else r'\]\(([^)]+)\)',(d/name).read_text()):
  if link.startswith('#r'):assert 1<=int(link[2:])<=n
  else:assert (d/link.split('#')[0]).is_file(),link
assert len(list(csv.reader((d/'findings.csv').open())))==n+1
print('Validated',n,'ranked findings and',sum(len(r[9].split()) for r in rows),'references in',len(files),'source files.',len(areas),'areas.',probes,'probes.',counts)
