import csv, html, re
from pathlib import Path
from collections import Counter
d=Path(__file__).resolve().parent
root=d.parents[1]
labels=['Critical','High','Medium','Lower']
e=html.escape
# Keys refer to the original input order, before severity sorting.
prior={1:'1 26',2:'59 85',3:'59',4:'2 3',5:'35',6:'33',7:'33',8:'34',9:'31',10:'31',11:'30',12:'29',13:'32',14:'28 32',15:'34',16:'5 10',17:'10',18:'7 10',19:'11',20:'11 27',21:'53',22:'77',23:'5',24:'6',26:'75',27:'7',28:'74',29:'8',30:'9',31:'7 10',32:'6',33:'11',34:'74',35:'7',36:'39',37:'43 45',38:'38',39:'40',40:'39',41:'39',42:'42',43:'41',44:'15',45:'17',46:'118',47:'13',48:'47',49:'17',50:'112',51:'112',53:'108',55:'68',57:'52',58:'69',59:'70',60:'111',63:'19 51',64:'64',65:'74',66:'79',68:'108',69:'58',70:'85',71:'85',72:'85',73:'85',74:'86',75:'102',76:'86',77:'86',78:'83',79:'84',82:'103',83:'101',84:'87',85:'22',86:'22',89:'89',91:'88',94:'21 89',95:'106',96:'89',97:'106',98:'106',99:'106',100:'106',101:'106',102:'104',104:'98',105:'98',106:'106',107:'121',108:'120',109:'121',110:'79',112:'116',113:'115',114:'92',115:'93',121:'114',124:'116',127:'116',128:'1'}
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
items=sorted(enumerate(raw,1),key=lambda item:item[1][0][0])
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
 related=' · [Earlier review '+earlier.replace(' ', ', ')+'](../../docs/round4.md)' if earlier else ''
 md.append(f'<a id="r{i}"></a>\n\n### {i:03} · {title}\n\n{area} · {doc} · {links}{related}\n\n{e(issue)}\n\n**Change and acceptance test** — {e(fix)}\n')
 rows.append([i,level,labels[int(p)],area,title,evidence,log,issue,fix,' '.join(n for n,u,_ in locs),earlier])
 sources=''.join(f'<a href="{u}" title="{e(line)}" target="_blank" rel="noopener">{n}</a>' for n,u,line in locs)
 detail=f'<a href="{log}">View {e(log)} ↗</a>' if log else ''
 if earlier:detail+=f'<a href="../../docs/round4.md">Earlier review {earlier.replace(" ",", ")}</a>'
 view.append(f'''<details data-tier="{level}" data-area="{e(area)}" data-type="{evidence}" id="r{i}" {'open' if i<=4 else ''}>
<summary><span class="num">{i:03}</span><span class="badge {level}">{level}</span><strong>{e(title)}</strong><span class="group">{e(area)}</span><span class="evidence">{evidence}</span></summary>
<div class="body"><p>{e(issue)}</p><p class="next"><b>Change and acceptance test</b>{e(fix)}</p><div class="links"><a href="#r{i}">#{i}</a>{detail}{sources}</div></div></details>''')
(d/'README.md').write_text('\n'.join(md))
with (d/'findings.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['Rank','Priority','Severity','Area','Finding','Evidence','Log','Observation and impact','Proposed change and acceptance test','Locations','Related round 4 IDs'])
 w.writerows(rows)
opts=''.join(f'<option value="{e(x)}">{e(x)} ({areas[x]})</option>' for x in sorted(areas))
base=(d/'../round4/audit/template.html').read_text()
head=base[:base.index('<header>')].replace('Ranked audit','Review 05')
cards=''.join(f'<button data-filter="P{p}" aria-pressed="false"><span class="P{p}">P{p}</span> {labels[p]}<b>{counts[str(p)]}</b></button>' for p in range(4))
body=fill('''<header><span>REVIEW 05 · WORKING TREE AFTER ROUND 4</span><nav><a href="README.md">Report</a><a href="experiments.md">Experiments</a><a href="findings.csv" download>CSV ↓</a></nav></header>
<h1>Speech recognition review</h1>
<p><b>Start with the four critical findings.</b> Three can replace files and one can return an unmasked address.<br>@@probes@@ findings with probe evidence · @@source@@ from source review · <a href="../../docs/round4.md">Earlier resolutions</a></p>
<aside><div><b>New speech sample</b><small>24 generated English clips · 258 words</small></div>
<div><small>Q8 default</small><b>29 edits · 185 ms</b></div><div><small>Q8 full context</small><b>23 edits · 1,304 ms</b></div>
<a href="#r@32@">Where full context lost ↗</a></aside><small>Median wall time per command. These one-thread measurements cover generated voices only.</small>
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
