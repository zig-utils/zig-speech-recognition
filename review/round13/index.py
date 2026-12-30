"""Regenerate the offline report and verify source and evidence line references."""
from pathlib import Path
import html,csv
from collections import Counter
D=Path('review/round13')
e=html.escape
rows=list(csv.DictReader(open(D/'findings.csv')))
priorities = Counter(r["Priority"] for r in rows)
probes = sum(r["Evidence"] == "Probe" for r in rows)
stats = " · ".join(f"{n} {k}" for k,n in sorted(priorities.items()))
logs = {}
assert len({r["Finding"] for r in rows}) == len(rows)
assert len(rows) == 261 and probes == 232
assert [r['Priority'] for r in rows] == sorted(r['Priority'] for r in rows)
status={r['Rank']:r for r in csv.DictReader(open(D/'implementation.csv'))}
body=[]
for r in rows:
 assert all(value.strip() for key,value in r.items() if key!='Log')
 assert r['Priority'] in {'P1','P2','P3'}
 assert r['Evidence'] in {'Probe','Source'}
 assert bool(r['Log'])==(r['Evidence']=='Probe')
 n=r['Rank']
 result=status[n]
 assert result['Finding']==r['Finding']
 p=r['Priority']
 kind=r['Evidence']
 area=r['Area']
 links=' &nbsp; '.join(f'<a href="../../{loc.split(":")[0]}#L{loc.split(":")[1]}">{e(loc)}</a>' for loc in r['Locations'].split(', '))
 assert int(n)==len(body)+1
 for loc in r['Locations'].split(', '):
  source,line=loc.split(':')
  assert 1<=int(line)<=len(Path(source).read_text().splitlines()),loc
 example=''
 if kind=='Probe':
  file,lines=r['Log'].split(':')
  if file not in logs: logs[file]=(D/file).read_text().splitlines()
  excerpt=[]
  for group in lines.split(', '):
   bounds=[int(v) for v in group.split('–')]
   assert 1<=bounds[0]<=bounds[-1]<=len(logs[file])
   for idx in range(bounds[0],bounds[-1]+1):
    excerpt.append(f'{idx:>3}  {logs[file][idx-1]}')
  example='<h2>Recorded output</h2><pre>'+e(chr(10).join(excerpt))+'</pre>'
  links+=f' &nbsp; <a href="{file}#L{lines.split("–")[0].split(",")[0]}">Result · {file} lines {lines}</a>'
 body.append(f'''<details id="r{n}" data-p="{p}" data-status="{e(result['Status'])}" data-kind="{kind}" data-area="{e(area)}">
<summary><span class="rank">#{n}</span><b>{p}</b><strong>{e(r['Finding'])}</strong><span>{e(area)}</span><span class="tag">{kind}</span></summary>
<section><h2>{e(result['Status'])}</h2><p>{e(result['Outcome'])} <a href="{e(result['Evidence'])}">Check evidence</a></p><h2>Original observation</h2><p>{e(r['Observation and impact'])}</p><h2>Proposed change and check</h2><p>{e(r['Proposed change and acceptance test'])}</p>{example}<footer><a href="#r{n}">#{n}</a> &nbsp; {links}</footer></section></details>''')
opts=''.join(f'<option>{e(a)}</option>' for a in sorted(set(r['Area'] for r in rows)))
(D/'index.html').write_text(('''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Speech recognition · Round 13 review</title>
<style>
*{box-sizing:border-box}body{font:16px/1.48 system-ui,sans-serif;color:#193041;background:#f5f7f8;margin:0 auto;max-width:1120px;padding:3em 4vw}header small,h2{font:bold 12px/1.4 system-ui;letter-spacing:.09em;text-transform:uppercase;color:#166960}h1{font-size:clamp(28px,5vw,42px);line-height:1.1;margin:10px 0 14px;letter-spacing:-.045em}a{color:#00695d;text-underline-offset:3px}nav{display:flex;gap:18px;flex-wrap:wrap;font-size:.9em}form,.actions{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:24px}label{display:grid;gap:4px;color:#43576a;font-size:13px}label:first-child{flex:1;min-width:175px}input,select,button{border:1px solid #bacbd2;border-radius:6px;padding:9px;color:#193041;background:white;font:15px system-ui}button,summary{cursor:pointer}button:hover,summary:hover{background:#e6f5f2}.actions{margin:14px 0;font-size:14px}output{margin-right:auto}.actions button{padding:6px 10px;font-size:14px}details{background:white;border-bottom:1px solid #e1e8e9;scroll-margin-top:24px}details:target{outline:2px solid #198d82}summary{display:grid;grid-template-columns:42px 36px minmax(0,1fr) 160px 54px 12px;gap:10px;align-items:center;padding:15px 12px;font-size:14px}summary::-webkit-details-marker{display:none}summary:after{content:'+'}details[open] summary:after{content:'−'}summary strong{font-size:16px;font-weight:600}summary span{color:#536778}.rank,.tag,footer{font:13px/1.65 ui-monospace,monospace}b{font-size:13px;color:#355578;background:#e9f1fa;border-radius:4px;padding:2px 0;text-align:center}[data-p=P0] b{color:white;background:#a81c33}[data-p=P1] b{color:#973d0a;background:#fff0d8}[data-p=P3] b{background:#ebeff0;color:#536778}section{padding:0 5% 22px 110px;max-width:910px}p{margin:0 0 14px}h2{margin:18px 0 6px}footer{overflow-wrap:anywhere}
@media(max-width:740px){body{padding:24px 3vw}summary{grid-template-columns:36px 32px auto 14px;gap:6px}summary span:nth-child(4){grid-column:3}summary:after{grid-column:4;grid-row:1}.tag{grid-row:2;grid-column:1/3}section{padding:4px 16px 20px}label{flex:auto}}
@media print{form,.actions,nav{display:none}details{break-inside:avoid}section{padding-left:30px}}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.65 ui-monospace,monospace;padding:12px;background:#f5f7f8;border-left:3px solid #78b5aa;tab-size:3}summary{list-style:none}summary strong{overflow-wrap:anywhere}header p{line-height:1.8}.actions{position:sticky;top:0;z-index:2;background:#f5f7f8;padding:8px 0}details{scroll-margin-top:82px}@media(max-width:740px){.actions{position:static}details{scroll-margin-top:1em}}input,button,select{max-width:100%}details[open]{box-shadow:inset 3px 0 #198d82}body{padding-bottom:20vh}summary strong{min-width:0}summary{grid-template-columns:46px 36px minmax(0,1fr) 136px 54px 12px} @media(max-width:740px){summary{grid-template-columns:40px 32px minmax(0,1fr) 12px}.actions{gap:6px}.actions output{width:100%}}
</style>
<header><small>Zig speech recognition &nbsp; / &nbsp; Round 13</small>
<h1>{count} reviewed improvements</h1><p>244 implemented · 17 measured</p><p>{stats} &nbsp; / &nbsp; {probe} with probe evidence · {source} from source review</p>
<p>Explore <a href="#r1">caller settings</a>, <a href="#r33">mailbox redaction</a>, <a href="#r54">batch errors</a>, <a href="#r89">speech accuracy</a> or <a href="#r106">technical scoring</a>. Expand each finding to see its evidence and proposed test. Priorities reflect impact. P3 includes optional features.</p>
<nav><a href="../../docs/round13-implementation.md">Implementation report</a><a href="implementation.csv" download>Download outcomes</a><a href="../../docs/round13.md">Original review</a><a href="?priority=P1">High priority</a><a href="findings.csv" download>Download CSV</a><a href="README.md">Reproduce</a><a href="../../docs/round12-implementation.md">Previous fixes</a></nav></header>
<form id="filters"><label>Search<input type="search" id="query" placeholder="Try speaker, clock or #7"></label>
<label>Priority<select id="priority"><option value="">All priorities</option><option>P1</option><option>P2</option><option>P3</option></select></label>
<label>Area<select id="area"><option value="">All areas</option>'''+opts+'''</select></label>
<label>Evidence<select id="kind"><option value="">All evidence</option><option>Probe</option><option>Source</option></select></label><label>Status<select id="status"><option value="">All outcomes</option><option>Implemented</option><option>Measured</option></select></label></form>
<div class="actions"><output id="count" aria-live="polite">{count} of {count}</output><button id="reset">Reset</button><button id="expand">Expand results</button><button id="fold">Collapse</button></div>
<main>'''+ '\n'.join(body)+'''</main>
<script>
const el=id=>document.getElementById(id),rows=[...document.querySelectorAll('details')],contents=rows.map(row=>row.textContent.toLowerCase())
function filterRows(){
 const q=el('query').value.toLowerCase().trim(),p=el('priority').value,a=el('area').value,k=el('kind').value,s=el('status').value
 let found=0
 rows.forEach((r,i)=>{
  const match=/^#\\d+$/.test(q)?r.id==='r'+q.slice(1):q.split(/\\s+/).every(w=>contents[i].includes(w))
  r.hidden=!(match&&(!p||r.dataset.p===p)&&(!a||r.dataset.area===a)&&(!k||r.dataset.kind===k)&&(!s||r.dataset.status===s))
  if(!r.hidden) found++
 })
 el('count').textContent=found+' of '+rows.length
}
el('filters').oninput=()=>{
 filterRows()
 const filters=new URLSearchParams()
 for(const key of ['area','priority','kind','status','query'])if(el(key).value)filters.set(key,el(key).value)
 try{history.replaceState(null,'',location.pathname+(filters.size?'?'+filters:''))}catch{}
}
el('filters').onsubmit=event=>event.preventDefault()
function clearFilters(){el('filters').reset();filterRows();try{history.replaceState(null,'',location.pathname+location.hash)}catch{}}
el('reset').onclick=clearFilters
el('expand').onclick=()=>rows.forEach(r=>{if(!r.hidden)r.open=true})
el('fold').onclick=()=>rows.forEach(r=>r.open=false)
function focusRank(){const r=el(location.hash.slice(1));if(r?.tagName==='DETAILS'){if(r.hidden)clearFilters();r.open=true;r.scrollIntoView()}}
window.addEventListener('hashchange',focusRank)
const params=new URLSearchParams(location.search)
for (const name of ['area','priority','kind','status','query']) if(params.has(name)) el(name).value=params.get(name)
let opened=[]
window.addEventListener('beforeprint',()=>{opened=rows.filter(r=>!r.hidden&&!r.open);for(const r of opened)r.open=true})
window.addEventListener('afterprint',()=>{for(const r of opened)r.open=false})
filterRows();focusRank()
</script></html>''').replace('{count}',str(len(rows))).replace('{stats}',stats).replace('{probe}',str(probes)).replace('{source}',str(len(rows)-probes)))
