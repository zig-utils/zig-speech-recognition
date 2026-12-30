from pathlib import Path
import subprocess as sp,json,html,csv,collections,re
d=Path(__file__).resolve().parent
root=d.parents[1]
data=json.loads((d/'data.json').read_text())
heads={'zig-audio':'6a51317ac9d2affdc132779f81c79fc58f9d402b','zig-speech-recognition':'468a3e15c99742c806a1013748b7ffafb6187b8b'}
files={}
def location(loc):
 name,n=loc.split(':')
 repo='zig-audio' if name.startswith('@') else 'zig-speech-recognition'
 path=name if name.endswith('.ts') else (name[1:] if name.startswith('#') else 'src/'+name.lstrip('@'))+'.zig'
 if (repo,path) not in files:
  files[repo,path]=sp.check_output(['git','-C',str(root.parent/repo),'show',heads[repo]+':'+path]).decode().splitlines()
 assert files[repo,path][int(n)-1].strip(),loc
 return ('audio/' if repo=='zig-audio' else '')+path.removeprefix('src/')+'#L'+n, 'https://github.com/zig-utils/'+repo+'/blob/'+heads[repo]+'/'+path+'#L'+n
assert [v[0] for v in data]==list(range(1,121))
assert len({v[2] for v in data})==120
assert collections.Counter(v[1] for v in data)==dict(P0=3,P1=31,P2=63,P3=23)
assert sum(v[4]=='Source' for v in data)==86
assert sum(v[4].endswith('?') for v in data)==2
labels={'P0':'Critical','P1':'High','P2':'Medium','P3':'Lower'}
md=[(d/'summary.md').read_text()]
view=[]
out=[]
esc=html.escape
for rank,tier,title,area,test,refs,issue,fix in data:
 locs=[location(z) for z in refs.split()]
 evidence='Source' if test=='Source' else 'Lead' if test.endswith('?') else 'Probe'
 log='' if test=='Source' else test.rstrip('?')+'.log'
 if log:assert (d/log).stat().st_size>0
 doc='[{}]({})'.format(evidence,log) if log else evidence
 if rank==1 or tier!=data[rank-2][1]:md.append(f'## {tier} · {labels[tier]}\n')
 links=' · '.join(f'[{name}]({link})' for name,link in locs)
 md.append(f'### {rank:03} · {title}\n\n{area} · {doc} · {links}\n\n{issue}\n\n**Next step** — {fix}\n')
 out.append([rank,tier,labels[tier],area,title,evidence,log,issue,fix,' '.join(name for name,_ in locs),' '.join(url for _,url in locs)])
 sources=''.join(f'<a href="{url}" target="_blank" rel="noopener">{name}</a>' for name,url in locs)
 detail=f'<a class="log" href="{log}">View {log} ↗</a>' if log else ''
 view.append(f"""<details data-tier="{tier}" data-area="{esc(area)}" data-type="{evidence}" id="r{rank}" {'open' if rank<=3 else ''}>
 <summary><span class="num">{rank:03}</span><span class="badge {tier}">{tier}</span><strong>{esc(title)}</strong><span class="group">{esc(area)}</span><span class="evidence">{evidence}</span></summary>
 <div class="body"><p>{esc(issue)}</p><p class="next"><b>Change and acceptance test</b>{esc(fix)}</p><div class="links">{detail}{sources}</div></div></details>""")
(d/'README.md').write_text('\n'.join(md))
with (d/'findings.csv').open('w',newline='') as file:
 writer=csv.writer(file)
 writer.writerow(['Rank','Priority','Severity','Area','Finding','Evidence','Log','Observation and impact','Proposed change and acceptance test','Locations','Permalinks'])
 writer.writerows(out)
opts=''.join(f'<option>{esc(x)}</option>' for x in sorted({r[3] for r in data}))
(d/'index.html').write_text((d/'template.html').read_text().replace('<!--AREAS-->',opts).replace('<!--ROWS-->','\n'.join(view)))
for filename in ['README.md','experiments.md']:
 for link in re.findall(r'\]\(([^)]+)\)',(d/filename).read_text()):
  assert link.startswith('https://') or (d/link).is_file(),link
print('Validated',len(data),'ranked rows and',sum(len(r[5].split()) for r in data),'line references across',len(files),'pinned files')
