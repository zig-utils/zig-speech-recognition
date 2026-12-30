from pathlib import Path
p=Path('review/fix3/report.py')
s=p.read_text().replace('metal3.log','currentmetal.log').replace("state=status['conclusion'] or status['status']", """jobs=json.loads(sp.check_output(['gh','api','repos/zig-utils/'+repo+'/actions/runs/'+str(run)+'/jobs?filter=latest&per_page=100'],text=True))['jobs']
    state=(status['conclusion'] or status['status'])+' · '+str(sum(j['conclusion']=='success' for j in jobs))+'/'+str(len(jobs))
    if status['conclusion']=='success':
        assert all(j['conclusion']=='success' for j in jobs)
    assert all(j['head_sha']==full for j in jobs)""")
s=s.replace("'- [Library tests]", """'- The [hosted macOS speech job](https://github.com/zig-utils/zig-speech-recognition/actions/runs/52197056684/job/161415902877) passed 128 tests with three skips, both Apple kernel parity checks, the safe build and 20,000 fuzz iterations. The [local default test build](currentdefault.log) passed. The local OS killed compiler processes on independent safe-mode and fuzz builds, so the corresponding results are from hosted CI.',
'- [Library tests]""")
p.write_text(s)
