import csv,collections,subprocess,pathlib
root=pathlib.Path(__file__).parent
def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()
base="98780dd"
url="https://github.com/zig-utils/zig-speech-recognition"
fixes={}
for line in (root/"fixes.md").read_text().splitlines():
    items,commit=line.split()
    for item in items.split(","):
        assert item not in fixes
        fixes[item]=commit
entries=list(csv.DictReader((root/"findings.csv").open()))
commits={line.split(" ")[0]:line.split(" ",1)[1] for line in git("log","--format=%h %s",base+"..HEAD").splitlines()}
assert len(fixes)==len(entries)==100 and set(fixes.values())<=commits.keys()
with (root/"resolutions.md").open('w') as f:
    def line(s=''): print(s,file=f)
    line('# Speech recognition audit fixes')
    line()
    line(f'[Original findings](README.md) · [Changes since the audit]({url}/compare/{base}...{git("rev-parse","HEAD")})')
    line()
    line('Each row identifies the change that addresses the original finding. A shared commit means that the findings had a common implementation. The source locations refer to the original revision.')
    line()
    for priority in sorted(set(r['Severity'] for r in entries)):
        group=[r for r in entries if r['Severity']==priority]
        line('## '+priority+' · '+str(len(group))+' findings')
        line()
        line('| ID | Original location | Change | Commit |')
        line('| --- | --- | --- | --- |')
        for r in group:
            i=r['ID']
            h=fixes[i]
            line(f"| {i} | [{r['Locations']}]({r['Source']}) | {commits[h].split(': ',1)[-1]} | [`{h}`]({url}/commit/{h}) |")
        line()
    line('## Follow-up checks')
    line()
    for key,sha in [('002','9ae52c3'),('084','d31f9e1'),('094','2636edf'),('099','c9b86a5'),('053','a3bc53e'),('061','8d956df')]:
        line(f"- {key} · [{commits[sha].split(': ',1)[-1]}]({url}/commit/{sha})")
    line()
    line('[GitHub Actions for the reviewed head]('+url+'/actions/runs/52062784962)')
print(collections.Counter(row['Severity'] for row in entries))
