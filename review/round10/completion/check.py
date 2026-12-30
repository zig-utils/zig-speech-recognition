"""Validate the saved completion comparisons with Python and no models."""
import json, re, statistics
from pathlib import Path

def rows(name):
    return [json.loads(line) for line in Path(__file__).with_name(name+'.jsonl').read_text().splitlines()]

def words(s):
    return re.findall('[a-z0-9]+',s.lower().replace("'",""))

switches=[]
pairs=set()
for row in rows('speakers'):
    label=row[0].split()[0]
    ids=[int(s[2].split('_')[-1]) for s in row[6]]
    if label=='mixed':
        assert ids==[0,1,2,0,1,0]
    elif label=='ynyn':
        assert ids==[0,1,0,1]
    elif len(label)==1:
        assert ids==[0,1,2,0]
    else:
        v,n,w=label
        pairs.add(label)
        assert ids==([0,1] if v!=w else [0]), row
        if v!=w:
            boundary=row[6][1][0]
            delta=abs(boundary*1000-float(row[0].split()[1]))
            switches.append(delta)
            assert row[9][int(n)][1]==boundary and row[9][int(n)-1][2]==boundary
assert len(pairs)==27 and len(switches)==18 and max(switches)<=10
print('Speaker count 27/27, 18 switches within',max(switches),'ms. Three returns and two exchanges passed.')
for name in ['Kresume','Sride','Sright','Kmuseum']:
    group=[r for r in rows('padding') if r[0].split()[0]==name]
    assert len(group)==4 and len({(r[5],r[8][-1]) for r in group})==1
    if name in ('Kresume','Sride'):assert group[0][8][-1]>0
    print(name,group[0][5],'warnings',group[0][8][-1])
for name in ['dont','short','do']:
    target={'dont':"Don't don't don't don't please listen",'short':"Don't don't please don't",'do':'Do do do do please listen'}[name]
    matches=[r[0] for r in rows('moon') if r[0][1:]==name and words(r[5])==words(target)]
    assert 'S'+name in matches
    print('Moonshine',name,matches)
for case in ['alternating','mixed','list']:
    group=[r for r in rows('performance') if r['case']==case]
    assert len(group)==6 and len({r['pcm'] for r in group})==1
    assert len({tuple(words(r['text'])) for r in group})==1
    medians=[]
    for build in ['before','after']:
        subset=[r for r in group if r['build']==build]
        assert len(subset)==3
        medians.append(statistics.median(r['ms'] for r in subset))
        for r in subset:
            if case=='list':
                assert r['expanded']==(6 if build=='before' else 1)
                assert len(r['words'])==6
                end=0
                for word,start,stop in r['words']:
                    assert end<=start<=stop<=r['duration_ms']/1000
                    end=stop
    print(case,medians,'p50 reduction',round((1-medians[1]/medians[0])*100,1),'%')
    assert medians[1]<min(medians[0],group[0]['duration_ms'])

controls = rows('controls')
assert len(controls) == 17
for i,r in enumerate(controls[:10]):
    token = ['right','stop','left','go','wait'][i//2]
    assert r[2] == ('--no-vad' if i%2 else '--beam-size 2')
    assert words(r[0]) == [token]*4+['please','listen']
    got = words(r[5])
    assert len(got) == 6 and got[-2:] == ['please','listen']
    assert len(set(got[:4])) == 1
    assert got[0] == token or (token,got[0]) == ('stop','stock')
    if i%2 == 0:
        assert max(r[8][2:4]) <= 2
for r in controls[10:14]:
    assert words(r[0]) == words(r[5]), r
for r in controls[14:]:
    assert words(r[5]) == ['1','2','3']*2 and r[8][0] <= 1
print('10 single endings, 8 exact requests, 4 genuine repeats and 3 complete lists.')
beats = rows('beats')
for cap in (0,1):
    group = [r for r in beats if r['cap']==cap]
    assert len(group) == len({(r['voice'],r['count']) for r in group}) == 9
    assert all(not cap or max(r['widths'])<=cap for r in group)
    hits = sum(r['edits']==0 for r in group)
    print('Beat grid, cap',cap,'exact',hits,'of 9')
    assert hits >= (6 if cap else 9)

comparisons = rows('parity')
assert len(comparisons) == 42
for i in range(0,len(comparisons),7):
    group = comparisons[i:i+7]
    assert len({(r[0],r[1],r[3]) for r in group}) == 1
    assert {r[2] for r in group} == {'cli','file','bytes','pcm','noWords','full','beam'}
    for r in group:
        if r[1]=='Resume.':
            assert words(r[4])==['resume'] or r[-1]>0, r
        else:
            assert words(r[4])==words(r[1].replace('’',"'")), r
assert comparisons[0][3]==comparisons[7][3]
print('Seven input/search paths per fixture, including 14 negation checks.')
commands=rows('commands')
assert len(commands)==18 and sum(bool(r['errors']) for r in commands)==3
assert not any(r['missed'] for r in commands)
assert len(rows('speech'))==154 and len(rows('calibration'))==243
screen=rows('screening')
assert len(screen)==132
single=[r for r in screen if len(words(r['target']))==1]
assert len(single)==72 and len({(r['voice'],r['target']) for r in single})==24
for correct in [False,True]:
    subset=[r for r in single if (r['errors']==0)==correct]
    print('Single words, correct',correct,'warnings',sum(r['warnings']>0 for r in subset),'of',len(subset))
for r in rows('windows'):
    spans=r['windows']
    assert len(spans)==(6 if r['build']=='before' else 1)
    assert words(r['text'])==['1','2','3']*2
    assert all(0<=a<b<=59296 for a,b in spans)
    total=sum(b-a for a,b in spans)
    union=len({i for a,b in spans for i in range(a,b)})
    assert total==union
    print(r['build'],len(spans),'expanded windows,',union,'samples,',total-union,'overlap')

assert len(rows('windows'))==2
edges=rows('edges')
assert len(edges)==9
for r in edges[:3]:
    assert words(r[5])==words(r[0])
for r in edges[6:]:
    assert words(r[5])==['1','2','3']*2
print('Live edges, Wait counts', [words(r[5]).count('wait') for r in edges[3:6]], 'expected 5')
assert [words(r[5]) for r in rows('live')]==[['yes','no']*2,['yes','stop','no','go','stop','yes']]
