"""Validate the post-change captures and attach evidence to each original rank."""
from collections import Counter
import csv, json, re
from pathlib import Path

D=Path(__file__).resolve().parent
A=D/'after'
def read(file, n, root=A):
    data=(root/file).read_text().splitlines()
    assert len(data)==n,(file,len(data))
    return data
def log(name,n,root=A):
    return [json.loads(line) for line in read(name+'.jsonl',n,root)]
def norm(s):
    return re.findall('[a-z0-9]+',s.lower().replace("'","").replace('’',''))
def boundaries(s):
    # Compare sentence endings by their positions between words.
    return [len(norm(s[:m.start()])) for m in re.finditer(r'[.!?]+(?=\s|$)',s)]
def metrics(data):
    return dict(total=len(data),exact=sum(r['exact'] for r in data),
        warned_correct=sum(r['exact'] and r['warning']>0 for r in data),
        warned_errors=sum(not r['exact'] and r['warning']>0 for r in data))

old=log('speech',273,D)
new=log('speech',273)
changes=[]
for i,(x,y) in enumerate(zip(old,new),1):
    assert (x['pcm'],x['target'])==(y['pcm'],y['target'])
    assert not x['exact'] or y['exact'],i
    assert y['exact']==(norm(y['target'])==norm(y['got']))
    if x['got']!=y['got'] or x.get('prior',x['got'])!=x['got']:
        changes.append(dict(row=i,target=y['target'],prior=x['prior'] if 'prior' in x else '',before=x['got'],after=y['got'],
           before_spans=x['spans'],after_spans=y['spans'],same_words=norm(x['got'])==norm(y['got']),
           sentence_positions=[boundaries(v) for v in (y['target'],x['got'],y['got'])]))
(A/'changes.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2)+'\n')
assert not new[0]['got'] and new[126]['warning']
assert all(r['windows'].get('confirmed_openings') for r in new[5:13])
assert all(r['windows'].get('disputed_openings') for r in new[1:5])
assert all(r['windows'].get('connected_checks') for r in new[198:203])
assert all(not r['windows'].get('connected_repairs') or r['exact'] for r in new)
summary=dict(before=metrics(old[13:]),after=metrics(new[13:]),partitions=metrics(new[1:13]),
    sentence_boundaries={label:sum(boundaries(r['got'])==boundaries(r['target']) for r in group[13:]) for label,group in [('before',old),('after',new)]},
    corrections=sum(r['windows'].get('connected_repairs',0) for r in new))
reference=log('reference',42)
for x,y in zip(log('reference',42,D),reference):
    assert x[:4]==y[:4] and norm(x[5])==norm(y[5]),x[0]
summary['reference_raw_changes']=[x[0] for x,y in zip(log('reference',42,D),reference) if x[5]!=y[5]]
beats=log('beats',18)
for x,y in zip(log('beats',18,D),beats):
    assert x['pcm']==y['pcm'] and x['cap']==y['cap'] and not y['missed']
    if y['cap']: assert max(y['widths']+[c['beam'] for c in y['candidates']])<=y['cap']
    if y['edits']: assert y['opening_end_ms'] and y['opening_probability'] is not None
summary['beats_exact']=sum(r['edits']==0 for r in beats)
controls=log('controls',146)
assert all('error' not in r for r in controls)
groups={}
for group in sorted({r['group'] for r in controls}):
    data=[r for r in controls if r['group']==group]
    groups[group]=dict(samples=len(data),exact=sum(r['exact'] for r in data),
       errors_without_warning=sum(not r['exact'] and not r['windows'] for r in data),
       warned_correct=sum(r['exact'] and r['windows']>0 for r in data))
    if group=='nonvoice': assert all(r['got']=='' for r in data)
    if group=='interval': assert all(not r['stats'].get('connected_repairs') for r in data if r['target'].count('Do')==5)
    if group=='cue':
        prompted=[r for r in data if r['options']]
        groups[group]['cue_adherence']=sum(norm(r['got'])[-1:]==norm(r['options'][-1])[-1:] for r in prompted)
        groups[group]['prompted']=len(prompted)
summary['controls']=groups

before=read('probe.txt',461,D)
probe=read('probe.txt',461)
profile=read('profile.txt',462)
assert before[:268]==probe[:268]
expected=read('expected-masks.tsv',180,D)
mask_ids={int(i) for row in (D/'masking.psv').read_text().splitlines() for i in row.split('|')[1].split(',')}
for i,reference_text in enumerate(expected,1):
    j=i+267
    assert probe[j]==profile[j] and probe[j].endswith('\t'+reference_text)
    assert (probe[j]!=before[j])==(i in mask_ids),i
policies=read('policies.txt',360)
assert all(line.split('\t')[3].startswith('0/') for line in policies)
summary['incremental_comparisons']=sum(int(line.split('\t')[3].split('/')[1]) for line in policies)
summary['mask_examples']=len(mask_ids)
score_ids={int(i) for row in (D/'scoring.psv').read_text().splitlines() for i in row.split('|')[0].split(',')}
for i in score_ids:
    assert profile[i-1].split('\t')[5]==str(i>83).lower(),i
assert profile[163].split('\t')[5]=='true'
summary['score_examples']=len(score_ids)
renders={f:json.loads(text) for row in profile if row.startswith('render\t') for _,f,text in [row.split('\t',2)]}
for f in ('tsv','tsv_speakers','csv'):
    assert 'display_end_ms' in renders[f] and 'redaction_continuation' in renders[f]
    assert '100\t101\t500\tfalse' in renders[f].replace(',','\t')
assert '99:59:59.999' in renders['md'] and '\u2060[00:02.50]' in renders['lrc']
assert 'MIXED' in renders['ass'] and any(r.startswith('stats\t1\t3\t') for r in profile)
signals=read('signals.txt',32)
for mode in ('false','true'):
    packets=[r.split('\t') for r in signals if r.startswith('packets\t'+mode)]
    assert len(packets)==4 and len({p[4] for p in packets})==1
    assert all(int(r[5])>0 and int(r[8])>0 and (int(r[9])==0)==(mode=='true') for r in packets)
client=log('client',139)
for i,code in {11:'WaveHeaderRequired',14:'InvalidDraftModel',17:'InvalidHotword',19:'InvalidPrompt',20:'InvalidUtf16',29:'InvalidSeed',30:'InvalidSeed',31:'InvalidSeed',36:'WorkerOnly',37:'WorkerOnly',41:'InvalidOptions',42:'InvalidOptions',43:'InvalidOptions',44:'InvalidOptions',46:'InvalidEndpoint',92:'InvalidPrompt',93:'InvalidHotword',95:'InvalidSeed',97:'WaveHeaderRequired'}.items():
    assert client[i-1][2]==code,(i,client[i-1])
assert client[96][-1]==4800 and client[46][2]['silenceClamped'] and client[48][2]['endpoint']=='disabled'
assert 'NaN' in client[52][0] and 'NaN' in client[52][3]
assert {r[2].get('pendingStage') for r in client[99:] if isinstance(r[2],dict)}>={'frame','resampler','recognizer'}
for i in (102,103,112,113): assert client[i-1][2]['reason']=='buffering'
assert client[107][2]['generation']==0 and client[108][2]['generation']==1
cli=log('cli',60)
for n in (2,3,32,33,34,35):
    for line in cli[n-1][3].splitlines(): json.loads(line)
for i in [9,10,22]: assert cli[i-1][1]!=0
assert json.loads(cli[33][3].splitlines()[-1])['rolled_back']
assert json.loads(cli[34][3].splitlines()[-1])['failed']==1
contracts=json.loads((A/'contracts.json').read_text())
assert not contracts['technical']['primary_zero_edits']
for p in ['technical','spoken','spoken_dmy']: assert contracts[p]['profile']==p
for mode in ('fixed','adaptive'): assert contracts[mode+' 0.00001']!=contracts[mode+' 0.05']


outcomes={}
def record(n,proof,outcome,status='Implemented'):
    assert n not in outcomes and (D/proof.split('#')[0]).is_file(), (n,proof)
    outcomes[n]=(status,outcome,proof)
for rank,value in {
 1:'Only plain records pass validation. Map and Date now raise InvalidOptions.',
 2:'Custom prototypes are rejected before cloning or transfer.',
 3:'Non-enumerable keys and accessor properties fail before values are read.',
 48:'Raw PCM with strictWave fails locally and on workers before transferring the buffer.',
 49:'Draft models must be live SpeechModel instances before packing.',
 50:'A failing hotword is identified by zero-based index on either thread.',
 51:'Unencodable model prompts now have a dedicated InvalidPrompt error.',
 52:'InvalidUtf16 identifies a lone surrogate before conversion to UTF-8.',
 53:'An accepted packet without a comparison now returns buffering.',
 127:'InvalidSeed reports the bigint range through the unsigned 64-bit maximum.',
 128:'Local calls reject ownership flags. Workers validate transfer intent before dispatch.',
 130:'InvalidEndpoint lists both supported policies.',
 131:'The stream snapshot records the requested interval, applied interval, clamp and disable state.',
 132:'The trace labels nonfinite values explicitly and integer errors include the received value.',
 133:'Flush closes the current generation. A fresh cursor and incremented generation follow it.',
 134:'A snapshot separates frame, resampler, recognizer and redaction state and reports buffered counts.'
}.items(): record(rank,'after/client.jsonl',value)
for rank,value in {
 54:'Parallel failures are indexed JSON events followed by one summary. The two-failure test parses every line.',
 55:'File rollback reports failed input and applied counts on stderr. Existing content survives.',
 129:'The four decoder timing and alignment combinations retain segment bounds. Only alignment adds words.',
 135:'Skipped events carry each input path and index, including repeated names.',
 136:'Text and JSON diagnostics name --seed at both invalid boundaries. The maximum succeeds.',
 138:'--stats reports requested and active workers and the limiting factor.',
 140:'Both endpoint modes report zero as an explicit disable switch.',
 141:'--silence-rms-threshold distinguishes the same quiet PCM at two finite thresholds.',
}.items(): record(rank,'after/contracts.json',value)
for rank,value in {
 137:'The shared positive track ID range ends at 4294967295.',
 139:'A positive millisecond step is accepted up to the model limit. Integration covers 1, 50, 199, 200 and 201 ms.',
 142:'Structured statistics separate run concurrency and indexed input timings from transcript data.'
}.items(): record(rank,'after/cli.jsonl',value)
for rank,value in {
 56:'--table-display-bounds retains the 100–500 ms visible mask and labels the continuation.',
 57:'CueStats.speaker_collisions records the mixed centisecond while preserving both labels.',
 143:'--explicit-tsv-units names both millisecond columns in both TSV formats.',
 144:'--markdown-hours preserves hour navigation beyond a day.',
 145:'unescapeLyric strips one generated prefix. Literal leading joiners are doubled.',
 146:'CueStats counts short display spans and reports peak characters per second without editing timing.',
 147:'validate_text rejects aggregate mismatches after skipping whitespace and empty continuation text.'
}.items(): record(rank,'after/profile.txt' if rank not in [145,147] else '../../src/export/formats.zig',value)
for rank,group,description in [
 (89,'turns','The previously silent Stock substitution now carries a retry warning. Unsplit and split word timings remain available.'),
 (90,'release','Both directions remain confusable. The paired releases include ten 10 ms energy and crossing measurements.'),
 (91,'interval','Only a second complete decode with the same word and unchanged suffix can reduce a count. Five-word readings still fail independently.'),
 (92,'prefix','Compared shortened and complete openings against Ways and Wakes. Daniel still substitutes both.'),
 (93,None,'Independent split agreement distinguishes eight recovered openings from four unresolved ones. Warnings remain visible.'),
 (94,'cue','Prompted and unprompted commands are scored separately. A context warning does not identify the correct homophone.'),
 (95,'right','Compared 0, 120 and 320 ms releases for Lift, List and Left across four voices.'),
 (96,'vowel','Measured Call, Cool and Cull with VAD on and off. The acoustic threshold was retained.'),
 (97,'plural','Singular and plural references include final active sample positions and timed words, with and without VAD.'),
 (98,'fragment','Compared End, Send, letters and abbreviations with 300 ms of extra right context. Errors remain.'),
 (99,'fragment','Captured duration, lexical token count and word count for short and two-word candidates without retaining candidate text.'),
 (100,None,'Both failed greedy prefixes have a measured boundary and first-token probability. All beam caps held.'),
 (102,'transient','Checked the intervening 100 ms and sustained attacks before trimming. Click and spoken lead-ins were synthesized.'),
 (103,'floor','The detector shares the rhythm amplitude bounds. Gain and seeded additive noise controls still expose missed cuts.'),
 (154,'nonvoice','Both engines stay empty on digital silence, click, pop and chord. The recovered May clip still succeeds.'),
 (155,None,'Sentence-boundary positions are scored separately. Raw text changes retain the original and current segment times.'),
 (163,'later','Opening detection now runs after the first turn too. One of two later requests still changes words.')
]:
    proof={93:'speech.jsonl',100:'beats.jsonl',155:'changes.json'}.get(rank,'controls.jsonl')
    if group:
        g=groups[group]
        description+=f" Group {group} matched {g['exact']}/{g['samples']} normalized targets."
    record(rank,'after/'+proof,description,'Measured')
for rank,value in {
 101:'The configuration snapshot exposes current mask modifiers, including the intentional reset on successful reconfiguration.',
 157:'Started streams return StreamStarted with the existing numeric status. Reset unlocks configuration.',
 158:'The size-checked diagnostics getter returns pending stage, frame deficit, counts, interval and generation in one call.',
 159:'Stream JSON reports private_context when retained redaction context blocks replay progress.',
 160:'verified_boundary describes an actual early commitment using the current reused boundary and at least 8000 samples.',
 161:'Discard traces keep the first eight entries, an omitted count and the last interval.',
 162:'Warnings up to 250 ms apart share an event. warned_ms excludes gaps and double-counted overlap.',
 104:'Strict alignment is opt-in and validates declared alignment and offsets. Omitted metadata defaults to 32.',
 105:'Sorted byte ranges reject exact aliases and partial overlaps before ownership transfer.',
 165:'Both vocabulary key orders reject mismatches with zero owned token-slab bytes.',
 166:'A truncated tensor reports its descriptor and required and available bytes without payload data.',
 167:'Legacy resume reports unverified_settings. --strict-resume rejects incomplete comparisons.',
 168:'A shared ordered field list drives checkpoint serialization and mismatch reporting.',
 169:'Bounded selection keeps a heap of retained indices and reuses frequency storage for inverse lookup.',
 170:'Capacity, slot and ranking bytes and resident cache use are reported separately.',
 171:'Per-stream conditions wake only the eligible head on slot release. Four waiting threads exercise four distinct exits.',
 172:'Separate counters attribute deadline, client cancellation and shutdown once. Shutdown has priority.',
 173:'PCM parameters share the quote-aware tokenizer and reject malformed quotes.',
 174:'Duplicate errors identify the canonical key and both sources, without including values.',
 175:'Latency quantiles sort a copy, preserving a frozen timeline.',
 176:'Zero-second expectations and zero baselines are distinct from an unspecified target.',
 177:'Structured archive changes include both SHA-256 digests, even for equal sizes.',
 178:'All three named Apple checks ran with the root test, including Accelerate and Metal.',
 179:'-Dtest-suite selects one root. The default still includes all four and the C smoke test.'
}.items():
    file=next(path for ranks,path in [
        ([101,157,158],'tests/c/smoke.c'),([159,160],'src/decode/stream.zig'),
        ([161,162],'src/decode/Transcriber.zig'),([104,105,165,166],'src/model/gguf.zig'),
        (range(167,171),'src/train/Trainer.zig'),(range(171,175),'src/server.zig'),
        ([175,176],'tests/contention.test.ts'),([177],'tests/distribution.py'),
        ([178,179],'review/round13/after/verification.txt')] if rank in ranks)
    record(rank,'../../'+file,value)
record(156,'after/signals.txt','Capacity and estimated relocated PCM bytes are reported for four packet sizes. Output hashes agree within each detector.')
record(164,'after/signals.txt','Score and flag shifts are counted separately over one minute of audio. Neural scores use synthetic weights.')
guest=read('freebsd.txt',4)
assert '14.4-RELEASE' in guest[0] and 'amd64' in guest[0] and guest[3]=='PASSED_C_SMOKE'
silence=json.loads(guest[2])
assert silence['text']=='' and silence['duration']==0.5
record(180,'after/freebsd.txt','The CLI, half-second silence transcription and dynamic C smoke passed on FreeBSD 14.4 amd64 under QEMU. The staged release has a separate CI gate.')
with (D/'findings.csv').open() as f:
    rows=list(csv.DictReader(f))
results=[]
for row in rows:
    i=int(row['Rank'])
    if row['Area']=='Redaction':
        ids=[int(x) for x in row['Log'].split(':')[1].split(', ')]
        value=' · '.join(probe[j-1].split('\t')[4] for j in ids)
        record(i,'after/probe.txt#L'+str(ids[0]),'Combined policy output — '+value)
    elif row['Area'] in ('Technical scoring','Locale scoring','Spoken forms'):
        ids=[int(x) for x in row['Log'].split(':')[1].split(', ')]
        assert all(n in score_ids for n in ids)
        profile_name='technical' if ids[0]<=83 else 'spoken'
        value='distinct' if profile_name=='technical' else 'equivalent'
        record(i,'after/profile.txt#L'+str(ids[0]),f"Opt-in {profile_name} profile scores the recorded pair(s) as {value}. Default comparisons are unchanged.")
    status,detail,proof=outcomes[i]
    results.append([i,row['Priority'],row['Area'],row['Finding'],status,detail,proof])
assert len(rows)==len(outcomes)==261
with (D/'implementation.csv').open('w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['Rank','Priority','Area','Finding','Status','Outcome','Evidence'])
    writer.writerows(results)
summary['status']=Counter(r[4] for r in results)
(A/'results.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
print('Checked',len(results),'findings',summary['status'],summary['after'])

