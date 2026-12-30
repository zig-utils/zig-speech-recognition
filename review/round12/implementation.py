"""Build the rank-by-rank implementation record. Run from the project root."""
import csv
import json
from pathlib import Path

root=Path('review/round12')
after=root/'after'
findings=list(csv.DictReader((root/'findings.csv').open()))
def capture(name):
    return (after/name).read_text().splitlines()
probe=[row.split('\t') for row in capture('probe.txt')]
before=(root/'probe.txt').read_text().splitlines()
clients=list(map(json.loads,capture('client.jsonl')))
cli=list(map(json.loads,capture('cli.jsonl')))
assert len(probe)==len(before)==276 and len(clients)==71 and len(cli)==67
diagnostics=list(map(json.loads,capture('diagnostics.jsonl')))
assert [r['exit']==0 for r in diagnostics]==[True,False,True,False]
assert len(diagnostics[0]['messages'])==4
assert clients[2][2]==clients[41][2]=='UnsupportedOption'
assert clients[47][1]!='ok' and clients[64][2]['pendingStage']=='frame'
assert clients[69][2]['pendingStage']=='resampler'
assert clients[44][2][-1]['longInterval'] and clients[43][2][-1]['endpoint']=='disabled'
assert all(clients[i-1][1]!='ok' for i in (17,18,19,22,23,25,26,27,28,30,32,33,37,38,39,40,41,42,47,48,66,71))
assert all(cli[i-1][1]!=0 for i in (2,4,16,21,35,42,43,44,53,62,65))
for i in (42,43):
    batch=list(map(json.loads,cli[i-1][2].splitlines()))
    assert [batch[-1][k] for k in ['completed','failed','skipped']]==[1,1,1]
    assert [x['type'] for x in batch]==['done','error','summary'] and batch[1]['index']==1
assert 'Input 2 of 2' in cli[43][3]
assert [list(json.loads(line))[0] for line in cli[52][3].splitlines()]==['warning','error']
runs=[line.split('\t') for line in capture('policies.txt')]
assert len(runs)==230 and all(x[3].startswith('0/') for x in runs)
print(sum(int(x[3].split('/')[1]) for x in runs),'matching incremental schedules')
assert len(capture('signals.txt'))==24
norm=[x.split('\t') for x in capture('norm.txt')]
old=(root.parent/'round11/after/probe.txt').read_text().splitlines()[:141]
assert len(norm)==289
for (x,y),previous in zip(norm[148:],old):
    assert (x==y)==(previous.split('\t')[5]=='true')
scope={}
def record(nums, evidence, change, status='Implemented'):
    for n in nums:
        assert n not in scope
        scope[n]=(status,evidence,change)

for f in findings:
    n=int(f['Rank'])
    if f['Area'].endswith('coring') or f['Area']=='Redaction':
        j=int(f['Log'].split(':')[1])
        row=probe[j-1]
        if row[0]=='score':
            assert (norm[j-1][0]==norm[j-1][1])==(row[5]=='true')
            assert (row[5]=='true')==(f['Priority']=='P3'),(n,row)
            text='Contextual scoring '+('equates' if row[5]=='true' else 'distinguishes')+' “'+row[2]+'” and “'+row[3]+'”.'
        else:
            assert row[0]=='mask'
            assert row[3]==row[4]
            assert ('[REDACTED:' in row[3])==(n not in (38,47))
            if n in (38,47): assert row[3]==row[2]
            assert (before[j-1]=='\t'.join(row))==(n in (54,130)),n
            text='Category output with the probe policies enabled — '+row[3]+'. Checked against incremental publication in both modes.'
            if n==54: text='The birth-cue policy includes ISO time. The broad date policy still masks the calendar portion only. Both have explicit regression cases.'
            if n==130: text='The broad date policy protects full dates. The birth-cue policy leaves unrelated calendar entries visible. Both have explicit regression cases.'
        record([n],'after/probe.txt#L'+str(j),text)
    elif f['Log'].startswith('client.jsonl:'):
        j=int(f['Log'].split(':')[1].split(',')[0].split('–')[0])
        row=clients[j-1]
        text='Binding probe — '+(' '.join(str(x) for x in row[1:]) if row[1]!='ok' else json.dumps(row[2],ensure_ascii=False))
        if n==123:text='Empty trimmed prompts and empty hints retain the direct transfer route. A detached test buffer reports zero bytes.'
        record([n],'after/client.jsonl#L'+str(j),text)
    elif f['Log'].startswith('cli.jsonl:'):
        j=int(f['Log'].split(':')[1].split(',')[0].split('–')[0])
        text={84:'Serial and jobs-mode envelope failures include input index, error kind and completion totals.',85:'Combined output names the failing file and its position. Atomic publication protects existing output.',86:'Warnings and errors are separate JSON objects, including when the endpoint is disabled.',87:'Numeric regions require three digits.',89:'Text scoring requires a concrete language. Audio detection stays separate.',146:'Blank prompts are trimmed and reported with --stats.',147:'Spoken digit validation names supported categories separately from card code validation.',148:'Track ID diagnostics include the supported range.',149:'Help and --stats explain zero as automatic speaker selection.',150:'Combined output rejects ambiguous dash paths and explains how to write ./-.',151:'Stats include requested and active job counts.',152:'Stats show the requested tag and effective recognition language.'}[n]
        evidence='after/diagnostics.jsonl' if n in (85,146,148,149,151,152) else 'after/cli.jsonl#L'+str(j)
        record([n],evidence,text)
record([55,65,66],'after/experiments.jsonl','Count usable frames once. The short fallback requires sustained, varying energy at EOF. Empty text can carry an activity flag. Review the gain, VAD and background controls.','Measured')
record([56,57],'after/repeats.jsonl','Separate acoustic evidence, disagreements, rhythm, search limits and retries. Merge warning windows separated by at most 250 ms and expose segment bounds. Corroborated repeats get a separate onset threshold.','Measured')
for n,description in {
58:'Compare Call and Cool on the same voices. Retain ambiguous outputs and expose the competing search margin.',
59:'Contrast default, no VAD and full context on the four initial consonants.',
60:'Compare singular and plural word endings at three trailing silence lengths.',
61:'Check matched endings with genuine And and Sand controls and record window activity.',
62:'Keep genuine two-word requests eligible and compare Save, Safe and See you.',
63:'Report a short prompt conflict as bit 64. The cue never replaces a recognized word.',
64:'Compare individual attacks with four-word runs and their closing instruction.',
69:'Canonicalize surplus zero lead on pulsed openings and compare the padded closing phrase.',
70:'Compare four and five beats independently from the closing phrase across three rates.',
71:'Measure recovered prefix identity and closing words separately.',
72:'Separate successful recovery counts from unresolved retries, rhythm and score warnings.',
73:'Record discarded sample totals by cause on the original recording clock.',
75:'Compare first tentative and confirmed text across cadences and a shorter initial step.',
76:'Measure input samples, encoder frames and closed-turn cache hits on each update.',
77:'Permit the prior agreed turn when a cached boundary precedes a substantial deferred fragment. Retain the partial tail.',
80:'Measure paired warm runs with full-window expansion enabled and disabled.',
131:'Compare June and Jane unprompted and with both name and calendar contexts.',
137:'Run recovery on the first bounded window with a following turn. Test three gaps around the boundary.',
138:'Count every decoder attempt in sample totals and each extra decode in the retry counter.',
141:'Record tentative substitutions and cumulative committed output separately at each cadence.',
142:'Compare word labels at two gains and three splice offsets. Nominal overlap does not guarantee simultaneous speech.',
143:'Compare six manually marked intervals for each of two connected lists. One output joined all digits and offers no internal boundaries. Keep the island refinement scoped to separated lists.'
}.items():
    record([n], 'after/boundaries.jsonl' if n==143 else 'after/profile.txt' if n in (75,80) else 'after/repeats.jsonl' if n==64 else 'after/experiments.jsonl',description,'Measured')
record([67,68,135,136],'after/signals.txt','Sweep active duration and one-frame dips at several lengths. Compare three sample rates and levels with hiss. Count retained PCM copies and simulate compacting a 96,000-sample buffer.','Measured')
record([78,79],'src/decode/Transcriber.zig','Compare exact names or single digits and check the final representable end before writing any alignment.')
record([81,82,83,144,145],'tests/c/smoke.c','Named mask constants cover the full replacement set. The header documents the 64-bit cursor, legacy field and null fallback. A checked wrapper reports invalid handles.')
record([109,213],'src/model/gguf.zig','Track declared and parsed vocabulary sizes independently and reject duplicate recognized metadata before model construction.')
record([110,111,215],'src/export/formats.zig','Reuse measured caption widths, account for whitespace and avoid splitting supported virama clusters.')
record([112,113],'src/train/Trainer.zig','Use little-endian bytes for shuffle inputs and PCM identities. Exercise exact restart under deterministic training.')
record([114,115],'src/train/Trainer.zig','Validate checksums, configuration and optimizer arrays before mutation. Version 5 names individual mismatches and supports loading versions 3 and 4.')
record([116,220],'src/train/Trainer.zig','Rank cache entries by reuse and recheck audio identity on subsequent epochs, including cached entries.')
record([117,222],'tests/integration.ts','Expose separate cancelled compute wait counts and durations and extend both histogram formats through five seconds.')
record([118,223,224,225,226],'src/server.zig','Account for upload activity separately. Notify on transitions, shorten deadline polling and drain cancelled pending jobs once during shutdown.')
record([119,227,228,229],'scripts/contention.ts','Separate supplied reference text, duration tolerance and exact repetition. Report warmup errors independently and mark percentiles below 20 samples.')
record([132],'src/decode/Transcriber.zig','Count blocked comparison searches without widening explicit greedy decoding.')
record([133],'src/decode/Transcriber.zig','Repeat counting and suffix extraction use the same punctuation boundaries.')
record([134],'after/profile.txt','Deduplicate trimmed case-sensitive phrases before tokenization. Check tokenizer call counts and exact sequence equality.')
record([214],'src/model/gguf.zig','Borrow token bytes from the model storage and retain a separately owned slice table. Verify token lifetime and deallocation in the synthetic GGUF test.')
record([216,217,218],'src/export/formats.zig','Fold whitespace for search, wrap long tokens and invalidate old asynchronous copy feedback on view changes.')
record([219,221],'src/train/Trainer.zig','Restrict optimizer validation to training and include the rollback buffer in memory accounting.')
record([230,231,232],'tests/distribution.py','Include byte and mode deltas in structured reports. Exercise malformed inputs, missing manifests and equal-size changes with exit status checks.')
assert len(scope)==len(findings)==232, set(range(1,233))-set(scope)
with (root/'implementation.csv').open('w',newline='') as file:
    out=csv.writer(file,lineterminator='\n')
    out.writerow(['Rank','Priority','Area','Finding','Status','Verification','Scope'])
    for f in findings:
        out.writerow([f[k] for k in ('Rank','Priority','Area','Finding')]+list(scope[int(f['Rank'])]))
print('232 ranks accounted for')
