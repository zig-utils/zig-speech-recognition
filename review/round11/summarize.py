"""Summarize the recorded replay. All paths are local to the implementation report."""
from pathlib import Path
from collections import Counter
import itertools,json,statistics,html
d=Path(__file__).parent/'after'
def rows(name):
    return list(map(json.loads,(d/(name+'.jsonl')).read_text().splitlines()))
def pattern(ids):
    run=[x for x,g in itertools.groupby(ids)]
    return None if None in run else ''.join(chr(65+list(dict.fromkeys(run)).index(x)) for x in run)
def rates(a, decision):
    bad=sum(bool(x['spoken_edits']) for x in a)
    tp=sum(bool(x['spoken_edits']) and bool(decision(x)) for x in a)
    fp=sum(not x['spoken_edits'] and bool(decision(x)) for x in a)
    return dict(n=len(a),errors=bad,warned_errors=tp,false_warnings=fp,misses=bad-tp,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/bad if bad else None)
def report():
    voice=rows('voice')
    screen=rows('screen')
    report={}
    for r in rows('replay-final'):
        name=r[0]
        expected={'S return':'ABCA','D return':'ABCA','K return':'ABCA','ynyn':'ABAB','mixed':'ABCABA'}.get(name)
        if expected and r[1]=='q8':
            actual=pattern([s[2] for s in r[6]])
            report.setdefault('returns',{})[name]=dict(expected=expected,observed=actual,correct=actual==expected)
    pairs=[r for r in voice if r['kind']=='pair']
    report['pairs']=dict(total=len(pairs),right_order=sum(r['order_exact'] for r in pairs),aligned=sum(r['aligned'] for r in pairs),
             mean_attributed_wer=statistics.mean(r['attributed_wer'] for r in pairs),errors=[r['voice'] for r in pairs if not r['aligned']])
    report['counts']={kind:dict(samples=len(group),literal_exact=sum(not r['literal_edits'] for r in group),
          spoken_exact=sum(not r['spoken_edits'] for r in group)) for kind,v in itertools.groupby(sorted(voice+screen,key=lambda x:x['kind']),key=lambda x:x['kind']) for group in [list(v)]}
    report['timing']={r['voice']:[r['median_error_ms'],r['max_error_ms']] for r in voice if r['kind']=='list'}
    single=[r for r in voice+screen if r['kind'] in ('heldout','screen') and len(r['target'].split())==1]
    report['reasons']={key:rates(single,lambda x:x[key]) for key in ['low_confidence_windows','search_disagreements','uncertain_commands']}
    report['by_voice']={}
    for speaker in sorted({r['voice'] for r in single}):
        a=[r for r in single if r['voice']==speaker]
        report['by_voice'][speaker]=dict(overall=rates(a,lambda x:x['low_confidence_windows']),
            names=rates([x for x in a if x['target'] in ['Maya.','Alice.','Anna.']],lambda x:x['low_confidence_windows']),
            confusion={mode:dict(Counter(r['target'].rstrip('.')+' → '+(r['got'].strip('.,! ') or 'empty') for r in a if r['target'] in ['Ride.','Right.','Stop.','Stock.'] and r['flags']==flags)) for mode,flags in [('default',[]),('hint',['--hotword','right,ride,stop,stock'] if speaker in ('Moira','Aman') else ['--hotword','stop,stock,right,ride'])]})
    report['duration']={}
    # Offline counterfactuals use recording length. Actual preprocessing can
    # shorten the command, and reported warnings include other evidence.
    for lo,hi in [(0,8000),(8000,9600),(9600,11200),(11200,12800),(12800,32000)]:
        bucket=[r for r in single if lo<=r['samples']<hi and len(r['scores'])==1 and r['scores'][0] is not None]
        report['duration'][str(lo//16)+'–'+str(hi//16)]=dict(
            step=rates(bucket,lambda x:x['scores'][0]<(-.32 if x['samples']<=9600 else -.65)),
            smooth=rates(bucket,lambda x:x['scores'][0]<-.32-.33*max(0,min(1,(x['samples']-9600)/4800))))
    return report
if __name__=='__main__':
    r=report()
    (d/'summary.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
    lines=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Short command warnings</title><style>body{font:16px/1.5 system-ui;color:#173043;max-width:850px;margin:3rem auto;padding:1rem} table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.5rem;border-bottom:1px solid #dce3ec}meter{width:6rem;vertical-align:middle}summary{cursor:pointer}h2{margin-top:2rem}</style><h1>Short command warnings</h1><p>Estimated from recording length and one available segment score. The recognizer also considers activity and search disagreement. Empty denominators have no estimate.</p><table><tr><th>Duration (ms)<th>Threshold<th>Trials<th>Precision<th>Recall</tr>']
    for duration,b in r['duration'].items():
        for key,row in b.items():
            def bar(value):
                return '—' if value is None else f'<meter value="{value}"></meter> {value:.0%}'
            lines.append(f'<tr><td>{duration}<td>{key}<td>{row["n"]}<td>{bar(row["precision"])}<td>{bar(row["recall"])}</tr>')
    lines.append('</table><h2>Observed warnings and word choices</h2>')
    for name,s in r['by_voice'].items():
        totals=s['overall']
        lines.append(f'<details><summary>{html.escape(name)} · {totals["false_warnings"]} false warnings · {totals["misses"]} missed errors</summary><pre>'+html.escape(json.dumps(s,indent=2,ensure_ascii=False))+'</pre></details>')
    (d/'confidence.html').write_text('\n'.join(lines)+'</html>\n')
