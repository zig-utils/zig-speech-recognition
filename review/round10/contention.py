"""Exercise the repository load-test reporter with controlled loopback responses."""
import json, os, subprocess as sp, tempfile
from pathlib import Path
server = r'''#!/usr/bin/env bun
import {appendFileSync} from 'node:fs'
const mode=process.env.SCENARIO
const threads=Number(process.argv[process.argv.indexOf('-t')+1])
let n=0
const app=Bun.serve({hostname:'127.0.0.1',port:0,async fetch(request){
  const url=new URL(request.url)
  if (url.pathname==='/metrics') {
    appendFileSync(process.env.COUNTER, String(n)+'\n')
    if (mode==='missing metrics') return Response.json({},{status:503})
    return Response.json({compute_slots:mode==='slots'?77:4,peak_compute:mode==='zero'?0:mode==='peak'?4:1,peak_kernel_workers:mode==='workers'?99:1})
  }
  const call=++n
  await request.arrayBuffer()
  if (mode==='all failed'||(mode==='bad warmup'&&call===1)) return new Response('',{status:503})
  const badTiming=mode==='invalid first'&&call===1
  const text=badTiming?'wrong':(mode==='mixed'&&call===2?'mismatch':'correct')
  const result={text,duration:1,timings:{queue_ms:badTiming?-1:2,dispatch_ms:1,reacquire_ms:0,inference_ms:3}}
  if(mode==='slow queue')result.timings.queue_ms=900000
  if(mode==='wrong sum'){result.timings.reacquire_ms=2;result.timings.dispatch_ms=2}
  if(mode==='fraction')result.timings.queue_ms=2.456
  if(mode==='duration drift')result.duration=call===1?1:2
  if(mode==='blank')result.text='   '
  if(mode==='zero time')result.timings.inference_ms=0
  if(mode==='bad word')result.words=[{word:'oops'}]
  if(mode==='empty')result.text=''
  if(mode==='zero duration')result.duration=0
  if(mode==='negative wait')result.timings.dispatch_ms=2.01
  if(mode==='huge')result.timings.inference_ms=900000
  if(mode==='warmup variance'&&call===1)result.text='warm'
  if(mode==='no json mime')return new Response(JSON.stringify(result))
  if(url.searchParams.get('stream')!=='true')return Response.json(result)
  const done={type:'transcript.text.done',...result}
  const delta={type:'transcript.text.delta',delta:result.text}
  const events=mode==='bad stream'?[done,done]:[delta,done]
  if(mode==='wrong event')return new Response(events.map(e=>'event: other\ndata: '+JSON.stringify(e)+'\n\n').join(''),{headers:{'Content-Type':'text/event-stream'}})
  if(mode==='stale count')done.segment_count=22
  if(mode==='bad delta'){delta.start=4;delta.end=1}
  if(mode==='empty delta')events.unshift({type:delta.type,delta:''})
  if(mode==='cr'){return new Response(events.map(e=>'data: '+JSON.stringify(e)+'\r\r').join(''),{headers:{'Content-Type':'text/event-stream'}})}
  if(mode==='bad framing')return new Response(events.map(e=>'data: '+JSON.stringify(e)).join('\n'))
  if(mode==='no sse mime')return new Response(events.map(e=>'data: '+JSON.stringify(e)+'\n\n').join(''))
  if(mode==='without done')return new Response('data: '+JSON.stringify(delta)+'\n\n')
  if(mode==='bad id')events[0].id=-4
  return new Response(events.map(e=>'data: '+JSON.stringify(e)+'\n\n').join(''),{headers:{'Content-Type':'text/event-stream'}})
}})
console.error(String(app.url)+' GET  /health')
'''
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    mock = root / 'asr'
    mock.write_text(server)
    mock.chmod(0o700)
    counter = root / 'requests'
    for mode in ['control','slow queue','wrong sum','fraction','duration drift','blank','zero time','bad word','wrong event','stale count','bad delta','empty delta','cr']:
        counter.write_text('')
        env = dict(os.environ, ASR_BIN=str(mock), SCENARIO=mode, COUNTER=str(counter), ASR_EXPECT_SILENCE='0')
        proc = sp.run(['bun','scripts/contention.ts','model',mock,'2','4'],env=env,capture_output=True,timeout=60)
        rows = [json.loads(line) for line in proc.stdout.splitlines()]
        assert len(rows)==12, proc.stderr
        i = int(mode in ['wrong event','stale count','bad delta','empty delta','cr'])
        row = {k:v for k,v in rows[i].items() if k not in ['completedTimings','timings','warmup','runs']}
        print(json.dumps([mode,proc.returncode,len(rows),counter.read_text().splitlines()[i],row]),flush=True)
