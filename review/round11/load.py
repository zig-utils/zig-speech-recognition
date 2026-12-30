"""Exercise the real load reporter against a controllable loopback fixture."""
import os, tempfile, json, subprocess, ast
from pathlib import Path
# Reuse the original fake server. Never start a real inference service.
tree=ast.parse(Path('review/round10/contention.py').read_text())
server=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and node.targets[0].id=='server')
server=server.replace('return Response.json({compute_slots:', '''return Response.json({
    kernel_ticket_wakeups:mode==='partial'?0.5:7+n,
    kernel_ticket_wait_ns:9007199254740000,
    kernel_broadcasts:mode==='missing'?undefined:1,
    kernel_directed_handoffs:mode==='flat'?7:7+n,
    compute_slots:''').replace('const badTiming=', '''if(mode==='slow' && call===2)await Bun.sleep(75)
  if(mode==='fail' && call===2)return new Response('',{status:503})
  const badTiming=''').replace("if(mode==='bad word')", """if(mode==='fail' && call===3)result.text='different'
  if(mode==='outside')result.segments=[{start:0,end:.5,text,words:[{word:text,start:0,end:.7}]}]
  if(mode==='reverse')result.words=[{word:'cor',start:.7,end:.9},{word:'rect',start:0,end:.2}]
  if(mode==='overlap')result.words=[{word:'cor',start:.1,end:.4},{word:'rect',start:.3,end:.5}]
  if(mode==='tie')result.words=[{word:'cor',start:.1,end:.1},{word:'rect',start:.1,end:.4}]
  if(mode==='empty')result.words=[]
  if(mode==='null')result.words=null
  if(mode==='bad word')""").replace("if(mode==='empty')result.text=''","")
with tempfile.TemporaryDirectory() as tmp:
    mock=Path(tmp)/'mock'
    mock.write_text(server)
    mock.chmod(0o700)
    for mode in ['slow','fail','flat','missing','partial','reverse','overlap','tie','outside','omitted','empty','null']:
        env=dict(os.environ,ASR_BIN=str(mock),SCENARIO=mode,COUNTER=str(mock)+'.log',ASR_LOAD_MODE='sustained',
                 ASR_MAX_THREADS='1',ASR_EXPECT_WORDS=str(int(mode in ('omitted','empty','null','tie'))))
        p=subprocess.run(['bun','scripts/contention.ts','model',mock,'2','4'],env=env,timeout=120,capture_output=True)
        rows=[json.loads(line) for line in p.stdout.splitlines()]
        assert len(rows)==6,p.stderr
        row=rows[2]
        assert row['clients']==2 and row['requests']==4
        if mode=='partial': assert 'Invalid counter' in row['metricsError']
        elif mode in ('flat','missing'): assert 'wakesPerHandoff' not in row
        elif mode=='fail': assert row['errors']['http']==row['errors']['mismatch']==1 and row['completedPerSecond']>row['matchedPerSecond']
        elif mode in ('tie','slow'): assert row['failed']==0 and row['directedHandoffs']==4 and row['wakesPerHandoff']==1
        else: assert row['errors']['parse']==4
        print(json.dumps(dict(scenario=mode,**{k:row.get(k) for k in ['errors','elapsedMs','completedPerSecond','matchedPerSecond','directedHandoffs','wakesPerHandoff','metricsError','activity']})),flush=True)
