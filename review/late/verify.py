from pathlib import Path
import tempfile,subprocess as sp,json,os,time,struct,signal
cmd=['zig-out/bin/asr','transcribe','-m','review/pipe/model.bin','-t','1','--no-vad','-f','verbose_json']
out=Path('review/late')
fixture=Path('src/audio/fixtures/late.m4a')
data=fixture.read_bytes()
base=data.index(b'mdat')-4
idx=data.index(b'moov')-4
stco=data.index(b'stco')+12
expected=json.loads(sp.check_output(cmd+[str(fixture)]))
with tempfile.TemporaryDirectory(dir=out) as t:
 d=Path(t).absolute()
 env=dict(os.environ,TMPDIR=str(d))
 for mb in [2,48]:
  extra=1024**2*mb
  head=data[:base]+struct.pack('>I4s',extra,b'mdat')
  body=bytearray(data[base:])
  struct.pack_into('>I',body,stco-base,struct.unpack_from('>I',data,stco)[0]+extra)
  with (out/f'{mb}.rss').open('wb') as metrics:
   p=sp.Popen(['/usr/bin/time','-l']+cmd+['-'],env=env,stdin=sp.PIPE,stdout=sp.PIPE,stderr=metrics)
   p.stdin.write(head)
   for i in range(extra//65536-1):p.stdin.write(bytes(65536))
   p.stdin.write(bytes(65536-8))
   p.stdin.write(body)
   p.stdin.close()
   result=json.loads(p.stdout.read())
   assert p.wait()==0 and expected['segments']==result['segments'] and expected['duration']==result['duration']
   assert not list(d.iterdir())
  print(mb,'MiB', (out/f'{mb}.rss').read_text().splitlines()[1], 'same transcript and no files left',flush=True)
 for sig in [signal.SIGINT,signal.SIGTERM,signal.SIGKILL]:
  p=sp.Popen(cmd+['-'],env=env,stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE)
  try:
   p.stdin.write(data[:base]+struct.pack('>I4s',1024**2*64,b'mdat')+bytes(1024**2*2))
   p.stdin.flush()
   assert p.poll() is None and not list(d.iterdir())
   p.send_signal(sig)
   p.wait(timeout=5)
   assert p.returncode==-sig and not list(d.iterdir())
   print(sig.name,'during copy, directory empty before and after',flush=True)
  finally:
   if p.poll() is None:p.kill()
