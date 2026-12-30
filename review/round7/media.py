from pathlib import Path
import struct,tempfile,subprocess as sp,os,json
le=lambda fmt,*args:struct.pack('<'+fmt,*args)
def chunk(tag,buf,sentinel=False):return tag+le('I',0xffffffff if sentinel else len(buf))+buf+b'\0'*(len(buf)%2)
def wave(code=1,depth=16,valid=None,size=3200,avg=None,mask=0,kind=b'RIFF',prefix=b'',rf=False,multi=False,tail=False):
 n=depth//8
 fmt=le('HHIIHH',code if valid is None else 65534,1,16000,avg if avg!=None else 16000*n,n,depth)
 if valid!=None:fmt+=le('HHII',22,valid,mask,code)+bytes.fromhex('00001000800000aa00389b71')
 data=bytes(size*n)
 rest=chunk(b'fmt ',fmt)+chunk(b'data',data,rf)
 if multi:rest+=chunk(b'data',data,rf)
 if tail:rest+=chunk(b"JUNK",bytes(3200))
 if rf:
  extra=le('I',1)+b'data'+le('Q',len(data)) if multi else le('I',0)
  ds=le('QQQ',4+len(prefix)+32+len(extra)+len(rest),len(data),size*(2 if multi else 1))+extra
  prefix+=chunk(b'ds64',ds)
 return kind+le('I',0xffffffff if rf else 4+len(prefix)+len(rest))+b'WAVE'+prefix+rest
with tempfile.TemporaryDirectory() as tmp:
 f=Path(tmp)/'test.wav'
 for name,w in [('normal',wave()),('rf',wave(kind=b'RF64',rf=True)),('bw',wave(kind=b'BW64',rf=True)),('riff64multi',wave(kind=b'RF64',rf=True,multi=True)),('pcm24',wave(depth=24,valid=20)),('pcm24-zero',wave(depth=24,valid=0)),('float64',wave(3,64)),('g711',wave(6,8)),('ext alaw',wave(6,8,8)),('ext mulaw',wave(7,8,8)),('lfe',wave(valid=16,mask=8)),('bad avg',wave(avg=7)),('multi',wave(multi=True)),('truncated',wave()[:-16]),('pcm8',wave(1,8)),('odd alaw',wave(6,8,size=3201)),('empty',wave(size=0)),('rf-no-ds64',wave(kind=b'RF64')),('multi plus metadata',wave(kind=b'RF64',rf=True,multi=True,tail=True))]:
  f.write_bytes(w);r=[name]
  for arg in [f,'-']:
   x=sp.run([os.environ['ASR'],'transcribe','-m','zig-out/round7/synthetic.bin','-f','verbose_json',arg],input=w,capture_output=True,timeout=10)
   r.append((x.returncode,json.loads(x.stdout)['duration'] if not x.returncode else x.stderr[:106].decode().strip()))
  print(json.dumps(r),flush=True)
