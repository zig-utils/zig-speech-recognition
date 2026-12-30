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
 rf=wave(kind=b'RF64',rf=True);base=wave()
 def patch(b,i,fmt,n):return b[:i]+le(fmt,n)+b[i+struct.calcsize('<'+fmt):]
 fmt=base[12:36]
 for name,w in [
  ('control',rf),('sample_count_mismatch',patch(rf,36,'Q',17)),('data_size_override',patch(patch(rf,28,'Q',60),76,'I',6400)),('rf_outer_short',patch(rf,4,'I',4)),('missing sentinel',patch(rf,4,'I',len(rf)-8)),('data zero',patch(rf,28,'Q',0)),('short riff',patch(base,4,'I',44)),('long riff',patch(base,4,'I',len(base)+42)),('orphan junk',patch(base+b'abc',4,'I',len(base)-5)),('truncated pad',wave(1,8,size=3201)[:-1]),('duplicate fmt',wave(prefix=fmt)),('conflicting fmt',wave(prefix=wave(depth=8)[12:36])),('mono stereo mask',wave(valid=16,mask=3)),('reserved mask',wave(valid=16,mask=1<<31)),('empty first',wave(multi=True,size=0)),('riff ds64',wave(prefix=rf[12:48])),('oversized cbsize',patch(wave(valid=16),36,'H',88)),('fmt invalid cbsize',patch(wave(valid=16),36,'H',1)),('truncated junk',wave(tail=True)[:-40]),('data shorter',patch(base,40,'I',6000)),('empty then data',wave(prefix=fmt+chunk(b'data',b'')))]:
  f.write_bytes(w);r=[name]
  for arg in [f,'-']:
   x=sp.run([os.environ['ASR'],'transcribe','-m','zig-out/r8/synthetic.bin','-f','verbose_json',arg],input=w,capture_output=True,timeout=10)
   r.append((x.returncode,json.loads(x.stdout)['duration'] if not x.returncode else x.stderr[:106].decode().strip()))
  print(json.dumps(r),flush=True)
