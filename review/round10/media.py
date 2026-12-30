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
 def riff(rest):return b'RIFF'+le('I',4+len(rest))+b'WAVE'+rest
 def formatdata(body):return riff(chunk(b'fmt ',body)+base[36:])
 def add(tag,data):return riff(fmt+chunk(tag,data)+base[36:])
 def ext(size,extra):return formatdata(base[20:36]+le('H',size)+extra)
 def wide(data,size,count):return patch(patch(data,28,'Q',size),36,'Q',count)
 def withfact(w,count):return riff(chunk(b'fact',le('I',count))+w[12:])
 for name,w in [
  ('normal',base),('fact',withfact(base,3200)),('sentinel bad fact',withfact(patch(base,40,'I',0xffffffff),5)),('fact after',riff(base[12:]+chunk(b'fact',le('I',5)))),('2 facts',withfact(withfact(base,3200),3200)),('unknown fact',withfact(base,0xffffffff)),('fact zero',withfact(base,0)),
  ('empty INFO',add(b'LIST',b'INFO')),('truncated INFO',add(b'LIST',b'INFOINAM'+le('I',48)+b'X')),('bad LIST type',add(b'LIST',bytes(4))),('good INFO',add(b'LIST',b'INFO'+chunk(b'INAM',b'X'))),('missing cue',add(b'cue ',le('I',5))),('orphan label',add(b'LIST',b'adtl'+chunk(b'labl',le('I',1)+b'Label'))),('short broadcast',add(b'bext',b'X')),('extra format bytes',ext(0,b'ABCD')),('extra cb bytes',ext(1,b'ab')),
  ('rf64',rf),('RF64 classic unknown count',wide(patch(rf,76,'I',6400),0,0)),('RF64 classic count',wide(patch(rf,76,'I',6400),0,3200)),('RF64 missing container size',patch(wide(patch(rf,76,'I',6400),0,3200),20,'Q',0)),('RF64 unknown bounds',patch(patch(rf,20,'Q',0),28,'Q',2**64-1)),('RF64 unknown counts',patch(wide(rf,2**64-1,0),20,'Q',0)),('RF64 unknown zero',patch(wide(rf,0,0),20,'Q',0)),('RF64 unknown trailing',patch(wide(rf,2**64-1,0),20,'Q',0)+bytes(3200)),
  ('bad sample count',patch(rf,36,'Q',3210)),('RF64 multi',wave(kind=b'RF64',rf=True,multi=True)),('trailing',base+base),('one extra byte',base+b'X'),('padding only',base+bytes(16)),('low valid bits',wave(valid=12)[:-2]+b'\x0f\0'),('bad fmt',wave(avg=1000)),('zero frames',wave(size=0))]:
  f.write_bytes(w);row=[name]
  for strict in [[],['--strict-wave']]:
   for arg in [f,'-']:
    p=sp.run([os.environ['ASR'],'transcribe','-m','zig-out/r9/synthetic.bin','-f','verbose_json','--stats',*strict,arg],input=w,capture_output=True,timeout=30)
    row.append([p.returncode,json.loads(p.stdout)['duration'] if not p.returncode else None,p.stderr.decode().replace(tmp,"TMP").splitlines()[:1]])
  print(json.dumps(row),flush=True)
