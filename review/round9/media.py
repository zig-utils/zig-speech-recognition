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
 for name,w in [
 ('base',base),('empty',wave(size=0)),('empty then data',riff(fmt+chunk(b'data',b'')+base[36:])),('data then empty',riff(base[12:]+chunk(b'data',b''))),
 ('split frame',riff(fmt+chunk(b'data',bytes(1))+chunk(b'data',bytes(6399)))),('zero fact',add(b'fact',b'')),('short fact',add(b'fact',bytes(1))),('wrong fact',add(b'fact',le('I',99))),('one extra fmt',formatdata(base[20:36]+b'X')),('bad cbsize',ext(400,b'')),('ok cbsize',ext(0,b'')),
 ('short list',add(b'LIST',b'x')),('empty list',add(b'LIST',b'')),('junk',add(b'JUNK',b'')),('zero id',add(bytes(4),b'xx')),('unprintable id',add(b'\0A\0B',b'X')),('fact as first',wave(prefix=chunk(b'fact',le('I',3200)))),
 ('ext 12',wave(valid=12)),('lfe only',wave(valid=16,mask=8)),('float32',wave(code=3,depth=32)),('float missing valid',wave(code=3,depth=32,valid=16)),('8bit pcm',wave(depth=8)),
 ('rf',rf),('rf zero length',patch(rf,20,'Q',0)),('rf no sample count',patch(rf,36,'Q',0)),('rf max count',patch(rf,36,'Q',2**64-1)),('rf classic data',patch(rf,76,'I',6400)),('rf classic zero size',wide(patch(rf,76,'I',6400),0,3200)),('rf mismatch',wide(patch(rf,76,'I',6400),70,3200)),('rf two',wave(kind=b'RF64',rf=True,multi=True)),('riff sentinel',patch(base,4,'I',0xffffffff)),('sentinel data',patch(base,40,'I',0xffffffff)),('both unknown',patch(patch(base,4,'I',0xffffffff),40,'I',0xffffffff)),('nonzero padding',riff(fmt+chunk(b'JUNK',b'x')[:-1]+b'\xff'+base[36:])),('raw beyond riff',base+bytes(12)),('second wave',base+base),('unreported data',base+base[36:]),('riff ds64',wave(prefix=rf[12:48])),('rate1',patch(patch(base,24,'I',1000),28,'I',2000)),('unknown fmt',wave(code=2))]:
  f.write_bytes(w);row=[name]
  for strict in [[],['--strict-wave']]:
   for arg in [f,'-']:
    p=sp.run([os.environ['ASR'],'transcribe','-m','zig-out/r9/synthetic.bin','-f','verbose_json',*strict,arg],input=w,capture_output=True,timeout=30)
    row.append(json.loads(p.stdout)['duration'] if not p.returncode else p.stderr.decode()[:74].strip())
  print(json.dumps(row),flush=True)
