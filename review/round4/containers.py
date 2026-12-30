from measure import *
import tempfile,struct
ff=lambda *args:sp.check_output(['ffmpeg','-y','-nostdin','-loglevel','error',*map(str,args)])
def ingress(path,mode):
 proc=sp.run([d/'ingress',mode if mode!='file' else path]+([path] if mode=='bytes' else []),input=path.read_bytes() if mode=='-' else None,capture_output=True,timeout=20)
 return array.array('f',proc.stdout) if not proc.returncode else proc.stderr.decode()[:45].strip()
def rms(samples):return math.sqrt(sum(x*x for x in samples)/max(len(samples),1))
def one(name,path):
 cases=[ingress(path,m) for m in ['file','-','bytes']]
 x=cases[0]
 try:
  y=array.array('f',ff('-i',path,'-map','0:a:0','-ac',1,'-ar',16000,'-f','f32le','-'))
  z=[f'ff={len(y)}']
  if not isinstance(x,str) and len(x):
   z+=[f'diff={len(x)-len(y)}',f'cos={sum(a*b for a,b in zip(x,y))/(max(1,min(len(x),len(y)))*rms(x)*rms(y)+1e-13):.5f}']
 except Exception:z=[]
 print(name,*[v if isinstance(v,str) else len(v) for v in cases], 'equal',cases[0]==cases[1]==cases[2],*z,flush=True)
with tempfile.TemporaryDirectory(dir=d) as tmp:
 root=Path(tmp);p=root/'speech.wav';p.write_bytes(wav(ref))
 for ext,c in [('mp3','libmp3lame'),('aac','aac'),('m4a','aac'),('opus','libopus'),('ogg','libvorbis'),('webm','libopus'),('flac','flac')]:
  q=root/('a.'+ext)
  for rate in ([48000,16000,8000] if c=='libopus' else [48000,44100,22050,16000,8000]):
   try:
    ff('-i',p,'-ac',1,'-ar',rate,'-c:a',c,q);one(f'{ext}-{rate}',q)
    if rate==48000:
     first=q.read_bytes()
     if ext in ('aac','mp3','flac','m4a'):
      tagged=root/('id3.'+ext)
      tagged.write_bytes(b'ID3\x04\x00\x00\x00\x00\x00\x00'+first)
      one('tagged-'+ext,tagged)
     if ext in ('ogg','opus'):
      r=root/('multi.'+ext)
      ff('-i',p,'-ac',2,'-ar',rate,'-c:a',c,r)
      r.write_bytes(first+r.read_bytes())
      one('chain-channels-'+ext,r)
    if ext=='ogg' and rate==16000:
     r=root/'different.ogg';r.write_bytes(first+q.read_bytes());one('chain-rates',r)
   except Exception as e:print('failed',ext,rate,str(e)[:90])
 for ext,c in [('m4a','aac'),('m4a','alac'),('mov','pcm_s16le'),('webm','libopus')]:
  for delay in ['0.5','0.013']:
   q=root/('offset.'+ext)
   ff('-itsoffset',delay,'-i',p,'-ar',48000,'-ac',2,'-c:a',c,q)
   one('offset-'+c+'-'+delay,q)
 for ext,c in [('m4a','aac'),('m4a','alac'),('mov','pcm_s16le')]:
  for flags in ['+empty_moov+default_base_moof','+frag_keyframe','+delay_moov+frag_keyframe']:
   q=root/('frag.'+ext)
   ff('-i',p,'-ar',48000,'-ac',1,'-c:a',c,'-movflags',flags,'-frag_duration','1000000',q)
   one(c+flags,q)
 for ext,c in [('wav','pcm_s24le'),('wav','pcm_f32le'),('flac','flac'),('m4a','alac'),('m4a','aac'),('webm','libopus'),('mp3','libmp3lame')]:
  q=root/('sur.'+ext)
  try:
   ff('-i',p,'-af','pan=5.1|FC=c0','-ar',48000,'-c:a',c,q)
   one('center-'+c,q)
  except Exception:pass
 for channels in [2,3,6]:
  q=root/'lfe.wav'
  # WAVE_FORMAT_EXTENSIBLE speaker masks. In every layout only LFE carries samples.
  mask={2:12,3:11,6:63}[channels]
  fmt=struct.pack('<HHIIHHHHI',65534,channels,16000,32000*channels,2*channels,16,22,16,mask)+bytes.fromhex('0100000000001000800000aa00389b71')
  data=b''.join(bytes(2*(min(channels,4)-1))+s+bytes(2*max(0,channels-4)) for s in [ref[i:i+2] for i in range(0,len(ref),2)])
  q.write_bytes(b'RIFF'+struct.pack('<I',60+len(data))+b'WAVEfmt '+struct.pack('<I',40)+fmt+b'data'+struct.pack('<I',len(data))+data)
  x=ingress(q,'file')
  print('lfe-only',channels,'rms',rms(x) if not isinstance(x,str) else x)

