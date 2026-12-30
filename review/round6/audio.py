import sys
sys.path.insert(0,'review/round4')
from measure import *
import tempfile,struct
ff=lambda *args:sp.check_output(['ffmpeg','-y','-nostdin','-loglevel','error',*map(str,args)])
def ingress(path,mode):
 proc=sp.run([Path('zig-out/probes6/ingress'),mode if mode!='file' else path]+([path] if mode=='bytes' else []),input=path.read_bytes() if mode=='-' else None,capture_output=True,timeout=20)
 return array.array('f',proc.stdout) if not proc.returncode else proc.stderr.decode()[:45].strip()
def rms(samples):return math.sqrt(sum(x*x for x in samples)/max(len(samples),1))
with tempfile.TemporaryDirectory() as tmp:
 for spec in ['pcm_s24le.wav','pcm_f32le.wav','pcm_s16be.aiff','alac.m4a','aac.m4a','aac.aac','libmp3lame.mp3','libopus.ogg','libopus.webm','libvorbis.ogg','flac.flac','flac.mka','pcm_mulaw.wav','pcm_alaw.wav','adpcm_ima_wav.wav']:
  codec,ext=spec.split('.')
  p=Path(tmp)/spec
  rate=48000 if codec=='libopus' else 44100
  try:ff('-i','review/ms/ref.wav','-ar',rate,'-ac','2','-c:a',codec,p)
  except:continue
  gold=array.array('f',ff('-i',p,'-ar',16000,'-ac','1','-f','f32le','pipe:1'))
  values=[ingress(p,m)for m in ['file','-','bytes']]
  def describe(val):
   if isinstance(val,str):return val
   return (len(val),round(rms(val),6),round(rms([x-y for x,y in zip(val,gold)]),6))
  print(spec,'ffmpeg',len(gold),round(rms(gold),6),[describe(val)for val in values],flush=True)
