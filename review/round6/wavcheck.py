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
 for codec in ['pcm_mulaw','pcm_alaw','pcm_u8','pcm_s16le','pcm_s24le','pcm_s32le','pcm_f32le','pcm_f64le','adpcm_ima_wav','adpcm_ms','gsm_ms']:
  for rate,ch in [(8000,1),(16000,1),(16000,2)]:
   p=Path(tmp)/'clip.wav'
   try:ff('-i','review/ms/ref.wav','-ar',rate,'-ac',ch,'-c:a',codec,p)
   except:continue
   vals=[ingress(p,m)for m in ['file','-','bytes']]
   x=sp.run([cli,'transcribe','-m',model,'-t','1','-f','json',p],capture_output=True)
   print(codec,rate,ch,[(len(v),round(rms(v),6))if type(v)!=str else v for v in vals],x.returncode,(x.stdout or x.stderr).decode().strip()[:108],flush=True)
