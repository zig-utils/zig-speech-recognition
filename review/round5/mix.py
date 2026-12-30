import sys
sys.path.insert(0,'review/round4')
from measure import *
import tempfile,struct
ff=lambda *args:sp.check_output(['ffmpeg','-y','-nostdin','-loglevel','error',*map(str,args)])
def ingress(path,mode):
 proc=sp.run([Path('zig-out/probes5/ingress'),mode if mode!='file' else path]+([path] if mode=='bytes' else []),input=path.read_bytes() if mode=='-' else None,capture_output=True,timeout=20)
 return array.array('f',proc.stdout) if not proc.returncode else proc.stderr.decode()[:45].strip()
def rms(samples):return math.sqrt(sum(x*x for x in samples)/max(len(samples),1))
with tempfile.TemporaryDirectory() as tmp:
 for layout,channel in [('5.1','LFE'),('5.1','FC'),('5.1','FL'),('3.0','FC')]:
  p=Path(tmp)/'bare.flac'
  ff('-i','review/ms/ref.wav','-af',f'pan={layout}|{channel}=c0',p)
  tag=p.with_name('tagged.flac')
  tag.write_bytes(b'ID3\x04'+bytes(6)+p.read_bytes())
  for path in [p,tag]:
   values=[ingress(path,m) for m in ['file','-','bytes']]
   print(layout,channel,path.name, [val if isinstance(val,str) else (len(val),round(rms(val),6)) for val in values])
