from pathlib import Path
import json,subprocess as sp,sys, tempfile, os
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from measure import ref,wav,silence,cli,moon,model,d
from voices import say,sentences,words,edit
def check(*args,data=None):
 r=sp.run([cli,*args],input=data,capture_output=True,timeout=40)
 return (r.returncode,r.stdout.decode().strip(),r.stderr.decode().strip())
for a,b,l in [('um','', 'pt'),('um','dois','pt'),('one','1','fr'),('1,5','15','de'),('café','cafe','english'),('café','cafe','en'),('café','cafe','auto'),('twenty twenty four','2024','en'),('one two three','123','en'),('one hundred and five','105','en'),('I have $1','I have one dollar','en'),('10:30','1030','en'),('我是中国人','我是中囯人','zh'),('hello [music]','hello','en'),('3.5','three point five','en'),('one half','0.5','en'),('colour','color','de'),('one two','three','en'),('10%','ten percent','en'),('one million five hundred thousand','1500000','en'),('1,2,3','123','en'),('é','é','fr'),("we'll","we will",'en'),('₹100','100','hi')]:
 code,out,err=check('eval','--ref',a,'--hyp',b,'-l',l,'--json')
 print(l,repr(a),repr(b),out or err)
with tempfile.TemporaryDirectory() as td:
 p=Path(td)
 f=p/'sample.wav';f.write_bytes(wav(ref))
 g=p/'more.wav';g.write_bytes(wav(ref))
 for name,args in [('doubleMask',['--redact','phone','--redact','email',d/'contact.aiff']),('negativeSpeakers',['--speakers','-1',f]),('badWidth',['--max-line-width','-1',f]),('twoJson',['-f','json',f,g]),('liveJson',['-f','json','--live',f]),('outdir',['--output-dir',p,'--output',p/'requested.txt',f]),('batch',['--jobs','2','--stats','--output-dir',p,f,g]),('track',['--track-id','2',f]),('wrongProb',['--no-speech-threshold','2',f]),('asInputs',[f,'-o',f])]:
  print(name,check('transcribe','-m',model,'-t','1',*args),'requested exists',(p/'requested.txt').exists(),'source header',f.read_bytes()[:8],flush=True)
 for name,m,pcm in [('moonSilence',moon,silence(4000)),('moon',moon,ref),('whisper',model,ref)]:
  print(name,check('transcribe','-m',m,'-t','1','-f','verbose_json','-',data=wav(pcm)),flush=True)
import voices
voice_tmp=tempfile.TemporaryDirectory()
voices.d=Path(voice_tmp.name)
for v,i in [('Daniel',5),('Samantha',2),('Samantha',5),('Daniel',4)]:
 b=say(i,v,sentences[i])
 for variant,extra in [('greedy',[]),('noDynamic',['--no-dynamic-ctx']),('beam',['--beam-size','3']),('noTS',['--without-timestamps']),('live',['--json']),('livePad',['--json'])]:
  live=variant.startswith('live')
  code,out,err=check('stream' if live else 'transcribe','-m',model,'-t','1',*extra,*([] if live else ['-','-f','verbose_json']),data=(b+(silence(2000) if variant=='livePad' else b'')) if live else wav(b))
  if live:
   rows=[json.loads(x) for x in out.splitlines()]
   txt=' '.join(x['confirmed'] for x in rows)
   desc=[(x['cursor_ms'],x['confirmed']) for x in rows]
  elif code:txt='';desc=[]
  else:
   t=json.loads(out);txt=t['text'];desc=[(x['start'],x['end'],x.get('compression_ratio'),x.get('avg_logprob')) for x in t['segments']]
  print(v,i,variant,code,'edits',edit(words(sentences[i]),words(txt)),len(words(txt)),txt[:125],desc,err,flush=True)

voice_tmp.cleanup()
