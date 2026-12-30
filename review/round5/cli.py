from pathlib import Path
import os,sys,subprocess as sp,json,tempfile,shutil
sys.path.insert(0,'review/round4')
from measure import *
def call(label,*args,data=None):
 r=sp.run([cli,*args],input=data,capture_output=True,timeout=45)
 print(label,r.returncode,repr(r.stdout.decode()[:165]),repr(r.stderr.decode()[:150]),flush=True)
 return r
for l,pairs in {
'en':[('12,34,567','1234567'),('1,2,345','1 2345'),('12,345,678','12345678'),('1.25,000','1.25000'),('1.2.3','1 2 3'),('1.2.3','1 2.3'),('3.14','three point one four'),('00012','12'),('0.50','0.5'),("we’d","we would"),('one oh five','105'),('1st','first'),('1 billion','1000000000'),('$1.00','one dollar'),('one dollar fifty cents','$1.50'),('50 percent','50%'),('21','twenty-one'),('minus three','-3'),('one and two','3'),('one two three','123'),('seven eleven','18'),('twelve thirty','42'),('one hundred one','101'),("it's","it has"),("she's","she is"),("John's","John is"),('OK','okay'),("can't","cannot"),('Dr. Jones','doctor Jones'),('colour','color'),('colouring','coloring'),('favourite','favorite'),('um',''),('music','[music]'),('road','road [noise]'),('9:30','nine thirty'),('12/25','1225'),('5–7','5 7'),('2+2','2 2'),('1e3','1000'),('１','1'),('€1.50','one euro fifty'),('I bought two apples','I bought 2 apples')],
'en-US':[('one','1')],'pt-BR':[('1,5','1.5')],'zh':[('北京 北京','北京北京'),('中国人','中 國 人')],'zh-Hans':[('你好','你号')],'ja':[('今日は','今日 は')],'fr':[('1 500,25','1500,25')],'de':[('1.500','1500'),('1.000.000,56','1000000,56')],'hi':[('१२','12')],'ko':[('서울','서 울')],'tr':[('I','ı'),('İ','i')],'es':[('un','1')],'sv':[('1,000','1.000')],'xx':[('i','I')],'ar':[('١٢٣','123')]}.items():
 for x,y in pairs:
  r=sp.run([cli,'eval','--json','--ref',x,'--hyp',y,'-l',l],capture_output=True)
  try:
   z=json.loads(r.stdout);print(l,x,'vs',y, 'match' if z['exact_match'] else 'DIFF',z['language'],z['primary_metric'],z['wer'],z['cer'],flush=True)
  except Exception:print(l,x,y,r.stderr[:72])
with tempfile.TemporaryDirectory() as tmp:
 t=Path(tmp)
 src=t/'clip.wav';src.write_bytes(wav(ref))
 src2=t/'clip2.wav';src2.write_bytes(wav(silence(1250)))
 alias=t/'a "test".bin';alias.symlink_to(model)
 mf=t/'training.tsv';mf.write_text(f'{src}\tHello\ten\n')
 stat=t/'state'
 call('quotedBench','bench','--json','-m',alias,'--iters','1',src)
 call('extraStream','stream','--json','-m',model,'-',data=ref)
 call('skipSecond','stream','--json','-m',model,'review/ms/ref.pcm','review/ms/ref.pcm')
 call('unsupportedFlag','transcribe','-m',model,'--redacts','email',src)
 for k,v in [('hotword-boost','-1'),('vad-min-silence-ms','61000'),('max-line-width','0'),('jobs','3'),('speakers','13'),('no-speech-threshold','0')]:
  call(k,'transcribe','-m',model,'--'+k,v,src)
 call('benchQuoted','bench','-m',alias,'--iters','1','--json',src2)
 tr=['train','-m',model,'--manifest',mf,'--no-spec-augment','--epochs','1','-t','1']
 call('twoNames',*tr,'--checkpoint',stat,'-o',tmp+'/./state')
 print('twoNames artifact',stat.read_bytes()[:15] if stat.exists() else None)
 call('sameValidation',*tr,'--validation',mf,'-o',t/'adam.bin')
 call('reloadValidation',*tr,'--resume',t/'adam.bin','-o',t/'x')
 call('badExtension',*tr,'-o',t/'adapter.gguf')
 mf.write_text(f'{src}\tHello\n')
 call('adapterAsBase','models','verify',t/'adapter.gguf','--json')
 call('missingBatch','transcribe','-m',model,'--output-dir',t,src,t/'clip.txt')
 print('materialized_missing_input',(t/'clip.txt').exists())
 for a,b in [('café','cafe'),('Ä','ä')]:
  x=t/(a+'.wav');y=t/(b+'.wav');x.write_bytes(wav(ref));y.write_bytes(wav(silence(1000)))
  call(a+'batch','transcribe','-m',model,'--output-dir',t,x,y)
  print('outputs',a,b,[(z.name,z.stat().st_size)for z in t.glob('*.txt')])
 for k in ['--no-vad','--without-timestamps','--live','--no-dynamic-ctx']:
  call('moon'+k,'transcribe','-m',moon,k,src)
 cache=t/'cache';cache.mkdir();cached=cache/model.name;shutil.copyfile(model,cached);os.environ['ZSR_CACHE_DIR']=str(cache)
 call('presetReport','eval','-m','tiny.en-q8_0','--manifest',mf,'--report',cached,'--json')
 print('presetReport output',cached.stat().st_size,cached.read_bytes()[:16])
 shutil.copyfile(model,cached)
 call('presetTrain','train','-m','tiny.en-q8_0','--manifest',mf,'--epochs','1','-t','1','-o',cached)
 print('presetTrain output',cached.stat().st_size,cached.read_bytes()[:16])
