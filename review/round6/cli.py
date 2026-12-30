import sys,tempfile
sys.path.insert(0,'review/round4')
from measure import *
with tempfile.TemporaryDirectory() as tmp:
 t=Path(tmp)
 src=t/'a.wav';src.write_bytes(wav(ref))
 silent=t/'b.wav';silent.write_bytes(wav(silence(3000)))
 mf=t/'eval.tsv'
 def run(label,*args,stdin=None):
  x=sp.run([cli,*args],stdin=stdin,stdout=sp.PIPE,stderr=sp.PIPE)
  print(label,x.returncode,repr(x.stdout.decode().replace(tmp,'TMP')[:520]),repr(x.stderr.decode().replace(tmp,'TMP')[:164]),flush=True)
 for i in ['--live','--stats','--json','-j2']:
  run('multi '+i,'transcribe','-m',model,'-t','2',i,src,src)
 run('requested jobs','transcribe','-m',model,'-t','2','-j','2',src,src)
 for flags in [['--word-timestamps','-f','txt'],['--diarize','-f','txt'],['-f','tsv_speakers'],['-f','json','--word-timestamps'],['-l','en-US'],['-f','vtt','--max-words-per-cue','2','--without-timestamps']]:
  run(str(flags),'transcribe','-m',model,'-t','1',*flags,src)
 for txt in [f'{src}\t\ten',f'{silent}\t\ten',f'{src}\tHello\ten-US',f'{src}\t你好\tzh-Hant-TW',f'{src}\tHello\ten\n{src}\t你好\tzh',f'{src}\tHello\tund',f'{src}\tHello\tauto']:
  mf.write_text(txt+'\n')
  run(txt.replace(tmp,'TMP').replace('\n',';'),'eval','-m',model,'-t','1','--json','--manifest',mf)
 run('literal und','eval','--ref','one','--hyp','1','-l','und','--json')
 with src.open('rb') as s:run('redirected','transcribe','-m',model,'-t','1','-o',src,'-',stdin=s)
 print('after redirected',src.read_bytes()[:24])
