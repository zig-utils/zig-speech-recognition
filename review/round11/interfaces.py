"""Local command-line behavior on generated audio and the synthetic fixture."""
import io, json, os, subprocess, tempfile, wave
from pathlib import Path
cli=Path(os.environ['ASR']).resolve()
model=Path('zig-out/r9/synthetic.bin').resolve()
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    def run(*args):
        p=subprocess.run([cli,*args],capture_output=True,cwd=tmp,timeout=45)
        def strip(data):
            return data.decode(errors='replace').replace(tmp,'TMP').replace(str(model),'MODEL').strip()
        out,err=strip(p.stdout),strip(p.stderr)
        name=' '.join(map(str,args)).replace(str(model),'MODEL')
        if '--help' in args:
            for line in out.splitlines():
                if any(x in line for x in ('--max-words','--redact-birth','--redact-preserve','--redact-internal','--jobs ','--language ','--json ','--model ','--format ','--threads ','--rate ','--output ')):
                    print(json.dumps([name,line]))
        else:
            print(json.dumps([name,p.returncode,len(out),out[:145],err[:185]]))
    for cmd in ['transcribe','translate','stream','serve','eval','train','convert']:
        run(cmd,'--help')
    for name in ['one.wav','two.wav','demo.1.wav','demo.2.wav']:
        with wave.open(str(root/name),'wb') as f:
            f.setparams((1,2,16000,0,'NONE','NONE'))
            f.writeframes(bytes(16000))
    for opts in ['--json','--json -f txt','--json -f srt','--json -f jsonl','--json -f verbose_json','--live --json','--live -f verbose_json','--live -f jsonl','--live -f txt','--live --stats','--diarize -f txt','--diarize -f tsv','--diarize -f lrc','--word-timestamps -f srt','--word-timestamps -f csv','--word-timestamps -f jsonl','--word-timestamps -f md','-f srt --max-words-per-cue 1 --without-timestamps','-f html --max-line-width 0','-f ndjson','-f json -f verbose_json','--stats --json','--language EN_us','--language en-1234','--language en-GB --language en-US','--language English --language en','--language auto --language en','--prompt hello --prompt world','--hotword red --hotword blue --hotword-boost 0','--no-vad --no-dynamic-ctx','--no-condition-on-prev --prompt hello','-j 1','-j 2','--redact all --redact card','--redact phone --redact email','--redact ip --redact IP','--redact all --group-redactions --live','--redact phone --group-redactions -f json','--redact all --group-redactions -f csv']:
        run('transcribe','-m',model,*opts.split(),'one.wav')
    for fmt in ['txt','srt','json','jsonl','verbose_json','csv','vtt','html','tsv_speakers']:
        run('transcribe','-m',model,'-f',fmt,'one.wav','two.wav')
    for fmt in ['txt','json','vtt','verbose_json']:
        run('transcribe','-m',model,'-f',fmt,'-o','out.'+fmt,'one.wav','two.wav')
    for ref,hyp in [('hi','hi'),('hello','bye'),('!','a'),('',''),('a',' '),('a',''),('[music]','[noise]')]:
        run('eval','--json','--ignore-sound-tags','--ref',ref,'--hyp',hyp)
