"""CLI contracts on synthetic silence. All outputs stay under a temporary directory."""
import json, os, subprocess, tempfile, wave, shlex
from pathlib import Path
cli=Path(os.environ['ASR']).resolve()
model=Path('zig-out/r9/synthetic.bin').resolve()
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    for name in ['a.wav','b.wav','file.weird.wav','a file.wav']:
        with wave.open(str(d/name),'wb') as f:
            f.setparams((1,2,16000,0,'NONE','NONE'));f.writeframes(bytes(16000))
    def run(args):
        job=shlex.split(args)
        z=subprocess.run([cli,*[str(model) if x=='MODEL' else x for x in job]],cwd=d,capture_output=True,timeout=75)
        def clean(x):return x.decode(errors='replace').replace(str(model),'MODEL').replace(tmp,'TMP').strip()
        print(json.dumps([args,z.returncode,clean(z.stdout)[:4096],clean(z.stderr)[:4096]],ensure_ascii=False),flush=True)
    for opt in ['--language ""','--language en_00','--language en-a1234567','--language en_US_US','--language EN-us','--language en-US --language fr','--prompt "   "','--prompt x --prompt y','--hotword ,','--hotword "a,,b"','--redact "phone,,email"','--redact phone --redact email','--redact all,phone','--redact all --redact-preserve-quantities','--redact ssn --redact-ssn-last4','--redact email --redact-spoken-digits','--max-words 0 -f txt','--max-words 2 --without-timestamps -f srt','--word-timestamps --without-timestamps','--no-vad --vad-min-silence-ms 1','--track-id 0','--threads 0','--beam-size 2 --best-of 2','--beam-size 2 --temperature 0.2','--beam-size 1 --patience 1.00000001','--temperature 1e-50','--temperature -0.0','--temperature 2 --temperature 0','--diarize --speakers 1024','--speakers 0','-f json -f srt','-f jsonl --jsonl-envelope --live','-f jsonl --jsonl-envelope --combined','--combined','--combined -f txt -o -','--jobs 2 --live','--jobs 3 --combined -o both.txt','--jsonl-envelope --json','--jsonl-envelope -f jsonl --jobs 2','--jsonl-envelope -f JSONL','-f lrc --word-timestamps']:
        run('transcribe -m MODEL '+opt+' a.wav')
    for opt in ['-f jsonl --jsonl-envelope a.wav missing.wav b.wav','-f jsonl --jsonl-envelope --jobs 2 a.wav missing.wav b.wav','-f txt --combined -o out.txt a.wav missing.wav','-f jsonl --jsonl-envelope "a file.wav" a.wav','-f jsonl --jsonl-envelope a.wav a.wav','-f json a.wav b.wav','-f csv a.wav b.wav','-f txt a.wav b.wav','--combined -f txt a.wav b.wav']:
        run('transcribe -m MODEL '+opt)
    for opt in ['--step-ms 0','--agreement-n 1','--silence-commit-ms 0','--silence-rms-threshold -1','--endpoint adaptive','--language en-00','--redact all --redact-partial-card']:
        run('stream -m MODEL --json '+opt+' a.wav')
    for args in ['--ref "" --hyp "word"','--ref "" --hyp ""','--ref "hello" --hyp ""','--ref "你好" --hyp "你" --language zh','--ref x --hyp x --language en-00','--ref x --hyp x --language nonsense','--ref "one" --hyp "1" --language en-US','--ref "one" --hyp "1" --language auto','--ref x --hyp x --contextual --language ja','--ref "!" --hyp "?"']:
        run('eval --json '+args)
