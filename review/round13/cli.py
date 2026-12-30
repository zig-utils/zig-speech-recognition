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
    for opt in [
        '--stats --strict-wave','--stats --json','--stats -f jsonl --jsonl-envelope',
        '--language en-x-private','--language en-US-posix','--language en-Latn-001','--language ENGLISH','--language " English "',
        '--track-id 4294967296','--track-id 18446744073709551615','--speakers 1','--jobs 17','--jobs 2 --threads 1',
        '--redact "email;phone"','--redact phone --redact-partial-card','--redact all --redact all',
        '--word-timestamps --without-timestamps -f verbose_json','--max-line-width 1 -f vtt','--max-words 1 -f ass',
        '--temperature 1e-44','--temperature 1e-49','--seed -1','--seed 9007199254740993','--beam-size 3 --patience 0.1',
        '--prompt "\u200b"','--hotword "\u200b"','--hotword "a , a" --stats',
        '--threads 1 --threads 2','--jobs 2 --jobs 3','-f json --json','-f json --quiet',
    ]: run('transcribe -m MODEL '+opt+' a.wav')
    for opts in [
        '--stats --jobs 2 -f jsonl --jsonl-envelope a.wav missing.wav b.wav',
        '-f jsonl --jsonl-envelope a.wav missing.wav missing2.wav b.wav',
        '-f jsonl --jsonl-envelope -o out.jsonl a.wav missing.wav',
        '--jobs 2 --output-dir out --json a.wav missing.wav b.wav',
        '--output-dir out --json a.wav ./a.wav','--output-dir out --json a.wav b.wav',
        '--output-dir out --json a.wav b.wav','-f json -o b.wav a.wav missing.wav',
        '--combined -f txt -o combined.txt a.wav a.wav','-f jsonl --jsonl-envelope missing.wav',
        '-f jsonl --jsonl-envelope a.wav ./a.wav','-f verbose_json --stats "a file.wav"',
    ]:run('transcribe -m MODEL '+opts)
    for opts in ['--step-ms 1','--silence-commit-ms 1','--endpoint fixed --silence-commit-ms 0',
                 '--agreement-n 9','--step-ms 25 --agreement-n 8','--endpoint disabled --silence-commit-ms 300',
                 '--endpoint adaptive --silence-rms-threshold 0','--language en-US-posix','--step-ms 1 --step-ms 2']:
        run('stream -m MODEL --json '+opts+' a.wav')
    for opts in ['--language en-US-posix','--language xx-XY','--language fr','--language en --language fr',
                 '--language zh-Hans-CN','--language en-x-private','--language English','--language "  en  "']:
        run('eval --json --contextual --ref one --hyp 1 '+opts)
