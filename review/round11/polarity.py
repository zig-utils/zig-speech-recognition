"""Moonshine polarity controls with varied pace and quiet margins."""
import json, subprocess, sys, tempfile, hashlib, re
from pathlib import Path
sys.path.insert(0,'review/round10')
from speech import cli,moon,wav,silence
with tempfile.TemporaryDirectory() as folder:
    source=Path(folder)/'test.aiff'
    for voice in ['Aman','Moira','Daniel','Karen']:
        for word in ["Don't","Do"]:
            target=', '.join([word]*4)+'. Please listen.'
            for rate in [155,175,195]:
                subprocess.run(['say','-o',source,'-v',voice,'-r',str(rate),target],check=True)
                pcm=subprocess.check_output(['ffmpeg','-v','error','-i',source,'-ar','16000','-ac','1','-f','s16le','-'])
                for lead,tail in [(0,0),(150,250)]:
                    audio=silence(lead)+pcm+silence(tail)
                    raw=subprocess.run([cli,'transcribe','-m',moon,'-f','verbose_json','-t','4','-'],input=wav(audio),capture_output=True,timeout=180)
                    text=json.loads(raw.stdout)['text'] if raw.returncode==0 else ''
                    tokens=re.findall('[a-z]+',text.lower().replace("'","").replace('’',''))
                    expected=word.lower().replace("'","")
                    print(json.dumps(dict(voice=voice,rate=rate,lead=lead,tail=tail,target=target,text=text,
                        pcm=hashlib.sha256(audio).hexdigest(),exit_code=raw.returncode,
                        exact=tokens==[expected]*4+['please','listen'],opposite=('do' if expected=='dont' else 'dont') in tokens)),flush=True)
