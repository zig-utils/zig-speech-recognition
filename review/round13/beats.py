"""Compare four, five and six beats under automatic and explicit greedy search."""
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile
import sys
sys.path.insert(0,"review/round10")
from speech import cli, model, voices, words, edit, wav

with tempfile.TemporaryDirectory() as tmp:
    voices.d = Path(tmp)
    for voice in ['Samantha', 'Karen', 'Daniel']:
        for count in [4,5,6]:
            target = ', '.join(['Wait'] * count) + '. I said go.'
            audio = voices.say(1, voice, target)
            for cap in [0,1]:
                cmd = [cli, 'transcribe', '-m', model, '-t', '4', '-f', 'verbose_json', '--word-timestamps']
                if cap:
                    cmd += ['--beam-size', str(cap)]
                output = subprocess.check_output([*cmd, '-'], input=wav(audio), timeout=180)
                r = json.loads(output)
                t = r['timings']
                actual = words(r['text'])
                errors = edit(words(target), actual)
                widths = [t['joint_beam_size'],t['expanded_beam_size']]
                if cap and max(widths) > cap:
                    raise RuntimeError('Explicit cap exceeded')
                print(json.dumps(dict(voice=voice, count=count, cap=cap, pcm=hashlib.sha256(audio).hexdigest(),
                    text=r['text'], waits=actual.count('wait'), edits=errors, widths=widths,
                    warnings=t['low_confidence_windows'], missed=bool(errors and t['low_confidence_windows']==0),
                    opening_end_ms=t["windows"]["opening_end_ms"],opening_probability=t["windows"]["opening_probability"],candidates=t["windows"]["candidates"],expanded_ms=t['expanded_ms'], expanded_passes=t['expanded_passes'])),flush=True)
