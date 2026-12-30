from pathlib import Path
p=Path('review/fix3/report.py')
s=p.read_text().replace('52196019993','52197056684').replace("for sha,ranks in [('eeb65e4'", "for sha,ranks in [('720091a',[7,16,37]),('eeb65e4'")
s=s.replace("'- [Local tests](sseback.log)", """'- [Open-pipe probes](gatedone.log) returned text before EOF at 9.6 s of audio with normal Whisper settings, 31 s without VAD and 10.9 s for Moonshine. With email redaction the first of two utterances was released before EOF and the unresolved final segment waited for EOF. [Padded Moonshine recordings](quietmoon.log) preserved duration and returned one sentence at 1% gain. A silent 21.4 s file produced zero segments.',
'- [Library tests](gatetest2.log) and [server tests](sseback.log)""").replace('ssewait.bun.log','gatedone.bun.log')
p.write_text(s)
