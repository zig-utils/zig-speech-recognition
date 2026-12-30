from pathlib import Path
p=Path('review/fix3/early.py')
s=p.read_text().replace("['--redact','email'],9600","['--redact','email'],16900").replace("  f.writeframes(ref+bytes(32*(ms+500)-len(ref)))","  pcm=ref+bytes(8000*32-len(ref))+ref if name=='redaction' else ref\n  f.writeframes(pcm+bytes(32*(ms+500)-len(pcm)))").replace("   print('after EOF',proc.communicate(b[-16000:],timeout=90),proc.returncode,flush=True)","""   suffix,err=proc.communicate(b[-16000:],timeout=90)
   print('after EOF',suffix,err,proc.returncode,flush=True)
   assert line and proc.returncode==0
   if name=='moon': assert b'Friday morning' in line and suffix==b''
   if name=='redaction': assert suffix and b'Friday morning' in suffix""")
p.with_name("gatedone.py").write_text(s)
