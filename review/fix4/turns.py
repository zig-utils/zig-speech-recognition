import sys
sys.path.insert(0,'review/round4')
from measure import *
for args in [[],['--no-vad']]:
 for m in [model,moon]:
  for gain in [0.01,0.03,1.]:
   b=ref+silence(50)+scale(ref,gain)
   try:
    r,ms=run('transcribe',m,wav(b),args)
    print('turn',args,m.name,gain,ms,edit(gold*2,words(r['text'])),r['text'],flush=True)
   except Exception as e:print(e,flush=True)
for n in range(2,9):
 try:
  rows,ms=run('stream',model,ref+ref,['--agreement-n',str(n)])
  text=''.join(x['confirmed'] for x in rows)
  print('agreement',n,ms,edit(gold*2,words(text)),text,flush=True)
 except Exception as e:print(e,flush=True)
for n in [50,125,150]:
 try:
  rows,ms=run('stream',model,ref+silence(3000),['--silence-commit-ms',str(n)])
  print('silence',n,ms,''.join(x['confirmed'] for x in rows),flush=True)
 except Exception as e:print(e,flush=True)
