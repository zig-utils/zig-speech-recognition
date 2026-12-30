from measure import *
text='You can send a message to Alice at example dot com. Or call me at two one two, five five five, zero one two three.'
def synth(name,voice,txt):
 path=d/(name+'.aiff')
 sp.run(['say','-v',voice,'-r','165','-o',str(path),txt],check=True)
 return sp.check_output(['ffmpeg','-loglevel','error','-i',path,'-ar','16000','-ac','1','-f','s16le','-'])
b=synth('contact','Samantha',text)
(d/'contact.pcm').write_bytes(b)
for extra in [[],['--redact','all'],['--redact','phone','--word-timestamps'],['--redact','all','--diarize','--word-timestamps']]:
 try:
  z,ms=run('transcribe',model,wav(b),extra)
  print(extra,z['text'],[w['word'] for w in z.get('words',[])],flush=True)
 except Exception as e:print(extra,e)
for step in [500,1000,1500,3000,10000]:
 for opt in [[],['--redact','all']]:
  try:
   z,ms=run('stream',model,b,['--step-ms',str(step),*opt]);print(step,opt,[x['confirmed'] for x in z],flush=True)
  except Exception as e:print(step,e)
source=(d/'httpcases.py').read_text().split(" send('pcm'")[0]
exec(source+"""
 ref=b
 send('rawPhone',ref,pcm,'redact=phone')
 send('multipartPhoneQuery',form(),multi,'redact=phone')
 send('multipartPhoneField',form(redact='phone'),multi)
 send('rawPhoneEncoded',ref,pcm,'redact=email%2Cphone')
 send('rawPhoneThenEmail',ref,pcm,'redact=phone&redact=email')
 send('rawRedactAll',ref,pcm,'redact=all')
 send('rawPhoneThenEmpty',ref,pcm,'redact=phone&redact=')
finally:
 p.terminate();p.wait(timeout=10)
""")

