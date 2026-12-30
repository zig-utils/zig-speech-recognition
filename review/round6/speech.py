"""Run at the repository root. Uses temporary system speech and local models."""
import sys
sys.path.insert(0,'review/round4')
from measure import *
import voices
here=Path(__file__).parent
voices.d=here
q5=model.with_name('ggml-tiny.en-q5_1.bin')
sentences=[
'The train to Oxford leaves at noon from platform nine.',
'Please bring the green bag, the green bag, and the blue one.',
'Before we begin, could you turn the air conditioner off?',
'Turn right. Turn left. Turn right. Turn left. Stop.',
'Can you email Robin about the budget on Tuesday?',
'Some of the apples fell into the river during the storm.',
'No, no, no. I said now, now, now.',
'Both offices will close early tomorrow because of the snow.'
]
def probe(name,pcm,expected,key,flags=[]):
 m={'moon':moon,'q5':q5}.get(key,model)
 live=key=='live'
 flags=flags+(['--no-dynamic-ctx'] if key=='full' else [])
 r=dict(case=name,mode=key,flags=flags,seconds=round(len(pcm)/32000,3),n=len(expected),reference=' '.join(expected))
 try:
  z,ms=run('stream' if live else 'transcribe',m,pcm if live else wav(pcm),flags)
  text=''.join(x['confirmed'] for x in z) if live else z['text']
  r.update(edits=edit(words(text),expected),ms=ms,text=text,data=z)
 except Exception as e:r['error']=str(e)
 print(json.dumps(r),flush=True)
if __name__=='__main__':
 for i,txt in enumerate(sentences):
  for voice in ['Samantha','Daniel','Karen']:
   b=voices.say(i,voice,txt)
   for key in ['q8','q5','moon','live','full']:
    probe(voice+str(i),b,words(txt),key)
