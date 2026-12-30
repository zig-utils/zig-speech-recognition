from speech import *
a,b,c=[voices.say(20+i,v,sentences[i])for i,v in enumerate(['Samantha','Daniel','Karen'])]
a1,b1,c1=map(words,sentences[:3])
for name,clip,target in [('a',a,a1),('b',b,b1),('c',c,c1),('abc',a+b+c,a1+b1+c1),('seq',a+silence(400)+b+silence(400)+c,a1+b1+c1),('baa',b+a+a,b1+a1*2),('aba',a+b+a,a1+b1+a1),('abab', (a+b)*2,(a1+b1)*2), ('quiet1',scale(a,.01)+b+c,a1+b1+c1),('quiet2',a+scale(b,.01)+c,a1+b1+c1),('quiet3',a+b+scale(c,.01),a1+b1+c1)]:
 for key in ['q8','live','moon']:probe(name,clip,target,key)
for gap in [0,300,1400]:
 for segments in [(a,b,a),(a,a,a)]:
  target=a1+b1+a1 if segments[1]==b else a1*3
  audio=silence(gap).join(segments)
  for flags in [['--diarize'],['--speakers','2']]:
   probe(('aba' if segments[1]==b else 'aaa')+str(gap),audio,target,'q8',flags+['--word-timestamps'])
for hz in [0.5,2,4]:
 pcm=array.array('h',[int(1800*math.sin(0.0864*i)*(0.6+0.4*math.sin(hz*math.tau*i/16000)))for i in range(64000)]).tobytes()
 for key in ['moon','q8','live']:probe('tone'+str(hz),pcm,[],key)
