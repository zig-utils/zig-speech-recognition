from speech import *
a,b=[voices.say(30+i,v,sentences[i])for i,v in enumerate(['Samantha','Daniel'])]
for step in [500,1000,1700,3000]:
 for commit in [0,1199,1200,1201]:
  probe('ab',a+b,words(' '.join(sentences[:2])),'live',['--step-ms',str(step),'--silence-commit-ms',str(commit)])
for gap in [150,300,600,1500]:
 for commit in [1199,1200,1201]:
  probe('pause'+str(gap),ref+silence(gap)+a,gold+words(sentences[0]),'live',['--silence-commit-ms',str(commit)])
