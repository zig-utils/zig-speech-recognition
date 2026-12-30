exec(open("review/round5/quality.py").read().split("for factor in")[0])
for f in [[],['--compression-ratio-threshold','10'],['--without-timestamps'],['--no-condition-on-prev'],['--no-dynamic-ctx'],['--no-vad']]:
 probe('3 copies',ref*3,gold*3,'q8',f)
for n in [200,500,1000,1500,3000,5000,10000]:
 probe('7 copies',ref*7,gold*7,'live',['--step-ms',str(n)])
v=voices.say(100,'Daniel','Every month our club has a meeting at the public library.')
expected=gold+words('Every month our club has a meeting at the public library.')+gold
for k in [.003,.01,.03,.1,1]:
 for mode in ['moon','q8','live']:probe('middle'+str(k), ref+silence(100)+scale(v,k)+silence(100)+ref, expected,mode)
for flag in [[],['--no-vad'],['--word-timestamps'],['--diarize'],['--speakers','1','--word-timestamps'],['--speakers','2','--word-timestamps']]:
 probe('pair',ref+silence(1200)+v,gold+expected[16:-16],'q8',flag)
for k in [0,75,350,500,750,1000,1250,1600,2500]:
 probe('pad'+str(k),ref+silence(k),gold,'live',[])
