from measure import *
sentences=['Please send the updated schedule to my office before lunch.', 'At the next station, change trains and follow the green signs.', 'We agreed to meet at the museum on Saturday afternoon.', 'My grandmother grows tomatoes and fresh herbs in her garden.', 'The next delivery will arrive early tomorrow morning.', 'She packed a blue jacket and a map for the journey.']
def say(i,voice,text):
 p=d/(voice+str(i)+'.aiff')
 sp.run(['say','-o',str(p),'-r','175','-v',voice,text],check=True)
 b=sp.check_output(['ffmpeg','-v','error','-i',p,'-ar','16000','-ac','1','-f','s16le','-'])
 p.unlink()
 return b
if __name__=='__main__':
 cases=[('greedy',model,[]),('q5',model.with_name('ggml-tiny.en-q5_1.bin'),[]),('beam',model,['--beam-size','3']),('moon',moon,[]),('live500',model,['--step-ms','500']),('live1000',model,['--step-ms','1000']),('live1500',model,['--step-ms','1500'])]
 stats={k:[] for k,_,_ in cases}
 n=0
 for v in ['Samantha','Daniel','Karen']:
  for i,txt in enumerate(sentences):
   b=say(i,v,txt)
   n+=len(words(txt))
   for key,m,opt in cases:
    live=key.startswith('live')
    try:
     z,ms=run('stream' if live else 'transcribe',m,b if live else wav(b),opt)
     out=' '.join(x['confirmed'] for x in z) if live else z['text']
     e=edit(words(txt),words(out))
     stats[key].append((e,ms,len(b)/32))
     print(v,i,key,e,ms,out,flush=True)
    except Exception as exc:print('error',v,i,key,exc,flush=True)
 for k,x in stats.items(): print('total',k,len(x),sum(t[0] for t in x),n,round(100*sum(t[0] for t in x)/n,2),'pct',statistics.median(t[1] for t in x),'ms median',round(sum(t[1] for t in x)/sum(t[2] for t in x),3),'RTF')

