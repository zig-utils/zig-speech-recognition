import { SpeechWorker, SpeechModel } from '../../ts/index.ts'
const w=await SpeechWorker.synthetic()
async function check(label:string,b:ArrayBufferView,call:()=>any) {
 const before=b.byteLength
 try{const v=await call();console.log(label,'ok',before,b.byteLength,JSON.stringify(v?.formatted ?? v?.text ?? v)?.slice(0,115))}
 catch(e:any){console.log(label,'err',before,b.byteLength,e.name,e.status,e.message.slice(0,126))}
}
for(const o of [{trackId:1},{redact:[]},{redact:['email,']},{redact:[' email ']},{redact:['\temail\t']},{language:' '},{language:'en-US'},{language:'auto'},{language:'zzz'},{task:'translate'},{beamSize:2,bestOf:2},{format:'txt',maxWordsPerCue:1},{format:'json',maxLineWidth:10},{format:'ass',maxLineWidth:0},{hotwords:['New York, NY']},{hotwords:['']},{hotwordBoost:2},{draftModel:undefined}]) {
 const a=new Float32Array(1600)
 await check(JSON.stringify(o),a,()=>w.transcribePcm(a,16000,1,{transfer:true,...o} as any))
}
await w.createStream()
for (const [rate,ch] of [[16000,1],[48000,1],[16000,2],[16000,1]]) {
 const a=new Int16Array(640)
 await check('push16 '+rate+'/'+ch,a,()=>w.pushPcmS16(a,rate,ch,{transfer:true}))
}
const a=new Float32Array(640)
await check('switch type',a,()=>w.pushPcm(a,{transfer:true}))
await w.reset()
const sub=new Float32Array(32000).subarray(10,330)
await check('partial view',sub,()=>w.pushPcm(sub,{transfer:true}))
await w.close()
const m=SpeechModel.synthetic()
for(const o of [{stepMs:1},{stepMs:199},{stepMs:200},{stepMs:1000},{silenceCommitMs:1},{language:'auto'},{agreementN:1}])await check('stream '+JSON.stringify(o),sub,()=>{using st=m.createStream(o);return st.pushPcm(sub)})
m.free()
