import {SpeechModel,SpeechWorker} from '../../ts/index.ts'
using m=SpeechModel.synthetic()
await using worker=await SpeechWorker.synthetic()
const attempt=async(fn:()=>any)=>{try{const r=await fn();return r?.audioCursorMs??r?.duration??'ok'}catch(e:any){return [e.code,e.name,e.message.slice(0,65)]}}
function log(...args:any[]){console.log(JSON.stringify(args))}
for (const o of [{language:''},{language:'  '},{language:' en '},{language:' auto '},{language:'en_US'},{language:'English'},{language:'en-1'},{language:'fr'},{stepMs:1},{stepMs:199},{stepMs:200},{stepMs:24001},{silenceRmsThreshold:1e-50},{silenceRmsThreshold:-1e-50},{silenceRmsThreshold:1.00000001},{silenceCommitMs:1},{silenceCommitMs:60001},{redact:[]},{redact:['phone,']},{redact:['credit_card']},{redact:['EMAIL']},{endpoint:'adaptive',silenceCommitMs:0}]){
 log(o,await attempt(()=>{using s=m.createStream(o as any)}),await attempt(()=>worker.createStream(o as any)))
}
for(const o of [{redact:['phone,']},{redact:['phone,,ssn']},{redact:['phone;ssn']},{redact:['credit_card']},{redact:['link']},{redact:['date_of_birth']},{redact:['SSN']},{redact:['email, ssn']},{redact:[]},{format:'tsv_speakers',diarize:false},{format:'srt',wordTimestamps:false,maxWordsPerCue:2},{format:'html',wordTimestamps:false,maxWordsPerCue:1},{format:'ass',wordTimestamps:false},{format:'ass',maxLineWidth:0},{format:'txt',maxLineWidth:0},{bestOf:2,beamSize:2},{useVad:false,vadSpeechPadMs:0},{hotwordBoost:0},{language:'English-US'},{language:'en-0a'},{language:'en-abcdefgh-abcdefgh'},{temperature:2.00000001},{patience:1.00000001},{trackId:1}]) {
 const a=new Float32Array(1000)
 log(o,await attempt(()=>m.preflight(o as any,'pcm')),await attempt(()=>worker.preflight(o as any,'pcm')),await attempt(()=>worker.transcribePcm(a,16000,1,{...o,transfer:true} as any)),a.byteLength)
}
for(const [rate,ch,n] of [[16000,1,0],[16000,2,3],[16000,2,1],[44100,1,1],[48000,2,2],[96000,1,10],[1000,1,400],[500,1,20],[16000,9,180],[16000,255,510],[384000,1,200],[768000,1,200]]){
 using s=m.createStream()
 await worker.createStream()
 const a=new Int16Array(n),b=a.slice()
 log([rate,ch,n],await attempt(()=>m.transcribePcmS16(a,rate,ch)),await attempt(()=>worker.transcribePcmS16(b,rate,ch,{transfer:true})),b.byteLength,await attempt(()=>s.pushPcmS16(a,rate,ch)),await attempt(()=>s.flush()),await attempt(()=>worker.pushPcmS16(a,rate,ch,{transfer:true})),a.byteLength,await attempt(()=>worker.flush()))
 await worker.reset()
}
for(const n of [1,2,3,4]){
 using s=m.createStream()
 await worker.createStream()
 const a=new Int16Array(n)
 log('split stereo',n,await attempt(()=>s.pushPcmS16(a,16000,2)),await attempt(()=>s.flush()),await attempt(()=>s.pushPcmS16(new Int16Array(16000),16000,1)),await attempt(()=>worker.pushPcmS16(a,16000,2)),await attempt(()=>worker.flush()),await attempt(()=>worker.pushPcmS16(new Int16Array(16000),16000,1)))
 await worker.reset()
}
