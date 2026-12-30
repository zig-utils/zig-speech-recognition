import {SpeechModel,SpeechWorker} from '../../ts/index.ts'
using m=SpeechModel.synthetic()
await using worker=await SpeechWorker.synthetic()
const attempt=async(fn:()=>any)=>{try{const r=await fn();return r?.audioCursorMs??r?.duration??'ok'}catch(e:any){return [e.code,e.name,e.message.slice(0,88)]}}
function log(...args:any[]){console.log(JSON.stringify(args))}
for(const o of [{redact:['phone'],redactSpokenDigits:true},{redact:['card'],redactCardCodes:true},{redact:['email'],groupRedactions:true},{noSpeechThreshold:2},{strictWave:true},{logprobThreshold:2},{compressionRatioThreshold:0},{hotwords:'foo'},{hotwords:[' ']},{useVad:'false'},{diarize:'false'},{wordTimestamps:'false'},{wordTimestamps:false,format:'ssa'},{temperatureFallback:0,bestOf:2},{prompt:'  '},{beamSize:2,bestOf:3},{temperature:0.1,temperatureFallback:false,bestOf:2},{redact:['\u00a0phone\u00a0']},{language:' en '},{language:' auto '},{format:'SRT',maxLineWidth:0},{format:'ASS',maxLineWidth:0},{format:'tsv_speakers',diarize:false},{format:'txt',maxLineWidth:0},{maxLineWidth:0,format:'html'},{format:'srt',maxWordsPerCue:1},{language:'EN-US'},{redact:['email;phone']},{hotwords:['abc']}]) {
 const a=new Float32Array(1000)
 log(o,await attempt(()=>m.preflight(o as any,'pcm')),await attempt(()=>worker.preflight(o as any,'pcm')),await attempt(()=>worker.transcribePcm(a,16000,1,{...o,transfer:true} as any)),a.byteLength)
}
for (const o of [{stepMs:1},{stepMs:0},{endpoint:'adaptive',silenceCommitMs:0},{language:' en '},{language:' auto '},{redact:['phone'],redactSpokenDigits:true},{silenceCommitMs:4294967295},{lockLanguage:'false'},{endpoint:'auto'},{changesOnly:1}]){
 log(o,await attempt(()=>{using s=m.createStream(o as any)}),await attempt(()=>worker.createStream(o as any)))
}
await worker.createStream()
for (const [rate,ch,len] of [[16000,2,1],[44100,2,2],[16000,2,1],[16000,1,1000],[16000,2,2]]) {
 const a=new Int16Array(len)
 log('push',rate,ch,len,await attempt(()=>worker.pushPcmS16(a,rate,ch,{transfer:true})),a.byteLength,await attempt(()=>worker.flush()))
}
await worker.reset()
for(const v of [NaN,Infinity,-Infinity,2,-2,1]){
 const a=new Float32Array(1600).fill(v)
 log(String(v),await attempt(()=>m.transcribePcm(a)),await attempt(()=>worker.transcribePcm(a,16000,1,{transfer:true})),a.byteLength)
}
