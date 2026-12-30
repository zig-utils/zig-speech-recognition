import {SpeechModel, SpeechWorker} from '../../ts/index.ts'
using m = SpeechModel.synthetic()
await using w = await SpeechWorker.synthetic()
const result = async (fn:()=>any) => {try { const x = await fn(); return x?.text ?? 'OK' } catch(e) { return String(e).slice(0,110) }}
for (const o of [{language:" auto "},{language:"AUTO"},{language:" en "},{language:"en-US"},{language:"english"},{language:"eng"},{language:"en_12345678"},{language:"en-123456789"},{trackId:1},{hotwords:[]},{hotwords:['x']},{prompt:' '},{format:'JSON'},{format:'srt',maxWordsPerCue:1},{format:'txt',maxLineWidth:12},{speakers:0},{diarize:false,speakers:0},{useVad:false,vadMinSilenceMs:0},{redact:['foo']},{temperature:0.0000000000000000000000000000000000000000000000000001,bestOf:2,temperatureFallback:false},{language:"en-us-x"},{threads:0},{format:'text'},{bestOf:10000},{maxTokens:10000},{redact:[]},{language:""},{normalize:true,highpass:true}]) {
 const b = new Float32Array(6400)
 console.log(JSON.stringify([o,await result(()=>m.preflight(o as any)),await result(()=>m.transcribePcm(b,16000,1,o as any)),await result(()=>w.preflight(o as any)),await result(()=>w.transcribePcm(b,16000,1,{...o,transfer:true} as any)),b.byteLength]))
}
console.log('create',await result(()=>w.createStream()))
for(const [size,rate,ch] of [[3,16000,2],[3,8000,1],[0,0,0],[0,16000,1],[8,16000,1]]){
 const b=new Int16Array(size)
 console.log(JSON.stringify([size,rate,ch,await result(()=>w.pushPcmS16(b,rate,ch,{transfer:true})),b.byteLength]))
}
for (const format of (await import('../../ts/catalog.ts')).formatNames) {
 const b = new Float32Array(6400)
 function describe(x:any){return {text:typeof x.formatted+':'+x.formatted?.length}}
 console.log(JSON.stringify([format,await result(()=>describe(m.transcribePcm(b,16000,1,{format}))),await result(async()=>describe(await w.transcribePcm(b,16000,1,{format,transfer:true}))),b.byteLength]))
}
