// Public contract checks using generated PCM and the built-in fixture.
import { SpeechModel, SpeechWorker } from '../../ts/index.ts'
using m = SpeechModel.synthetic()
await using w = await SpeechWorker.synthetic()
async function record(label:string, f:()=>unknown) {
  try {
    const r = await f()
    console.log(JSON.stringify([label,'ok',r]))
  } catch(e:any) {
    console.log(JSON.stringify([label,e.name,e.code??'',e.message]))
  }
}
for(const opts of [{language:'fr'},{task:'translate'},{language:'en-1234'},{language:'en-uk'},{language:'Auto'},{language:' english '},{trackId:2},{redact:['phone'],redactPartialSsn:true},{redact:['phone'],redactInternalMailboxes:true},{normalize:true,highpass:true},{format:'txt',maxLineWidth:42},{hotwords:['  ']},{temperature:1e-40},{patience:1.0000000001},{logprobThreshold:-1e-40},{noSpeechThreshold:1e-40},{temperature:2.00000001}]) {
  const id=JSON.stringify(opts)
  await record('local '+id,()=>m.preflight(opts as any,'pcm'))
  await record('worker '+id,()=>w.preflight(opts as any,'pcm'))
}
for (const opts of [{language:'fr'},{task:'translate'},{format:'txt'},{prompt:'hey'}]){
  let reads=0
  await record('reader '+JSON.stringify(opts),()=>m.transcribeReader(()=>{reads++;return 0},opts as any,()=>true))
  console.log(JSON.stringify(['read count',reads]))
}
for(const opts of [{silenceCommitMs:0,endpoint:'adaptive'},{stepMs:1},{stepMs:60000},{silenceCommitMs:1},{silenceRmsThreshold:1e-40},{agreementN:8},{changesOnly:true}]) {
  await record('stream '+JSON.stringify(opts),()=>{
    using stream=m.createStream(opts as any)
    const a=stream.pushPcm(new Float32Array(500))
    const b=stream.pushPcm(new Float32Array(0))
    return [a.audioCursorMs,b.audioCursorMs,Object.keys(a)]
  })
}
for(const method of ['reset','flush'] as const) await record('before stream '+method,()=>w[method]())
await w.createStream()
await record('worker partial frame',()=>w.pushPcmS16(new Int16Array(7),44100,2))
await record('worker flush incomplete',()=>w.flush())
await record('worker finish frame',()=>w.pushPcmS16(new Int16Array(1),44100,2))
await record('worker flush',()=>w.flush())
for (const prompt of [undefined,' ','hello']) {
  const b=new Int16Array(1600)
  await record('transfer '+prompt, async()=>{await w.transcribePcmS16(b,16000,1,{transfer:true,prompt})})
  console.log(JSON.stringify(['bytes retained',b.byteLength]))
}
