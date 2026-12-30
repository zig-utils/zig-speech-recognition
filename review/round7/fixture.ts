import { SpeechModel,SpeechWorker, effectiveThreads } from './ts/index.ts'
using m=SpeechModel.synthetic()
m.save(process.argv[2],'f32')
console.log('model',JSON.stringify(m.info()),effectiveThreads())
await using w=await SpeechWorker.synthetic()
for(const options of [{language:'en_US'},{language:'en-whatever'},{language:' auto '},{language:''},{hotwords:['one','two']},{hotwordBoost:2},{beamSize:2,bestOf:2},{useVad:false,vadSpeechPadMs:20},{redact:[]},{wordTimestamps:true,withoutTimestamps:true},{task:'transcribe',temperature:0.0000000000001,bestOf:2,temperatureFallback:false},{format:'HTM',maxLineWidth:3}]) {
 for(const worker of [false,true]){
  const samples=new Float32Array(1600)
  try{const x=await (worker?w:m).transcribePcm(samples,16000,1,{...options,transfer:true} as any);console.log(JSON.stringify(options),worker,'ok',x.duration)}
  catch(e:any){ console.log(JSON.stringify(options),worker,e.name,e.message,samples.byteLength) }
 }
}
for(const options of [{},{silenceCommitMs:0},{silenceCommitMs:1},{stepMs:1},{stepMs:0},{silenceRmsThreshold:2},{endpoint:'adaptive',silenceCommitMs:0}]){
 try{using st=m.createStream(options as any); console.log('stream',JSON.stringify(options),st.pushPcm(new Float32Array(1)).audioCursorMs)}
 catch(e:any){console.log('stream',JSON.stringify(options),e.message)}
}
await w.createStream()
let sub=new Int16Array(3)
console.log('split',await w.pushPcmS16(sub,44100,2,{transfer:true}),sub.byteLength)
try{console.log('flush',await w.flush())}catch(e:any){console.log('flush',e.message)}
try{console.log('recover',await w.pushPcmS16(new Int16Array(1),44100,2),await w.flush())}catch(e:any){console.log('recover',e.message)}
