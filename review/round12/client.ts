// Test only generated samples and the local synthetic model.
import { SpeechModel, SpeechWorker, recognitionLanguage } from '../../ts/index.ts'
using model=SpeechModel.synthetic()
await using worker=await SpeechWorker.synthetic()
async function probe(label:string,run:()=>unknown) {
  try {
    const value=await run()
    console.log(JSON.stringify([label,'ok',value??null]))
  } catch(e:any) { console.log(JSON.stringify([label,e.name,e.code??'',e.message])) }
}
for(const o of [
  {redact:[],redactCardCodes:false},{redaction:['email']},{mask:['email']},{redact:['all','phone']},
  {redact:['card,phone']},{redact:['phone'],groupRedactions:'yes'},
  {prompt:'\ud800'},{hotwords:['\u00a0']},{hotwords:['foo\tbar']},{hotwords:['Test','test','test']},
  {format:'TXT '},{wordTimestamps:false,format:'lrc'},{format:'srt',maxWordsPerCue:0},{format:'txt',maxWordsPerCue:0},
  {task:null},{language:null},{beamSize:null},{beam_size:0},{speaker:2},{diarize:false,speakers:0},{diarize:true,speakers:1024},
  {language:'en_XY-12'},{language:'en-00'},{language:'en-abcdefg9'},{language:'en-GB-extra-extra-GB-UK'},
  {useVad:false,vadSpeechPadMs:0},{patience:1+1e-9},{temperature:1e-42},{bestOf:2,beamSize:2},
  {hotwords:['hi'],hotwordBoost:0},{temperatureFallback:false,temperature:0.2,bestOf:2},
  {normalize:true,peakNormalize:false},{strictLanguage:true,language:'en-US'},
])await probe('preflight '+JSON.stringify(o),()=>model.preflight(o as any,'pcm'))
for(const o of [
  {silenceCommitMs:0,silenceRmsThreshold:0},{silenceRmsThreshold:0},{language:'en-us',lockLanguage:true},
  {useVad:false},{beamSize:3},{prompt:'hello'},{format:'srt'},{groupRedactions:true,redact:['email']},{mask:['phone']},
  {agreementN:8,stepMs:2,silenceCommitMs:5},{endpoint:'adaptive',silenceCommitMs:0},
  {silenceCommitMs:0xffffffff},{silenceCommitMs:119,stepMs:120},{stepMs:null}
])await probe('stream '+JSON.stringify(o),()=>{
  using stream=model.createStream(o as any)
  const a=stream.pushPcmS16(new Int16Array(3),16000,2)
  return [a.pendingTail,a.inputFormat,a.reason,stream.diagnostics]
})
for(const opts of [{transfer:false,requireTransfer:true},{transfer:true,hotwords:[]},{transfer:true,prompt:'  '},{transfer:true,task:'test'},{requireTransfer:true,trackId:1}]){
  const audio=new Float32Array(1600)
  await probe('transfer '+JSON.stringify(opts),async()=>{await worker.transcribePcm(audio,16000,1,opts as any);return audio.byteLength})
}
for(const input of ['en-US','en-00','en--US','en-Latn-US','en_US-GB','english-US','autO','auto-US',' en-US ','cmn','eng','zh-Hant-TW'])await probe('language '+input,()=>recognitionLanguage(input))
await worker.createStream()
await probe('partial',async()=>await worker.pushPcmS16(new Int16Array(1),44100,2))
await probe('replace during partial',()=>worker.createStream())
await probe('flush partial',()=>worker.flush())
await probe('change format after failed flush',()=>worker.pushPcm(new Float32Array(12)))
await probe('reset',()=>worker.reset())
await probe('empty alternate',async()=>{await worker.pushPcmS16(new Int16Array(4),48000,2);return worker.pushPcm(new Float32Array(0))})
await probe('after close',async()=>{await worker.close();return worker.preflight({})})
