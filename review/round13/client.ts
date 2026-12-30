// Run with Bun against the installed binding and the synthetic model.
import { SpeechModel, SpeechWorker, recognitionLanguage } from '../../ts/index.ts'
using local=SpeechModel.synthetic()
await using worker=await SpeechWorker.synthetic()
async function record(label:string,run:()=>unknown,buf?:Int16Array){
 try{
  const result=await run()
  console.log(JSON.stringify([label,'ok',result??null,buf?.byteLength]))
 }catch(e:any){console.log(JSON.stringify([label,e.name,e.code??null,e.message,buf?.byteLength]))}
}
for(const opt of [
 {redact:['all;email']},{redact:['date_of_birth'],redactBirthCuesOnly:true},{redact:['phone;ip'],redactPreserveQuantities:true},
 {redact:['all'],redactCardCodes:null},{redact:['credit_card'],redactPreserveQuantities:true},
 {redact:['card'],redactPreserveQuantities:true},{redact:['ssn'],redactCardCodes:true},
 {redact:['email'],redactSpokenDigits:true},{redact:['url'],redactSpokenDigits:true},{groupRedactions:true},
 {strictWave:true},{normalize:true,highpass:true},{format:'csv',maxLineWidth:24},
 {draftModel:'no-such-draft'},{hotwordBoost:5},{hotwords:['ab\u0001cd']},{hotwords:['\u200b']},
 {prompt:'a\u0000b'},{prompt:'\u200b'},{prompt:'\uD800'},
 {temperature:-1},{temperatureFallback:false,bestOf:3},{bestOf:2,temperature:0},{patience:0},
 {maxWordsPerCue:5,format:'md'},{logprobThreshold:0.1},{noSpeechThreshold:1.00000001},
 {compressionRatioThreshold:0},{seed:1.5},{seed:-1},{seed:9007199254740992},{trackId:4294967296},
 {speakers:1,diarize:false},{language:' English ',strictLanguage:true},{language:'AUTO',strictLanguage:true},
 {transfer:true},{requireTransfer:true},{transfer:'false'},{threads:1.5},{wordTimestamps:true,withoutTimestamps:true},
 new Map([['redact',['phone']]]),new Date(0),Object.create({mask:['phone']}),Object.defineProperty({},'mask',{value:['phone']}),
])await record('preflight '+(opt instanceof Map?'Map':opt instanceof Date?'Date':'mask' in opt?Object.hasOwn(opt,'mask')?'hidden mask':'inherited mask':JSON.stringify(opt)),()=>local.preflight(opt as any,'pcm'))
for(const opt of [
 {language:'en-US',strictLanguage:true},{endpoint:'off'},{silenceCommitMs:1},{silenceCommitMs:90000000},
 {silenceCommitMs:0,endpoint:'adaptive'},{silenceRmsThreshold:1.00000001},{silenceRmsThreshold:0},
 {stepMs:0},{stepMs:NaN},{stepMs:0.5},{stepMs:10,agreementN:8},{stepMs:25,agreementN:1},{stepMs:25,agreementN:9},
 {language:'   '},{language:'not-a-language'},{language:'auto',lockLanguage:true},{threads:0},{changesOnly:0},
 {redact:['email'],redactSpokenDigits:true},{redact:['url'],groupRedactions:true},{redact:['phone;ip']},
 {redact:['all','phone']},{redact:['credit_card'],redactPartialCard:true},
 {redact:['CARD'],redactCardCodes:true},{redact:[' phone '],redactPartialSsn:true},
]){
 await record('stream '+JSON.stringify(opt,(_k,v)=>typeof v==='number'&&!Number.isFinite(v)?String(v):v),()=>{
  using s=local.createStream(opt as any)
  return s.diagnostics
 })
}
for(const tag of ['en-US-posix','en-001','en-Abcd','en-ZZ','en-us-0000','en-USA','en-1234','en_001_extra','eng-US','en-a-foo','en-US-x-private','zh-Hans-CN','zh-cmn-Hans','english','ENGLISH','de-CH-1901','auto-GB','en\u0000x','ｅｎ','\uFEFFen-US'])
 await record('tag '+tag,()=>recognitionLanguage(tag))
for(const opt of [{transfer:true,prompt:'     '},{requireTransfer:true,hotwords:['a']},{transfer:true,prompt:'\u200b'},{transfer:true,hotwords:['\u200b']},
 {transfer:true,hotwordBoost:0},{transfer:true,seed:1.5},{transfer:true,format:'srt',maxWordsPerCue:2},
 {transfer:true,strictWave:true},{transfer:true,normalize:true},{transfer:true,redact:['phone;ip']}]) {
 const pcm=new Int16Array(2400)
 await record('worker '+JSON.stringify(opt),async()=>{await worker.transcribePcmS16(pcm,16000,1,opt as any)},pcm)
}
for(const rate of [8000,16000,44100,48000]){
 using s=local.createStream({stepMs:100})
 for (const n of [1,1,62,0,256,0,1200,0]){
  await record('partial '+rate+' '+n,()=>s.pushPcmS16(new Int16Array(n),rate,2))
 }
 await record('flush '+rate,()=>s.flush())
 await record('idle '+rate,()=>s.pushPcmS16(new Int16Array(0),rate,2))
}

