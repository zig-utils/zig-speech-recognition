import {SpeechModel, SpeechWorker} from '../../ts/index.ts'
const m=SpeechModel.synthetic()
const pcm=Float32Array.from({length:16000}, (_,i)=>Math.sin(i*.12)*.25)
function test(name:string, fn:()=>any) {try{const v=fn();console.log(name,'ok',JSON.stringify(v)?.slice(0,140))}catch(e){console.log(name,'error',e.name,e.status,e.message.slice(0,128))}}
for (const o of [{trackId:0},{threads:999},{speakers:1025},{hotwordBoost:101},{vadMinSilenceMs:60001},{repetitionPenalty:0},{hotwords:['hello,world']},{redact:['']},{redact:[]},{temperature:NaN},{temperature:4},{format:'bad'},{language:''},{beamSize:2,temperature:1},{patience:2},{task:null},{format:'srt',maxLineWidth:0},{format:'srt',maxLineWidth:4097},{format:'srt',maxWordsPerCue:5000}]){
 test('options '+JSON.stringify(o),()=>m.transcribePcm(pcm,16000,1,{useVad:false,...o}).text)
}
for(const opts of [{},{threads:999},{silenceRmsThreshold:0},{silenceRmsThreshold:1.1},{stepMs:10000}]){
 test('stream '+JSON.stringify(opts),()=>{using st=m.createStream(opts);return st.pushPcm(new Float32Array(100))})
}
using s=m.createStream({stepMs:100})
test('empty f',()=>s.pushPcm(new Float32Array()))
test('empty s',()=>s.pushPcmS16(new Int16Array()))
test('f',()=>s.pushPcm(pcm.subarray(0,320)))
test('s16',()=>s.pushPcmS16(new Int16Array(320)))
test('flush',()=>s.flush())
test('change 48 after flush',()=>s.pushPcmS16(new Int16Array(960),48000))
test('reset after error',()=>{s.reset();return s.pushPcmS16(new Int16Array(961),48000,2)})
test('partial flush',()=>s.flush())
test('correct frame',()=>s.pushPcmS16(new Int16Array(1),48000,2))
test('correct flush',()=>s.flush())
const bytes=await Bun.file('review/ms/ref.wav').bytes()
for (const cb of [()=>-1,()=>0.5,()=>1e9]) test('invalid reader',()=>m.transcribeReader(cb))
test('empty bytes',()=>m.transcribeBytes(new Uint8Array()))
test('empty pathname',()=>m.transcribeFile(''))
test('empty pcm',()=>m.transcribePcm(new Float32Array()))
for(const key of ['file','pcm','read'])test('invalid track '+key,()=>key=='file'?m.transcribeFile('review/ms/ref.wav',{trackId:1}):key=='pcm'?m.transcribePcm(pcm,16000,1,{trackId:1}):m.transcribeReader(()=>0,{trackId:1}))
m.free()
await using w=await SpeechWorker.synthetic()
await w.createStream()
const buf=new Float32Array(640)
try {await w.pushPcm(buf.subarray(0,buf.length),{transfer:true}); console.log('full subarray remaining',buf.byteLength)}catch(e){console.log(e.message)}
const b=new Float32Array(320)
try{await w.transcribePcm(b,16000,1,{transfer:true,threads:0})}catch(e){console.log('bad opts transfer remaining',b.byteLength,e.name,e.message)}
