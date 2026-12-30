import {SpeechModel,SpeechWorker} from './fixture/ts/index.ts'
const path=process.env.HOME+'/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin'
const contact=new Uint8Array(await Bun.file('review/round4/contact.aiff').arrayBuffer())
const ref=new Uint8Array(await Bun.file('review/ms/ref.wav').arrayBuffer())
using m=SpeechModel.loadFile(path)
for(const red of [['email','phone'],['email\0','phone'],['email\0,phone']]) {
 try {console.log('redaction',JSON.stringify(red),m.transcribeBytes(contact,{threads:4,redact:red}).text)} catch(e){console.log('failure',String(e))}
}
let at=0;let seen=0
const z=m.transcribeReader(b=>{const n=Math.min(ref.length-at,b.length);b.set(ref.subarray(at,at+n));at+=n;return n},{threads:4,wordTimestamps:true},s=>{seen++;console.log('callback keys',Object.keys(s).join(','),s.text)})
console.log('received',seen,'summary',JSON.stringify(z))
const tr=m.transcribeBytes(ref,{threads:4,wordTimestamps:true,format:'verbose_json'})
const again=JSON.parse(tr.formatted!)
console.log('direct',Object.keys(tr).join(','),'rerender',Object.keys(again).join(','))
console.log('timings',tr.timings,again.timings,'w0',tr.words?.[0],again.words?.[0])
using syn=SpeechModel.synthetic()
for (let x of [false,true]){
 let n=0
 const st=syn.createStream({stepMs:200,changesOnly:x,threads:1})
 const updates=[]
 for(let i=0;i<32;i++){const u=st.pushPcm(new Float32Array(320).fill(.05));if(u.tentativeChanged) n++;updates.push([u.audioCursorMs,u.tentativeChanged,u.tentativeText])}
 console.log('changesOnly',x,n,JSON.stringify(updates.filter(u=>u[1]||u[0]==220)))
 st.free()
}
try {const w=await SpeechWorker.synthetic();try {await w.createStream();await w.pushPcm(new Float32Array(1600).fill(.1));await w.createStream();console.log('reopen',JSON.stringify(await w.flush()))}finally{await w.close()}}catch(e){console.log('worker',String(e))}

for (const opts of [{task:'wrong'},{language:'en\0ru'},{repetitionPenalty:0.2},{redact:['  ']},{format:'otherformat'}]){
 try {console.log(opts,syn.transcribePcm(new Float32Array(3200).fill(.1),16000,1,opts as any).task)} catch(e){console.log(opts,String(e))}
}
for (const s of [0,1,2]) {
 try {let pos=0;let callbacks=0
 const result=syn.transcribeReader(b=>{const n=Math.min(ref.length-pos,b.length);b.set(ref.subarray(pos,pos+n));pos+=n;return n},{threads:1},((seg:any)=>{callbacks++;if(s===0)return false;if(s===1)return Promise.resolve(false);throw undefined}) as any)
 console.log('onSegment',s,callbacks,result.text)} catch(e){console.log('onSegment',s,String(e))}}
