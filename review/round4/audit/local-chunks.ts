import {SpeechModel} from './fixture/ts/index.ts'
using m=SpeechModel.loadFile(process.env.HOME+'/.cache/zig-speech-recognition/models/ggml-tiny.en-q8_0.bin')
let src=new Int16Array(await Bun.file('review/ms/ref.pcm').arrayBuffer())
for(const step of [500,1000]) for(const n of [320,1600,4096,16000,src.length]){
 using stream=m.createStream({threads:1,stepMs:step,changesOnly:true})
 const a=[]
 let prev='',same=0
 for(let j=0;j<src.length;j+=n){
  let u=stream.pushPcmS16(src.subarray(j,j+n))
  if(u.tentativeChanged && u.tentativeText===prev)same++
  if(u.tentativeChanged)prev=u.tentativeText
  if(u.tentativeChanged||u.confirmedText)a.push([u.audioCursorMs,u.confirmedText,u.tentativeText])
 }
 let f=stream.flush()
 a.push([f.audioCursorMs,f.confirmedText,f.tentativeText])
 console.log(step,n,'updates',a.length,'same',same,'plain',a.map(x=>x[1]).join(''),'data',JSON.stringify(a))
}
