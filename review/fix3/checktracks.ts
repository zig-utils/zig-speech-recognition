import {SpeechModel} from '../../ts/index.ts'
import assert from 'node:assert/strict'
using m=SpeechModel.synthetic()
const opts={threads:1,useVad:false}
for(const name of ['tracks','artwork']) {
  const path='review/fix3/'+name+'.m4a'
  const data=new Uint8Array(await Bun.file(path).arrayBuffer())
  for (const trackId of name==='tracks'?[1,2]:[1]){
    const opt={...opts,trackId}
    const file=m.transcribeFile(path,opt)
    const bytes=m.transcribeBytes(data,opt)
    let pos=0
    const input=m.transcribeReader(b=>{
      const len=Math.min(data.length-pos,b.length,8192)
      b.set(data.subarray(pos,pos+len))
      pos+=len
      return len
    },opt)
    console.log(name,trackId,file.duration,bytes.duration,input.duration)
    assert.equal(file.duration,bytes.duration)
    assert.equal(file.duration,input.duration)
    assert.equal(file.duration,trackId===1?0.31:0.65)
  }
}
