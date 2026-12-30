import { SpeechModel, SpeechWorker } from '../../ts/index.ts'
import { mkdtempSync,copyFileSync,rmSync,statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
const folder=mkdtempSync(join(tmpdir(),'asr-test-'))
try{
 const p=join(folder,'copy.bin')
 copyFileSync(process.argv[2]!,p)
 using model=SpeechModel.loadFile(p)
 const before=statSync(p).size
 try{model.save(p,'q5_1');console.log('self save',before,statSync(p).size,model.info().weight_bytes)}catch(e){console.log('self save',String(e))}
 const b=await Bun.file('review/ms/ref.wav').bytes()
 const h=new Uint8Array(44)
 h.set([82,73,70,70,36,0,0,0,87,65,86,69,102,109,116,32,16,0,0,0,1,0,1,0,128,62,0,0,0,125,0,0,2,0,16,0,76,73,83,84,4,0,0,0])
 const list=new Uint8Array([...h,119,97,118,108]);list[4]=40
 for(const v of [list,b]){
   try{console.log('language',v.length,model.detectLanguage(v))}catch(e){console.log('language',String(e))}
 }
 const a=new Float32Array(2400)
 const opts={trackId:1}
 try{model.transcribePcm(a,16000,1,opts)}catch(e){console.log('PCM track',String(e))}
 let pos=0
 try {
 const summary=model.transcribeReader(buf=>{let n=Math.min(buf.length,b.length-pos);buf.set(b.subarray(pos,pos+n));pos+=n;return n},{wordTimestamps:true},s=>console.log('segment keys',Object.keys(s).join(',')))
 console.log('summary',summary.text,summary.segment_count,summary.segments.length)
 } catch(e){console.log(String(e))}
}finally{rmSync(folder,{recursive:true,force:true})}
