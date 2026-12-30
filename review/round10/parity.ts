import {SpeechModel} from '../../ts/index.ts'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
const tmp=mkdtempSync(join(tmpdir(),'speech-compare-'))
const path=process.argv[2]
using m=SpeechModel.loadFile(path)
function run(cmd:string[]){const p=Bun.spawnSync(cmd);if(p.exitCode)throw Error(p.stderr.toString());return p.stdout}
try{
 for(const [voice,text] of [['Samantha','Don’t, Don’t, Don’t, Don’t. Please listen.'],['Samantha',"Don't, don't, don't, don't. Please listen."],['Daniel','Right, Right, Right, Right. Please listen.'],['Karen','Resume.'],['Samantha','Stop. Stop. Stop the car.'],['Daniel','Left, Left, Left, Left. Please listen.']]){
 if(process.env.ASR_PARITY_NEGATION_ONLY==='1' && !text.startsWith("Don"))continue
 const file=join(tmp,'voice.aiff'),wav=join(tmp,'voice.wav')
 run(['say','-o',file,'-r','175','-v',voice,text])
 run(['ffmpeg','-y','-v','error','-i',file,'-ar','16000','-ac','1','-c:a','pcm_s16le',wav])
 const raw=run(['ffmpeg','-v','error','-i',wav,'-f','s16le','-'])
 const bytes=new Uint8Array(await Bun.file(wav).arrayBuffer())
 const pcm=new Int16Array(raw.buffer,raw.byteOffset,raw.length/2)
 const opts={wordTimestamps:true,threads:4}
 for(const [name,fn] of Object.entries({
 cli:()=>JSON.parse(run([process.env.ASR!,'transcribe','-m',path,'-t','4','-f','verbose_json','--word-timestamps',wav]).toString()),
 file:()=>m.transcribeFile(wav,opts),bytes:()=>m.transcribeBytes(bytes,opts),
 pcm:()=>m.transcribePcmS16(pcm,16000,1,opts),noWords:()=>m.transcribePcmS16(pcm),full:()=>m.transcribePcmS16(pcm,16000,1,{...opts,dynamicAudioCtx:false}),beam:()=>m.transcribePcmS16(pcm,16000,1,{...opts,beamSize:3})})){
 const r=fn()
 console.log(JSON.stringify([voice,text,name,Bun.hash(raw).toString(),r.text,r.timings?.joint_searches,r.timings?.expanded_passes,r.timings?.low_confidence_windows]))
 }
 }
}finally{rmSync(tmp,{recursive:true,force:true})}
