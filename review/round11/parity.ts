import {SpeechModel} from '../../ts/index.ts'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
const tmp=mkdtempSync(join(tmpdir(),'speech-parity-'))
const path=process.argv[2]!
using model=SpeechModel.loadFile(path)
const count=(text:string)=>text.match(/[\p{L}\p{N}']+/gu)?.length??0
try {
  for(const key of ['Kresume','Kmuseum','Ddo','Ddont','Krequest','Drequest']) {
    const raw=await Bun.file('zig-out/r11/audio/'+key+'.pcm').bytes()
    const pcm=new Int16Array(raw.buffer,raw.byteOffset,raw.length/2)
    const wav=Buffer.concat([Buffer.from('524946460000000057415645666d74201000000001000100803e0000007d0000020010006461746100000000','hex'),raw])
    wav.writeUInt32LE(wav.length-8,4)
    wav.writeUInt32LE(raw.length,40)
    const file=join(tmp,key+'.wav')
    await Bun.write(file,wav)
    const opts={wordTimestamps:true,threads:4}
    const cli=Bun.spawnSync([process.env.ASR!,'transcribe','-m',path,'-t','4','-f','verbose_json','--word-timestamps',file])
    if(cli.exitCode) throw Error(cli.stderr.toString())
    const baseline=JSON.parse(cli.stdout.toString())
    for(const [input,run] of Object.entries({
      cli:()=>baseline,file:()=>model.transcribeFile(file,opts),bytes:()=>model.transcribeBytes(wav,opts),
      pcm:()=>model.transcribePcmS16(pcm,16000,1,opts),
      untimed:()=>model.transcribePcmS16(pcm,16000,1,{...opts,wordTimestamps:false}),
      full:()=>model.transcribePcmS16(pcm,16000,1,{...opts,dynamicAudioCtx:false})})) {
      const r=run()
      const sameCount=count(r.text)===count(baseline.text)
      const comparable=['file','bytes','pcm'].includes(input)
      console.log(JSON.stringify({key,input,pcm:Bun.hash(raw).toString(),text:r.text,words:count(r.text),sameCount,comparable,
        timed:input!=='untimed',dynamic:input!=='full',expanded:r.timings?.expanded_passes,low:r.timings?.low_confidence_windows}))
      if(comparable&&!sameCount)process.exitCode=1
    }
  }
}finally{rmSync(tmp,{recursive:true,force:true})}
