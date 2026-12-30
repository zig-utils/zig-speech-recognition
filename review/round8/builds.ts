import { SpeechModel as DebugModel } from '../../ts/index.ts'
import { SpeechModel as FastModel } from '../../zig-out/r8/fast/ts/index.ts'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
const tmp = mkdtempSync(join(tmpdir(), 'asr-compare-'))
function say(voice:string, text:string) {
  const dest = join(tmp,voice+'.aiff')
  const result = Bun.spawnSync(['say','-o',dest,'-r','175','-v',voice,text])
  if (result.exitCode) throw Error(result.stderr.toString())
  const wav = Bun.spawnSync(['ffmpeg','-v','error','-i',dest,'-ar','16000','-ac','1','-f','s16le','-'])
  if (wav.exitCode) throw Error(wav.stderr.toString())
  return wav.stdout
}
try {
  using debug = DebugModel.loadFile(process.argv[2]!)
  using fast = FastModel.loadFile(process.argv[2]!)
  const a = say('Samantha','The train to Oxford leaves at noon from platform nine.')
  const stop = say('Karen','Stop.')
  const no = say('Daniel','No.')
  for(const [name,clip] of [
    ['stop',stop], ['no',no], ['train then no',Buffer.concat([a,no])],
    ['four waits',say('Daniel','Wait, Wait, Wait, Wait. I said go.')],
    ['four nows',say('Daniel','Now, Now, Now, Now. Turn left.')],
    ['train then stop',Buffer.concat([a,stop])]
  ] as const) {
    const input = new Int16Array(clip.buffer,clip.byteOffset,clip.byteLength/2)
    const out = [debug,fast,fast].map(m => m.transcribePcmS16(input.slice(),16000,1,{threads:4,wordTimestamps:true}).text)
    console.log(JSON.stringify([name,input.length,...out]))
  }
} finally {
  rmSync(tmp,{recursive:true,force:true})
}
