import { SpeechWorker } from '../../ts/index'
const w=await SpeechWorker.synthetic()
console.log('init')
for (const op of [()=>w.transcribeBytes(new Uint8Array(4),{task:'typo'} as any),()=>w.createStream({threads:1}),()=>w.pushPcm(new Float32Array(320),{transfer:true}),()=>w.createStream(),()=>w.pushPcm(new Float32Array(640).subarray(0,320),{transfer:true}),()=>w.reset(),()=>w.createStream(),()=>w.close()]){
 console.log('next')
 try {console.log(await op())} catch(e){console.log(String(e))}
}
