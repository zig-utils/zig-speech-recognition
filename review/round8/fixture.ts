import { SpeechModel } from '../../ts/index.ts'
using model = SpeechModel.synthetic()
model.save('zig-out/r8/synthetic.bin', 'f32')
