from pathlib import Path

p=Path('src/model/WhisperModel.zig')
s=p.read_text()+'''
/// End-to-end streaming fixtures need a decoder with a reachable stop token.
/// The random-weight fixture is still used to test exhaustion and loops.
pub fn initSyntheticTerminating(a: std.mem.Allocator, h: HParams) !WhisperModel {
    var m = try initSynthetic(a,h);
    @memset(m.d_ln_b,1);
    const start = @as(usize,m.tokenizer.special.eot)*h.n_text_state*4;
    const bytes = m.d_te.mutableBytes()[start..];
    for(0..h.n_text_state) |i| std.mem.writeInt(u32,bytes[i*4..][0..4],@bitCast(@as(f32,1)),.little);
    return m;
}
'''
p.write_text(s)
for f in ['decode/Transcriber','decode/stream','capi']:
 p=Path('src/'+f+'.zig')
 p.write_text(p.read_text().replace('.initSynthetic(','.initSyntheticTerminating(',1))

