from pathlib import Path

p=Path('src/model/WhisperModel.zig')
s=p.read_text()
i=s.index('    @memset(m.d_ln_b, 1);',s.index('pub fn initSyntheticTerminating'));j=s.index('    return m;',i)
s=s[:i]+'''    // The tied embedding sends SOT to an opening timestamp, both
    // timestamp and no-timestamp prompts to a printable token, and that
    // token to EOT. This exercises actual delivery in streaming tests.
    const sp=m.tokenizer.special;
    const bytes=m.d_te.mutableBytes();
    const rows=[_]struct{id:u32,x:f32,y:f32}{
        .{.id=sp.sot,.x=2,.y=0},
        .{.id=sp.no_timestamps,.x=2,.y=0},
        .{.id=sp.timestamp_begin,.x=2,.y=0},
        .{.id=1,.x=5,.y=5},
        .{.id=sp.eot,.x=0,.y=16},
    };
    for(rows) |row| {
        const start=@as(usize,row.id)*h.n_text_state*4;
        std.mem.writeInt(u32,bytes[start..][0..4],@bitCast(row.x),.little);
        std.mem.writeInt(u32,bytes[start+4..][0..4],@bitCast(row.y),.little);
    }
'''+s[j:]
p.write_text(s)

