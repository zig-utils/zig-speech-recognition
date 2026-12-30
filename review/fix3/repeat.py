from pathlib import Path
import subprocess as sp
p=Path("src/audio/ingest.zig")
def fix(s):
 return s.replace('const input = [_]u8{ 0, 2, 0, 4 } * *960;', 'const input: [3840]u8 = @splat(2);').replace('const data = [_]f32{ 0.75, -0.75, -0.25, 0.25 } * *32;', 'var data: [128]f32 = undefined;\n    for (&data, 0..) |*v, i| v.* = if (i % 2 == 0) 0.75 else -0.75;')
p.write_text(fix(p.read_text()))
staged=fix(sp.check_output(['git','show',':'+str(p)],text=True))
obj=sp.check_output(['git','hash-object','-w','--stdin'],input=staged,text=True).strip()
sp.run(['git','update-index','--cacheinfo','100644',obj,str(p)],check=True)
