"""Copy a source tree and trace expanded windows. Pass src and a fresh output path."""
import shutil, sys
from pathlib import Path
root = Path(sys.argv[2])
shutil.copytree(sys.argv[1], root)
p = root / 'decode/Transcriber.zig'
src = p.read_text()
anchor = 'span.end_sample = span.start_sample + chunk_pcm.len;'
assert src.count(anchor) == 1
line = 'if (expanded) std.debug.print("expanded {d} {d}\\n", .{ span.start_sample, span.end_sample });'
p.write_text(src.replace(anchor, anchor + '\n            ' + line))
