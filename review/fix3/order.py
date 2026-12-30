from pathlib import Path
p=Path('src/server.zig')
s=p.read_text()
i=s.index('    pub fn cancelled(self:*const Later)');j=s.index('    arena: arena_mod.Arena,',i);k=s.index('    /// Memory that lasts',j)
s=s[:i]+s[j:k]+s[i:j]+s[k:]
s=s.replace('const body=&(self.upload orelse return error.NotStreaming);','const body=self.upload orelse return error.NotStreaming;')
p.write_text(s)
