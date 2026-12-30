from pathlib import Path
p=Path('src/server.zig')
s=p.read_text()

s=s.replace('            if (n == 0) return error.EndOfStream;\n            try w.writeAll(bytes[0..n]);','''            // A complete transfer ends in the framing layer. Socket EOF
            // while that layer still needs bytes is a truncated upload.
            if (n == 0) return error.ReadFailed;
            try w.writeAll(bytes[0..n]);''')
s=s.replace('    fn writeStreamAll(self: *Later, bytes: []const u8) io.Error!void {\n        var off: usize = 0;\n        while (off < bytes.len) {','''    fn writeStreamAll(self: *Later, bytes: []const u8) io.Error!void {
        var off: usize = 0;
        while (off < bytes.len) {
            if(self.deadline.expired() or (self.stopping!=null and self.stopping.?.load(.acquire))) return error.BrokenPipe;''')
s=s.replace('    pub fn bodyReader(self:', '    pub fn bodyReader(self:')
s=s.replace('    const H = struct {\n        fn select', '''    const H = struct {
        fn select''')
s=s.replace('        self.streamed = true;\n        self.keep_alive = false;', '        self.streamed = true;')
s=s.replace('        self.keep_alive = false;\n        self.finish();','        self.finish();')

p.write_text(s)
