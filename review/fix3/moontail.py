from pathlib import Path
p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('if (chunk_pcm.len < 400 or std.mem.allEqual(f32, chunk_pcm, 0)) continue;', 'if (chunk_pcm.len < 400) continue;')
s=s.replace('fn speechEnd(pcm:', 'pub fn speechEnd(pcm:')
s=s.replace('    if (after_boundary and last <= 1600', '''    // If the activity threshold was never crossed, preserve low-level
    // recordings in full. Only exact digital silence is unambiguous.
    if (last == 0 and std.mem.allEqual(f32, pcm, 0)) return 0;
    if (after_boundary and last <= 1600''')
s=s.replace('    pcm[10] = 0.08;', '''    try std.testing.expectEqual(0, speechEnd(&pcm, false));
    pcm[10] = 0.00001;
    try std.testing.expectEqual(pcm.len, speechEnd(&pcm, false));
    pcm[10] = 0.08;''')
p.write_text(s)
p=Path('src/model/MoonshineModel.zig')
s=p.read_text()
s=s.replace('if (output.callback_only and output.callback == null) return error.InvalidArgument;', '''if (output.callback_only and output.callback == null) return error.InvalidArgument;
        if (budget == 0 or bos >= self.cfg.vocab_size or eos >= self.cfg.vocab_size) return error.InvalidArgument;''')
s=s.replace('        fn advance(self: *WindowDecoder) !void {','''        fn consume(self: *WindowDecoder, size: usize, end: usize) void {
            self.cursor = end;
            const tail = self.pending.items[size..];
            std.mem.copyForwards(f32, self.pending.items[0..tail.len], tail);
            self.pending.items.len = tail.len;
        }

        fn advance(self: *WindowDecoder) !void {''')
s=s.replace('                const result = try self.model.decodeInto(self.a, self.pending.items[0..size],','''                // The acoustic window may be shorter than the input span.
                // Consume its silence on the recording clock without asking
                // the language model to invent a transcript for padding.
                const active = transcriber.speechEnd(self.pending.items[0..size], false);
                if (active == 0) return self.consume(size, end);
                const result = try self.model.decodeInto(self.a, self.pending.items[0..active],''')
s=s.replace('.end_ms = @intCast(end / 16), .text = result.text', '.end_ms = @intCast((self.cursor + active) / 16), .text = result.text')
s=s.replace('''                self.cursor = end;
                const tail = self.pending.items[size..];
                std.mem.copyForwards(f32, self.pending.items[0..tail.len], tail);
                self.pending.items.len = tail.len;
                return;''','''                return self.consume(size, end);''')
s=s.replace('    defer a.free(txt);\n}', '''    defer a.free(txt);

    // This model would exhaust its budget on every attempted window.
    // Silent full windows and the short EOF tail should never reach it.
    const silence = try a.alloc(f32, 160000 + 1600);
    defer a.free(silence);
    @memset(silence, 0);
    const source = ingest.Source{ .mono = silence };
    const silent = try m.transcribeSource(a, source, .{}, 1, 2, 1, 1, .{});
    defer a.free(silent.segments);
    try std.testing.expectEqual(10100, silent.duration_ms);
    try std.testing.expectEqual(0, silent.segments.len);
    try std.testing.expectError(error.InvalidArgument, m.transcribeSource(a, source, .{}, 1, 2, 0, 1, .{}));
}''')
p.write_text(s)
