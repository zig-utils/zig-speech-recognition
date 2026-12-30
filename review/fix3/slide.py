from pathlib import Path

p=Path('src/decode/stream.zig')
s=p.read_text().replace('    revised: bool = false,','    revised: bool = false,\n    last_aligned: usize = 0,\n    repaired: bool = false,')
s=s.replace('        self.failed = false;', '        self.last_aligned=0;\n        self.repaired=false;\n        self.failed = false;')
s=s.replace('const hyp = self.decodeCurrentBuffer(!endpoint and !rotate)','self.decodeCurrentBuffer(!endpoint,rotate,committed)').replace('                try self.observe(hyp, committed);','').replace('if (endpoint or rotate) {\n                try self.commitTail','if (endpoint or (rotate and self.pcm_buf.items.len == window)) {\n                try self.commitTail')
s=s.replace('            try self.observe(try self.decodeCurrentBuffer(false), &committed);','            try self.decodeCurrentBuffer(false,false,&committed);')
s=s.replace('fn decodeCurrentBuffer(self: *StreamSession, slide: bool) ![]u8', 'fn decodeCurrentBuffer(self: *StreamSession, slide: bool, forced: bool, committed: *std.ArrayList(u8)) !void')
s=s.replace('            if (slide) {','            if (slide and !forced) {')
s=s.replace('        if (slide and dur_ms >= 6000 and prefix.len != 0 and !res.fallback_triggered and std.ascii.startsWithIgnoreCase(trimmed, prefix)) {','''        if (slide and !forced and trimmed.len==0 and self.prev_hypothesis.len!=0) {
            self.voiced_since_decode=true;
            return;
        }
        try self.observe(try self.allocator.dupe(u8,trimmed),committed);
        const agreed=self.prev_hypothesis[0..self.confirmed_prefix_len];
        if (slide and (forced or (dur_ms >= 6000 and agreed.len > self.last_aligned)) and !res.discardHistory() and std.ascii.startsWithIgnoreCase(trimmed, agreed)) {
            self.last_aligned=agreed.len;''').replace('        const prefix = self.prev_hypothesis[0..self.confirmed_prefix_len];\n        if (slide','        if (slide')
s=s.replace('words, dur_ms)) |suffix| return suffix;', '''words, dur_ms)) |suffix| {
                self.allocator.free(suffix);
                self.last_aligned=0;
            }''').replace('        return self.allocator.dupe(u8, trimmed);\n','')
s=s.replace('if (word.end_ms > duration - 1000) break;', 'if (word.end_ms > duration - @min(1000, duration/4)) break;').replace('word.end_ms < 2000','word.end_ms < @min(2000,@max(20,duration/5))')
s=s.replace('        self.clearHypotheses();\n        self.prev_hypothesis = old;', '''        // Keep the aligned suffix of every observation in the agreement ring.
        for (self.extra_hyps[0..self.extra_count]) |*item| {
            const revised=if (std.ascii.startsWithIgnoreCase(item.*,text[0..cut])) std.mem.trimStart(u8,item.*[cut..]," ") else alignedSuffix(text[0..cut],item.*);
            const next=try a.dupe(u8,revised);
            a.free(item.*);
            item.*=next;
        }
        a.free(self.prev_hypothesis);
        self.prev_hypothesis = old;''').replace('        const drop = end - 16000;', '''        const history = @min(16000, (end/640)*320);
        const drop = end - history;''').replace('        self.context_samples = 16000;','        self.context_samples = history;')
s=s.replace('        if (prefix.len != 0 and !std.mem.startsWith(u8, hyp, prefix)) {','''        self.repaired = prefix.len != 0 and !std.mem.startsWith(u8,hyp,prefix);
        if (self.repaired) {''').replace('            const reconciled = try std.mem.concat(a, u8, &.{ prefix, suffix });','''            const separator: []const u8=if (suffix.len>0 and suffix[0]!=' ' and unicode.joinAfter(unicode.lastScalar(prefix),suffix)) " " else "";
            const reconciled = try std.mem.concat(a, u8, &.{ prefix, separator,suffix });''')
s=s.replace('        try self.remember(self.current_ids.items);','''        if (self.repaired and self.current_ids.items.len!=0) {
            const accepted=try self.model.tokenizer.encode(a,self.prev_hypothesis);
            defer a.free(accepted);
            try self.remember(accepted);
        } else try self.remember(self.current_ids.items);
        self.repaired=false;
        self.last_aligned=0;''')
s=s.replace('    var best = afterUnits(text, count);','    var best = text;')
s=s.replace('    try std.testing.expectEqualStrings("hello again", confirmed.items);','    try std.testing.expectEqualStrings("hello hi again", confirmed.items);').replace('    try std.testing.expectEqualStrings(" today", alignedSuffix("we agree", "agree today"));','    try std.testing.expectEqualStrings("new words", alignedSuffix("we agree", "new words"));\n    try std.testing.expectEqualStrings(" today", alignedSuffix("we agree", "agree today"));')
p.write_text(s)

