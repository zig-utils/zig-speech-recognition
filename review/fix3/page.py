from pathlib import Path

p=Path('src/decode/decoder.zig')
s=p.read_text().replace('    max_tokens: usize = 224,','''    max_tokens: usize = 224,
    /// A caller can explicitly request the next page of a greedy or sampled
    /// decode, retaining the same attention state. The model context is hard.
    on_page: ?*const fn ([]const u32, []const f32) bool = null,''')
s=s.replace('    const max_steps = @min(opts.max_tokens, h.n_text_ctx -| prompt.len);\n\n    var hw_state: usize = 0;\n    for (0..max_steps) |_| {','''    const capacity = h.n_text_ctx -| prompt.len;
    var page_end = @min(opts.max_tokens, capacity);

    var hw_state: usize = 0;
    while (tokens.items.len < page_end) {''',1)
s=s.replace('        if (tokens.items.len == max_steps or self_kv.len + 1 >= h.n_text_ctx) break;', '''        if (tokens.items.len == page_end) {
            if (page_end == capacity) break;
            const more = opts.on_page orelse break;
            if (!more(tokens.items,probs.items)) break;
            page_end += @min(capacity-page_end,opts.max_tokens);
        }''',1).replace('!ended and owned_tokens.len == max_steps,','!ended and owned_tokens.len == page_end,',1)
p.write_text(s)
p=Path('src/decode/stream.zig')
s=p.read_text().replace('    fn decodeCurrentBuffer(','''    fn nextPage(tokens: []const u32, probabilities: []const f32) bool {
        // A page boundary alone cannot authorize consuming any of the PCM.
        return tokens.len != 0 and probabilities.len == tokens.len;
    }

    fn decodeCurrentBuffer(''')
s=s.replace('        dec_opts.prompt_tokens = try self.prompt();','        dec_opts.prompt_tokens = try self.prompt();\n        dec_opts.on_page = nextPage;')
s=s.replace('        const res = try decoder.decodeWithScratch', '        var res = try decoder.decodeWithScratch')
s=s.replace('        try self.capture(res.tokens, res.fallback_triggered, self.model.tokenizer.special.eot);','''        if ((res.incomplete() or res.text.len == 0) and self.prompt_tokens.items.len != 0) {
            self.prompt_tokens.clearRetainingCapacity();
            dec_opts.prompt_tokens = try self.prompt();
            const fresh = try decoder.decodeWithScratch(self.allocator, self.model, cross_kv, dur_ms, dec_opts, &self.dec_scratch);
            res.deinit(self.allocator);
            res = fresh;
        }
        if (res.incomplete()) {
            if (slide) {
                self.voiced_since_decode = true;
                return error.NeedMoreAudio;
            }
            return if (res.stopped_on_loop) error.RepetitionLoop else error.TokenBudgetExceeded;
        }
        try self.capture(res.tokens, res.discardHistory(), self.model.tokenizer.special.eot);''')
s=s.replace('            if (!endpoint or voiced or self.prev_hypothesis.len == 0) try self.observe(try self.decodeCurrentBuffer(!endpoint and !rotate), committed);','''            if (!endpoint or voiced or self.prev_hypothesis.len == 0) {
                const hyp = self.decodeCurrentBuffer(!endpoint and !rotate) catch |err| switch(err) {
                    error.NeedMoreAudio => continue,
                    else => return err,
                };
                try self.observe(hyp, committed);
            }''').replace('if (self.samples_since_decode != 0 and active.len >= 400 and self.pendingVoice())','if (active.len >= 400 and self.pendingVoice())')
p.write_text(s)

