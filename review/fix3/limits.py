from pathlib import Path

p=Path('src/decode/decoder.zig')
s=p.read_text().replace('    reached_limit: bool = false,','''    reached_limit: bool = false,
    stopped_on_loop: bool = false,
    failed_quality: bool = false,

    pub fn incomplete(self: DecodedChunk) bool {
        return self.reached_limit or self.stopped_on_loop;
    }

    pub fn discardHistory(self: DecodedChunk) bool {
        return self.fallback_triggered or self.failed_quality or self.stopped_on_loop;
    }''').replace('pending and !self.reached_limit','pending and !self.incomplete()')
s=s.replace('    return best_attempt.?;', '''    var failed = best_attempt.?;
    failed.failed_quality = true;
    return failed;''').replace('.reached_limit = !ended and owned_tokens.len == max_steps,','.reached_limit = !ended and owned_tokens.len == max_steps,\n        .stopped_on_loop = hasRepetitionLoop(owned_tokens),')
s=s.replace(', rank_score: f64','').replace('                    .rank_score = tot / len_denom,\n','').replace('a.rank_score > b.rank_score','a.total_score > b.total_score').replace('Sort candidates by length-normalized score descending','All children have the same length. Normalize only across generations.')
i=s.index('            const next_len_f:');j=s.index('            for (0..kk)',i)
s=s[:i]+s[j:]
s=s.replace('    if (finished.items.len > 0) {\n        for (finished.items)', '    var completed = false;\n    {\n        for (finished.items)').replace('                best_score = fb.score;','                best_score = fb.score;\n                completed = true;').replace('    } else {\n        for (0..active_beams) |i| {\n            const len_f:', '''    }
    if (!completed or (finished.items.len < max_finished and active_beams > 0 and beams[0].tokens.items.len == max_steps)) {
        for (0..active_beams) |i| {
            if (completed and hasRepetitionLoop(beams[i].tokens.items)) continue;
            const len_f:''').replace('                best_score = beams[i].score;', '                best_score = beams[i].score;\n                completed = false;').replace('best_toks.len, finished.items.len != 0','best_toks.len, completed').replace('finished.items.len == 0 and best_toks.len == max_steps,','!completed and best_toks.len == max_steps,\n        .stopped_on_loop = !completed and hasRepetitionLoop(best_toks),')
p.write_text(s)
p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('if (opts.callback_only and opts.segment_cb == null)','if (opts.max_tokens == 0 or (opts.callback_only and opts.segment_cb == null))')
s=s.replace('            var published = decoded.tokens.len;', '            var advanced = false;\n            var published = decoded.tokens.len;').replace('                    published = boundary.tokens;', '                    advanced = true;\n                    published = boundary.tokens;').replace('} else if (decoded.reached_limit) {','}\n            if (!advanced and decoded.incomplete()) {').replace('if (chunk_pcm.len < 800) return error.TokenBudgetExceeded;', '''if (decoded.stopped_on_loop) self.prev_tokens.clearRetainingCapacity();
                if (chunk_pcm.len < 800) return if (decoded.stopped_on_loop) error.RepetitionLoop else error.TokenBudgetExceeded;''').replace('if (decoded.fallback_triggered)', 'if (decoded.discardHistory())')
s=s.replace('    chunk.tokens = ids[0..2];','''    chunk.reached_limit = false;
    chunk.stopped_on_loop = true;
    try std.testing.expectEqual(3, chunk.lastBoundary(sp, 30000).?.tokens);
    chunk.tokens = ids[0..2];''')
s+='''
test "a zero token budget fails before touching the model or input" {
    const m: wm_mod.WhisperModel = undefined;
    try std.testing.expectError(error.InvalidArgument, Session.init(std.testing.allocator,&m,.{.max_tokens=0}));
}
'''
p.write_text(s)

