p='src/decode/decoder.zig';s=open(p).read().replace('    fallback_triggered: bool,','    fallback_triggered: bool,\n    reached_limit: bool = false,')
i=s.index('/// Compute exact Whisper');j=s.index('    var out =',i)
s=s[:i]+'''/// Whisper uses the complete zlib stream, including header and checksum.
pub fn compressionRatio(allocator:std.mem.Allocator,text:[]const u8) f32 {
    if(text.len==0) return 0;
'''+s[j:]
s=s.replace('&hist_buf, .raw,','&hist_buf, .zlib,').replace('    comp.writer.flush() catch return 1.0;\n','')
s=s.replace('(opts.max_initial_timestamp_ms / 20)','(@min(opts.max_initial_timestamp_ms,max_audio_ms) / 20)').replace('max_audio_ms + 200','max_audio_ms +| 200').replace('audio_duration_ms + 200','audio_duration_ms +| 200')
s=s.replace('if (cand.avg_logprob > prev.avg_logprob)','if (prefer(cand,prev,opts))').replace('if (!high_comp and !low_lp)', 'if (!high_comp and !low_lp and !hasRepetitionLoop(cur.tokens))')
s=s.replace('        if (best_attempt) |ba| ba.deinit(allocator);\n        best_attempt = cur;', '''        if (best_attempt) |ba| {
            if (!prefer(cur,ba,opts)) {
                cur.deinit(allocator);
                continue;
            }
            ba.deinit(allocator);
        }
        best_attempt = cur;''')
i=s.index('pub fn canSpeculate')
s=s[:i]+'''fn prefer(c:DecodedChunk,prev:DecodedChunk,opts:DecodeOptions) bool {
    const loop=hasRepetitionLoop(c.tokens);
    if(loop!=hasRepetitionLoop(prev.tokens)) return !loop;
    const compressed=c.compression_ratio>opts.compression_ratio_threshold;
    if(compressed!=(prev.compression_ratio>opts.compression_ratio_threshold)) return !compressed;
    return c.avg_logprob>prev.avg_logprob;
}

fn averageScore(total:f64, count:usize, eot:bool) f32 {
    return @floatCast(total/@as(f64,@floatFromInt(@max(1,count+@as(usize,@intFromBool(eot))))));
}

'''+s[i:]
s=s.replace('    var sum_logprob: f64 = 0.0;', '    var sum_logprob: f64 = 0.0;\n    var ended=false;')
s=s.replace('        if (picked.id == sp.eot) break;','        if (picked.id == sp.eot) {sum_logprob+=picked.logprob; ended=true; break;}')
i=s.index('    const avg_lp: f32 = if (tokens');j=s.index('    var',i) if False else s.index('    const owned_tokens',i);s=s[:i]+'''    const avg_lp=averageScore(sum_logprob,tokens.items.len,ended);
'''+s[j:]
s=s.replace('        .avg_logprob = avg_lp,','        .avg_logprob = avg_lp,\n        .reached_limit = !ended and owned_tokens.len==max_steps,',1)
i=s.index('    if (next_tok.id == sp.eot)');j=s.index('    try tokens.append',i);s=s[:i]+s[i:j].replace('.avg_logprob = 0.0,','.avg_logprob = next_tok.logprob,')+s[j:]
s=s.replace('    while (tokens.items.len < max_steps) {\n        const k_step = @min(K,','    var width:usize=K;\n    while (tokens.items.len < max_steps) {\n        const k_step = @min(width,')
s=s.replace('            if (tp.id == sp.eot) {','            if (tp.id == sp.eot) {\n                sum_logprob+=tp.logprob;ended=true;').replace('        if (hit_eot) break;', '''        if (hit_eot) break;
        if(n_drafted>0) {
            if(accepted==1) width=@max(1,width/2) else if(accepted>n_drafted) width=@min(K,width+1);
        }''')
s=s.replace('.avg_logprob = if (owned_tokens.len > 0) @floatCast(sum_logprob / @as(f64, @floatFromInt(owned_tokens.len))) else 0.0,','.avg_logprob=averageScore(sum_logprob,owned_tokens.len,ended),\n        .reached_limit=!ended and owned_tokens.len==max_steps,')
i=s.index('            if (beams[bi].kv.?.len + 1');j=s.index('            const last_t',i);s=s[:i]+'''            if (hasRepetitionLoop(beams[bi].tokens.items)) continue;
'''+s[j:]
s=s.replace('@floatFromInt(@max(p.tokens.items.len, 1))','@floatFromInt(p.tokens.items.len+1)')
i=s.index('    const avg_lp: f32 = if (best_toks');j=s.index('    const owned =',i);s=s[:i]+'''    const avg_lp=averageScore(best_score,best_toks.len,finished.items.len!=0);
'''+s[j:]
s=s.replace('        .fallback_triggered = hasRepetitionLoop(best_toks),','        .fallback_triggered = hasRepetitionLoop(best_toks),\n        .reached_limit=finished.items.len==0 and best_toks.len==max_steps,')
s=s.replace('    const r_norm = compressionRatio', '''    try std.testing.expect(compressionRatio(a,"aaaaaaaaaaaaaaaaaaaaaaaa") < 2.4);
    try std.testing.expectEqual(@as(f32,-1),averageScore(-3,2,true));
    const r_norm = compressionRatio''')
open(p,'w').write(s)
