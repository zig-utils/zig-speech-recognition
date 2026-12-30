p='src/decode/decoder.zig';s=open(p).read().replace('    n_threads: usize = 4,','''    n_threads: usize = 4,
    cancelled:?*const std.atomic.Value(bool)=null,
    fn checkCancelled(self:DecodeOptions) !void {
        if(self.cancelled) |flag| if(flag.load(.acquire)) return error.Cancelled;
    }''',1)
for marker in ['    for (schedule, 0..) |temp, ti| {','        for (0..n_samples) |si| {','    for (0..max_steps) |_| {','    while (tokens.items.len < max_steps) {','    for (1..max_steps) |_| {']:
 s=s.replace(marker,marker+'\n        try opts.checkCancelled();')
i=s.index('    pub fn deinit(self: *const DecodedChunk');s=s[:i]+'''    pub const Boundary=struct{tokens:usize,ms:u32};
    /// Only a timestamp closing emitted text authorizes advancing the audio
    /// cursor. An opening timestamp on a capped attempt is not a completion.
    pub fn lastBoundary(self:*const DecodedChunk,sp:@import("../model/tokenizer.zig").SpecialTokens,duration:u32) ?Boundary {
        var last:?Boundary=null;
        var pending=false;
        for(self.tokens,0..) |id,i| {
            if(id<sp.eot) pending=true;
            if(sp.isTimestamp(id) and pending) {
                const ms=@min(duration,sp.timestampMs(id));
                if(ms>0) last=.{.tokens=i+1,.ms=ms};
                pending=false;
            }
        }
        return if(pending and !self.reached_limit) null else last;
    }

'''+s[i:]
open(p,'w').write(s)
p='src/decode/Transcriber.zig';s=open(p).read().replace('    best_of: usize = 1,','    best_of: usize = 1,\n    max_tokens:usize=224,').replace('            .best_of = opts.best_of,','            .best_of = opts.best_of,\n            .max_tokens=opts.max_tokens,.cancelled=opts.cancelled,')
s=s.replace('    for (spans) |span| {','''    for (spans) |region| {
        var cursor=region.start_sample;
        var limit=region.end_sample;
        while(cursor<region.end_sample){
        var span=vad_mod.SpeechSpan{.start_sample=cursor,.end_sample=limit};
        cursor=limit;
        limit=region.end_sample;''')
s=s.replace('        first_decode = false;', '''        var published=decoded.tokens.len;
        if(decoded.lastBoundary(model.tokenizer.special,chunk_dur_ms)) |boundary| {
            const consumed=@as(usize,boundary.ms)*16;
            if(consumed>=400 and consumed+400<=chunk_pcm.len){
                span.end_sample=span.start_sample+consumed;
                cursor=span.end_sample;
                published=boundary.tokens;
            }
        } else if(decoded.reached_limit){
            // Retry a smaller window before publishing any unverified text.
            if(chunk_pcm.len<800) return error.TokenBudgetExceeded;
            cursor=span.start_sample;
            limit=cursor+chunk_pcm.len/2;
            continue;
        }
        const accepted=decoded.tokens[0..published];
        first_decode = false;''')
s=s.replace('for (decoded.tokens) |tid|','for (accepted) |tid|').replace('model, decoded.tokens, span.startMs()', 'model, accepted, span.startMs()').replace('                decoded.tokens,\n                decoded.token_probs,','                accepted,\n                decoded.token_probs[0..published],')
s=s.replace('        // Optional exact Cross-Attention','        if(opts.cancelled) |flag| if(flag.load(.acquire)) return error.Cancelled;\n        // Optional exact Cross-Attention')
s=s.replace('            if (redactor == null) if','            if (redactor == null and !opts.diarize) if')
s=s.replace('    // Do not publish a sensitive prefix','    }\n    if(opts.cancelled) |flag| if(flag.load(.acquire)) return error.Cancelled;\n    // Do not publish a sensitive prefix').replace('        if (opts.segment_cb) |cb| for (segments.items) |*seg| cb.on_segment(cb.ctx, seg);','')
s=s.replace('    // 4. Join full transcript','''    if(redactor!=null or opts.diarize) if(opts.segment_cb) |cb| for(segments.items) |*seg| {
        if(opts.cancelled) |flag| if(flag.load(.acquire)) return error.Cancelled;
        cb.on_segment(cb.ctx,seg);
    };
    // 4. Join full transcript''')
s=s.replace('    return .{\n        .text = try full_text.toOwnedSlice(allocator),','''    const text=try full_text.toOwnedSlice(allocator);
    errdefer allocator.free(text);
    const language=try allocator.dupe(u8,detected_lang);
    errdefer allocator.free(language);
    return .{
        .text = text,''').replace('        .language = try allocator.dupe(u8, detected_lang),','        .language = language,')
s+='''
test "token limits resume only at a closed text boundary" {
    const sp=@import("../model/tokenizer.zig").SpecialTokens.fromVocabSize(51864);
    var ids=[_]u32{sp.timestamp_begin,2,sp.timestamp_begin+50,sp.timestamp_begin+60,3};
    var chunk:decoder.DecodedChunk=undefined;
    chunk.tokens=&ids;
    chunk.reached_limit=true;
    const b=chunk.lastBoundary(sp,30000).?;
    try std.testing.expectEqual(1000,b.ms);
    try std.testing.expectEqual(3,b.tokens);
    chunk.tokens=ids[0..2];
    try std.testing.expect(chunk.lastBoundary(sp,30000)==null);
}
'''
open(p,'w').write(s)
