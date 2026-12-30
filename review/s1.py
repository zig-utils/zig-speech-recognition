p='src/decode/stream.zig'
s=open(p).read().replace('    samples_since_decode:','''    current_ids: std.ArrayList(u32) = .empty,
    combined: std.ArrayList(u32) = .empty,
    samples_since_decode:''').replace('self.prompt_tokens.deinit(self.allocator);','''self.prompt_tokens.deinit(self.allocator);
        self.current_ids.deinit(self.allocator);
        self.combined.deinit(self.allocator);''').replace('self.prompt_tokens.clearRetainingCapacity();','''self.prompt_tokens.clearRetainingCapacity();
        self.current_ids.clearRetainingCapacity();''')
s=s.replace('afterUnits(hyp, unitCount(prefix))','alignedSuffix(prefix,hyp)')
i=s.index('        const tokens = try self.model.tokenizer.encode')
j=s.index('        if (self.prompt_tokens.items.len',i)
s=s[:i]+'''        try self.remember(self.current_ids.items);
        self.current_ids.clearRetainingCapacity();
        self.clearHypotheses();
        self.trailing_silence_samples = 0;
    }

    fn capture(self:*StreamSession, ids:[]const u32, rollback:bool, eot:u32) !void {
        self.current_ids.clearRetainingCapacity();
        if (rollback) {
            self.prompt_tokens.clearRetainingCapacity();
            return;
        }
        try self.current_ids.ensureTotalCapacity(self.allocator,ids.len);
        for(ids) |id| if(id < eot) {self.current_ids.appendAssumeCapacity(id);};
    }

    fn prompt(self:*StreamSession) ![]const u32 {
        self.combined.clearRetainingCapacity();
        try self.combined.appendSlice(self.allocator,self.opts.decode.prompt_tokens);
        try self.combined.appendSlice(self.allocator,self.prompt_tokens.items);
        return self.combined.items;
    }

    fn remember(self:*StreamSession, tokens:[]const u32) !void {
        try self.prompt_tokens.appendSlice(self.allocator, tokens);
'''+s[j:]
s=s.replace('        a.free(self.prev_hypothesis);\n        self.prev_hypothesis = &.{};','''    }

    fn clearHypotheses(self:*StreamSession) void {
        const a=self.allocator;
        a.free(self.prev_hypothesis);
        self.prev_hypothesis = &.{};''').replace('self.confirmed_prefix_len = 0;\n        self.trailing_silence_samples = 0;', 'self.confirmed_prefix_len = 0;')
i=s.index('        if (dec_opts.prompt_tokens.len')
j=s.index('        const dur_ms',i)
s=s[:i]+'''        dec_opts.prompt_tokens = try self.prompt();

'''+s[j:]
s=s.replace('        const trimmed = std.mem.trim(u8, res.text','        try self.capture(res.tokens,res.fallback_triggered,self.model.tokenizer.special.eot);\n        const trimmed = std.mem.trim(u8, res.text')
i=s.index('fn appendText')
s=s[:i]+'''// Search close to the expected boundary. Prefer the longest matching
// committed suffix, breaking ties by distance to preserve repeated words.
fn alignedSuffix(prefix:[]const u8, text:[]const u8) []const u8 {
    const count=unitCount(prefix);
    const begin=count -| 32;
    var tail=afterUnits(prefix,begin);
    var words:[32][]const u8=undefined;
    const n=count-begin;
    for(words[0..n]) |*w|{
        const end=nextUnit(tail);
        w.*=std.mem.trim(u8,tail[0..end]," .,!?");
        tail=tail[end..];
    }
    var scores:[33]usize=@splat(0);
    var rest=afterUnits(text,begin -| 32);
    var best=afterUnits(text,count);
    var length:usize=0;
    var distance:usize=std.math.maxInt(usize);
    for(begin -| 32..count+32) |i|{
        if(rest.len==0)break;
        const end=nextUnit(rest);
        const word=std.mem.trim(u8,rest[0..end]," .,!?");
        rest=rest[end..];
        var k=n;
        while(k>0):(k-=1) scores[k]=if(std.mem.eql(u8,words[k-1],word)) scores[k-1]+1 else 0;
        const d=@max(i+1,count)-@min(i+1,count);
        if(scores[n]>length or (length!=0 and scores[n]==length and d<distance)){
            length=scores[n];
            distance=d;
            best=rest;
        }
    }
    return best;
}

'''+s[i:]
s+='''
test "stream aligns insertions, deletions, and repeated words" {
    try std.testing.expectEqualStrings(" today",alignedSuffix("we agree","agree today"));
    try std.testing.expectEqualStrings(" today",alignedSuffix("we agree","we all agree today"));
    try std.testing.expectEqualStrings(" again",alignedSuffix("yes yes","oh yes yes again"));
}
test "stream combines original token IDs with the initial prompt and clears loops" {
    const a=std.testing.allocator;
    const m:wm_mod.WhisperModel=undefined;
    var session=StreamSession.init(a,&m,.{.decode=.{.prompt_tokens=&.{7}}});
    defer session.deinit();
    var out:std.ArrayList(u8)=.empty;
    defer out.deinit(a);
    try session.capture(&.{2,3,99},false,99);
    try session.commitTail(&out);
    try std.testing.expectEqualSlices(u32,&.{7,2,3},try session.prompt());
    try session.capture(&.{4,4,4},true,99);
    try session.commitTail(&out);
    try std.testing.expectEqualSlices(u32,&.{7},try session.prompt());
}
'''
open(p,'w').write(s)
