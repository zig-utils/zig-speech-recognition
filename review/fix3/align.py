from pathlib import Path

p=Path('src/decode/Transcriber.zig')
s=p.read_text()
s=s.replace('    dec_scratch: decoder.Scratch = .{},','    dec_scratch: decoder.Scratch = .{},\n    alignment: AlignmentScratch=.{},').replace('        self.dec_scratch.deinit(a);','        self.dec_scratch.deinit(a);\n        self.alignment.deinit(a);')
s=s.replace('chunk_words = try computeChunkWordTimings(', 'chunk_words = try self.alignment.compute(')
i=s.index('pub fn computeChunkWordTimings(');j=s.index('    const sp =',i)
sig=s[i:j]
k=s.index('\n}',j)+2
s=s[:i]+sig+'''    var scratch=AlignmentScratch{};
    defer scratch.deinit(allocator);
    return scratch.compute(allocator,model,cross_kv,tokens,token_probs,ranges,start_ms,end_ms,language,task,n_threads);
}

pub const AlignmentScratch=struct{
    kv:?kv_mod.SelfKVCache=null,
    ws:engine.DecodeWorkspace=.{},
    scores:std.ArrayList(f32)=.empty,
    pub fn deinit(self:*AlignmentScratch,a:std.mem.Allocator) void{
        if(self.kv) |*kv| kv.deinit(a);
        self.ws.deinit(a);
        self.scores.deinit(a);
        self.*=.{};
    }

'''+sig.replace('computeChunkWordTimings(','compute(self:*AlignmentScratch,')+s[j:k]+'\n};'+s[k:]
i=s.index('        var align_kv =');j=s.index('        var align_out',i)
s=s[:i]+'''        if(self.kv) |*kv| if(kv.max_ctx<seq.len or kv.n_layers!=h.n_text_layer or kv.d_model!=h.n_text_state) {
            kv.deinit(allocator);
            self.kv=null;
        };
        if(self.kv==null) self.kv=try kv_mod.SelfKVCache.init(allocator,h.n_text_layer,@min(h.n_text_ctx,try std.math.ceilPowerOfTwo(usize,seq.len)),h.n_text_state);
        self.kv.?.len=0;
        const rows=n_toks+1;
        try self.scores.resize(allocator,n_align_heads*rows*cross_kv.enc_len);
        const probs_buf=self.scores.items;
'''+s[j:]
s=s.replace('.n_tokens = seq.len,','.n_tokens = rows,\n            .first_row=prefix.len-1,').replace('try engine.decodeTokens(allocator, model, seq, cross_kv, &align_kv,','try engine.decodeTokensWithWorkspace(allocator,&self.ws, model, seq, cross_kv, &self.kv.?,').replace('enc_frames, seq.len, prefix.len - 1, cross_kv.enc_len','enc_frames, rows, 0, cross_kv.enc_len')
p.write_text(s)
p=Path('src/decode/stream.zig')
s=p.read_text().replace('    dec_scratch: decoder.Scratch = .{},','    dec_scratch: decoder.Scratch = .{},\n    alignment: @import("Transcriber.zig").AlignmentScratch=.{},').replace('        self.dec_scratch.deinit(self.allocator);','        self.dec_scratch.deinit(self.allocator);\n        self.alignment.deinit(self.allocator);').replace('@import("Transcriber.zig").computeChunkWordTimings(', 'self.alignment.compute(')
p.write_text(s)
p=Path('src/model/Engine.zig')
s=p.read_text().replace('    n_tokens: usize,','    n_tokens: usize,\n    first_row:usize=0,',1).replace('align_head_cursor * q_len * ao.enc_len','align_head_cursor * ao.n_tokens * ao.enc_len').replace('n_cap) * q_len * ao.enc_len','n_cap) * ao.n_tokens * ao.enc_len').replace('.head_mask = mask, .probs_out = ao.probs[start_idx..end_idx]', '.head_mask = mask,.first_row=ao.first_row,.row_count=ao.n_tokens, .probs_out = ao.probs[start_idx..end_idx]').replace('const cap = @max(q_len, 16);','const cap = try std.math.ceilPowerOfTwo(usize,@max(q_len,16));')
p.write_text(s)
p=Path('src/tensor/ops.zig')
s=p.read_text().replace('    probs_out: ?[]f32 = null,','    probs_out: ?[]f32 = null,\n    first_row:usize=0,\n    row_count:?usize=null,').replace('''                if (capture_this) {
                    const probs_base = (captured_idx * c.q_len + qi) * c.k_len;''','''                if (capture_this and qi>=c.align_capture.?.first_row and qi-c.align_capture.?.first_row<(c.align_capture.?.row_count orelse c.q_len)) {
                    const probs_base = (captured_idx * (c.align_capture.?.row_count orelse c.q_len) + (qi-c.align_capture.?.first_row)) * c.k_len;''')
p.write_text(s)

