from pathlib import Path

p=Path('src/decode/decoder.zig')
s=p.read_text()
i=s.index('    const Beam = struct');j=s.index('    const FinishedBeam',i)
beam=s[i:j]
s=s[:i]+s[j:]
i=s.index('    var beams: [8]');j=s.index('    var finished:',i)
s=s[:i]+'''    const storage=&scratch.beam;
    const beams=&storage.beams;
    for(beams) |*bm| {
        if(bm.kv) |*kv| kv.len=0;
        bm.tokens.clearRetainingCapacity();
        bm.probs.clearRetainingCapacity();
    }

'''+s[j:]
i=s.index('    const scores = try allocator.alloc(f32, B');j=s.index('    @memcpy(logits, scratch.scores',i)
s=s[:i]+'''    try storage.scores.resize(allocator,B*h.n_vocab);
    try storage.rows.resize(allocator,2*B*h.n_text_state);
    const scores=storage.scores.items;
    const kv_rows=storage.rows.items;
    const logits=scores[0..h.n_vocab];
    const capacity=@min(h.n_text_ctx-prompt.len,opts.max_tokens);
    const scratch_kvs=&storage.kvs;
    const scratch_toks=&storage.tokens;
    const scratch_probs=&storage.probs;

'''+s[j:]
s=s.replace('decodeBeams(allocator, &ws,','decodeBeams(allocator, &storage.ws,')
s=s.replace('pub const Scratch = struct {','''const BeamStorage=struct{
'''+beam+'''
    beams:[8]Beam=@splat(.{}),
    kvs:[8]?SelfKVCache=@splat(null),
    tokens:[8]std.ArrayList(u32)=@splat(.empty),
    probs:[8]std.ArrayList(f32)=@splat(.empty),
    scores:std.ArrayList(f32)=.empty,
    rows:std.ArrayList(f32)=.empty,
    ws:engine.DecodeWorkspace=.{},
    fn deinit(self:*BeamStorage,a:std.mem.Allocator) void{
        for(&self.beams,0..) |*bm,i| {
            if(bm.kv) |*kv| kv.deinit(a);
            if(self.kvs[i]) |*kv| kv.deinit(a);
            bm.tokens.deinit(a);
            bm.probs.deinit(a);
            self.tokens[i].deinit(a);
            self.probs[i].deinit(a);
        }
        self.scores.deinit(a);
        self.rows.deinit(a);
        self.ws.deinit(a);
    }
};

pub const Scratch = struct {
    beam:BeamStorage=.{},
    draft_kv:?SelfKVCache=null,
    draft_ws:engine.DecodeWorkspace=.{},
    draft_scores:std.ArrayList(f32)=.empty,
    verification:std.ArrayList(f32)=.empty,
''')
s=s.replace('        a.free(self.scores);','''        a.free(self.scores);
        self.beam.deinit(a);
        if(self.draft_kv) |*kv| kv.deinit(a);
        self.draft_ws.deinit(a);
        self.draft_scores.deinit(a);
        self.verification.deinit(a);''',1)
i=s.index('    var d_kv = try SelfKVCache.init');j=s.index('    @memcpy(t_logits',i)
s=s[:i]+'''    if(scratch.draft_kv) |*kv| {
        if(kv.n_layers!=dh.n_text_layer or kv.max_ctx!=dh.n_text_ctx or kv.d_model!=dh.n_text_state) {
            kv.deinit(allocator);
            scratch.draft_kv=null;
        }
    }
    if(scratch.draft_kv==null) scratch.draft_kv=try SelfKVCache.init(allocator,dh.n_text_layer,dh.n_text_ctx,dh.n_text_state);
    const d_kv=&scratch.draft_kv.?;
    d_kv.len=0;
    try scratch.verification.resize(allocator,(K+1)*th.n_vocab);
    try scratch.draft_scores.resize(allocator,dh.n_vocab);
    const t_logits=scratch.verification.items;
    const d_logits=scratch.draft_scores.items;
'''+s[j:]
s=s.replace('&d_ws, draft','&scratch.draft_ws, draft').replace('draft_cross, &d_kv,','draft_cross, d_kv,')
s=s.replace('    var draft_hist: std.ArrayList(u32) = .empty;\n    defer draft_hist.deinit(allocator);','    try tokens.ensureTotalCapacity(allocator,max_steps);')
s=s.replace('        draft_hist.clearRetainingCapacity();\n        try draft_hist.appendSlice(allocator, tokens.items);','        const accepted_len=tokens.items.len;')
s=s.replace('draft_hist.items','tokens.items').replace('try draft_hist.append(allocator, dp.id);','tokens.appendAssumeCapacity(dp.id);').replace('        const batch_len = 1 + n_drafted;','        tokens.items.len=accepted_len;\n        const batch_len = 1 + n_drafted;')
p.write_text(s)

