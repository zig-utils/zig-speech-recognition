p='src/decode/hotwords.zig'
s=open(p).read().replace('        if (self.boost == 0) return;\n        const initial = self.nodes[0].next;','').replace('        const continuations: Set = if (at == 0)', '''        self.applyState(at,logits);
    }

    pub fn step(self:*const HotwordTrie,state:usize,id:u32)usize {
        return advance(self.nodes,state,id);
    }

    pub fn applyState(self:*const HotwordTrie,at:usize,logits:[]f32)void{
        if(self.boost==0)return;
        const initial=self.nodes[0].next;
        const continuations: Set = if (at == 0)''')
s+='''
test "hotword branches share a prefix but retain independent rollback states" {
    const a=std.testing.allocator;
    var tok=try tok_mod.Tokenizer.initSynthetic(a,256);
    defer tok.deinit(a);
    var trie=try HotwordTrie.init(a,&tok,&.{"Zig","Zebra","igloo"},3);
    defer trie.deinit(a);
    const parent=trie.step(0,'Z');
    for("ieX")|branch|{
        const child=trie.step(parent,branch);
        var replay:[256]f32=@splat(0);
        var incremental:[256]f32=@splat(0);
        trie.applyBias(&.{'Z',branch},&replay);
        trie.applyState(child,&incremental);
        try std.testing.expectEqualSlices(f32,&replay,&incremental);
    }
}
'''
open(p,'w').write(s)
p='src/decode/decoder.zig'
s=open(p).read()
i=s.index('pub fn applyLogitRules(')
j=s.index('    const sp =',i)
s=s[:j]+'''    applyRules(model,logits,generated,opts,max_audio_ms,null);
}

fn hotwordStep(opts:DecodeOptions,at:usize,id:u32)usize{
    return if(opts.hotwords)|hw|hw.step(at,id) else 0;
}

'''+s[i:j].replace('pub fn applyLogitRules','fn applyRules').replace('    max_audio_ms: u32,','    max_audio_ms: u32,\n    state:?usize,')+s[j:]
s=s.replace('        hw.applyBias(generated, logits);','        if(state)|at|hw.applyState(at,logits) else hw.applyBias(generated, logits);')
s=s.replace('    for (0..max_steps) |_| {','    var hw_state:usize=0;\n    for (0..max_steps) |_| {',1).replace('applyLogitRules(model, logits, tokens.items, opts, audio_duration_ms);','applyRules(model,logits,tokens.items,opts,audio_duration_ms,hw_state);').replace('        try tokens.append(allocator, picked.id);','        try tokens.append(allocator, picked.id);\n        hw_state=hotwordStep(opts,hw_state,picked.id);')
s=s.replace('    try tokens.append(allocator, next_tok.id);','    try tokens.append(allocator, next_tok.id);\n    var hw_state=hotwordStep(opts,0,next_tok.id);').replace('        var cur_d_tok = last_accepted;', '        var draft_state=hw_state;\n        var cur_d_tok = last_accepted;').replace('applyLogitRules(draft, d_logits, draft_hist.items, opts, audio_duration_ms);','applyRules(draft,d_logits,draft_hist.items,opts,audio_duration_ms,draft_state);').replace('            cur_d_tok = dp.id;','            draft_state=hotwordStep(opts,draft_state,dp.id);\n            cur_d_tok = dp.id;').replace('applyLogitRules(target, row, tokens.items, opts, audio_duration_ms);','applyRules(target,row,tokens.items,opts,audio_duration_ms,hw_state);').replace('            try tokens.append(allocator, tp.id);','            try tokens.append(allocator, tp.id);\n            hw_state=hotwordStep(opts,hw_state,tp.id);')
s=s.replace('    const Beam = struct {','    const Beam = struct {\n        hw_state:usize=0,').replace('            try beams[active_beams].tokens.append(allocator, top_ids[i]);','            beams[active_beams].hw_state=hotwordStep(opts,0,top_ids[i]);\n            try beams[active_beams].tokens.append(allocator, top_ids[i]);').replace('applyLogitRules(model, row_logits, beams[bi].tokens.items, opts, audio_duration_ms);','applyRules(model,row_logits,beams[bi].tokens.items,opts,audio_duration_ms,beams[bi].hw_state);').replace('        var sel_cands:', '        var states:[8]usize=undefined;\n        var sel_cands:').replace('            sel_cands[next_b] = cand;','            states[next_b]=hotwordStep(opts,p.hw_state,cand.tok);\n            sel_cands[next_b] = cand;').replace('            beams[i].score = cand.total_score;','            beams[i].hw_state=states[i];\n            beams[i].score = cand.total_score;')
open(p,'w').write(s)
