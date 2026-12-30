p='src/model/Engine.zig';s=open(p).read();i=s.index('pub fn decodeTokensRangeWithWorkspace(');j=s.index('    const h = model.hparams;',i)
sig=s[i:j];s=s[:j]+'''    return decodeRows(allocator,ws,model,tokens,cross_kv,self_kv,logits_out,compute_all_logits,vocab_start,vocab_end,align_out,n_threads,null);
}

/// Each row belongs to an independent hypothesis. The prompt cache is
/// immutable up to its length. Its spare space stages one suffix at a time.
pub const BeamRows=struct {
    suffixes:[]const *SelfKVCache,
    kv_rows:[]f32,
};
pub fn decodeBeams(a:std.mem.Allocator,ws:*DecodeWorkspace,model:*const WhisperModel,ids:[]const u32,cross:*const CrossKVCache,prompt:*SelfKVCache,scores:[]f32,start:usize,end:usize,threads:usize,rows:BeamRows) !void {
    return decodeRows(a,ws,model,ids,cross,prompt,scores,true,start,end,null,threads,rows);
}

'''+sig.replace('pub fn decodeTokensRangeWithWorkspace','fn decodeRows').replace('    n_threads: usize,','    n_threads: usize,\n    batch:?BeamRows,')+s[j:]
s=s.replace('    if (q_len == 0 or pos_offset + q_len > h.n_text_ctx) return error.ContextExceeded;', '''    if (q_len==0) return error.ContextExceeded;
    if(batch) |b| {
        if(b.suffixes.len!=q_len or b.kv_rows.len<2*q_len*d_model) return error.InvalidBeamBatch;
        for(b.suffixes) |suffix| if(suffix.len>=suffix.max_ctx or pos_offset+suffix.len>=self_kv.max_ctx or pos_offset+suffix.len>=h.n_text_ctx) return error.ContextExceeded;
    } else if(pos_offset+q_len>h.n_text_ctx) return error.ContextExceeded;''')
s=s.replace('        const pos = pos_offset + ti;','        const pos = pos_offset + if(batch) |b| b.suffixes[ti].len else ti;')
s=s.replace('.y = self_kv.slotKRange(li, pos_offset, q_len)', '.y = if(batch) |b| b.kv_rows[0..x.len] else self_kv.slotKRange(li, pos_offset, q_len)').replace('.y = self_kv.slotVRange(li, pos_offset, q_len)', '.y = if(batch) |b| b.kv_rows[x.len..][0..x.len] else self_kv.slotVRange(li, pos_offset, q_len)')
i=s.index('        ops.flashAttentionMT(',s.index('fn decodeRows('));s=s[:i]+'''        if(batch) |b| {
            for(b.suffixes,0..) |suffix,row| {
                const offset=row*d_model;
                @memcpy(suffix.slotK(li,suffix.len),b.kv_rows[offset..][0..d_model]);
                @memcpy(suffix.slotV(li,suffix.len),b.kv_rows[x.len+offset..][0..d_model]);
                const count=suffix.len+1;
                @memcpy(self_kv.slotKRange(li,pos_offset,count),suffix.layerKPrefix(li,count));
                @memcpy(self_kv.slotVRange(li,pos_offset,count),suffix.layerVPrefix(li,count));
                const active=pos_offset+count;
                ops.flashAttentionMT(q[offset..][0..d_model],self_kv.layerKPrefix(li,active),self_kv.layerVPrefix(li,active),attn_out[offset..][0..d_model],1,active,n_heads,head_dim,true,active-1,null,n_threads);
            }
        } else '''+s[i:]
s=s.replace('    self_kv.len = new_kv_len;', '    if(batch) |b| { for(b.suffixes) |kv| kv.len+=1; } else self_kv.len=new_kv_len;')
i=s.index('\n}',s.index('    for (logits_batch, logits_step)'));s=s[:i]+'''
    var ws:DecodeWorkspace=.{};
    defer ws.deinit(a);
    var caches:[8]SelfKVCache=undefined;
    var ptrs:[8]*SelfKVCache=undefined;
    var init_count:usize=0;
    defer for(caches[0..init_count]) |*cache| cache.deinit(a);
    for(&caches,0..) |*cache,i| {
        cache.*=try SelfKVCache.init(a,1,4,16);
        init_count+=1;
        ptrs[i]=cache;
    }
    var buf:[2*8*16]f32=undefined;
    var scores:[8*64]f32=undefined;
    const ids=[_]u32{2,3,4,5,6,7,8,9};
    for([_]usize{2,4,8}) |width| {
        try decodeBeams(a,&ws,&model,ids[0..width],&cross_kv,&kv_batch,&scores,0,64,1,.{.suffixes=ptrs[0..width],.kv_rows=&buf});
        for(ids[0..width],0..) |id,i| {
            kv_step.copyPrefixFrom(&kv_batch);
            for(0..caches[i].len) |_| try decodeTokens(a,&model,&.{id},&cross_kv,&kv_step,logits_step,false,null,1);
            for(scores[i*64..][0..64],logits_step) |actual,expected| try std.testing.expectApproxEqAbs(expected,actual,1e-4);
        }
    }
'''+s[i:];open(p,'w').write(s)
p='src/decode/decoder.zig';s=open(p).read()
i=s.index('fn decodeBeamSearch(');i=s.rindex('///',0,i);s=s[:i]+'''fn ensureSuffix(a:std.mem.Allocator,slot:*?SelfKVCache,prompt:*const SelfKVCache,needed:usize,limit:usize) !void {
    if(slot.*) |cache| if(cache.max_ctx>=needed) return;
    const previous=if(slot.*) |kv| kv.max_ctx else 0;
    const size=@min(limit,@max(needed,previous*2,8));
    var next=try SelfKVCache.init(a,prompt.n_layers,size,prompt.d_model);
    if(slot.*) |*old| {
        next.copyPrefixFrom(old);
        old.deinit(a);
    }
    slot.*=next;
}

'''+s[i:]
i=s.index('    const logits = try allocator.alloc(f32, h.n_vocab);',s.index('fn decodeBeamSearch('));j=s.index('    var ws:',i)
s=s[:i]+'''    const scores=try allocator.alloc(f32,B*h.n_vocab);
    defer allocator.free(scores);
    const kv_rows=try allocator.alloc(f32,2*B*h.n_text_state);
    defer allocator.free(kv_rows);
    const logits=scores[0..h.n_vocab];
'''+s[j:]
s=s.replace('const capacity = @min(h.n_text_ctx, prompt.len +| opts.max_tokens);','const capacity = @min(h.n_text_ctx-prompt.len,opts.max_tokens);')
i=s.index('        for (0..active_beams) |bi| {');j=s.index('            const next_len_f:',i)
s=s[:i]+'''        var indices:[8]usize=undefined;
        var ids:[8]u32=undefined;
        var suffixes:[8]*SelfKVCache=undefined;
        var count:usize=0;
        var start:usize=h.n_vocab;
        var end:usize=0;
        for(beams[0..active_beams],0..) |*beam,bi| {
            const tokens=beam.tokens.items;
            if(hasRepetitionLoop(tokens)) continue;
            try ensureSuffix(allocator,&beam.kv,&scratch.kv.?,tokens.len,capacity);
            indices[count]=bi;
            ids[count]=tokens[tokens.len-1];
            suffixes[count]=&beam.kv.?;
            const range=computeVocabRange(model,tokens,opts,audio_duration_ms);
            start=@min(start,range.start);
            end=@max(end,range.end);
            count+=1;
        }
        if(count==0) break;
        try engine.decodeBeams(allocator,&ws,model,ids[0..count],cross_kv,&scratch.kv.?,scores,start,end,opts.n_threads,.{.suffixes=suffixes[0..count],.kv_rows=kv_rows});
        for(indices[0..count],0..) |bi,row| {
            const row_logits=scores[row*h.n_vocab..][0..h.n_vocab];
            applyLogitRules(model,row_logits,beams[bi].tokens.items,opts,audio_duration_ms);
            const kk=topKLogProbs(row_logits,B,&top_ids,&top_lps);
'''+s[j:]
s=s.replace('if (scratch_kvs[i] == null) scratch_kvs[i] = try SelfKVCache.init(allocator, h.n_text_layer, capacity, h.n_text_state);','try ensureSuffix(allocator,&scratch_kvs[i],&scratch.kv.?,p.kv.?.len,capacity);')
open(p,'w').write(s)
