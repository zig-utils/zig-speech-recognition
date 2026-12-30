p='src/decode/decoder.zig';s=open(p).read().replace('        kv: SelfKVCache,','        kv: ?SelfKVCache = null,')
i=s.index('    var beams =');j=s.index('    var finished:',i)
s=s[:i]+'''    var beams: [8]Beam = @splat(.{});
    defer for (&beams) |*bm| {
        if (bm.kv) |*kv| kv.deinit(allocator);
        bm.tokens.deinit(allocator);
        bm.probs.deinit(allocator);
    };

'''+s[j:]
i=s.index('    // Pre-allocate scratch KV');j=s.index('    var scratch_toks',i)
s=s[:i]+'''    // Allocate a suffix only for a live beam, and scratch only on a fork.
    const capacity = @min(h.n_text_ctx,prompt.len +| opts.max_tokens);
    var scratch_kvs: [8]?SelfKVCache = @splat(null);
    defer for (&scratch_kvs) |*slot| {
        if (slot.*) |*kv| kv.deinit(allocator);
    };

'''+s[j:]
s=s.replace('    beams[0].kv.copyPrefixFrom(&scratch.kv.?);','').replace('            if (active_beams > 0) beams[active_beams].kv.copyPrefixFrom(&beams[0].kv);','')
s=s.replace('            if (beams[bi].kv.len + 1', '''            if (beams[bi].kv == null) {
                beams[bi].kv = try SelfKVCache.init(allocator,h.n_text_layer,capacity,h.n_text_state);
                beams[bi].kv.?.copyPrefixFrom(&scratch.kv.?);
            }
            if (beams[bi].kv.?.len + 1''').replace('&beams[bi].kv, logits','&beams[bi].kv.?, logits').replace('std.mem.swap(SelfKVCache,','std.mem.swap(?SelfKVCache,').replace('                scratch_kvs[i].copyPrefixFrom(&p.kv);','''                if (scratch_kvs[i] == null) scratch_kvs[i] = try SelfKVCache.init(allocator,h.n_text_layer,capacity,h.n_text_state);
                scratch_kvs[i].?.copyPrefixFrom(&p.kv.?);''')
for source in ['beams[bi]','p']:
 i=s.index('.tokens = try allocator.dupe(u32, '+source+'.tokens.items),');j=s.rindex('try finished.append',0,i);k=s.index('.score =',i)
 s=s[:j]+f'''try finished.ensureUnusedCapacity(allocator,1);
                const toks = try allocator.dupe(u32,{source}.tokens.items);
                errdefer allocator.free(toks);
                const ps = try allocator.dupe(f32,{source}.probs.items);
                finished.appendAssumeCapacity(.{{
                    .tokens = toks,
                    .probs = ps,
                    '''+s[k:]
s=s.replace('    return .{\n        .tokens = try allocator.dupe(u32, best_toks),','    const owned = try allocator.dupe(u32,best_toks);\n    errdefer allocator.free(owned);\n    return .{\n        .tokens = owned,')
s+='''
test "beam allocations are released once at every failure point" {
    const a = std.testing.allocator;
    var m = try wm_mod.initSynthetic(a, .{ .n_vocab = 64, .n_audio_ctx = 8, .n_audio_state = 16, .n_audio_head = 2, .n_audio_layer = 1, .n_text_ctx = 16, .n_text_state = 16, .n_text_head = 2, .n_text_layer = 1, .n_mels = 80 });
    defer m.deinit(a);
    var cross = try CrossKVCache.init(a, 1, 8, 16);
    defer cross.deinit(a);
    @memset(cross.k,0);
    @memset(cross.v,0);
    cross.enc_len = 8;
    const Case = struct {
        fn run(alloc: std.mem.Allocator, model: *const WhisperModel, kv: *const CrossKVCache) !void {
            const result = try decodeChunk(alloc,model,kv,100,.{.n_threads=1,.beam_size=3,.max_tokens=4,.temperature_fallback=false,.without_timestamps=true});
            result.deinit(alloc);
        }
    };
    try std.testing.checkAllAllocationFailures(a,Case.run,.{&m,&cross});
}
'''
open(p,'w').write(s)
