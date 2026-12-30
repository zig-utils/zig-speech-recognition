from pathlib import Path
p=Path('src/decode/decoder.zig')
s=p.read_text().replace('pub const DecodeOptions = struct {','''pub fn validateSchedule(beam:usize,best:usize,patience:f32,temp:f32,fallback:bool) !void {
    try validateSearch(beam,best,patience,temp);
    if((beam>1 and temp>0) or (patience!=1 and beam==1) or (best>1 and temp==0 and !fallback))return error.InvalidArgument;
}

pub const DecodeOptions = struct {
    seed:u64=0,
    window_offset:u64=0,''').replace('try validateSearch(opts.beam_size, opts.best_of, opts.patience, opts.temperature);','try validateSchedule(opts.beam_size, opts.best_of, opts.patience, opts.temperature,opts.temperature_fallback);')
i=s.index('        for (0..n_samples)');j=s.index('        const cur = attempt',i)
s=s[:i]+'''        if(n_samples==1){
            attempt=try decodeOnce(scratch,allocator,model,cross_kv,prompt,lang_code,lang_prob,audio_duration_ms,temp,streamSeed(opts,ti,0),opts);
        }else{
            attempt=try sampleBatch(scratch,allocator,model,cross_kv,prompt,lang_code,lang_prob,audio_duration_ms,temp,ti,opts);
        }
'''+s[j:]
s=s.replace('seed_salt: usize,','seed_salt: u64,').replace('std.Random.DefaultPrng.init(0x9e37_79b9_7f4a_7c15 ^ @as(u64, seed_salt) * 1337)','std.Random.DefaultPrng.init(seed_salt)')
s=s.replace('    const max_i = simdLocateMax(logits, max_v);','').replace('    if (temp <= 1e-4) {','    if (temp == 0) {\n        const max_i = simdLocateMax(logits, max_v);').replace('var chosen: usize = max_i;','var chosen: usize = logits.len;').replace('    const raw_sum = simdPrunedExpSum(logits, max_v, max_v - 22.0);','    if(chosen==logits.len)chosen=simdLocateMax(logits,max_v);\n    const raw_sum = if(temp==1)sum else simdPrunedExpSum(logits, max_v, max_v - 22.0);')
i=s.index('fn decodeOnce(')
s=s[:i]+'''// One byte covers every (temperature, candidate) pair in a schedule.
// Window positions are absolute input sample offsets.
fn streamSeed(opts:DecodeOptions,attempt:usize,candidate:usize) u64 {
    const index=(opts.window_offset<<8)|@as(u64,attempt*32+candidate);
    return 0x9e37_79b9_7f4a_7c15 ^ opts.seed ^ (index *% 1337);
}

fn sampleBatch(scratch:*Scratch,a:std.mem.Allocator,model:*const WhisperModel,cross:*const CrossKVCache,prompt:[]const u32,lang:[]const u8,lang_prob:f32,audio_ms:u32,temp:f32,ti:usize,opts:DecodeOptions) !DecodedChunk {
    const h=model.hparams;
    const store=&scratch.beam;
    const cap=h.n_text_ctx-prompt.len;
    const cost=@as(usize,8)*h.n_text_layer*h.n_text_state*cap+4*h.n_vocab;
    const width=@min(opts.best_of,4,@max(1,(128*1024*1024)/cost));
    try store.scores.resize(a,width*h.n_vocab);
    try store.rows.resize(a,2*width*h.n_text_state);
    scratch.kv.?.truncate(prompt.len);
    var best:?DecodedChunk=null;
    errdefer if(best)|b|b.deinit(a);
    var base:usize=0;
    while(base<opts.best_of):(base+=width){
        const count=@min(width,opts.best_of-base);
        var random:[4]std.Random.DefaultPrng=undefined;
        var indices:[4]usize=undefined;
        var ended:[4]bool=@splat(false);
        var pages:[4]usize=@splat(@min(cap,opts.max_tokens));
        for(0..count)|i|{
            const b=&store.beams[i];
            if(b.kv)|*c|c.reset();
            b.tokens.clearRetainingCapacity();
            b.probs.clearRetainingCapacity();
            b.hw_state=0;
            b.score=0;
            random[i]=std.Random.DefaultPrng.init(streamSeed(opts,ti,base+i));
            indices[i]=i;
            @memcpy(store.scores.items[i*h.n_vocab..][0..h.n_vocab],scratch.scores[0..h.n_vocab]);
        }
        var active=count;
        while(active!=0){
            try opts.checkCancelled();
            var ids:[4]u32=undefined;
            var kvs:[4]*SelfKVCache=undefined;
            var n:usize=0;
            var start:usize=h.n_vocab;
            var end:usize=0;
            for(0..active)|row|{
                const i=indices[row];
                const b=&store.beams[i];
                const logits=store.scores.items[row*h.n_vocab..][0..h.n_vocab];
                applyRules(model,logits,b.tokens.items,opts,audio_ms,b.hw_state);
                const pick=pickToken(logits,temp,random[i].random());
                b.score+=pick.logprob;
                if(pick.id==model.tokenizer.special.eot){
                    ended[i]=true;
                    continue;
                }
                try b.tokens.append(a,pick.id);
                try b.probs.append(a,@exp(pick.logprob));
                b.hw_state=hotwordStep(opts,b.hw_state,pick.id);
                if(hasRepetitionLoop(b.tokens.items))continue;
                if(b.tokens.items.len==pages[i]){
                    if(pages[i]==cap)continue;
                    const more=opts.on_page orelse continue;
                    if(!more(b.tokens.items,b.probs.items))continue;
                    pages[i]+=@min(cap-pages[i],opts.max_tokens);
                }
                try ensureSuffix(a,&b.kv,&scratch.kv.?,b.tokens.items.len,cap);
                const vr=computeVocabRange(model,b.tokens.items,opts,audio_ms);
                start=@min(start,vr.start);
                end=@max(end,vr.end);
                indices[n]=i;
                ids[n]=pick.id;
                kvs[n]=&b.kv.?;
                n+=1;
            }
            active=n;
            if(n!=0) try engine.decodeBeams(a,&store.ws,model,ids[0..n],cross,&scratch.kv.?,store.scores.items[0..n*h.n_vocab],start,end,opts.n_threads,.{.suffixes=kvs[0..n],.kv_rows=store.rows.items});
        }
        // Compare in candidate order so ties match serial sampling.
        for(0..count)|i|{
            const b=&store.beams[i];
            const text=try model.tokenizer.decode(a,b.tokens.items);
            errdefer a.free(text);
            const tokens=try a.dupe(u32,b.tokens.items);
            errdefer a.free(tokens);
            const loop=hasRepetitionLoop(tokens);
            const cand=DecodedChunk{.tokens=tokens,.token_probs=try a.dupe(f32,b.probs.items),.text=text,.language=lang,.language_prob=lang_prob,.avg_logprob=averageScore(b.score,tokens.len,ended[i]),.reached_limit=!ended[i] and tokens.len==pages[i],.stopped_on_loop=loop,.no_speech_prob=scratch.silence,.compression_ratio=compressionRatio(a,text),.temperature_used=temp,.fallback_triggered=temp>=0.5 or loop};
            if(best==null or prefer(cand,best.?,opts)){
                if(best)|old|old.deinit(a);
                best=cand;
            } else cand.deinit(a);
        }
    }
    return best.?;
}

'''+s[i:]
s+='''
test "sampling seeds separate windows, temperatures and all 32 draws" {
    var seen:std.AutoHashMapUnmanaged(u64,void)=.empty;
    defer seen.deinit(std.testing.allocator);
    for(0..2)|window|for(0..6)|ti|for(0..32)|si|{
        const seed=streamSeed(.{.seed=42,.window_offset=window},ti,si);
        try std.testing.expect(!(try seen.getOrPut(std.testing.allocator,seed)).found_existing);
    };
    try std.testing.expectError(error.InvalidArgument,validateSchedule(2,1,1,0.2,true));
    try std.testing.expectError(error.InvalidArgument,validateSchedule(1,3,1,0,false));
    try validateSchedule(2,3,1,0,true);
}
'''
i=s.index('    for ([_]usize{ 1, 3 }) |width|')
s=s[:i]+'''    {
        var storage:Scratch=.{};
        defer storage.deinit(a);
        const prompt=&[_]u32{sp.sot,sp.no_timestamps};
        const opts=DecodeOptions{.without_timestamps=true,.n_threads=1,.best_of=7,.max_tokens=5,.temperature=1};
        try storage.prefill(a,&m,&cross,prompt,1);
        const batch=try sampleBatch(&storage,a,&m,&cross,prompt,"en",1,100,1,1,opts);
        defer batch.deinit(a);
        var best:?DecodedChunk=null;
        defer if(best)|chunk|chunk.deinit(a);
        for(0..opts.best_of)|i|{
            const cand=try decodeOnce(&storage,a,&m,&cross,prompt,"en",1,100,1,streamSeed(opts,1,i),opts);
            if(best==null or prefer(cand,best.?,opts)){
                if(best)|chunk|chunk.deinit(a);
                best=cand;
            }else cand.deinit(a);
        }
        try std.testing.expectEqualSlices(u32,best.?.tokens,batch.tokens);
        try std.testing.expectApproxEqAbs(best.?.avg_logprob,batch.avg_logprob,0.00001);
    }
'''+s[i:]
p.write_text(s)
p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('    best_of: usize = 1,','    best_of: usize = 1,\n    seed:u64=0,').replace('try decoder.validateSearch(opts.beam_size, opts.best_of, opts.patience, opts.temperature);','try decoder.validateSchedule(opts.beam_size,opts.best_of,opts.patience,opts.temperature,opts.temperature_fallback);').replace('                .best_of = opts.best_of,','                .best_of = opts.best_of,\n                .seed=opts.seed,.window_offset=span.start_sample,')
p.write_text(s)
p=Path('src/main.zig')
s=p.read_text().replace('validateSearch(beam_size, best_of, patience, temperature);','validateSchedule(beam_size, best_of, patience, temperature,true);').replace('        .best_of = best_of,','        .best_of = best_of,\n        .seed=try std.fmt.parseInt(u64,ctx.getOption("seed") orelse "0",10),',1).replace('                        .best_of = options.best_of,','                        .best_of = options.best_of,\n                        .seed=options.seed,').replace('    _ = try cmd.addOption(cli.Option.init("beam-size", "beam-size", "Beam search width (1 = greedy)", .int));','''    _ = try cmd.addOption(cli.Option.init("seed","seed","Reproducible sampling seed (default 0)",.int));
    _ = try cmd.addOption(cli.Option.init("beam-size","beam-size","Zero-temperature beam width (1 = greedy)",.int));''').replace('Number of candidates when temperature > 0 (default 1)','Samples per positive-temperature pass including fallback (default 1)')
p.write_text(s)

