p='src/train/Trainer.zig'
s=open(p).read().replace('    spec_augment: bool = true,','''    spec_augment: bool = true,
    encoder_cache_bytes:usize=128*1024*1024,''').replace('    n_mel_frames: usize,','''    n_mel_frames: usize,
    active_frames:?usize=null,''').replace('    supervised_tokens: usize,','    supervised_tokens: usize,\n    encoder_cache_hits:usize,')
s=s.replace('    // 2 frequency masks', '''    maskActive(mel,n_mels,n_frames,n_frames,rng);
}

fn maskActive(mel:[]f32,n_mels:usize,stride:usize,n_frames:usize,rng:std.Random) void{
    if(n_frames==0 or n_mels==0)return;
    // 2 frequency masks''').replace('const f = rng.uintLessThan(usize, @min(12, n_mels));','const f = 1+rng.uintLessThan(usize, @min(12, n_mels));').replace('m * n_frames .. (m + 1) * n_frames','m * stride .. m*stride+n_frames').replace('const t = rng.uintLessThan','const t = 1+rng.uintLessThan').replace('m * n_frames + t0 .. m * n_frames + @min','m * stride + t0 .. m * stride + @min')
s=s.replace('        if (samp.source == null and','        if(samp.active_frames)|active| if(active==0 or active>samp.n_mel_frames)return error.InvalidAudioLength;\n        if (samp.source == null and')
s=s.replace('    for (0..opts.epochs) |epoch| {','''    var remaining=if(!opts.spec_augment and opts.epochs>1)opts.encoder_cache_bytes else 0;
    const cache=try allocator.alloc(?engine.EncodeResult,if(remaining==0)0 else samples.len);
    @memset(cache,null);
    defer {
        for(cache)|entry|if(entry)|value|value.deinit(allocator);
        allocator.free(cache);
    }
    var hits:usize=0;
    for (0..opts.epochs) |epoch| {''').replace('        for (samples) |samp| {\n            const in_toks','        for (samples,0..) |samp,index| {\n            const in_toks')
s=s.replace('            // Optional SpecAugment on reusable mel buffer','''            const cached=if(cache.len==0)null else cache[index];
            const enc=if(cached)|entry|blk:{
                hits+=1;
                break :blk entry;
            }else fresh:{
            var active=samp.active_frames orelse samp.n_mel_frames;''').replace('                const mel = try model.logMel', '                active=(mono.samples.len+mel_mod.HOP_LENGTH-1)/mel_mod.HOP_LENGTH;\n                const mel = try model.logMel').replace('applySpecAugment(mel_copy, h.n_mels, samp.n_mel_frames, prng.random());','maskActive(mel_copy,h.n_mels,samp.n_mel_frames,active,prng.random());')
s=s.replace('            const enc = try engine.encodeMelWithWorkspace','            const value = try engine.encodeMelWithWorkspace').replace('            defer enc.deinit(allocator);','''            const cost=value.hidden.len*@sizeOf(f32);
            if(cache.len>0 and cost<=remaining){
                cache[index]=value;
                remaining-=cost;
            }
            break :fresh value;
            };
            defer if(cache.len==0 or cache[index]==null)enc.deinit(allocator);''').replace('        .samples_seen = global_step,','        .samples_seen = global_step,\n        .encoder_cache_hits=hits,')
s=s.replace('    // The first step uses', '''    opts.epochs=2;
    const cached=try trainLora(a,&model,&samples,opts);
    try std.testing.expectEqual(1,cached.encoder_cache_hits);
    opts.encoder_cache_bytes=0;
    const uncached=try trainLora(a,&model,&samples,opts);
    try std.testing.expectEqual(cached.token_loss,uncached.token_loss);
    opts.encoder_cache_bytes=4096;
    opts.spec_augment=true;
    try std.testing.expectEqual(0,(try trainLora(a,&model,&samples,opts)).encoder_cache_hits);
    opts.epochs=1;
    opts.spec_augment=false;
    // The first step uses''')
s+='''
test "SpecAugment masks only active frames of padded input" {
    var mel:[80*3000]f32=@splat(1);
    var rng=std.Random.DefaultPrng.init(2);
    maskActive(&mel,80,3000,200,rng.random());
    for(0..80)|m|{
        try std.testing.expect(std.mem.indexOfScalar(f32,mel[m*3000..][0..200],0)!=null);
        try std.testing.expect(std.mem.allEqual(f32,mel[m*3000+200..][0..2800],1));
    }
}
'''
open(p,'w').write(s)
p='src/main.zig'
s=open(p).read().replace('        .epochs = epochs,','        .epochs = epochs,\n        .spec_augment=!ctx.hasOption("no-spec-augment"),').replace('    _ = try train_cmd.addOption(cli.Option.init("epochs",','    _ = try train_cmd.addOption(cli.Option.init("no-spec-augment","no-spec-augment","Disable random masks and cache frozen encoder outputs (128 MiB)",.bool));\n    _ = try train_cmd.addOption(cli.Option.init("epochs",')
open(p,'w').write(s)
