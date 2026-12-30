from pathlib import Path
p=Path('src/model/MoonshineModel.zig')
s=p.read_text()
s=s.replace('    pub const EncodeWorkspace = struct {','''    const Cancel = ?*const std.atomic.Value(bool);
    fn check(flag:Cancel) !void {
        if(flag)|f|if(f.load(.acquire))return error.Cancelled;
    }
    pub const EncodeWorkspace = struct {''')
i=s.index('    pub fn encodeAudioWithWorkspace(');j=s.index('        const d =',i)
s=s[:j]+'''        return self.encodeInto(allocator,ws,pcm_16k,n_threads,null,null);
    }

    fn encodeInto(self:*const MoonshineModel,allocator:std.mem.Allocator,ws:*EncodeWorkspace,pcm_16k:[]const f32,n_threads:usize,storage:?*std.ArrayList(f32),cancel:Cancel) !struct { data: []f32, t_enc: usize } {
        try check(cancel);
'''+s[j:]
s=s.replace('const x = try allocator.alloc(f32, t_enc * d);\n        errdefer allocator.free(x);','''const x=if(storage)|buf| blk:{
            try buf.resize(allocator,t_enc*d);
            break :blk buf.items;
        } else try allocator.alloc(f32,t_enc*d);
        errdefer if(storage==null) allocator.free(x);''')
s=s.replace('for (self.enc_blocks) |*blk| {','for (self.enc_blocks) |*blk| {\n            try check(cancel);')
s=s.replace('    pub const DecodeWorkspace = struct {','    pub const DecodeWorkspace = struct {\n        cancelled:Cancel=null,')
s=s.replace('// 1. Causal Self-Attention','try check(ws.cancelled);\n            // 1. Causal Self-Attention')
s=s.replace('defer stream.pending.deinit(a);','defer stream.pending.deinit(a);\n        defer stream.scratch.deinit(a);')
s=s.replace('    const WindowDecoder = struct {','''    const WindowScratch=struct {
        encoder:EncodeWorkspace=.{},
        hidden:std.ArrayList(f32)=.empty,
        decoder:?DecodeWorkspace=null,
        cross:?kv.CrossKVCache=null,
        causal:?kv.SelfKVCache=null,
        logits:std.ArrayList(f32)=.empty,
        generated:std.ArrayList(u32)=.empty,

        fn deinit(self:*WindowScratch,a:std.mem.Allocator) void {
            self.encoder.deinit(a);
            self.hidden.deinit(a);
            if(self.decoder)|*d|d.deinit(a);
            if(self.cross)|*c|c.deinit(a);
            if(self.causal)|*c|c.deinit(a);
            self.logits.deinit(a);
            self.generated.deinit(a);
        }
    };

    const WindowDecoder = struct {
        scratch:WindowScratch=.{},''')
s=s.replace('const result = try self.model.decodeWindow(self.a, self.pending.items[0..size], self.bos, self.eos, self.budget, self.threads);','const result = try self.model.decodeInto(self.a, self.pending.items[0..size], self.bos, self.eos, self.budget, self.threads,&self.scratch,self.output.cancelled);')
i=s.index('    pub fn decodeWindow(');j=s.index('        if (pcm_16k.len',i)
s=s[:j]+'''        var scratch:WindowScratch=.{};
        defer scratch.deinit(allocator);
        return self.decodeInto(allocator,pcm_16k,bos_token,eos_token,max_tokens,n_threads,&scratch,null);
    }

'''+s[i:j].replace('pub fn decodeWindow','fn decodeInto').replace('    ) !Window','    scratch:*WindowScratch,cancel:Cancel,\n    ) !Window')+s[j:]
i=s.index('        var enc_ws:',j);j=s.index('        const decoder_mod',i)
s=s[:i]+'''        const enc=try self.encodeInto(allocator,&scratch.encoder,pcm_16k,n_threads,&scratch.hidden,cancel);
        try check(cancel);
        if(scratch.cross==null or scratch.cross.?.max_enc_len<enc.t_enc){
            const next=try kv.CrossKVCache.init(allocator,self.dec_blocks.len,enc.t_enc,self.cfg.d_model);
            if(scratch.cross)|*old|old.deinit(allocator);
            scratch.cross=next;
        }
        self.precomputeCrossKVWithScratch(enc.data,enc.t_enc,&scratch.cross.?,scratch.encoder.q8_scratch,n_threads);
        const cap_steps=@max(@as(usize,8),budget+2);
        if(scratch.causal==null) scratch.causal=try kv.SelfKVCache.init(allocator,self.dec_blocks.len,cap_steps,self.cfg.d_model);
        scratch.causal.?.reset();
        try scratch.logits.resize(allocator,self.cfg.vocab_size);
        const logits=scratch.logits.items;
        const generated=&scratch.generated;
        generated.clearRetainingCapacity();
        if(scratch.decoder==null) scratch.decoder=try DecodeWorkspace.init(allocator,self.cfg.d_model,self.cfg.ff_dim);
        scratch.decoder.?.cancelled=cancel;
'''+s[j:]
s=s.replace('try self.decodeStepWithWorkspace(&ws, cur_tok, &cross_kv, &self_kv, logits, n_threads);','try check(cancel);\n            try self.decodeStepWithWorkspace(&scratch.decoder.?, cur_tok, &scratch.cross.?, &scratch.causal.?, logits, n_threads);')
s=s.replace('return .{ .text = try self.tokenizer.decode(allocator, generated.items), .stop = stop };','try check(cancel);\n        return .{ .text = try self.tokenizer.decode(allocator, generated.items), .stop = stop };')
p.write_text(s)

