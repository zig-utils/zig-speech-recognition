p='src/model/MoonshineModel.zig';s=open(p).read();i=s.index('fn loadFromSafetensorsInternal');j=s.index('test "MoonshineModel',i);s=s[:i]+open('review/ms/reader').read()+'\n'+s[j:]
s=s.replace('RMSNorm + SwiGLU','LayerNorm + GELU/SwiGLU').replace('    rope_theta: f64 = 10_000.0,','    rope_theta: f64 = 10_000.0,\n    bos:u32=1,eos:u32=2,max_positions:usize=194,')
s=s.replace('    gate_w: WeightMatrix = .{},\n    up_w: WeightMatrix = .{},\n    down_w: WeightMatrix = .{},','    fc1_w: WeightMatrix = .{},fc2_w: WeightMatrix = .{},fc1_b:[]f32=&.{},fc2_b:[]f32=&.{},').replace('        self.gate_w.deinit(a);\n        self.up_w.deinit(a);\n        self.down_w.deinit(a);','        self.fc1_w.deinit(a); self.fc2_w.deinit(a); a.free(self.fc1_b); a.free(self.fc2_b);')
s=s.replace('    conv1_w:','    group_w:[]f32=&.{},group_b:[]f32=&.{},conv2_b:[]f32=&.{},conv3_b:[]f32=&.{},\n    conv1_w:').replace('        self.conv1_w.deinit(a);','        a.free(self.group_w);a.free(self.group_b);a.free(self.conv2_b);a.free(self.conv3_b);\n        self.conv1_w.deinit(a);')
s=s.replace('        up: []f32 = &.{},\n','').replace('            next.up = try allocator.alloc(f32, need_ff);\n','').replace('            if (self.up.len > 0) allocator.free(self.up);\n','').replace('        const up = ws.up[0 .. t_enc * self.cfg.ff_dim];','')
s=s.replace('        // Stage 2:', '''        // GroupNorm with one group spans all channels and time positions.
        var sum:f64=0;
        for(c1) |v1| sum+=v1;
        const count:f64=@floatFromInt(c1.len);
        const mean=sum/count;
        var sq:f64=0;
        for(c1) |v1| sq+=(v1-mean)*(v1-mean);
        const inv=1.0/@sqrt(sq/count+1e-5);
        for(0..t1) |t| for(c1[t*d..][0..d],self.group_w,self.group_b) |*v1,g,b| {
            v1.*=@floatCast((v1.*-mean)*inv*g+b);
        };

        // Stage 2:''').replace('&self.conv2_w, null','&self.conv2_w, self.conv2_b').replace('&self.conv3_w, null','&self.conv3_w, self.conv3_b')
import re
s=re.sub(r'ops.rmsNorm(MT)?\(([^,]+), ([^,]+),',r'ops.layerNorm\1(\2, \3, &.{},',s)
i=s.index('            const gu =');j=s.index('            ops.addInplace',i)
s=s[:i]+'''            gemm.linearForwardEx(t_enc,&blk.fc1_w,norm,blk.fc1_b,gate,0,blk.fc1_w.rows,ws.q8_scratch,n_threads);
            ops.geluInplaceMT(gate,n_threads);
            gemm.linearForwardEx(t_enc,&blk.fc2_w,gate,blk.fc2_b,proj,0,blk.fc2_w.rows,ws.q8_scratch,n_threads);
'''+s[j:]
i=s.index('            const gu =');j=s.index('            ops.addInplace',i)
s=s[:i]+'''            gemm.linearForwardEx(1,&blk.fc1_w,ws.norm,blk.fc1_b,ws.gate,0,blk.fc1_w.rows,ws.q8_scratch,n_threads);
            const hidden=ws.gate[0..self.cfg.ff_dim];
            ops.swiglu(ws.gate[self.cfg.ff_dim..],hidden,hidden);
            gemm.linearForwardEx(1,&blk.fc2_w,hidden,blk.fc2_b,ws.proj,0,blk.fc2_w.rows,ws.q8_scratch,n_threads);
'''+s[j:]
s=s.replace('const gate = try allocator.alloc(f32, ff_dim);','const gate = try allocator.alloc(f32, 2*ff_dim);').replace('            const up = try allocator.alloc(f32, ff_dim);\n            errdefer allocator.free(up);\n','').replace('.up = up, ','')
s=re.sub('const vocab_bytes = try st.readVocabulary.*?var m = try loadFromSafetensorsBorrowed\\(allocator, ([^,]+), vocab_bytes\\);',r'var m = try loadWithSidecars(allocator,io,path,\1);',s,flags=re.S)
s=s.replace('bytes, vocab_json, false);','bytes, vocab_json, false,null);').replace('bytes, vocab_json, true);','bytes, vocab_json, true,null);')
s=s.replace('        .gate_w = try WeightMatrix.initEmpty(a, cfg.ff_dim, cfg.d_model, .f32),\n','').replace('.up_w =','.fc1_w =').replace('.down_w =','.fc2_w =')
for block,ff in [('enc_blocks','cfg.ff_dim'),('dec_blocks','2*cfg.ff_dim')]:
 i=s.index('    '+block+'[0] =');j=s.index('    @memset('+block,i);s=s[:i]+s[i:j].replace('.fc1_w = try WeightMatrix.initEmpty(a, cfg.ff_dim,','.fc1_b=try a.alloc(f32,'+ff+'),.fc2_b=try a.alloc(f32,cfg.d_model),.fc1_w = try WeightMatrix.initEmpty(a, '+ff+',')+'    @memset('+block+'[0].fc1_b,0);@memset('+block+'[0].fc2_b,0);\n'+s[j:]
s=s.replace('        .conv1_w = try WeightMatrix.initEmpty','        .group_w=try a.alloc(f32,cfg.d_model),.group_b=try a.alloc(f32,cfg.d_model),.conv2_b=try a.alloc(f32,cfg.d_model),.conv3_b=try a.alloc(f32,cfg.d_model),\n        .conv1_w = try WeightMatrix.initEmpty').replace('    @memset(m.enc_norm_w','    @memset(m.group_w,1);@memset(m.group_b,0);@memset(m.conv2_b,0);@memset(m.conv3_b,0);\n    @memset(m.enc_norm_w')
open(p,'w').write(s)
p='src/tensor/ops.zig';s=open(p).read().replace('const bv: Vec = c.beta[j..][0..VecLen].*;', 'const bv: Vec = if(c.beta.len==0) @splat(0) else c.beta[j..][0..VecLen].*;').replace('+ c.beta[j];','+ (if(c.beta.len==0) 0 else c.beta[j]);');open(p,'w').write(s)
