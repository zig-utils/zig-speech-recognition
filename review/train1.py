p='src/train/Trainer.zig'
s=open(p).read().replace('    avg_loss: f32,','''    /// Example mean and token mean for the final epoch.
    avg_loss: f32,
    token_loss:f32,
    supervised_tokens:usize,''')
i=s.index('pub fn trainLora(')
s=s[:i]+'''fn learningRate(base:f32,step:usize,total:usize) f32 {
    const warmup=total/10;
    if(step<=warmup)return base*@as(f32,@floatFromInt(step))/@as(f32,@floatFromInt(warmup));
    const peak=@max(1,warmup);
    const progress=@as(f32,@floatFromInt(step-peak))/@as(f32,@floatFromInt(@max(1,total-peak)));
    return base*(0.1+0.45*(1+@cos(math.pi*progress)));
}

'''+s[i:]
s=s.replace('    const h = model.hparams;\n    for (samples)', '''    for([_]f32{opts.beta1,opts.beta2,opts.eps,opts.weight_decay,opts.grad_clip})|v| if(!math.isFinite(v) or v<0)return error.InvalidOptimizer;
    if(opts.beta1>=1 or opts.beta2>=1 or opts.eps==0 or !math.isFinite(opts.learning_rate*opts.weight_decay))return error.InvalidOptimizer;
    const total_steps = try math.mul(usize, opts.epochs, samples.len);
    var supervised:usize=0;
    const h = model.hparams;
    for (samples)''').replace('        if (samp.tokens.len - 1 >','        supervised=try math.add(usize,supervised,samp.tokens.len-1-samp.loss_start_idx);\n        if (samp.tokens.len - 1 >')
s=s.replace('    const total_steps = try math.mul(usize, opts.epochs, samples.len);\n    var last_avg_loss', '    var token_loss:f32=0;\n    var last_avg_loss')
s=s.replace('    const warmup_steps: usize = if (total_steps >= 10) total_steps / 10 else 0;', '').replace('        var epoch_loss:', '        var weighted:f64=0;\n        var epoch_loss:').replace('            epoch_loss += loss;', '            epoch_loss += loss;\n            weighted+=@as(f64,loss)*@as(f64,@floatFromInt(seq_len-samp.loss_start_idx));')
i=s.index('            const lr: f32 = if (warmup_steps')
j=s.index('            adam_a.step',i)
s=s[:i]+'''            const lr=learningRate(opts.learning_rate,global_step,total_steps);
'''+s[j:]
s=s.replace('        last_avg_loss =', '        token_loss=@floatCast(weighted/@as(f64,@floatFromInt(supervised)));\n        last_avg_loss =').replace('        .avg_loss = last_avg_loss,','        .avg_loss = last_avg_loss,\n        .token_loss=token_loss,.supervised_tokens=supervised,')
s=s.replace('    try std.testing.expect(model.d_layers[0].cross_out_w.lora == null);','''    for([_]TrainOptions{.{.beta1=1},.{.beta2=-0.1},.{.eps=0},.{.weight_decay=math.nan(f32)},.{.grad_clip=math.inf(f32)}})|bad|try std.testing.expectError(error.InvalidOptimizer,trainLora(a,&model,&.{.{
        .tokens=&.{1,2},.loss_start_idx=0,.n_mel_frames=16}},bad));
    try std.testing.expect(model.d_layers[0].cross_out_w.lora == null);''')
s+='''
test "Adam first update reaches base rate on short schedules" {
    const a=std.testing.allocator;
    for([_]usize{1,2,9,10})|n|{
        var adam=try AdamState.init(a,1);
        defer adam.deinit(a);
        adam.grad[0]=1;
        var param=[_]f32{0};
        adam.step(&param,learningRate(0.2,1,n),.{.weight_decay=0},1,false);
        try std.testing.expectApproxEqAbs(@as(f32,-0.2),param[0],1e-6);
        if(n>1)try std.testing.expectApproxEqAbs(@as(f32,0.02),learningRate(0.2,n,n),1e-6);
    }
}
'''
open(p,'w').write(s)
p='src/main.zig'
s=open(p).read().replace('final_loss={d:.4})','example_loss={d:.4}, token_loss={d:.4}, supervised_tokens={d})').replace('metrics.avg_loss, out_path','metrics.avg_loss, metrics.token_loss, metrics.supervised_tokens, out_path')
open(p,'w').write(s)
