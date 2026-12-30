p='src/decode/decoder.zig';s=open(p).read();i=s.index('pub const DecodeOptions');s=s[:i]+'''pub fn validateLanguage(model:*const WhisperModel,language:?[]const u8,task:Task) !void {
    const sp=model.tokenizer.special;
    if(task==.translate and !sp.is_multilingual) return error.UnsupportedTask;
    const lang=language orelse return;
    if(std.ascii.eqlIgnoreCase(lang,"auto")) return;
    if(!sp.is_multilingual and (std.ascii.eqlIgnoreCase(lang,"en") or std.ascii.eqlIgnoreCase(lang,"english"))) return;
    if(sp.languageToken(lang)==null) return error.UnsupportedLanguage;
}

pub fn validateSearch(beam:usize,best:usize,patience:f32,temp:f32) !void {
    if(beam<1 or beam>8 or best<1 or best>32 or !(patience>=1 and patience<=10) or !(temp>=0 and temp<=2)) return error.InvalidArgument;
}

'''+s[i:]
s=s.replace('    kv: ?SelfKVCache = null,\n    ws:','    validated_target:?*const WhisperModel=null,\n    validated_draft:?*const WhisperModel=null,\n    kv: ?SelfKVCache = null,\n    ws:')
s=s.replace('    fn project(self:', '''    pub fn checkDraft(self:*Scratch,m:*const WhisperModel,draft:*const WhisperModel) !void {
        if(self.validated_target==m and self.validated_draft==draft) return;
        try validateDraft(m,draft);
        self.validated_target=m;
        self.validated_draft=draft;
    }

    fn project(self:''')
s=s.replace('    // 1. Resolve or detect language','    try validateLanguage(model,opts.language,opts.task);\n    try validateSearch(opts.beam_size,opts.best_of,opts.patience,opts.temperature);\n    // 1. Resolve or detect language').replace('if (opts.draft_model) |draft| try validateDraft(model, draft);','if (opts.draft_model) |draft| try scratch.checkDraft(model, draft);')
s=s.replace('    const B = @min(opts.beam_size, 8);','    const B = opts.beam_size;').replace('* @max(opts.patience, 1.0)','* opts.patience')
s+='''
test "search bounds reject narrowing and nonfinite patience" {
    try validateSearch(8,32,10,1);
    try std.testing.expectError(error.InvalidArgument,validateSearch(9,1,1,0));
    try std.testing.expectError(error.InvalidArgument,validateSearch(1,33,1,0));
    for([_]f32{0.5,11,std.math.inf(f32),std.math.nan(f32)}) |p| try std.testing.expectError(error.InvalidArgument,validateSearch(1,1,p,0));
}
'''
open(p,'w').write(s)
p='src/decode/Transcriber.zig';s=open(p).read().replace('    const t0_ns = monotonicNs();','    try decoder.validateLanguage(model,opts.language,opts.task);\n    try decoder.validateSearch(opts.beam_size,opts.best_of,opts.patience,opts.temperature);\n    const t0_ns = monotonicNs();').replace('try decoder.validateDraft(model, dm);','try dec_scratch.checkDraft(model, dm);')
s=s.replace('            const d_mel =','            const dm0=monotonicNs();\n            const d_mel =').replace('            const d_enc =','            t_mel_ns+=monotonicNs()-|dm0;\n            const de0=monotonicNs();\n            const d_enc =').replace('            defer d_enc.deinit(allocator);','            defer d_enc.deinit(allocator);\n            t_enc_ns+=monotonicNs()-|de0;\n            const dc0=monotonicNs();').replace('shared_draft_enc_ws.q8_scratch, opts.n_threads);','shared_draft_enc_ws.q8_scratch, opts.n_threads);\n            t_ckv_ns+=monotonicNs()-|dc0;')
open(p,'w').write(s)
p='src/capi.zig';s=open(p).read().replace('error.StreamFormatChanged, error.InvalidOptionsSize','error.UnsupportedLanguage,error.UnsupportedTask,error.InvalidVadOptions,error.StreamFormatChanged, error.InvalidOptionsSize').replace('    out.task = if (c.task','    if(c.task>1) return error.InvalidArgument;\n    out.task = if (c.task').replace('if (c.patience > 0.0) c.patience else 1.0;', 'if(c.patience==0) 1 else c.patience;\n    try speech.decode.decoder.validateSearch(out.beam_size,out.best_of,out.patience,c.temperature);')
s=s.replace('    const sh = a.create(StreamHandle)', '''    speech.decode.decoder.validateLanguage(&h.model,if(language) |l| std.mem.span(l) else null,.transcribe) catch |err| return mapError(err);
    const sh = a.create(StreamHandle)''')
open(p,'w').write(s)
p='src/server.zig';s=open(p).read().replace('form.getText("beam_size")) |v| bounded(usize, v, 1, 32)','form.getText("beam_size")) |v| bounded(usize, v, 1, 8)').replace('bounded(f32, v, 0.01, 10)','bounded(f32, v, 1, 10)')
for before,lang,space in [('        const transcript = speech.decode.Transcriber.transcribePcm16k','raw_q.language','        '),('    if (want_stream) {','form.getText("language")','    ')]:
 i=s.index(before);s=s[:i]+space+'speech.decode.decoder.validateLanguage(state.model,'+lang+',task) catch |err| { writeJsonError(res,400,@errorName(err)); return false; };\n'+s[i:]
open(p,'w').write(s)
p='src/main.zig';s=open(p).read()
for item in ['std.fmt.parseInt(usize, bs, 10) catch 1','std.fmt.parseInt(usize, bo, 10) catch 1','std.fmt.parseFloat(f32, pt) catch 1.0','std.fmt.parseFloat(f32, ts) catch 0.0']:
 s=s.replace(item,item.split(' catch')[0]+' catch return error.InvalidArgument')
open(p,'w').write(s)
p='ts/index.ts';s=open(p).read().replace("integer('beamSize', opts?.beamSize ?? 1, 1, 255)","integer('beamSize', opts?.beamSize ?? 1, 1, 8)").replace("integer('bestOf', opts?.bestOf ?? 1, 1)","integer('bestOf', opts?.bestOf ?? 1, 1, 32)").replace("  view.setFloat32(80, float('patience', opts?.patience ?? 0.0), true)", """  const patience = float('patience', opts?.patience ?? 1)
  if (patience < 1 || patience > 10) throw new RangeError('patience must be between 1 and 10')
  view.setFloat32(80, patience, true)""");open(p,'w').write(s)
p='ts/index.test.ts';s=open(p).read().replace('rejects narrowing and preserves verbose translation metadata','rejects unsupported search options and tasks and preserves verbose metadata').replace('[{ beamSize: 256 },','[{ beamSize: 9 }, { bestOf: 33 }, { patience: 0.5 }, { beamSize: 256 },').replace("  const tr = model.transcribePcm(pcm, 16000, 1, { task: 'translate',", """  expect(() => model.transcribePcm(pcm, 16000, 1, { task: 'translate' })).toThrow()
  expect(() => model.transcribePcm(pcm, 16000, 1, { language: 'invalid' })).toThrow()
  const tr = model.transcribePcm(pcm, 16000, 1, { task: 'transcribe',""");open(p,'w').write(s)
