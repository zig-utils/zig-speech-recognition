from pathlib import Path

p=Path('src/audio/mel.zig')
s=p.read_text().replace('pub const MelSpectrogram = struct {','pub const MelSpectrogram = struct {\n    borrowed:bool=false,').replace('        allocator.free(self.data);','        if (!self.borrowed) allocator.free(self.data);',1)
s=s.replace('pub const FrameCache = struct {','''pub const FrameCache = struct {
    /// When enabled, spectra borrow output until the next cache operation.
    reuse_output:bool=false,
    output: std.ArrayList(f32)=.empty,''').replace('        self.rows.deinit(a);','        self.rows.deinit(a);\n        self.output.deinit(a);',1)
s=s.replace('''    const mel_data = try allocator.alloc(f32, n_mels * n_frames);
    errdefer allocator.free(mel_data);''','''    const borrowed=cache!=null and cache.?.reuse_output;
    const mel_data=if(borrowed) blk:{
        try cache.?.output.resize(allocator,n_mels*n_frames);
        break :blk cache.?.output.items;
    } else try allocator.alloc(f32,n_mels*n_frames);
    errdefer if(!borrowed) allocator.free(mel_data);''').replace('        .data = mel_data,','        .data = mel_data,\n        .borrowed=borrowed,')
p.write_text(s)
p=Path('src/model/Engine.zig')
s=p.read_text().replace('pub const EncodeResult = struct {','pub const EncodeResult = struct {\n    borrowed:bool=false,').replace('        allocator.free(self.hidden);','        if (!self.borrowed) allocator.free(self.hidden);',1)
s=s.replace('pub const EncodeWorkspace = struct {','''pub const EncodeWorkspace = struct {
    /// Reuse output for sequential inference. Borrowed until the next encode.
    reuse_output:bool=false,
    output:std.ArrayList(f32)=.empty,
    cancelled:?*const std.atomic.Value(bool)=null,''').replace('var next: EncodeWorkspace = .{};', 'var next: EncodeWorkspace = .{.reuse_output=self.reuse_output,.cancelled=self.cancelled};')
s=s.replace('        if (self.c1.len > 0)', '        self.output.deinit(allocator);\n        if (self.c1.len > 0)',1)
s=s.replace('    const x = try allocator.alloc(f32, enc_len * d_model);\n    errdefer allocator.free(x);','''    const x=if(ws.reuse_output) blk:{
        try ws.output.resize(allocator,enc_len*d_model);
        break :blk ws.output.items;
    } else try allocator.alloc(f32,enc_len*d_model);
    errdefer if(!ws.reuse_output) allocator.free(x);''').replace('    return .{ .hidden = x,','    return .{ .borrowed=ws.reuse_output,.hidden = x,')
s=s.replace('    for (model.e_layers) |*layer| {','    for (model.e_layers) |*layer| {\n        if(ws.cancelled) |flag| if(flag.load(.acquire)) return error.Cancelled;')
s=s.replace('pub const DecodeWorkspace = struct {','pub const DecodeWorkspace = struct {\n    cancelled:?*const std.atomic.Value(bool)=null,').replace('var next: DecodeWorkspace = .{ .training = self.training };','var next: DecodeWorkspace = .{.cancelled=self.cancelled, .training = self.training };')
i=s.index('    for (model.d_layers, 0..) |*layer, li| {',s.index('pub const DecodeWorkspace'))
i=s.index('\n',i)
s=s[:i]+'''\n        if(ws.cancelled) |flag| if(flag.load(.acquire)) return error.Cancelled;'''+s[i:]
p.write_text(s)
p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('    alignment: AlignmentScratch = .{},','    alignment: AlignmentScratch = .{},\n    features:mel_mod.FrameCache=.{.reuse_output=true},').replace('        self.alignment.deinit(a);','        self.alignment.deinit(a);\n        self.features.deinit(a);')
s=s.replace('        var cursor = bounds.start_sample;', '''        self.features.rows.clearRetainingCapacity();
        var origin=base;
        self.shared_enc_ws.reuse_output=true;
        self.shared_draft_enc_ws.reuse_output=true;
        self.shared_enc_ws.cancelled=opts.cancelled;
        self.shared_draft_enc_ws.cancelled=opts.cancelled;
        self.alignment.ws.cancelled=opts.cancelled;
        var cursor = bounds.start_sample;''')
s=s.replace('            const mel = try model.logMel(allocator, chunk_pcm, enc_ctx * 2, opts.n_threads);','''            self.features.advance(span.start_sample-origin);
            origin=span.start_sample;
            const mel = if (model.mel_ranges.len==0) try model.logMel(allocator, chunk_pcm, enc_ctx * 2, opts.n_threads) else try mel_mod.computeCached(allocator,chunk_pcm,model.mel_filters,model.mel_ranges,enc_ctx*2,opts.n_threads,&self.features);''')
p.write_text(s)
p=Path('src/decode/stream.zig')
s=p.read_text().replace('    spectra: mel_mod.FrameCache = .{},','    spectra: mel_mod.FrameCache = .{.reuse_output=true},').replace('        const enc = try engine.encodeMelWithWorkspace', '        self.enc_ws.reuse_output=true;\n        self.enc_ws.cancelled=self.opts.decode.cancelled;\n        self.alignment.ws.cancelled=self.opts.decode.cancelled;\n        const enc = try engine.encodeMelWithWorkspace')
p.write_text(s)
p=Path('src/decode/decoder.zig')
s=p.read_text().replace('    try scratch.prefill(allocator, model, cross_kv, prompt, opts.n_threads);','''    scratch.ws.cancelled=opts.cancelled;
    scratch.draft_ws.cancelled=opts.cancelled;
    scratch.beam.ws.cancelled=opts.cancelled;
    try scratch.prefill(allocator, model, cross_kv, prompt, opts.n_threads);''')
p.write_text(s)

