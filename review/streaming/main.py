from pathlib import Path
p=Path('src/main.zig')
s=p.read_text()
i=s.index('fn loadAudioFromPathOrStdin(')
j=s.index('    if (std.mem.eql',i)
k=s.index('fn loadModelWithOptionalLora',j)
s=s[:i]+'''const AudioInput=struct {
    source:speech.audio.ingest.Source,
    stdin_bytes:?[]u8=null,

    fn deinit(self:AudioInput,a:std.mem.Allocator) void {
        if(self.stdin_bytes) |bytes| a.free(bytes);
    }
};

fn audioInput(app:*const AppContext,audio_path:[]const u8) !AudioInput {
'''+s[j:k].replace('return speech.audio.ingest.loadMono16kFromBytes(app.allocator, buf.items, pre_opts);','const bytes=try buf.toOwnedSlice(app.allocator);\n        return .{.source=.{.bytes=bytes},.stdin_bytes=bytes};').replace('return speech.audio.ingest.loadMono16kFromFile(app.allocator, app.io, audio_path, pre_opts);','return .{.source=.{.file=.{.io=app.io,.path=audio_path}}};')+s[k:]
i=s.index('                    const mono = try' if '                    const mono = try' in s else '                    const mono = speech.audio.ingest.loadMono16kFromFile(bc.a')
j=s.index('                        bc.failures[idx] = .{ .stage = "transcribe"',i)
s=s[:i]+'''                    const tr = speech.decode.Transcriber.transcribe(bc.a,bc.model,.{.file=.{.io=bc.io,.path=ap}},bc.pre_opts,bc.opts) catch |err| {
'''+s[j:]
s=s.replace('    opts.segment_cb = seg_cb;','    opts.segment_cb = seg_cb;\n    opts.callback_only = live_out;')
s=s.replace('        const mono = try loadAudioFromPathOrStdin(app, audio_path, pre_opts);\n        defer mono.deinit(a);','        const input=try audioInput(app,audio_path);\n        defer input.deinit(a);').replace('speech.decode.Transcriber.transcribePcm16k(a, &model, mono.samples, opts)','speech.decode.Transcriber.transcribe(a,&model,input.source,pre_opts,opts)').replace('transcript.segments.len,','transcript.segment_count,')
s=s.replace('const segments = try ms.transcribeSegments(a, mono.samples, ms.cfg.bos, ms.cfg.eos, ms.cfg.max_positions, threads);','const recording=try ms.transcribeSource(a,input.source,pre_opts,ms.cfg.bos,ms.cfg.eos,ms.cfg.max_positions,threads);\n        const segments=recording.segments;').replace('const dur_ms = mono.durationMs();','const dur_ms = recording.duration_ms;')
s=s.replace('    const mono = try loadAudioFromPathOrStdin(app, audio_path, .{});\n    defer mono.deinit(a);','    const input=try audioInput(app,audio_path);\n    defer input.deinit(a);\n    const head=try input.source.prefix(a,30*16000);\n    defer a.free(head);').replace('detectLanguagePcm(a, &model, mono.samples, threads)','detectLanguagePcm(a, &model, head, threads)')
s=s.replace('''            const mono = try speech.audio.ingest.loadMono16kFromFile(a, app.io, apath, pre);
            defer mono.deinit(a);
            const tr = try speech.decode.Transcriber.transcribePcm16k(a, &model, mono.samples, options);''','''            const tr=try speech.decode.Transcriber.transcribe(a,&model,.{.file=.{.io=app.io,.path=apath}},pre,options);''')
i=s.index('    var loaded_mono:')
j=s.index('        const buf = try a.alloc(f32, 5 * 16_000);',i)
s=s[:i]+'''    const source:speech.audio.ingest.Source=if(ctx.getArgument(0)) |apath| .{.file=.{.io=app.io,.path=apath}} else blk:{
'''+s[j:]
s=s.replace('        owned_pcm = buf;\n        break :blk buf;', '        owned_pcm = buf;\n        break :blk .{.mono=buf};')
s=s.replace('speech.decode.Transcriber.transcribePcm16k(a, &model, pcm, opts)', 'speech.decode.Transcriber.transcribe(a,&model,source,.{.remove_dc=owned_pcm==null},opts)')
p.write_text(s)
p=Path('src/capi.zig')
s=p.read_text()
for src in ['.{.f32_pcm=.{.samples=s[0..sample_count],.rate=sample_rate,.channels=channels}}','.{.s16le=.{.bytes=bytes,.rate=sample_rate,.channels=channels}}','.{.bytes=d[0..data_len]}','.{.file=.{.io=threaded.io(),.path=p[0..path_len]}}']:
 i=s.index('    const mono = speech.audio.ingest.')
 j=s.index('    var hw:',i)
 s=s[:i]+s[j:]
 s=s.replace('speech.decode.Transcriber.transcribePcm16k(a, &h.model, mono.samples, t_opts)',f'speech.decode.Transcriber.transcribe(a,&h.model,{src},parsePreprocessOpts(opts),t_opts)',1)
s=s.replace('    const mono = speech.audio.ingest.loadMono16kFromBytes(a, d[0..data_len], .{}) catch |err| return mapError(err);\n    defer mono.deinit(a);','    const source=speech.audio.ingest.Source{.bytes=d[0..data_len]};\n    const head=source.prefix(a,30*16000) catch |err| return mapError(err);\n    defer a.free(head);').replace('detectLanguagePcm(a, &h.model, mono.samples, 4)','detectLanguagePcm(a, &h.model, head, 4)')
p.write_text(s)
