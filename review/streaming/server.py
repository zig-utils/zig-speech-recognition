from pathlib import Path
p=Path('src/server.zig')
s=p.read_text()
i=s.index('fn infer(state:')
j=s.index('fn executeDetect',i)
s=s[:i]+'''const InferenceInput=struct {
    state:*AppState,
    session:*speech.decode.Transcriber.Session,
    live:?*LiveStream,

    fn write(raw:*anyopaque,block:[]const f32) !void {
        const input:*InferenceInput=@ptrCast(@alignCast(raw));
        if(input.live) |live| {
            if(live.thread==null) {
                live.thread=std.Thread.spawn(.{}, LiveStream.writer, .{live}) catch return error.WriterUnavailable;
                live.later.beginSse(200,"*") catch {
                    live.cancelled.store(true,.release);
                    live.join();
                    live.thread=null;
                    return error.StreamUnavailable;
                };
            }
        }
        input.state.infer_mutex.lock();
        defer input.state.infer_mutex.unlock();
        try input.session.push(block);
    }
};

fn infer(state:*AppState,source:speech.audio.ingest.Source,pre:speech.audio.ingest.PreprocessOptions,opts:speech.TranscribeOptions,live:?*LiveStream) !speech.Transcript {
    var session=try speech.decode.Transcriber.Session.init(state.allocator,state.model,opts);
    defer session.deinit();
    var input=InferenceInput{.state=state,.session=&session,.live=live};
    try source.conditioned(state.allocator,pre,.{.ctx=&input,.write=InferenceInput.write});
    state.infer_mutex.lock();
    defer state.infer_mutex.unlock();
    return session.finish();
}

fn inferenceError(res:*http.Response,err:anyerror) void {
    const code:u16=switch(err) {
        error.InvalidAudio,error.InvalidAudioFormat,error.TruncatedPcmFrame,error.InvalidVadOptions,error.StreamTooLong=>400,
        error.WriterUnavailable=>503,
        else=>500,
    };
    var buf:[128]u8=undefined;
    const msg=std.fmt.bufPrint(&buf,"Transcription failed: {s}",.{@errorName(err)}) catch "Transcription failed";
    writeJsonError(res,code,msg);
}

'''+s[j:]
s=s.replace('    const mono = speech.audio.ingest.loadMono16kFromBytes(a, file_field.data, .{}) catch {','    const source=speech.audio.ingest.Source{.bytes=file_field.data};\n    const head=source.prefix(a,30*16000) catch {',1).replace('    defer mono.deinit(a);','    defer a.free(head);',1).replace('state.model, mono.samples, state.opts.inference_threads','state.model, head, state.opts.inference_threads')
i=s.index('        const mono = if (is_raw_pcm)')
j=s.index('        const raw_redact',i)
s=s[:i]+'''        const source:speech.audio.ingest.Source=if(is_raw_pcm)
            .{.s16le=.{.bytes=body,.rate=raw_q.sample_rate,.channels=raw_q.channels}}
        else .{.bytes=body};

'''+s[j:]
s=s.replace('infer(state, mono.samples, .{','infer(state,source,.{},.{')
i=s.index('        }) catch |err| {',s.index('const transcript = infer'))
j=s.index('            return false;',i)
s=s[:i]+'''        },null) catch |err| {
            inferenceError(res,err);
'''+s[j:]
i=s.index('    const mono = speech.audio.ingest.loadMono16kFromBytes')
j=s.index('    speech.decode.decoder.validateLanguage',i)
s=s[:i]+'''    const pre=speech.audio.ingest.PreprocessOptions{.remove_dc=true,.highpass_80hz=want_highpass,.normalize_rms=want_normalize};

'''+s[j:]
i=s.index('    if (want_stream) {\n        live.thread')
j=s.index('    const t_opts =',i)
s=s[:i]+s[j:]
i=s.index('    const transcript = infer(state, mono.samples')
j=s.index('        return false;',i)
s=s[:i]+'''    const transcript=infer(state,.{.bytes=file_field.data},pre,t_opts,if(want_stream) live else null) catch |err| {
        if(live.thread!=null) return true;
        inferenceError(res,err);
'''+s[j:]
p.write_text(s)
