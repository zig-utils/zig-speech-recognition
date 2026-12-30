from pathlib import Path

p=Path('src/server.zig')
s=p.read_text().replace('    max_body_bytes: usize = 128 * 1024 * 1024,','''    max_body_bytes: usize = 128 * 1024 * 1024,
    max_buffered_bytes:usize=256*1024*1024,
    max_duration_ms:u32=4*3600*1000,
    io:?std.Io=null,''').replace('    /// At most one job may expand a body and run inference at a time.\n    infer_mutex: http.io.Mutex = .{},','''    streams_delivered:std.atomic.Value(u64)=.init(0),
    streams_failed:std.atomic.Value(u64)=.init(0),''')
s=s.replace('    started: usize = 0,','''    started: usize = 0,
    active:[3]?*LiveStream=@splat(null),
    monitor:?std.Thread=null,
    fn watch(self:*JobQueue) void {
        while(true){
            self.mutex.lock();
            const stop_now=self.closing;
            for(self.active) |slot| if(slot) |stream| {
                if(stop_now or stream.later.cancelled()) stream.cancelled.store(true,.release);
            };
            self.mutex.unlock();
            if(stop_now) return;
            http.io.sleepMs(25);
        }
    }
    fn register(self:*JobQueue,stream:*LiveStream) usize {
        self.mutex.lock();
        defer self.mutex.unlock();
        if(self.closing) stream.cancelled.store(true,.release);
        for(&self.active,0..) |*slot,i| if(slot.*==null) {slot.*=stream;return i;};
        unreachable;
    }
    fn unregister(self:*JobQueue,slot:usize) void{
        self.mutex.lock();
        defer self.mutex.unlock();
        self.active[slot]=null;
    }''')
s=s.replace('        for (&self.workers) |*thread| {','        self.monitor=try std.Thread.spawn(.{},watch,.{self});\n        for (&self.workers) |*thread| {').replace('        for (self.workers[0..self.started])','        if(self.monitor) |monitor| monitor.join();\n        for (self.workers[0..self.started])')
s=s.replace('        self.state.queue.stop();\n        self.http_server.stop();','        self.http_server.stop();\n        self.state.queue.stop();')
s=s.replace('            .max_body_bytes = opts.max_body_bytes,','''            .max_body_bytes = opts.max_body_bytes,
            .max_buffered_bytes=opts.max_buffered_bytes,
            .stream_body=struct{
                fn select(method:http.Method,target:[]const u8,content_type:[]const u8) bool {
                    const path=target[0..std.mem.indexOfScalar(u8,target,'?') orelse target.len];
                    return method==.POST and (std.mem.eql(u8,path,"/v1/audio/transcriptions") or std.mem.eql(u8,path,"/v1/audio/translations")) and !containsIgnoreCase(content_type,"multipart/form-data");
                }
            }.select,''')
s=s.replace('    response_format: ?[]const u8 = null,','    response_format: ?[]const u8 = null,\n    stream:bool=false,\n    delta_only:bool=false,')
s=s.replace('            .sample_rate = raw_q.sample_rate,','            .stream=raw_q.stream,.delta_only=raw_q.delta_only,\n            .sample_rate = raw_q.sample_rate,',1)
s=s.replace('            out.response_format = qp.value;', '''            out.response_format = qp.value;
        } else if(std.ascii.eqlIgnoreCase(qp.key,"stream")){
            out.stream=try boolean(qp.value);
        } else if(std.ascii.eqlIgnoreCase(qp.key,"delta_only")){
            out.delta_only=try boolean(qp.value);''')
i=s.index('/// Single producer');j=s.index('    fn write(self: *LiveStream',i)
old=s[i:j]
s=s[:i]+'''/// One bounded writer per inference job. Sending synchronously applies
/// socket backpressure without holding any model or dispatch lock.
const LiveStream=struct{
    a:std.mem.Allocator,
    later:*http.server.Later,
    cancelled:std.atomic.Value(bool)=.init(false),
    last_scalar:?u21=null,
    compact:bool=false,
    complete_ok:bool=false,
    started:bool=false,

    fn emit(raw:*anyopaque,seg:*const speech.Segment) !void {
        const self:*LiveStream=@ptrCast(@alignCast(raw));
        if(self.cancelled.load(.acquire)) return error.Cancelled;
'''+old[old.index('        var event:'):old.index('        self.mutex.lock();')]+'''        try self.send("transcript.text.delta",event.items);
        self.last_scalar=speech.unicode.lastScalar(seg.text);
    }

'''+s[j:]
i=s.index('        var buf: [128]u8',s.index('    fn send(self: *LiveStream'));j=s.index('fn runInferenceJob',i)
s=s[:i]+r'''        var frame:std.ArrayList(u8)=.empty;
        defer frame.deinit(self.a);
        const len="event: \ndata: \n\n".len+kind.len+data.len;
        try frame.ensureTotalCapacity(self.a,len+32);
        try frame.print(self.a,"{x}\r\nevent: {s}\ndata: {s}\n\n\r\n",.{len,kind,data});
        try self.write(frame.items);
    }

    fn complete(self:*LiveStream,tr:speech.Transcript) !void{
        if (self.compact) {
            var buf:[256]u8=undefined;
            const json=try std.fmt.bufPrint(&buf,"{{\"type\":\"transcript.text.done\",\"duration_ms\":{d},\"segment_count\":{d}}}",.{tr.duration_ms,tr.segment_count});
            try self.send("transcript.text.done",json);
        } else {
            const json=try speech.formats.renderVerboseJson(self.a,tr);
            defer self.a.free(json);
            const body=try std.mem.concat(self.a,u8,&.{"{\"type\":\"transcript.text.done\",",json[1..]});
            defer self.a.free(body);
            try self.send("transcript.text.done",body);
        }
        try self.write("0\r\n\r\n");
        self.complete_ok=true;
    }

    fn close(self:*LiveStream,state:*AppState) void{
        if(self.complete_ok) {
            _=state.streams_delivered.fetchAdd(1,.monotonic);
        } else {
            _=state.streams_failed.fetchAdd(1,.monotonic);
            if(!self.cancelled.load(.acquire)){
                self.send("transcript.text.error","{\"type\":\"transcript.text.error\",\"error\":\"Transcription interrupted\"}") catch return;
                self.write("0\r\n\r\n") catch {};
            }
        }
    }
};

'''+s[j:]
s=s.replace('    const streamed = executeTranscription', '''    const slot=state.queue.register(&live);
    const streamed = executeTranscription''').replace('    if (streamed) live.join();','    if(streamed) live.close(state);\n    state.queue.unregister(slot);')
i=s.index('        if (input.live) |live| {');j=s.index('        try input.session.push(block);',i)
s=s[:i]+'''        if(input.session.windows.position()+block.len > @as(usize,input.state.opts.max_duration_ms)*16) return error.AudioTooLong;
        if (input.live) |live| {
            if(!live.started) {
                try live.later.beginSse(200,"*");
                live.started=true;
            }
        }
'''+s[j:]
s=s.replace('    state.infer_mutex.lock();\n    defer state.infer_mutex.unlock();\n','').replace('        state.infer_mutex.lock();\n        defer state.infer_mutex.unlock();\n','')
s=s.replace('        error.WriterUnavailable => 503,','''        error.AudioTooLong,error.TemporaryStorageLimit,error.UploadTooLarge =>413,
        error.ReadFailed,error.EndOfStream=>400,
        error.WriterUnavailable => 503,''')
i=s.index('        const source: speech.audio.ingest.Source = if (is_raw_pcm)');j=s.index('        const raw_redact',i)
s=s[:i]+'''        live.compact=raw_q.delta_only;
        const source:speech.audio.ingest.Source=if(live.later.upload!=null) .{.reader=.{
            .input=live.later.bodyReader() catch {writeJsonError(res,500,"Unable to open upload");return false;},
            .io=state.opts.io orelse std.Io.Threaded.global_single_threaded.io(),
            .storage_limit=state.opts.max_body_bytes,
            .raw=if(is_raw_pcm) .{.rate=raw_q.sample_rate,.channels=raw_q.channels} else null,
        }} else if(is_raw_pcm) .{.s16le=.{.bytes=body,.rate=raw_q.sample_rate,.channels=raw_q.channels}} else .{.bytes=body};

'''+s[j:]
s=s.replace('''        }, null) catch |err| {
            inferenceError(res, err);''','''            .cancelled=&live.cancelled,
            .segment_cb=if(raw_q.stream) .{.ctx=live,.write=LiveStream.emit} else null,
            .callback_only=raw_q.stream and live.compact,
        }, if(raw_q.stream) live else null) catch |err| {
            if(live.started) return true;
            inferenceError(res,if(live.later.upload!=null and live.later.upload.?.too_large) error.UploadTooLarge else err);''')
s=s.replace('        const rendered = speech.formats.renderWithOptions(a, transcript, out_fmt, .{','''        if(raw_q.stream){
            live.complete(transcript) catch live.cancelled.store(true,.release);
            return true;
        }
        const rendered = speech.formats.renderWithOptions(a, transcript, out_fmt, .{''',1)
s=s.replace('    const want_stream = if (form.getText("stream"))','''    live.compact=if(form.getText("delta_only")) |v| boolean(v) catch {
        writeJsonError(res,400,"Invalid delta_only"); return false;
    } else raw_q.delta_only;
    const want_stream = if (form.getText("stream"))''')
s=s.replace('.on_segment = LiveStream.emit','.write = LiveStream.emit').replace('.cancelled = if (want_stream) &live.cancelled else null,','.cancelled=&live.cancelled,\n        .callback_only=want_stream and live.compact,').replace('if (live.thread != null)','if (live.started)')
s=s.replace('        const audio_ms = state.audio_ms_total','        const delivered=state.streams_delivered.load(.monotonic);\n        const failed=state.streams_failed.load(.monotonic);\n        const audio_ms = state.audio_ms_total')
s=s.replace('                    "# TYPE zsr_mean_rtf',r'''                    "zsr_streams_delivered_total {d}\nzsr_streams_failed_total {d}\n" ++
                    "# TYPE zsr_mean_rtf''').replace(r'\"mean_rtf\":{d:.4}',r'\"streams_delivered\":{d},\"streams_failed\":{d},\"mean_rtf\":{d:.4}').replace('audio_ms, proc_ms, mean_rtf','audio_ms,proc_ms,delivered,failed,mean_rtf')
p.write_text(s)
p=Path('src/main.zig')
s=p.read_text().replace('            .host = host_ip,','            .io=app.io,\n            .host = host_ip,')
p.write_text(s)

