from pathlib import Path
p=Path('bench/main.zig')
s=p.read_text().replace('    try profileVocab(init.io);','    try profileStream(init.io,out_path);\n    try profileVocab(init.io);')
s+=r'''
// Exercise rolling inference with deterministic weights and 20 ms producer
// blocks. Cursor times measure audio consumed. Wall time includes a producer
// stall, while per-push timing measures processing only.
fn profileStream(io:std.Io,out_path:[]const u8) !void {
    var model=try speech.model.WhisperModel.initSyntheticTerminating(g_alloc,.{
        .n_vocab=64,.n_audio_ctx=64,.n_audio_state=16,.n_audio_head=2,.n_audio_layer=1,
        .n_text_ctx=32,.n_text_state=16,.n_text_head=2,.n_text_layer=1,.n_mels=80,
    });
    defer model.deinit(g_alloc);
    var meter=std.testing.FailingAllocator.init(g_alloc,.{});
    const a=meter.allocator();
    var session=speech.StreamSession.init(a,&model,.{.step_ms=200,.max_window_ms=1200,.changes_only=true,.decode=.{.n_threads=1,.without_timestamps=true,.temperature_fallback=false}});
    defer session.deinit();
    var first:u64=0;
    var confirmed:u64=0;
    var revisions:usize=0;
    var retained:usize=0;
    var prefix_ns:i96=0;
    var timings:[MEL_SAMPLES/320]u64=undefined;
    const start=std.Io.Clock.awake.now(io).nanoseconds;
    var previous:std.ArrayList(u8)=.empty;
    defer previous.deinit(g_alloc);
    for(&timings,0..) |*elapsed,i|{
        if(i==4)try io.sleep(.fromMilliseconds(10),.awake);
        const t=std.Io.Clock.awake.now(io).nanoseconds;
        {
            const update=try session.pushPcm(g_pcm[i*320..][0..320]);
            defer update.deinit(a);
            const now=std.Io.Clock.awake.now(io).nanoseconds;
            elapsed.*=@intCast(now-t);
            if(first==0 and update.tentative_text.len+update.confirmed_text.len!=0){
                first=update.audio_cursor_ms;
                prefix_ns=now-start;
            }
            if(update.confirmed_text.len!=0){
                if(confirmed==0)confirmed=update.audio_cursor_ms;
                previous.clearRetainingCapacity();
            }
            if(update.tentative_changed){
                if(!std.mem.startsWith(u8,update.tentative_text,previous.items))revisions+=1;
                previous.clearRetainingCapacity();
                try previous.appendSlice(g_alloc,update.tentative_text);
            }
        }
        retained=@max(retained,meter.allocated_bytes-meter.freed_bytes);
    }
    const final=try session.flush();
    defer final.deinit(a);
    if(first==0 or confirmed==0 or confirmed<first or final.audio_cursor_ms!=5000)return error.MissingStreamOutput;
    std.mem.sort(u64,&timings,{},std.sort.asc(u64));
    const line=try std.fmt.allocPrint(g_alloc,
        "{{\"synthetic\":true,\"block_ms\":20,\"source_stall_ms\":10,\"first_audio_ms\":{d},\"first_wall_ns\":{d},\"confirmed_audio_ms\":{d},\"confirmation_delay_ms\":{d},\"revisions\":{d},\"peak_retained_bytes\":{d},\"allocated_bytes\":{d},\"allocations\":{d},\"push_p95_ns\":{d},\"push_max_ns\":{d}}}\n",
        .{first,prefix_ns,confirmed,confirmed-first,revisions,retained,meter.allocated_bytes,meter.allocations,timings[timings.len*95/100],timings[timings.len-1]});
    defer g_alloc.free(line);
    const path=try std.fmt.allocPrint(g_alloc,"{s}.stream.json",.{out_path});
    defer g_alloc.free(path);
    try std.Io.Dir.cwd().writeFile(io,.{.sub_path=path,.data=line});
    std.debug.print("Rolling inference {s}",.{line});
}
'''
p.write_text(s)
p=Path('.github/workflows/ci.yml')
p.write_text(p.read_text().replace('          path: zig-out/bench.json','          path: |\n            zig-out/bench.json\n            zig-out/bench.json.stream.json'))
