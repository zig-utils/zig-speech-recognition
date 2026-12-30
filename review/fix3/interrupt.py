from pathlib import Path

p=Path('src/io/interruptible.zig')
p.write_text('''//! Bridge an external atomic cancellation request to the active Zig I/O
//! task. The reader must use cancelable I/O on the supplied Io instance.
const std = @import("std");
const Io = std.Io;

pub fn run(io: Io, flag: *const std.atomic.Value(bool), comptime operation: anytype, args: std.meta.ArgsTuple(@TypeOf(operation))) @typeInfo(@TypeOf(operation)).@"fn".return_type.? {
    const Task = struct {
        fn execute(context: Io, ready: *Io.Event, arguments:@TypeOf(args)) @typeInfo(@TypeOf(operation)).@"fn".return_type.? {
            defer ready.set(context);
            return @call(.auto,operation,arguments);
        }
    };
    if(flag.load(.acquire)) return error.Cancelled;
    var done:Io.Event=.unset;
    var future=try io.concurrent(Task.execute,.{io,&done,args});
    var interrupted=false;
    while(!done.isSet()){
        if(flag.load(.acquire)) {interrupted=true;break;}
        done.waitTimeout(io,.{.duration=.{.clock=.awake,.raw=.fromMilliseconds(20)}}) catch |err| switch(err){
            error.Timeout=>continue,
            error.Canceled=>{interrupted=true;break;},
        };
    }
    // Always join before the caller can release the reader, sink or buffers.
    if(interrupted) return future.cancel(io) catch return error.Cancelled;
    return future.await(io);
}
''')
p=Path('src/audio.zig')
s=p.read_text().replace('pub const m4a =', 'pub const interruptible=@import("io/interruptible.zig");\npub const m4a =',1)
s+='''
test "external cancellation interrupts a stalled media read and reclaims replay storage" {
    const a=std.testing.allocator;
    const io_context=std.testing.io;
    var tmp=std.testing.tmpDir(.{.iterate=true});
    defer tmp.cleanup();
    const path=try tmp.dir.realPathFileAlloc(io_context,".",a);
    defer a.free(path);
    const Stall=struct {
        flag: std.atomic.Value(bool)=.init(false),
        reader: std.Io.Reader,
        interrupted:bool=false,
        fn stream(r:*std.Io.Reader,_:*std.Io.Writer,_:std.Io.Limit) std.Io.Reader.StreamError!usize{
            const self:*@This()=@fieldParentPtr("reader",r);
            self.flag.store(true,.release);
            std.testing.io.sleep(.fromSeconds(5),.awake) catch {
                self.interrupted=true;
                return error.ReadFailed;
            };
            return error.EndOfStream;
        }
    };
    var buf=[_]u8{0,0,1,0,'m','d','a','t',1,2,3,4,5,6,7,8};
    var st=Stall{.reader=.{.buffer=&buf,.end=buf.len,.seek=0,.vtable=&.{.stream=Stall.stream}}};
    var probe=BlockProbe{};
    try std.testing.expectError(error.Cancelled,codecs.aac.decodeM4aPipe(a,&st.reader,.{.io=io_context,.cancelled=&st.flag,.temp_dir=path},probe.sink()));
    try std.testing.expect(st.interrupted);
    var iter=tmp.dir.iterate();
    try std.testing.expect(try iter.next(io_context)==null);
}
'''
p.write_text(s)
p=Path('src/codecs/aac_decoder.zig')
s=p.read_text().replace('    return readMovie(a, input, null, options, sink);','''    if (options.cancelled) |flag| return @import("../io/interruptible.zig").run(options.io,flag,readMovie,.{a,input,null,options,sink});
    return readMovie(a, input, null, options, sink);''').replace('fn readMovie(a: Allocator, input: *std.Io.Reader, file: ?*std.Io.File.Reader, pipe: ?Mp4PipeOptions, sink: pcm_output.Sink) !pcm_output.Format','fn readMovie(a: Allocator, input: *std.Io.Reader, file: ?*std.Io.File.Reader, pipe: ?Mp4PipeOptions, sink: pcm_output.Sink) anyerror!pcm_output.Format')
p.write_text(s)

