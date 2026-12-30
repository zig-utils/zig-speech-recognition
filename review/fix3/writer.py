from pathlib import Path

p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('    on_segment: *const fn (ctx: *anyopaque, seg: *const Segment) void,','''    on_segment: ?*const fn (ctx: *anyopaque, seg: *const Segment) void = null,
    write: ?*const fn(ctx:*anyopaque, seg:*const Segment) anyerror!void = null,''').replace('        cb.on_segment(cb.ctx, seg);','        if (cb.write) |write| try write(cb.ctx,seg) else if (cb.on_segment) |emit| emit(cb.ctx,seg) else return error.InvalidArgument;')
s+='''
test "output failure halts delivery at the failed segment" {
    const a=std.testing.allocator;
    const Writer=struct {
        fn write(ctx:*anyopaque,_:*const Segment) !void {
            const calls:*usize=@ptrCast(@alignCast(ctx));
            calls.*+=1;
            return error.BrokenPipe;
        }
    };
    var calls:usize=0;
    var list:std.ArrayList(Segment)=.empty;
    defer list.deinit(a);
    try list.resize(a,3);
    try std.testing.expectError(error.BrokenPipe,publishSegments(a,&list,0,false,.{.callback=.{.ctx=&calls,.write=Writer.write}}));
    try std.testing.expectEqual(1,calls);
}
'''
p.write_text(s)
p=Path('src/main.zig')
s=p.read_text()
i=s.index('fn liveCallback(');j=s.index('\n}',i)
s=s[:i]+s[i:j].replace('.on_segment =','.write =').replace('Segment) void','Segment) !void').replace('            w.print','            try w.print').replace('}) catch {};','});').replace('w.flush() catch {};','try w.flush();')+s[j:]
p.write_text(s)

