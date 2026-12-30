from pathlib import Path

p=Path("src/tensor/thread_pool.zig")
s=p.read_text().replace('''    inline fn drainItems(self: *Pool, func: WorkFn, ctx: *anyopaque, total: usize, chunk: usize) void {
        while''','''    inline fn drainItems(self: *Pool, func: WorkFn, ctx: *anyopaque, total: usize, chunk: usize) void {
        in_kernel=true;
        defer in_kernel=false;
        while''')
s=s.replace('var dispatch_mutex: std.Io.Mutex = .init;', '''threadlocal var in_kernel=false;
// Hand the shared pool to independent callers in arrival order. The ticket
// covers one kernel, never a full decode, source read or user callback.
var dispatch_mutex: std.Io.Mutex = .init;
var dispatch_ready:std.Io.Condition=.init;
var issued:u64=0;
var serving:u64=0;

fn acquire(io:std.Io) void {
    dispatch_mutex.lockUncancelable(io);
    defer dispatch_mutex.unlock(io);
    const mine=issued;
    issued+%=1;
    while(mine!=serving) dispatch_ready.waitUncancelable(io,&dispatch_mutex);
}
fn release(io:std.Io) void {
    dispatch_mutex.lockUncancelable(io);
    defer dispatch_mutex.unlock(io);
    serving+%=1;
    if(serving!=issued) dispatch_ready.broadcast(io);
}''')
s=s.replace('if (clamped_threads <= 1 or','if (in_kernel or clamped_threads <= 1 or')
i=s.index('    // Try non-blocking lock');j=s.index('    global_pool.ensureStarted',i)
s=s[:i]+'''    const i=Pool.io();
    acquire(i);
    defer release(i);

'''+s[j:]
s+='''
test "independent callers share the pool while nested kernels run inline" {
    if(!canSpawnThreads()) return error.SkipZigTest;
    const Caller=struct{
        sum:std.atomic.Value(usize)=.init(0),
        fn item(ctx:*anyopaque,_:usize) void{
            const self:*@This()=@ptrCast(@alignCast(ctx));
            _=self.sum.fetchAdd(1,.monotonic);
        }
        fn kernel(ctx:*anyopaque,_:usize) void { parallelFor(3,1,2,ctx,item); }
        fn run(self:*@This()) void { for(0..20) |_| parallelFor(16,1,4,self,kernel); }
    };
    var one=Caller{};
    var two=Caller{};
    const thread=try std.Thread.spawn(.{},Caller.run,.{&one});
    two.run();
    thread.join();
    try std.testing.expectEqual(960,one.sum.load(.monotonic));
    try std.testing.expectEqual(960,two.sum.load(.monotonic));
}
'''
p.write_text(s)

