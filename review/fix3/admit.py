from pathlib import Path
p=Path('src/server.zig')
s=p.read_text()

s=s.replace('    max_connections_per_worker: usize = 8192,','''    max_connections_per_worker: usize = 8192,
    /// Aggregate capacity of all connection input buffers, including requests
    /// held by deferred handlers. Zero disables shared accounting.
    max_buffered_bytes:usize=0,''')
s=s.replace('    stopping: std.atomic.Value(bool)', '    buffered: std.atomic.Value(usize)=.init(0),\n    stopping: std.atomic.Value(bool)',1)
s=s.replace('        conn.in.deinit(self.server.gpa);','''        if(self.server.config.max_buffered_bytes!=0) _=self.server.buffered.fetchSub(conn.in.capacity,.monotonic);
        conn.in.deinit(self.server.gpa);''')
s=s.replace('    /// Reads everything available.', '''    fn growInput(self:*Worker,conn:*Conn,cap:usize) !void {
        const gpa=self.server.gpa;
        const budget=self.server.config.max_buffered_bytes;
        if(conn.in.items.len<conn.in.capacity) return;
        const previous=conn.in.capacity;
        const target=@min(cap,@max(16384,previous+|previous/2));
        if(budget==0) return conn.in.ensureTotalCapacityPrecise(gpa,target);
        var current=self.server.buffered.load(.monotonic);
        const increment=target-previous;
        while(true){
            if(increment>budget-|current) return error.UploadCapacity;
            current=self.server.buffered.cmpxchgWeak(current,current+increment,.monotonic,.monotonic) orelse break;
        }
        errdefer _=self.server.buffered.fetchSub(increment,.monotonic);
        try conn.in.ensureTotalCapacityPrecise(gpa,target);
    }

    /// Reads everything available.''')
s=s.replace('            conn.in.ensureUnusedCapacity(self.server.gpa, @min(16 * 1024, available)) catch return false;','''            self.growInput(conn,cap) catch {
                conn.in.clearRetainingCapacity();
                conn.close_after_flush=true;
                self.respondStatic(conn,503) catch {};
                return false;
            };''')
s+='''
test "aggregate input reservations reject excess and release on close" {
    const handler=struct{ fn handle(_: *anyopaque,_:*Ctx,_:*const Request,_:*Response) void {} };
    var dummy:u8=0;
    var server=Server.init(testing.allocator,.{.threads=1,.address=.loopback_any_port,.max_buffered_bytes=16384},.{.context=&dummy,.handle=handler.handle});
    try server.start();
    {
        defer server.stop();
        const client=try io.Stream.connect(.loopback(server.port));
        defer client.close();
        const data:[17000]u8=@splat(32);
        try client.writeAll("POST / HTTP/1.1\\r\\nContent-Length: 18000\\r\\n\\r\\n"++data);
        var buf:[256]u8=undefined;
        const n=try client.read(&buf);
        try testing.expect(std.mem.startsWith(u8,buf[0..n],"HTTP/1.1 503"));
    }
    try testing.expectEqual(0,server.buffered.load(.monotonic));
}
'''

p.write_text(s)
