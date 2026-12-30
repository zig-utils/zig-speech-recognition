from pathlib import Path
p=Path('src/server.zig')
s=p.read_text()

s=s.replace('    body: []const u8,\n    keep_alive:', '    body: []const u8,\n    /// If set, consume the body through Later.bodyReader instead.\n    streaming:bool=false,\n    keep_alive:',1)
s=s.replace('    deferred: ?*Later = null,','    deferred: ?*Later = null,\n    upload:?Upload=null,')
s=s.replace('            .done = worker.done,','            .done = worker.done,\n            .upload=self.upload,\n            .deadline=self.deadline,\n            .stopping=&worker.server.stopping,',1)
s=s.replace('pub const Later = struct {','''pub const Later = struct {
    upload:?Upload=null,
    deadline:io.Deadline=.none,
    stopping:?*const std.atomic.Value(bool)=null,

    pub fn cancelled(self:*const Later) bool {
        return self.deadline.expired() or (self.stopping!=null and self.stopping.?.load(.acquire)) or self.conn.stream.peerClosed();
    }

    /// Call once from the deferred handler. The returned reader borrows the
    /// buffered request prefix and owns the remaining socket reads until finish.
    pub fn bodyReader(self:*Later) !*std.Io.Reader {
        const body=&(self.upload orelse return error.NotStreaming);
        if (body.opened) return error.AlreadyReading;
        const a=self.allocator();
        const state=try a.create(BodyReader);
        state.*=.{.later=self,.prefix=body.prefix,.budget=body.max_bytes,
            .raw=.{.buffer=try a.alloc(u8,16384),.seek=0,.end=0,.vtable=&.{.stream=BodyReader.receive}},
            .http=undefined,.framed=undefined,
            .interface=.{.buffer=try a.alloc(u8,32768),.seek=0,.end=0,.vtable=&.{.stream=BodyReader.read}},
        };
        state.http=.{.in=&state.raw,.interface=undefined,.state=.received_head,.max_head_len=16384,.side=.request};
        state.framed=state.http.bodyReader(try a.alloc(u8,8192),if(body.chunked) .chunked else .none,body.length);
        self.upload.?.opened=true;
        return &state.interface;
    }
''')
i=s.index('/// The answers other threads')
s=s[:i]+'''const Upload=struct{
    prefix:[]const u8,
    length:usize,
    max_bytes:usize,
    chunked:bool,
    opened:bool=false,
    too_large:bool=false,
};

const BodyReader=struct{
    later:*Later,
    prefix:[]const u8,
    budget:usize,
    raw:std.Io.Reader,
    http:std.http.Reader,
    framed:*std.Io.Reader,
    interface:std.Io.Reader,

    fn receive(r:*std.Io.Reader,w:*std.Io.Writer,limit:std.Io.Limit) std.Io.Reader.StreamError!usize {
        const self:*BodyReader=@fieldParentPtr("raw",r);
        if(self.prefix.len!=0){
            const n=try w.write(limit.slice(self.prefix));
            self.prefix=self.prefix[n..];
            return n;
        }
        var bytes:[16384]u8=undefined;
        while(true){
            if(self.later.deadline.expired() or self.later.stopping.?.load(.acquire)) return error.ReadFailed;
            const n=self.later.conn.stream.read(limit.slice(&bytes)) catch |err| switch(err){
                error.WouldBlock=>{io.sleepMs(1);continue;},
                else=>return error.ReadFailed,
            };
            if(n==0) return error.EndOfStream;
            try w.writeAll(bytes[0..n]);
            return n;
        }
    }

    fn read(r:*std.Io.Reader,w:*std.Io.Writer,limit:std.Io.Limit) std.Io.Reader.StreamError!usize {
        const self:*BodyReader=@fieldParentPtr("interface",r);
        if(self.budget==0){
            _=try self.framed.takeByte();
            self.later.upload.?.too_large=true;
            return error.ReadFailed;
        }
        const n=try self.framed.stream(w,.limited(limit.minInt(self.budget)));
        self.budget-=n;
        return n;
    }
};

'''+s[i:]
s=s.replace('    max_buffered_bytes: usize = 0,','''    max_buffered_bytes: usize = 0,
    /// Opt in selected requests for streaming, including chunked transfer.
    /// Streamed uploads use a dedicated connection that closes after response.
    stream_body:?*const fn(Method,[]const u8,[]const u8) bool=null,''')
s=s.replace('    expect_continue: bool,','    expect_continue: bool,\n    content_type:[]const u8="",\n    chunked:bool=false,\n    streaming:bool=false,')
s=s.replace('    const end = std.mem.indexOf(u8, buf, "\\r\\n\\r\\n")','''    return parseRequest(buf,max_header,max_body,null);
}

fn parseRequest(buf:[]const u8,max_header:usize,max_body:usize,selector:?*const fn(Method,[]const u8,[]const u8) bool) ParseError!?Head {
    var length_set=false;
    const end = std.mem.indexOf(u8, buf, "\\r\\n\\r\\n")''',1)
s=s.replace('            head.content_length = std.fmt.parseInt', '''            if(length_set or head.chunked or value.len==0) return error.BadRequest;
            for(value) |c| if(!std.ascii.isDigit(c)) return error.BadRequest;
            length_set=true;
            head.content_length = std.fmt.parseInt''',1)
s=s.replace('            if (!std.ascii.eqlIgnoreCase(value, "identity")) return error.Unsupported;', '''            if(std.ascii.eqlIgnoreCase(value,"chunked")) {
                if(length_set or head.chunked or http10) return error.BadRequest;
                head.chunked=true;
            } else if (!std.ascii.eqlIgnoreCase(value, "identity")) return error.Unsupported;
        } else if(std.ascii.eqlIgnoreCase(name,"content-type")){
            head.content_type=value;''')
s=s.replace('    return head;\n}', '''    if(selector) |select| head.streaming=select(head.method,head.target,head.content_type);
    if(head.chunked and !head.streaming) return error.Unsupported;
    if(head.streaming) head.keep_alive=false;
    return head;
}''',1)
s=s.replace('    sent_continue: bool = false,','    sent_continue: bool = false,\n    buffered_target:usize=0,')
s=s.replace('        const cap = cfg.max_header_bytes +| cfg.max_body_bytes +| 1;', '''        const cap=if(cfg.stream_body!=null) @max(conn.buffered_target,cfg.max_header_bytes+|1) else cfg.max_header_bytes +| cfg.max_body_bytes +| 1;''')
s=s.replace('const head = parseHead(conn.in.items, cfg.max_header_bytes, cfg.max_body_bytes)', 'const head = parseRequest(conn.in.items, cfg.max_header_bytes, cfg.max_body_bytes,cfg.stream_body)')
s=s.replace('''            const total = head.head_len + head.content_length;
            if (conn.in.items.len < total) {''','''            const total = if(head.streaming) conn.in.items.len else head.head_len + head.content_length;
            conn.buffered_target=total;
            if (conn.in.items.len < total or head.streaming) {''')
s=s.replace('''                return;
            }
            conn.sent_continue = false;''','''                if(!head.streaming or conn.pending.count!=0) return;
            }
            conn.buffered_target=0;
            conn.sent_continue = false;''')
s=s.replace('            .body = buf[head.head_len .. head.head_len + head.content_length],','''            .streaming=head.streaming,
            .body = if(head.streaming) "" else buf[head.head_len .. head.head_len + head.content_length],''')
s=s.replace('            .origin = .{ .worker = self, .conn = conn, .slot = conn.slot },','''            .upload=if(head.streaming) .{.prefix=buf[head.head_len..],.length=head.content_length,.chunked=head.chunked,.max_bytes=self.server.config.max_body_bytes} else null,
            .origin = .{ .worker = self, .conn = conn, .slot = conn.slot },''')
s=s.replace('            later.total = head.head_len + head.content_length;', '            later.total = if(head.streaming) buf.len else head.head_len + head.content_length;')
s+='''
test "deferred body reader decodes framed uploads and enforces decoded length" {
    const H=struct{
        fn select(_:Method,_:[]const u8,_:[]const u8) bool{return true;}
        fn handle(_:*anyopaque,ctx:*Ctx,_:*const Request,_:*Response) void{
            const later=ctx.later() orelse return;
            defer later.finish();
            const reader=later.bodyReader() catch unreachable;
            var buf:[32]u8=undefined;
            const n=reader.readSliceShort(&buf) catch {
                later.res.status=if(later.upload.?.too_large) 413 else 400;
                return;
            };
            later.res.writeBody(buf[0..n]) catch unreachable;
        }
    };
    var dummy:u8=0;
    var server=Server.init(testing.allocator,.{.threads=1,.address=.loopback_any_port,.max_body_bytes=5,.stream_body=H.select},.{.context=&dummy,.handle=H.handle});
    try server.start();
    defer server.stop();
    for([_][]const u8{"Content-Length: 5\\r\\n\\r\\nhello","Transfer-Encoding: chunked\\r\\n\\r\\n2\\r\\nhe\\r\\n3\\r\\nllo\\r\\n0\\r\\n\\r\\n","Transfer-Encoding: chunked\\r\\n\\r\\n6\\r\\nhello!\\r\\n0\\r\\n\\r\\n"},0..) |payload,i| {
        const client=try io.Stream.connect(.loopback(server.port));
        defer client.close();
        try client.writeAll("POST / HTTP/1.1\\r\\n");
        try client.writeAll(payload);
        var buf:[512]u8=undefined;
        var used:usize=0;
        while(used<buf.len){
            const n=try client.read(buf[used..]);
            if(n==0) break;
            used+=n;
        }
        if(i==2) try testing.expect(std.mem.startsWith(u8,buf[0..used],"HTTP/1.1 413")) else try testing.expect(std.mem.endsWith(u8,buf[0..used],"hello"));
    }
}
'''

p.write_text(s)
