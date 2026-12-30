from pathlib import Path
p=Path('src/server.zig')
s=p.read_text().replace("powered by Pantry `zig-http`", "powered by `zig-http`")
s=s.replace("    started: bool = false,\n\n    fn emit", """    started: bool = false,
    poller: ?http.io.Poller = null,

    fn emit""")
a=s.index("    fn write(self: *LiveStream")
b=s.index("            const n = self.later",a)
s=s[:a]+"""    fn deadlineNs() u64 {
        return monotonicNs() +| 5 * std.time.ns_per_s;
    }

    fn waitMs(now: u64, deadline: u64) !u32 {
        if (now >= deadline) return error.SlowConsumer;
        // Bound cancellation latency even when the peer never reads again.
        return @intCast(@min(25, 1 + (deadline - now - 1) / std.time.ns_per_ms));
    }

    fn write(self: *LiveStream, bytes: []const u8, deadline: u64) !void {
        // After a partial write the wire may be inside a chunk. Appending
        // another SSE error event would corrupt the HTTP framing.
        errdefer self.cancelled.store(true, .release);
        var off: usize = 0;
        while (off < bytes.len) {
            if (self.cancelled.load(.acquire)) return error.Cancelled;
            const timeout = try waitMs(monotonicNs(), deadline);
"""+s[b:]
s=s.replace("                    http.io.sleepMs(1);","""                    if (self.poller == null) self.poller = try http.io.Poller.init();
                    const poller = &self.poller.?;
                    var events: [1]http.io.Event = undefined;
                    try poller.arm(self.later.conn.stream.fd, 1, .write);
                    const ready = try poller.wait(&events, timeout);
                    if (ready.len != 0 and !ready[0].writable and ready[0].hangup) return error.Disconnected;""")
s=s.replace("kind: []const u8, data: []const u8) !void {","kind: []const u8, data: []const u8, deadline: u64) !void {")
s=s.replace("try self.write(frame.items);","try self.write(frame.items, deadline);")
s=s.replace('try self.send("transcript.text.delta", event.items);','try self.send("transcript.text.delta", event.items, deadlineNs());')
s=s.replace("        first: bool = true,\n        fn chunk","        deadline: u64,\n        first: bool = true,\n        fn chunk")
s=s.replace(r'''            try self.stream.write(header);
            try self.stream.write(body);
            try self.stream.write("\r\n");''',r'''            try self.stream.write(header, self.deadline);
            try self.stream.write(body, self.deadline);
            try self.stream.write("\r\n", self.deadline);''')
s=s.replace("fn complete(self: *LiveStream, tr: speech.Transcript) !void {","""fn complete(self: *LiveStream, tr: speech.Transcript) !void {
        const deadline = deadlineNs();""")
s=s.replace('try self.send("transcript.text.done", json);','try self.send("transcript.text.done", json, deadline);').replace('Completion{ .stream = self }','Completion{ .stream = self, .deadline = deadline }')
s=s.replace(r'self.write("2\r\n\n\n\r\n")',r'self.write("2\r\n\n\n\r\n", deadline)').replace(r'self.write("0\r\n\r\n")',r'self.write("0\r\n\r\n", deadline)')
s=s.replace("fn close(self: *LiveStream, state: *AppState) void {","""fn close(self: *LiveStream, state: *AppState) void {
        defer if (self.poller) |*poller| poller.deinit();""")
s=s.replace('                self.send("transcript.text.error",','                const deadline = deadlineNs();\n                self.send("transcript.text.error",').replace(r'interrupted\"}") catch return;',r'interrupted\"}", deadline) catch return;')
s+="""
test "SSE writes share one event deadline and bound cancellation latency" {
    const end = 5 * std.time.ns_per_s;
    try std.testing.expectEqual(25, try LiveStream.waitMs(1, end));
    try std.testing.expectEqual(2, try LiveStream.waitMs(end - std.time.ns_per_ms - 1, end));
    try std.testing.expectEqual(1, try LiveStream.waitMs(end - 1, end));
    try std.testing.expectError(error.SlowConsumer, LiveStream.waitMs(end, end));
}
"""
p.write_text(s)
