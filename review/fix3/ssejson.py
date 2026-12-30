from pathlib import Path
p=Path('src/export/formats.zig')
s=p.read_text()
s=s.replace('    var span_start: usize = 0;','''    try appendEscaped(a,out,s);
    try out.append(a,'"');
}
fn appendEscaped(a:std.mem.Allocator,out:*std.ArrayList(u8),s:[]const u8) !void {
    var span_start: usize = 0;''',1).replace('    if (span_start < s.len) try out.appendSlice(a, s[span_start..]);\n    try out.append(a, \'"\');','    if (span_start < s.len) try out.appendSlice(a, s[span_start..]);',1)
s=s.replace('verboseBuffer(allocator, t);','verboseBuffer(allocator, t,null);')
s=s.replace('fn verboseBuffer(allocator: std.mem.Allocator, t: Transcript) !std.ArrayList(u8) {','''pub const JsonOutput=struct{
    ctx:*anyopaque,
    write:*const fn(*anyopaque,[]const u8)anyerror!void,
    fn drain(self:JsonOutput,buf:*std.ArrayList(u8)) !void{
        if(buf.items.len!=0)try self.write(self.ctx,buf.items);
        buf.clearRetainingCapacity();
    }
};

/// Write the compact object as a series of borrowed byte slices. No
/// delimiter is included, so the caller controls the surrounding framing.
pub fn streamVerboseJson(allocator:std.mem.Allocator,t:Transcript,output:JsonOutput) !void{
    var buf=try verboseBuffer(allocator,t,output);
    defer buf.deinit(allocator);
    try output.drain(&buf);
}

fn verboseBuffer(allocator: std.mem.Allocator, t: Transcript, output:?JsonOutput) !std.ArrayList(u8) {''')
s=s.replace('try out.ensureTotalCapacity(allocator, 384 + t.text.len * 2 + t.segments.len * 192);','try out.ensureTotalCapacity(allocator,if(output!=null)8192 else 384 + t.text.len * 2 + t.segments.len * 192);')
i=s.index('    try appendJsonStr(allocator, &out, t.text);',s.index('fn verboseBuffer'))
j=s.index('fn formatTimestamp',i)
part=s[i:j].replace('    try appendJsonStr(allocator, &out, t.text);','''    if(output)|dest|{
        try out.append(allocator,'"');
        var rest=t.text;
        while(rest.len>0){
            const n=@min(rest.len,4096);
            try appendEscaped(allocator,&out,rest[0..n]);
            if(out.items.len>=4096)try dest.drain(&out);
            rest=rest[n..];
        }
        try out.append(allocator,'"');
    }else try appendJsonStr(allocator,&out,t.text);''')
part=part.replace('        if (i > 0) try out.append','        if(output)|dest|if(out.items.len>=4096)try dest.drain(&out);\n        if (i > 0) try out.append').replace('                try out.appendSlice(allocator, "{\\"word\\":");','                if(output)|dest|if(out.items.len>=4096)try dest.drain(&out);\n                try out.appendSlice(allocator, "{\\"word\\":");')
part=part.replace('try out.appendSlice(allocator, "]}\\n");','try out.appendSlice(allocator, if(output==null)"]}\\n" else "]}");')
s=s[:i]+part+s[j:]
s+=r'''
test "streamed completion preserves escaped text across output chunks" {
    const a=std.testing.allocator;
    var body:[19001]u8=@splat('a');
    body[4095]='\n';
    body[4096]='"';
    const tr=Transcript{.text=&body,.language=@constCast("en"),.language_prob=1,.duration_ms=1,.processing_ms=1,.rtf=1,.segments=&.{}};
    const expected=try renderVerboseJson(a,tr);
    defer a.free(expected);
    const Capture=struct{
        out:std.ArrayList(u8)=.empty,
        count:usize=0,
        fn write(raw:*anyopaque,bytes:[]const u8)!void{
            const self:*@This()=@ptrCast(@alignCast(raw));
            self.count+=1;
            try self.out.appendSlice(std.testing.allocator,bytes);
        }
    };
    var capture:Capture=.{};
    defer capture.out.deinit(a);
    try streamVerboseJson(a,tr,.{.ctx=&capture,.write=Capture.write});
    try std.testing.expect(capture.count>=4);
    try std.testing.expectEqualStrings(expected[0..expected.len-1],capture.out.items);
}
'''
p.write_text(s)
p=Path('src/server.zig')
s=p.read_text().replace('        while (off < bytes.len) {\n            if (monotonicNs()', '        while (off < bytes.len) {\n            if(self.cancelled.load(.acquire))return error.Cancelled;\n            if (monotonicNs()')
i=s.index('    fn complete(self: *LiveStream')
s=s[:i]+r'''    const Completion=struct{
        stream:*LiveStream,
        first:bool=true,
        fn chunk(raw:*anyopaque,bytes:[]const u8) !void {
            const self:*Completion=@ptrCast(@alignCast(raw));
            const prefix=if(self.first)"event: transcript.text.done\ndata: {\"type\":\"transcript.text.done\"," else "";
            const body=if(self.first)bytes[1..] else bytes;
            self.first=false;
            var buf:[128]u8=undefined;
            const header=try std.fmt.bufPrint(&buf,"{x}\r\n{s}",.{prefix.len+body.len,prefix});
            try self.stream.write(header);
            try self.stream.write(body);
            try self.stream.write("\r\n");
        }
    };

'''+s[i:]
i=s.index('            const json = try speech.formats.renderVerboseJson',s.index('    fn complete(self: *LiveStream'));j=s.index('        }\n        try self.write("0',i)
s=s[:i]+r'''            var completion=Completion{.stream=self};
            try speech.formats.streamVerboseJson(self.a,tr,.{.ctx=&completion,.write=Completion.chunk});
            try self.write("2\r\n\n\n\r\n");
'''+s[j:]
p.write_text(s)
