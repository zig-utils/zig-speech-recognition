from pathlib import Path

p=Path('src/decode/redact.zig')
s=p.read_text()
i=s.index('    pub fn publish(')
s=s[:i]+'''    const max_private_bytes = 16 * 1024;

    // Return the first byte whose interpretation could change after a join.
    // Never truncate an open identifier in order to meet the memory budget.
    fn unsafeStart(self: *const Redactor, text: []const u8) usize {
        var cut = text.len;
        for (self.compiled) |entry| switch(entry.category) {
            .card,.phone,.ip,.dob,.ssn => {
                var pos = text.len;
                while (pos>0) {
                    const c = text[pos-1];
                    if (!std.ascii.isDigit(c) and std.mem.indexOfScalar(u8," +-./()",c)==null) break;
                    pos -= 1;
                }
                cut = @min(cut,pos);
            },
            .email => {
                var pos = text.len;
                while (pos>0 and localPart(text[pos-1])) pos-=1;
                cut = @min(cut,pos);
                if (std.mem.lastIndexOfScalar(u8,text,'@')) |at| {
                    var possible = true;
                    for (text[at+1..],at+1..) |c,i| {
                        if (std.ascii.isAlphanumeric(c) or c=='.' or c=='-') continue;
                        if (c==' ' and (i==at+1 or i+1==text.len or text[i-1]=='.' or text[i+1]=='.')) continue;
                        possible=false;
                        break;
                    }
                    if (possible) {
                        var start = at;
                        if (start>0 and text[start-1]==' ') start-=1;
                        while (start>0 and localPart(text[start-1])) start-=1;
                        cut=@min(cut,start);
                    }
                }
            },
            .url => {
                for ([_][]const u8{"http://","https://"}) |scheme| {
                    var pos=text.len -| scheme.len;
                    while(pos<text.len):(pos+=1) if(std.mem.startsWith(u8,scheme,text[pos..])) {
                        cut=@min(cut,pos);
                        break;
                    };
                    if (std.mem.lastIndexOf(u8,text,scheme)) |start| {
                        const rest=std.mem.trimStart(u8,text[start+scheme.len..]," ");
                        if(std.mem.indexOfAny(u8,rest," \\r\\n\\t<>\\")")==null) cut=@min(cut,start);
                    }
                }
            },
        };
        return cut;
    }

    fn localPart(c:u8) bool {
        return std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8,"._%+-",c)!=null;
    }

'''+s[i:]
s=s.replace('            if (cut == 0) return a.dupe(u8, "");','''            cut=@min(cut,self.unsafeStart(raw));
            if(raw.len-cut>max_private_bytes) return error.RedactionLimitExceeded;
            if (cut == 0) return a.dupe(u8, "");''')
s=s.replace('        const out = try render(a, raw, hits, 0,','        if(raw.len-cut>max_private_bytes) return error.RedactionLimitExceeded;\n        const out = try render(a, raw, hits, 0,')
s=s.replace('        const ready = if (final) segments.len else segments.len -| 16;\n        if (ready == 0) return 0;\n        var boundary: usize = 0;','        if (segments.len==0) return 0;').replace('            if (i + 1 == ready) boundary = joined.items.len;\n','')
s=s.replace('        defer a.free(all);\n        var n: usize = 0;', '''        defer a.free(all);
        var ready = segments.len;
        var boundary=if (final) text.len else self.unsafeStart(text);
        // Snap to a segment boundary, then walk overlapping hits backwards.
        var idx=all.len;
        while(true) {
            while(ready>0 and starts[ready-1]+segments[ready-1].text.len>boundary) ready-=1;
            boundary=if(ready==0) 0 else starts[ready-1]+segments[ready-1].text.len;
            while(idx>0 and all[idx-1].start>=boundary) idx-=1;
            if(idx==0 or all[idx-1].end<=boundary) break;
            boundary=all[idx-1].start;
        }
        if (text.len-boundary>max_private_bytes or segments.len-ready>256) return error.RedactionLimitExceeded;
        if (ready==0) return 0;
        var n: usize = 0;''')
s+='''
test "unbounded email local parts fail closed and plain speech advances" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a,&.{.email,.url});
    defer r.deinit();
    try std.testing.expectEqual(6,r.unsafeStart("plain speech"));
    try std.testing.expectEqual(0,r.unsafeStart("alice @ foo ."));
    var tail: std.ArrayList(u8)=.empty;
    defer tail.deinit(a);
    try tail.appendNTimes(a,'x',Redactor.max_private_bytes+1);
    try std.testing.expectError(error.RedactionLimitExceeded,r.publish(a,&tail,false));
}
'''
p.write_text(s)
p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('        if (!final and items.len - published < 32) return published;\n','').replace('try std.testing.expect(session.segments.items.len < 32);','try std.testing.expect(session.segments.items.len <= 2);\n        if (i==0) try std.testing.expectEqual(1, probe.seen);')
p.write_text(s)

