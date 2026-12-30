from pathlib import Path
p=Path("src/decode/redact.zig")
s=p.read_text().replace('const regex =','const unicode = @import("../unicode.zig");\nconst regex =')
s=s.replace('for (segments, 0..) |seg, i| {\n            if (i > 0) try joined.append(a, \' \');','''const starts = try a.alloc(usize, segments.len);
        defer a.free(starts);
        for (segments, 0..) |seg, i| {
            if (unicode.joinAfter(unicode.lastScalar(joined.items), seg.text)) try joined.append(a, ' ');
            starts[i] = joined.items.len;''')
s=s.replace('var cursor: usize = 0;\n        var wi: usize = 0;\n        for (segments) |seg| {','var wi: usize = 0;\n        for (segments, starts) |seg,start| {\n            var cursor = start;').replace('        var start: usize = 0;\n        wi = 0;', '        wi = 0;').replace('for (segments) |*seg| {','for (segments, starts) |*seg,start| {').replace('            start = end + 1;','').replace("if (i > 0) try joined.append(a, ' ');","if (unicode.joinAfter(unicode.lastScalar(joined.items), w.text)) try joined.append(a, ' ');")
s=s.replace('[- ]?){15}', '[- ]?){12,18}').replace('digits < 16','digits < 19')
s=s.replace('[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+','[A-Za-z0-9._%+-]+[ ]?@[ ]?[A-Za-z0-9.-]+[ ]?').replace(r'\.[A-Za-z]{2,}',r'\.[ ]?[A-Za-z]{2,}').replace('https?://[','https?://[ ]?[')
s+='''
test "mask ASR separators and every supported card length" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a,&.{.card,.phone,.email,.url});
    defer r.deinit();
    for (13..20) |n| {
        const out = try r.redact(a,"4111111111111111111"[0..n]);
        defer a.free(out);
        try std.testing.expectEqualStrings("[REDACTED:CARD]",out);
    }
    const out = try r.redact(a,"alice @example.com or john@example .com and https:// example.org");
    defer a.free(out);
    try std.testing.expectEqualStrings("[REDACTED:EMAIL] or [REDACTED:EMAIL] and [REDACTED:URL]",out);
}
'''
p.write_text(s)
p=Path('src/decode/Transcriber.zig')
s=p.read_text()+'''
test "redaction matches the exact transcript join before masking words" {
    const a = std.testing.allocator;
    var r = try redact_mod.Redactor.init(a,&.{.email,.ip});
    defer r.deinit();
    for ([_][3][]const u8{.{"test@example",".com","[REDACTED:EMAIL]"},.{"192.168",".0.1","[REDACTED:IP]"}}) |parts| {
        var segments:[2]Segment=undefined;
        for (parts[0..2],0..) |part,i| {
            segments[i]=.{.id=@intCast(i),.text=try a.dupe(u8,part),.start_ms=0,.end_ms=1,.words=try a.alloc(align_mod.WordTiming,1)};
            segments[i].words[0]=.{.start_ms=0,.end_ms=1,.text=try a.dupe(u8,part),.probability=1};
        }
        defer for (segments)|seg|seg.deinit(a);
        try r.redactSegments(a,&segments);
        for (segments)|seg|{
            try std.testing.expectEqualStrings(parts[2],seg.text);
            try std.testing.expectEqualStrings(parts[2],seg.words[0].text);
        }
    }
}
'''
p.write_text(s)
p=Path('src/server.zig')
s=p.read_text().replace('sent: usize = 0,','last_scalar: ?u21 = null,').replace('if (self.sent == 0) "" else " "', 'if (speech.unicode.joinAfter(self.last_scalar, seg.text)) " " else ""').replace('self.sent += 1;', 'self.last_scalar = speech.unicode.lastScalar(seg.text);')
p.write_text(s)
