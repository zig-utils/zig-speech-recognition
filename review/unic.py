p='src/eval.zig'
s=open(p).read().replace('    var clean: std.ArrayList(u8) = .empty;', '''    return normalizeWithOptions(allocator,raw,.{});
}

pub const Options=struct{
    language:?[]const u8=null,
    accents:enum{auto,preserve,strip}=.auto,

    pub fn stripAccents(self:Options)bool{
        return switch(self.accents){
            .strip=>true,.preserve=>false,
            .auto=>if(self.language)|lang|std.ascii.eqlIgnoreCase(lang,"en") else true,
        };
    }
};

fn normalizeWithOptions(allocator:std.mem.Allocator,input:[]const u8,opts:Options)![]u8{
    const raw=try @import("casefold.zig").normalize(allocator,input,opts.stripAccents());
    defer allocator.free(raw);
    var clean: std.ArrayList(u8) = .empty;''',1)
s=s.replace('''        const lower = unicode.toLowerBasic(cp);
        const stripped = unicode.stripDiacritic(lower) orelse continue;
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(stripped, &buf) catch continue;
        try clean.appendSlice(allocator, buf[0..n]);''','''        try clean.appendSlice(allocator,raw[i-len..i]);''')
s=s.replace('    const norm_ref = try normalizeWhisperText(allocator, reference);','''    return evaluateWithOptions(allocator,reference,hypothesis,.{});
}

pub fn evaluateWithOptions(allocator:std.mem.Allocator,reference:[]const u8,hypothesis:[]const u8,opts:Options)!EvalScore{
    const norm_ref = try normalizeWithOptions(allocator, reference,opts);''').replace('const norm_hyp = try normalizeWhisperText(allocator, hypothesis);','const norm_hyp = try normalizeWithOptions(allocator, hypothesis,opts);')
s+='''
test "caseless evaluation preserves Vietnamese contrast and canonical equivalence" {
    const a=std.testing.allocator;
    try std.testing.expect((try evaluate(a,"ΚΟΣΜΟΣ","κόσμος")).exact_match);
    try std.testing.expect((try evaluate(a,"Straße","STRASSE")).exact_match);
    const vi=Options{.language="vi"};
    try std.testing.expect(!(try evaluateWithOptions(a,"má","ma",vi)).exact_match);
    try std.testing.expect((try evaluateWithOptions(a,"VIỆT","Vie\\u{302}\\u{323}t",vi)).exact_match);
    try std.testing.expect((try evaluateWithOptions(a,"café","cafe\\u{301}",vi)).exact_match);
    try std.testing.expect((try evaluateWithOptions(a,"각","각",vi)).exact_match);
}
'''
open(p,'w').write(s)
