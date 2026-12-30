p='src/decode/align.zig';s=open(p).read();i=s.index('fn validWord(');j=s.index('\ntest ',i);repair=s[i:j].replace('fn validWord','pub fn validText');s=s[:i]+s[j:];s=s.replace('try validWord(', 'try tok_mod.validText(');open(p,'w').write(s)
p='src/model/tokenizer.zig';s=open(p).read();s=s.replace('    special: SpecialTokens,\n    /// Precomputed','    special: SpecialTokens,\n    sentence_piece: bool = false,\n    /// Precomputed')
i=s.index('    /// Decode a sequence');s=s[:i]+'''    /// Moonshine uses SentencePiece text and byte fallback, with explicit
    /// control IDs. Padding and extra timestamp entries have no text.
    pub fn initSentencePiece(a:std.mem.Allocator,json:[]const u8,size:usize,bos:u32,eos:u32) !Tokenizer {
        const doc = try std.json.parseFromSlice(std.json.Value,a,json,.{});
        defer doc.deinit();
        if(doc.value != .object or bos>=size or eos>=size or bos==eos) return error.InvalidModel;
        const vocab = if(doc.value.object.get("model")) |m| blk:{
            if(m!=.object) return error.InvalidModel;
            break :blk m.object.get("vocab") orelse return error.InvalidModel;
        } else doc.value;
        if(vocab!=.object or vocab.object.count()>size or vocab.object.count()<=@max(bos,eos)) return error.InvalidModel;
        const pieces = try a.alloc([]u8,size);
        errdefer a.free(pieces);
        @memset(pieces,&.{});
        const seen = try a.alloc(bool,vocab.object.count());
        defer a.free(seen);
        @memset(seen,false);
        const slab = try a.alloc(u8,json.len);
        errdefer a.free(slab);
        var used:usize=0;
        var it = vocab.object.iterator();
        while(it.next()) |entry| {
            if(entry.value_ptr.* != .integer or entry.value_ptr.integer < 0 or entry.value_ptr.integer >= seen.len) return error.InvalidModel;
            const id:usize=@intCast(entry.value_ptr.integer);
            if(seen[id]) return error.InvalidModel;
            seen[id]=true;
            const key = entry.key_ptr.*;
            if(id==bos or id==eos or std.mem.eql(u8,key,"<unk>")) continue;
            const start = used;
            if(key.len==6 and std.mem.startsWith(u8,key,"<0x") and key[5]=='>'){
                slab[used]=std.fmt.parseInt(u8,key[3..5],16) catch return error.InvalidModel;
                used+=1;
            } else {
                var rest=key;
                while(rest.len>0) {
                    const space=std.mem.startsWith(u8,rest,"▁");
                    slab[used]=if(space) ' ' else rest[0];
                    used+=1;
                    rest=rest[if(space) @as(usize,3) else 1..];
                }
            }
            pieces[id]=slab[start..used];
        }
        const end:u32=@intCast(size);
        return .{.tokens=pieces,.token_slab=slab,.sentence_piece=true,.non_speech_tokens=&.{},.piece_to_id=std.StringHashMap(u32).init(a),.special=.{.sot=bos,.eot=eos,.lang_start=end,.n_langs=0,.translate=end,.transcribe=end,.sot_lm=end,.sot_prev=end,.no_speech=end,.no_timestamps=end,.timestamp_begin=end,.is_multilingual=false}};
    }

'''+s[i:]
s=s.replace('if (id < self.special.eot and id < self.tokens.len)', 'if ((self.sentence_piece or id < self.special.eot) and id < self.tokens.len)')
s=s.replace('        return buf;\n    }\n\n    const Class', '''        const text = if(self.sentence_piece and buf.len!=0 and buf[0]==' ') buf[1..] else buf;
        if(text.len == buf.len and std.unicode.utf8ValidateSlice(text)) return buf;
        defer allocator.free(buf);
        return validText(allocator,text);
    }

    const Class''')
s+='\n'+repair+'''
test "SentencePiece decodes high IDs, byte fallback and truncated scalars" {
    const a = std.testing.allocator;
    var tok = try Tokenizer.initSentencePiece(a,
        \\{"model":{"vocab":{"<unk>":0,"<s>":1,"</s>":2,"<0xC3>":3,"<0xA9>":4,"▁caf":5}}}
    ,6,1,2);
    defer tok.deinit(a);
    const full = try tok.decode(a,&.{1,5,3,4,2});
    defer a.free(full);
    try std.testing.expectEqualStrings("café",full);
    const cut = try tok.decode(a,&.{5,3});
    defer a.free(cut);
    try std.testing.expectEqualStrings("caf�",cut);
}
'''
open(p,'w').write(s)
