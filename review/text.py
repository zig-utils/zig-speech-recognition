p='src/decode/stream.zig';s=open(p).read().replace('if (out.items.len != 0 and !isTrailingPunct(text[0]) and (text[0] < 128 or out.items[out.items.len - 1] < 128))','if (unicode.joinAfter(unicode.lastScalar(out.items),text))');open(p,'w').write(s)
p='src/decode/Transcriber.zig';s=open(p).read().replace('const std = @import("std");','const std = @import("std");\nconst unicode=@import("../unicode.zig");').replace("        if (i > 0) full_text.appendAssumeCapacity(' ');","        if (i>0 and unicode.joinAfter(unicode.lastScalar(full_text.items),s.text)) full_text.appendAssumeCapacity(' ');");open(p,'w').write(s)
p='src/main.zig';s=open(p).read().replace('    var chunk: [8192]u8 = undefined;', '    var previous_scalar:?u21=null;\n    var chunk: [8192]u8 = undefined;').replace('writeStreamUpdate(app, upd,','writeStreamUpdate(app,&previous_scalar, upd,').replace('writeStreamUpdate(app, last,','writeStreamUpdate(app,&previous_scalar,last,').replace('fn writeStreamUpdate(app: *const AppContext, upd:', 'fn writeStreamUpdate(app: *const AppContext, previous_scalar:*?u21,upd:').replace('        try app.stdout.writeAll(upd.confirmed_text);', '''        if(speech.unicode.joinAfter(previous_scalar.*,upd.confirmed_text)) try app.stdout.writeByte(' ');
        try app.stdout.writeAll(upd.confirmed_text);
        if(upd.confirmed_text.len>0) previous_scalar.*=speech.unicode.lastScalar(upd.confirmed_text);''').replace("        try app.stdout.writeByte(if (final) '\\n' else ' ');","        if(final) try app.stdout.writeByte('\\n');");open(p,'w').write(s)
p='src/export/formats.zig';s=open(p).read().replace('const std = @import("std");','const std = @import("std");\nconst unicode=@import("../unicode.zig");').replace('if (k > 0) try joined.append', 'if (k>0 and unicode.joinAfter(unicode.lastScalar(joined.items),w.text)) try joined.append')
i=s.index('        if (col == 0) {',s.index('fn appendWrappedCaption'));j=s.index('\n    }\n}',i)
s=s[:i]+'''        const width=try std.unicode.utf8CountCodepoints(word);
        if(col>0) {
            if(col+1+width>max_cols){try out.append(a,'\\n');col=0;}
            else {try out.append(a,' ');col+=1;}
        }
        var rest=word;
        while(rest.len>0){
            const n=try std.unicode.utf8ByteSequenceLength(rest[0]);
            const cp=try std.unicode.utf8Decode(rest[0..n]);
            if(col>=max_cols and !unicode.isPunctuation(cp) and !(cp>=0x300 and cp<=0x36f)){
                try out.append(a,'\\n');
                col=0;
            }
            try out.appendSlice(a,rest[0..n]);
            rest=rest[n..];
            col+=1;
        }'''+s[j:]
s+='''
test "caption width measures scalars and wraps continuous scripts" {
    const a=std.testing.allocator;
    var out:std.ArrayList(u8)=.empty;
    defer out.deinit(a);
    try appendWrappedCaption(a,&out,"café 你好世界",4);
    try std.testing.expectEqualStrings("café\\n你好世界",out.items);
    out.clearRetainingCapacity();
    try appendWrappedCaption(a,&out,"こんにちは世界",4);
    try std.testing.expectEqualStrings("こんにち\\nは世界",out.items);
}
'''
open(p,'w').write(s)
p='src/decode/align.zig';s=open(p).read()
i=s.index('        const starts_new = blk:');j=s.index('\n    }\n\n    try flushWord',i)
s=s[:i]+'''        // A token may contain several complete scalars or only a fragment.
        // Divide its interval among scalar starts and keep continuation bytes
        // attached to the preceding scalar across token boundaries.
        var units:usize=0;
        if(!space_delimited) for(piece) |byte| {
            if(byte&0xc0!=0x80) units+=1;
        };
        var offset:usize=0;
        var unit:usize=0;
        while(offset<piece.len) {
            var end=offset+1;
            if(space_delimited) end=piece.len else while(end<piece.len and piece[end]&0xc0==0x80) end+=1;
            const fragment=piece[offset..end];
            const continuation=fragment[0]&0xc0==0x80;
            const boundary=if(space_delimited) std.ascii.isWhitespace(fragment[0]) else blk:{
                if(continuation) break :blk false;
                const width=std.unicode.utf8ByteSequenceLength(fragment[0]) catch break :blk true;
                var buf:[4]u8=undefined;
                var used:usize=0;
                for(tokens[i..],0..) |next,idx| {
                    const part=if(idx==0) fragment else tokenizer.tokenBytes(next);
                    const n=@min(width-used,part.len);
                    @memcpy(buf[used..][0..n],part[0..n]);
                    used+=n;
                    if(used==width) break;
                }
                if(used!=width) break :blk true;
                const cp=std.unicode.utf8Decode(buf[0..used]) catch break :blk true;
                break :blk !unicode.isPunctuation(cp) and !(cp>=0x300 and cp<=0x36f);
            };
            if(cur_text.items.len>0 and boundary) {
                try flushWord(allocator,&words,&cur_text,cur_start_ms,cur_end_ms,cur_prob_sum,cur_prob_n);
                cur_prob_sum=0;
                cur_prob_n=0;
            }
            const duration:usize=e_ms-|s_ms;
            if(cur_text.items.len==0) cur_start_ms=s_ms+@as(u32,@intCast(unit*duration/@max(1,units)));
            if(!continuation) unit+=1;
            cur_end_ms=if(units<2) e_ms else s_ms+@as(u32,@intCast(unit*duration/units));
            if(offset==0 or cur_prob_n==0){cur_prob_sum+=prob;cur_prob_n+=1;}
            try cur_text.appendSlice(allocator,fragment);
            offset=end;
        }'''+s[j:]
s+='''
test "multi-scalar tokens yield individual CJK timings" {
    const a=std.testing.allocator;
    const pieces=try a.alloc([]u8,1);
    pieces[0]=try a.dupe(u8,"你好。");
    var tok=try tok_mod.Tokenizer.initFromTokens(a,pieces,64);
    defer tok.deinit(a);
    const words=try groupTokensIntoWords(a,&tok,&.{0},&.{1},&.{0},&.{6},0,120,"zh");
    defer {for(words) |w| w.deinit(a);a.free(words);}
    try std.testing.expectEqual(2,words.len);
    try std.testing.expectEqualStrings("好。",words[1].text);
    try std.testing.expectEqual(words[0].end_ms,words[1].start_ms);
}
'''
open(p,'w').write(s)
