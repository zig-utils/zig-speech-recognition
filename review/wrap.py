p='src/export/formats.zig'
s=open(p).read()
i=s.index('fn appendWrappedCaption')
s=s[:i]+'''// The generated ranges distinguish zero-width marks and wide/full-width
// characters. Joined emoji and paired flags occupy a single display unit.
fn cells(cp:u21)usize{
    if(cp<128)return if(cp<32)0 else 1;
    const table=@embedFile("../display.dat");
    var lo:usize=0;
    var hi:usize=table.len/5;
    while(lo+1<hi){
        const mid=lo+(hi-lo)/2;
        if(std.mem.readInt(u32,table[mid*5..][0..4],.little)<=cp)lo=mid else hi=mid;
    }
    return table[lo*5+4];
}

fn captionUnit(text:[]const u8)!struct{bytes:usize,width:usize}{
    var len:usize=0;
    var width:usize=0;
    var join=false;
    var regional=false;
    while(len<text.len){
        const n=try std.unicode.utf8ByteSequenceLength(text[len]);
        if(n>text.len-len)return error.InvalidUtf8;
        const cp=try std.unicode.utf8Decode(text[len..][0..n]);
        const size=cells(cp);
        const flag=cp>=0x1f1e6 and cp<=0x1f1ff;
        if(len>0 and size!=0 and !join and !(regional and flag))break;
        width=@max(width,size);
        if(cp==0xfe0f or cp==0x20e3 or (regional and flag))width=2;
        regional=flag and !regional;
        join=cp==0x200d;
        len+=n;
    }
    return .{.bytes=len,.width=width};
}

'''+s[i:]
s=s.replace('        const width = try std.unicode.utf8CountCodepoints(word);','''        var width:usize=0;
        var scan=word;
        while(scan.len!=0){
            const unit=try captionUnit(scan);
            width+=unit.width;
            scan=scan[unit.bytes..];
        }''')
i=s.index('            const n = try std.unicode.utf8ByteSequenceLength(rest[0]);')
j=s.index('        }\n    }\n}',i)
s=s[:i]+'''            const unit=try captionUnit(rest);
            if(col!=0 and col+unit.width>max_cols){
                try out.append(a,'\\n');
                col=0;
            }
            try out.appendSlice(a,rest[0..unit.bytes]);
            rest=rest[unit.bytes..];
            col+=unit.width;
'''+s[j:]
s=s.replace('caption width measures scalars','caption width measures display cells').replace('café\\n你好世界','café\\n你好\\n世界').replace('こんにち\\nは世界','こん\\nにち\\nは世\\n界')
s+='''
test "caption wrapping preserves combining and joined emoji sequences" {
    const a=std.testing.allocator;
    var out:std.ArrayList(u8)=.empty;
    defer out.deinit(a);
    try appendWrappedCaption(a,&out,"e\\u{301}e\\u{301}👩🏽‍💻🇵🇹界",2);
    try std.testing.expectEqualStrings("e\\u{301}e\\u{301}\\n👩🏽‍💻\\n🇵🇹\\n界",out.items);
}
'''
open(p,'w').write(s)
