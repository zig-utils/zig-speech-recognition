p='src/eval.zig'
s=open(p).read()
i=s.index('        if (parseNumberSpan(toks.items, ti))')
j=s.index('    return out.toOwnedSlice',i)
s=s[:i]+'''        if (!first) try out.append(allocator, ' ');
        first=false;
        const tok=toks.items[ti];
        const sign:?u8=if(std.mem.eql(u8,tok,"minus") or std.mem.eql(u8,tok,"negative"))'-' else if(std.mem.eql(u8,tok,"plus") or std.mem.eql(u8,tok,"positive"))'+' else null;
        const start=ti+@as(usize,@intFromBool(sign!=null));
        const span=if(start<toks.items.len)parseNumberSpan(toks.items,start) else null;
        const literal=start<toks.items.len and std.ascii.isDigit(toks.items[start][0]);
        if(span==null and !literal){
            try out.appendSlice(allocator,tok);
            ti+=1;
            continue;
        }
        if(sign)|c|try out.append(allocator,c);
        if(span)|num|{
            var buf:[32]u8=undefined;
            const digits=try std.fmt.bufPrint(&buf,"{d}",.{num.value});
            try out.appendSlice(allocator,digits);
            ti=num.next_idx;
            if(num.ordinal){
                try out.appendSlice(allocator,ordinalSuffix(num.value));
                continue;
            }
        }else{
            try out.appendSlice(allocator,toks.items[start]);
            ti=start+1;
        }
        // Keep each spoken decimal digit, including leading zeroes.
        if(ti+1<toks.items.len and std.mem.eql(u8,toks.items[ti],"point")){
            var end=ti+1;
            while(end<toks.items.len):(end+=1){
                const digit=toks.items[end];
                const value:u8=if(digit.len==1 and std.ascii.isDigit(digit[0])) digit[0] else if(std.mem.eql(u8,digit,"oh"))'0' else blk:{
                    const nw=lookupNumberWord(digit) orelse break;
                    if(nw.kind!=.unit)break;
                    break :blk @as(u8,@intCast(nw.val))+'0';
                };
                if(end==ti+1)try out.append(allocator,'.');
                try out.append(allocator,value);
            }
            if(end>ti+1)ti=end;
        }
    }
'''+s[j:]
s+='''
test "spoken signs and decimal digits match signed numeric literals" {
    const a=std.testing.allocator;
    try std.testing.expect((try evaluate(a,"negative ten","-10")).exact_match);
    try std.testing.expect((try evaluate(a,"plus three point one four","+3.14")).exact_match);
    try std.testing.expect((try evaluate(a,"minus twelve point oh five","-12.05")).exact_match);
    try std.testing.expect(!(try evaluate(a,"negative ten","10")).exact_match);
    try std.testing.expect((try evaluate(a,"a thousand and five","1005")).exact_match);
}
'''
open(p,'w').write(s)
