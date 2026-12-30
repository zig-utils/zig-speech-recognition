from pathlib import Path

p=Path('src/decode/diarize.zig')
s=p.read_text().replace('    sums: std.ArrayList(Vector) = .empty,','    sums: std.ArrayList(Vector) = .empty,\n    weights:std.ArrayList(f32)=.empty,').replace('        self.sums.deinit(a);','        self.sums.deinit(a);\n        self.weights.deinit(a);')
i=s.index('        for (groups, 0..) |*group, i|');j=s.index('        for (labels) |*label|',i)
s=s[:i]+'''        // Rectangular Hungarian assignment. Unused recording identities
        // are columns at the new-speaker threshold, not mandatory clusters.
        const known=self.sums.items.len;
        const m=@min(limit,known+n);
        if(m<n or !math.isFinite(opts.merge_threshold)) return error.InvalidArgument;
        const Col=struct{row:usize=0,via:usize=0,used:bool=false,potential:f64=0,dist:f64=math.inf(f64)};
        const cols=try a.alloc(Col,m+1);
        defer a.free(cols);
        @memset(cols,.{});
        const dual=try a.alloc(f64,n+1);
        defer a.free(dual);
        @memset(dual,0);
        for(1..n+1) |row|{
            cols[0].row=row;
            for(cols) |*col| {col.used=false;col.dist=math.inf(f64);}
            var at:usize=0;
            while(cols[at].row!=0){
                cols[at].used=true;
                const r=cols[at].row;
                var delta=math.inf(f64);
                var next:usize=0;
                for(cols[1..],1..) |*col,k|{
                    if(col.used) continue;
                    const score=if(k<=known) similarity(&groups[r-1],&self.sums.items[k-1]) else opts.merge_threshold;
                    if(!math.isFinite(score)) return error.InvalidAudio;
                    const cost=-@as(f64,score)-dual[r]-col.potential;
                    if(cost<col.dist){col.dist=cost;col.via=at;}
                    if(col.dist<delta){delta=col.dist;next=k;}
                }
                for(cols) |*col| {
                    if(col.used){dual[col.row]+=delta;col.potential-=delta;}else col.dist-=delta;
                }
                at=next;
            }
            while(at!=0){
                const prev=cols[at].via;
                cols[at].row=cols[prev].row;
                at=prev;
            }
        }
        try self.sums.ensureTotalCapacity(a,m);
        try self.weights.ensureTotalCapacity(a,m);
        for(cols[1..],0..) |col,k| {
            if(col.row==0) continue;
            const id=if(k<known) k else self.sums.items.len;
            if(id==self.sums.items.len){
                self.sums.appendAssumeCapacity(@splat(0));
                self.weights.appendAssumeCapacity(0);
            }
            ids[col.row-1]=@intCast(id);
        }
        for(items,labels) |v,local|{
            const id=ids[local];
            const weight=&self.weights.items[id];
            weight.*=@min(weight.*+1,32);
            for(&self.sums.items[id],v) |*mean,value| mean.*+=(value-mean.*)/weight.*;
        }
'''+s[j:]
s=s.replace('    try clusterWindows(allocator, embeds[0..count], valid, opts);','''    var local=opts;
    if(speakers!=null and opts.num_speakers!=0){
        local.max_speakers=opts.num_speakers;
        local.num_speakers=0;
    }
    try clusterWindows(allocator, embeds[0..count], valid, local);''')
s+='''
test "joint assignment reserves a strong match and bounds old speaker evidence" {
    const a=std.testing.allocator;
    var bank=Speakers{};
    defer bank.deinit(a);
    var x:Speakers.Vector=@splat(0);
    x[0]=1;
    var y:Speakers.Vector=@splat(0);
    y[1]=1;
    const opts=DiarizeOptions{.num_speakers=2};
    var labels=[_]u32{0,0};
    try bank.assign(a,&.{x,x},&labels,opts);
    try std.testing.expectEqual(1,bank.sums.items.len);
    try bank.assign(a,&.{y,y},&labels,opts);
    try std.testing.expectEqual(2,bank.sums.items.len);
    var ambiguous:Speakers.Vector=@splat(0);
    ambiguous[0]=0.8;
    ambiguous[1]=0.6;
    labels=.{0,1};
    try bank.assign(a,&.{ambiguous,x},&labels,opts);
    try std.testing.expectEqualSlices(u32,&.{1,0},&labels);
    for(0..80) |_|{
        labels=.{0,0};
        try bank.assign(a,&.{x,x},&labels,opts);
    }
    try std.testing.expectEqual(32,bank.weights.items[0]);
}
'''
p.write_text(s)
p=Path('src/decode/Transcriber.zig')
s=p.read_text()
i=s.index('    const mid =',s.index('fn speakerAt('));j=s.index('fn splitTurns',i)
s=s[:i]+'''    // Weight evidence by intersection with the word. Ambiguous turns
    // (including ties) remain unknown.
    const lo=start-|offset;
    const hi=@max(lo+|1,end-|offset);
    var best:u32=diarize_mod.unknown_speaker;
    var weight:u32=0;
    const first=@min(lo/250,labels.len);
    const last=@min((hi+|249)/250,labels.len);
    for(first..last) |i|{
        const id=labels[i];
        if(id==diarize_mod.unknown_speaker) continue;
        var support:u32=0;
        for(first..last) |j| if(labels[j]==id){
            const cell:u32=@intCast(j*250);
            support+=@min(hi,cell+250)-|@max(lo,cell);
        };
        if(support>weight){weight=support;best=id;}
    }
    return if(weight>(hi-lo)/2) best else null;
}

// Use 375 ms of acoustic evidence every 250 ms.
'''+s[j:]
s=s.replace('(pcm.len + 7999) / 8000','(pcm.len + 3999) / 4000').replace('i * 500 -| 125','i * 250 -| 62').replace('i * 500 + 625','i * 250 + 313')
s+='''
test "speaker assignment preserves an interjection and leaves exact ties unknown" {
    const labels=[_]u32{0,1,0};
    try std.testing.expectEqual(@as(?u32,1),speakerAt(&labels,0,270,470));
    try std.testing.expect(speakerAt(&labels,0,150,350)==null);
}
'''
p.write_text(s)

