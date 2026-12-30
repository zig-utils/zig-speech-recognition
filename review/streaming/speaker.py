from pathlib import Path
p=Path('src/decode/diarize.zig')
s=p.read_text()
i=s.index('/// Unvoiced spans')
j=s.index('    const n = segments.len;',i)
s=s[:i]+'''/// Match each local cluster to a persistent speaker by cosine similarity.
/// One centroid per speaker survives a window, regardless of recording length.
pub const Speakers=struct {
    const Vector=[EMBED_DIM]f32;
    sums:std.ArrayList(Vector)=.empty,

    pub fn deinit(self:*Speakers,a:std.mem.Allocator) void {
        self.sums.deinit(a);
    }

    fn similarity(x:*const Vector,y:*const Vector) f32 {
        return cosineSim(x,y)/@sqrt(@max(1e-20,cosineSim(x,x)*cosineSim(y,y)));
    }

    fn assign(self:*Speakers,a:std.mem.Allocator,items:[]const Vector,labels:[]u32,opts:DiarizeOptions) !void {
        const n=@as(usize,std.mem.max(u32,labels))+1;
        const groups=try a.alloc(Vector,n);
        defer a.free(groups);
        @memset(groups,@splat(0));
        for(items,labels) |v,id| for(&groups[id],v) |*sum,value| {sum.*+=value;};
        const ids=try a.alloc(u32,n);
        defer a.free(ids);
        const limit=if(opts.num_speakers>0)opts.num_speakers else @max(1,opts.max_speakers);
        for(groups,0..) |*group,i| {
            var best:?usize=null;
            var score:f32=-math.inf(f32);
            for(self.sums.items,0..) |*mean,k| {
                if(std.mem.indexOfScalar(u32,ids[0..i],@intCast(k))!=null) continue;
                const sim=similarity(mean,group);
                if(sim>score) { best=k; score=sim; }
            }
            if(self.sums.items.len<limit and (best==null or score<opts.merge_threshold)) {
                best=self.sums.items.len;
                try self.sums.append(a,@splat(0));
            }
            const index=best orelse return error.InvalidArgument;
            ids[i]=@intCast(index);
            for(&self.sums.items[index],group) |*sum,v| sum.*+=v;
        }
        for(labels) |*label| label.*=ids[label.*];
    }
};

'''+s[i:j]+'''    return diarizeWindow(allocator,pcm_16k,segments,opts,null);
}

pub fn diarizeWindow(allocator: std.mem.Allocator,pcm_16k:[]const f32,segments:[]const SegmentSpan,opts:DiarizeOptions,speakers:?*Speakers) ![]u32 {
'''+s[j:]
s=s.replace('    for (positions[0..count], valid)', '    if(speakers) |bank| try bank.assign(allocator,embeds[0..count],valid,opts);\n    for (positions[0..count], valid)')
p.write_text(s)
