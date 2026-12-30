from pathlib import Path
p=Path('src/model/MoonshineModel.zig')
s=p.read_text().replace('const std = @import("std");','const std = @import("std");\nconst ingest = @import("../audio/ingest.zig");')
i=s.index('        var list: std.ArrayList(Segment)',s.index('    pub fn transcribeSegments'))
j=s.index('    pub fn joinSegments',i)
s=s[:i]+'''        const result=try self.transcribeSource(a,.{.mono=samples},.{.remove_dc=false},bos,eos,budget,threads);
        return result.segments;
    }

    const Recording=struct { segments:[]Segment,duration_ms:u32 };

    pub fn transcribeSource(self:*const MoonshineModel,a:std.mem.Allocator,source:ingest.Source,pre:ingest.PreprocessOptions,bos:u32,eos:u32,budget:usize,threads:usize) !Recording {
        var stream=WindowDecoder{.a=a,.model=self,.bos=bos,.eos=eos,.budget=budget,.threads=threads};
        defer stream.pending.deinit(a);
        errdefer {
            for(stream.segments.items) |seg| seg.deinit(a);
            stream.segments.deinit(a);
        }
        try source.conditioned(a,pre,.{.ctx=&stream,.write=WindowDecoder.write});
        while (stream.pending.items.len!=0) try stream.advance();
        return .{.duration_ms=@intCast(stream.cursor/16),.segments=try stream.segments.toOwnedSlice(a)};
    }

    const WindowDecoder=struct {
        a:std.mem.Allocator,
        model:*const MoonshineModel,
        bos:u32,eos:u32,budget:usize,threads:usize,
        cursor:usize=0,
        pending:std.ArrayList(f32)=.empty,
        segments:std.ArrayList(Segment)=.empty,

        fn write(ctx:*anyopaque,block:[]const f32) !void {
            const self:*WindowDecoder=@ptrCast(@alignCast(ctx));
            var rest=block;
            // Keep the convolution stem's minimum suffix as lookahead, so
            // boundary() sees the same search interval as an owned slice.
            const capacity=max_samples+min_samples;
            while(rest.len!=0) {
                const n=@min(capacity-self.pending.items.len,rest.len);
                try self.pending.appendSlice(self.a,rest[0..n]);
                rest=rest[n..];
                if(self.pending.items.len==capacity) try self.advance();
            }
        }

        fn advance(self:*WindowDecoder) !void {
            var limit:usize=max_samples;
            while(true) {
                const size=boundary(self.pending.items,limit);
                const end=try std.math.add(usize,self.cursor,size);
                if(end/16>std.math.maxInt(u32)) return error.StreamTooLong;
                const result=try self.model.decodeWindow(self.a,self.pending.items[0..size],self.bos,self.eos,self.budget,self.threads);
                if(result.stop!=.eos) {
                    self.a.free(result.text);
                    if(size<2*min_samples) return if(result.stop==.limit) error.TokenLimitReached else error.RepetitionLoop;
                    limit=size/2;
                    continue;
                }
                if(result.text.len>0) {
                    errdefer self.a.free(result.text);
                    try self.segments.append(self.a,.{.id=@intCast(self.segments.items.len),.start_ms=@intCast(self.cursor/16),.end_ms=@intCast(end/16),.text=result.text});
                } else self.a.free(result.text);
                self.cursor=end;
                const tail=self.pending.items[size..];
                std.mem.copyForwards(f32,self.pending.items[0..tail.len],tail);
                self.pending.items.len=tail.len;
                return;
            }
        }
    };

'''+s[j:]
p.write_text(s)
