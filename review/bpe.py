p='src/model/tokenizer.zig';s=open(p).read();i=s.index('    pub fn encode(self:')
s=s[:i]+'''    const Link=struct{prev:usize,next:usize};
    const Pair=struct {
        rank:u32,left:usize,right:usize,end:usize,
        fn order(_:void,a:Pair,b:Pair) std.math.Order {
            return if(a.rank==b.rank) std.math.order(a.left,b.left) else std.math.order(a.rank,b.rank);
        }
    };
    const Heap=std.PriorityQueue(Pair,void,Pair.order);
    fn enqueue(self:*const Tokenizer,a:std.mem.Allocator,heap:*Heap,links:[]Link,part:[]const u8,i:usize) !void {
        if(i>=part.len) return;
        const j=links[i].next;
        if(j>=part.len) return;
        const end=links[j].next;
        if(end-i>self.max_piece_len) return;
        const rank=self.piece_to_id.get(part[i..end]) orelse return;
        try heap.push(a,.{.rank=rank,.left=i,.right=j,.end=end});
    }

    fn encodeLong(self:*const Tokenizer,a:std.mem.Allocator,part:[]const u8,out:*std.ArrayList(u32)) !void {
        const links=try a.alloc(Link,part.len);
        defer a.free(links);
        var heap:Heap=.empty;
        defer heap.deinit(a);
        for(links,0..) |*link,i| link.*=.{.prev=if(i==0) part.len else i-1,.next=i+1};
        for(0..part.len-1) |i| try self.enqueue(a,&heap,links,part,i);
        while(heap.pop()) |pair| {
            // An adjacent merge invalidates a queued pair. Endpoints only
            // move forward, so stale entries never need a heap search.
            const i=pair.left;
            const j=pair.right;
            if(links[i].next!=j or links[j].next!=pair.end) continue;
            links[i].next=pair.end;
            links[j].next=0;
            if(pair.end<part.len) links[pair.end].prev=i;
            try self.enqueue(a,&heap,links,part,links[i].prev);
            try self.enqueue(a,&heap,links,part,i);
        }
        var i:usize=0;
        while(i<part.len):(i=links[i].next) try out.append(a,self.piece_to_id.get(part[i..links[i].next]) orelse return error.UnmappedByte);
    }

'''+s[i:]
s=s.replace('            try bounds.resize(allocator, n + 1);','''            if(n>64) {
                try self.encodeLong(allocator,part,&out);
                continue;
            }
            try bounds.resize(allocator, n + 1);''')
i=s.index('        "<<",');j=s.index('        "♪",',i)
s=s[:i]+'''        "<<",">>","<<<",">>>","--","---","-(","-[","('","(\\\"","((","))","(((",")))","[[","]]","{{","}}","♪♪","♪♪♪",
'''+s[j:]
i=s.index('    var list: std.ArrayList(u32)',s.index('fn buildNonSpeechTokens'))
s=s[:i]+'''    for([_][]const u8{" -"," '"}) |piece| if(map.get(piece)) |id| try set.put(id,{});
    // A split musical symbol shares the U+26xx prefix. Suppress the
    // actual first BPE token for each spelling, including the space form.
    const temp=Tokenizer{.tokens=tokens,.special=special,.piece_to_id=map.*,.non_speech_tokens=&.{},.max_piece_len=4};
    for([_][]const u8{"♩","♪","♫","♬","♭","♮","♯"}) |sym| {
        pref_buf[0]=' ';
        @memcpy(pref_buf[1..4],sym);
        for(0..2) |start| {
            const ids=temp.encode(allocator,pref_buf[start..4]) catch |err| switch(err) {error.UnmappedByte=>continue,else=>return err};
            defer allocator.free(ids);
            if(ids.len!=0) try set.put(ids[0],{});
        }
    }

'''+s[i:]
s+='''
test "long BPE merges preserve rank and leftmost tie order" {
    const a=std.testing.allocator;
    const pieces=try a.alloc([]u8,6);
    for(pieces,[_][]const u8{"a","aa","aaaa","'"," -"," '"}) |*p,word| p.*=try a.dupe(u8,word);
    var tok=try Tokenizer.initFromTokens(a,pieces,64);
    defer tok.deinit(a);
    const ids=try tok.encode(a,"a"**1027);
    defer a.free(ids);
    try std.testing.expectEqual(258,ids.len);
    for(ids[0..256]) |id| try std.testing.expectEqual(2,id);
    try std.testing.expectEqualSlices(u32,&.{1,0},ids[256..]);
    try std.testing.expect(std.mem.indexOfScalar(u32,tok.non_speech_tokens,3)==null);
    try std.testing.expect(std.mem.indexOfScalar(u32,tok.non_speech_tokens,4)!=null);
}
'''
open(p,'w').write(s)
p='src/decode/hotwords.zig';s=open(p).read();i=s.index('    // Keys');j=s.index('    max_prefix:',i);s=s[:i]+'''    const Node=struct {
        edges:std.AutoHashMapUnmanaged(u32,usize)=.empty,
        next:Set=.empty,
        fail:usize=0,
    };
    nodes:[]Node,
'''+s[j:]
s=s.replace('        const addUnique = struct {','''        var seen=std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        const addUnique = struct {''').replace('fn push(a: std.mem.Allocator, list:', 'fn push(a: std.mem.Allocator, unique:*std.StringHashMap(void),list:').replace('if (enc.len == 0) {','if (enc.len == 0 or (try unique.getOrPut(std.mem.sliceAsBytes(enc))).found_existing) {').replace('addUnique(allocator, &seqs','addUnique(allocator,&seen,&seqs')
i=s.index('        var index =');j=s.index('    pub fn deinit',i)
s=s[:i]+'''        var nodes:std.ArrayList(Node)=.empty;
        errdefer {
            freeNodes(allocator,nodes.items);
            nodes.deinit(allocator);
        }
        try nodes.append(allocator,.{});
        var longest:usize=0;
        for(seqs.items) |seq| {
            longest=@max(longest,seq.len-1);
            var at:usize=0;
            for(seq,0..) |id,i| {
                try nodes.items[at].next.put(allocator,id,{});
                if(i+1==seq.len) break;
                const entry=try nodes.items[at].edges.getOrPut(allocator,id);
                if(!entry.found_existing){
                    entry.value_ptr.*=nodes.items.len;
                    at=nodes.items.len;
                    try nodes.append(allocator,.{});
                } else at=entry.value_ptr.*;
            }
        }
        // Breadth-first failure links avoid rehashing every suffix of every prefix.
        var queue:std.ArrayList(usize)=.empty;
        defer queue.deinit(allocator);
        try queue.append(allocator,0);
        var qi:usize=0;
        while(qi<queue.items.len):(qi+=1){
            const parent=queue.items[qi];
            var it=nodes.items[parent].edges.iterator();
            while(it.next()) |edge| {
                const child=edge.value_ptr.*;
                try queue.append(allocator,child);
                if(parent==0) continue;
                const f=advance(nodes.items,nodes.items[parent].fail,edge.key_ptr.*);
                nodes.items[child].fail=f;
                if(f!=0){
                    var inherited=nodes.items[f].next.keyIterator();
                    while(inherited.next()) |id| try nodes.items[child].next.put(allocator,id.*,{});
                }
            }
        }
        const owned=try seqs.toOwnedSlice(allocator);
        errdefer {
            for(owned) |seq| allocator.free(seq);
            allocator.free(owned);
        }
        return .{.sequences=owned,.nodes=try nodes.toOwnedSlice(allocator),.max_prefix=longest,.boost=boost};
    }

    fn advance(nodes:[]const Node,start:usize,id:u32) usize {
        var at=start;
        while(true) {
            if(nodes[at].edges.get(id)) |next| return next;
            if(at==0) return 0;
            at=nodes[at].fail;
        }
    }
    fn freeNodes(a:std.mem.Allocator,nodes:[]Node) void {
        for(nodes) |*node| {node.edges.deinit(a);node.next.deinit(a);}
    }

'''+s[j:];s=s.replace('        freeIndex(allocator, &self.prefixes);','        freeNodes(allocator,self.nodes);allocator.free(self.nodes);')
i=s.index('        const initial =');j=s.index('        var it = continuations',i)
s=s[:i]+'''        const initial=self.nodes[0].next;
        var at:usize=0;
        for(history[history.len-|self.max_prefix..]) |id| at=advance(self.nodes,at,id);
        const continuations:Set=if(at==0) .empty else self.nodes[at].next;
'''+s[j:]
s=s.replace('    var logits: [256]f32', '    try std.testing.expectEqual(258,trie.sequences.len);\n    var logits: [256]f32')
open(p,'w').write(s)
