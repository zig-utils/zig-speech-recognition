from pathlib import Path
p=Path('src/codecs/aac_decoder.zig')
s=p.read_text()
s=s.replace('const Mp4AudioTrack = struct {','''// Large seekable tables are addressed in the original file. The movie
// skeleton keeps just their FullBox headers. Each cursor owns one page.
const TableRef=struct{ header:usize, offset:u64, len:u64,file:*std.Io.File.Reader };
const Page=struct{bytes:[4096]u8=undefined,at:usize=0,used:usize=0};
const Table=struct{
    bytes:[]const u8=&.{},
    remote:?TableRef=null,
    len:usize=0,

    fn init(data:[]const u8,refs:[]const TableRef,header:usize,needed:u64) !Table {
        const len=std.math.cast(usize,needed) orelse return error.IndexTooLarge;
        for(refs)|ref|if(ref.header==header){
            if(needed>ref.len)return AudioError.TruncatedData;
            return .{.remote=ref,.len=len};
        };
        if(data.len<len)return AudioError.TruncatedData;
        return .{.bytes=data[0..len],.len=len};
    }

    fn int(self:Table,comptime T:type,at:usize,page:*Page) !T {
        const n=@sizeOf(T);
        if(at>self.len or n>self.len-at)return AudioError.TruncatedData;
        const ref=self.remote orelse return std.mem.readInt(T,self.bytes[at..][0..n],.big);
        if(at<page.at or at+n>page.at+page.used){
            page.at=at;
            page.used=@min(self.len-at,page.bytes.len);
            if(try ref.file.file.readPositionalAll(ref.file.io,page.bytes[0..page.used],ref.offset+at)!=page.used)return AudioError.TruncatedData;
        }
        return std.mem.readInt(T,page.bytes[at-page.at..][0..n],.big);
    }
};

const Mp4AudioTrack = struct {''')
for field in ['sample_sizes','stsc_entries','chunk_offsets']:
 s=s.replace(field+': []const u8 = &.{},',field+': Table=.{},')
i=s.index('    fn sampleSize(');j=s.index('    fn entry(',i)
s=s[:i]+'''    fn sampleSize(t:*const Mp4AudioTrack,i:usize,page:*Page) !usize {
        if(t.uniform_sample_size!=0)return t.uniform_sample_size;
        return switch(t.size_bits){
            4=>blk:{const pair=try t.sample_sizes.int(u8,i/2,page);break :blk if(i%2==0)pair>>4 else pair&15;},
            8=>try t.sample_sizes.int(u8,i,page),
            16=>try t.sample_sizes.int(u16,i*2,page),
            else=>try t.sample_sizes.int(u32,i*4,page),
        };
    }

'''+s[j:]
s=s.replace('const Mp4Iterator = struct {','''const Mp4Iterator = struct {
    offsets:Page=.{},
    chunks:Page=.{},
    sizes:Page=.{},''')
s=s.replace('std.mem.readInt(u64, t.chunk_offsets[pos..][0..8], .big)','try t.chunk_offsets.int(u64,pos,&self.offsets)').replace('std.mem.readInt(u32, t.chunk_offsets[pos..][0..4], .big)','try t.chunk_offsets.int(u32,pos,&self.offsets)')
for n in [0,4,8,12]:
 old='t.stsc_entries[self.entry + '+str(n)+' ..][0..4]' if n else 't.stsc_entries[0..4]'
 s=s.replace('std.mem.readInt(u32, '+old+', .big)','try t.stsc_entries.int(u32,'+('self.entry+'+str(n) if n else '0')+',&self.chunks)')
s=s.replace('const size = t.sampleSize(self.sample);','const size=try t.sampleSize(self.sample,&self.sizes);').replace('try std.testing.expectEqual(i + 1, track.sampleSize(i));','try std.testing.expectEqual(i+1,try track.sampleSize(i,&.{}));')
s=s.replace('end: usize, track: *Mp4AudioTrack) !void {','end: usize, track: *Mp4AudioTrack,refs:[]const TableRef) !void {')
s=s.replace('                if (needed > d.len - 12) return AudioError.TruncatedData;\n                track.sample_sizes = d[12..];','                track.sample_sizes=try Table.init(d[12..],refs,box.data_start,needed);')
s=s.replace('            if (count > table.len / width) return AudioError.TruncatedData;','            const tab=try Table.init(table,refs,box.data_start,@as(u64,count)*width);').replace('= table[0 .. count * width];','= tab;')
s=s.replace('fn parseTrakForAudio(data: []const u8, start: usize, end: usize)', 'fn parseTrakForAudio(data: []const u8, start: usize, end: usize,refs:[]const TableRef)').replace('ibox.box_end, &track);','ibox.box_end, &track,refs);').replace('try parseStbl(&table, 0, table.len, &track);','try parseStbl(&table, 0, table.len, &track,&.{});').replace('std.mem.readInt(u32, track.stsc_entries[8..12], .big)','try track.stsc_entries.int(u32,8,&.{})')
s=s.replace('fn audioTrack(movie: []const u8, selected: ?u64)', 'fn audioTrack(movie: []const u8, selected: ?u64,refs:[]const TableRef)').replace('parseTrakForAudio(movie, box.data_start, box.box_end)','parseTrakForAudio(movie, box.data_start, box.box_end,refs)').replace('try audioTrack(movie, sink.track_id);','try audioTrack(movie, sink.track_id,&.{});')
s=s.replace('    fn readIndex(self: *Mp4Stream,','''    // Retain only boxes used by track selection, edits and decoding. Skip
    // artwork and unrelated metadata in place, including on non-seekable input.
    fn movieChildren(self:*Mp4Stream,end:u64,dest:*std.ArrayList(u8),refs:*std.ArrayList(TableRef),depth:u8) anyerror!void {
        if(depth>6)return AudioError.InvalidHeader;
        const limit=16*1024*1024;
        while(self.position<end){
            if(end==math.maxInt(u64) and !try @import("../core/encoded.zig").more(self.input))break;
            if(end-self.position<8)return AudioError.TruncatedData;
            var b=try self.box();
            if(b.end==math.maxInt(u64))b.end=end;
            if(b.end>end or self.position>b.end)return AudioError.TruncatedData;
            const k=std.mem.readInt(u32,&b.kind,.big);
            const nested=switch(k){
                tag("trak"),tag("mdia"),tag("minf"),tag("stbl"),tag("edts"),tag("mvex")=>true,
                tag("tkhd"),tag("mdhd"),tag("hdlr"),tag("mvhd"),tag("elst"),tag("stsd"),tag("stsz"),tag("stz2"),tag("stco"),tag("co64"),tag("stsc"),tag("trex")=>false,
                else=>{try self.skipTo(b.end);continue;},
            };
            if(dest.items.len>limit-8)return error.IndexTooLarge;
            const pos=dest.items.len;
            try dest.appendSlice(self.a,&.{0,0,0,0});
            try dest.appendSlice(self.a,&b.kind);
            if(nested){
                try self.movieChildren(b.end,dest,refs,depth+1);
            }else{
                var n=b.end-self.position;
                const header:usize=switch(k){
                    tag("stsz"),tag("stz2")=>12,
                    tag("stco"),tag("co64"),tag("stsc")=>8,
                    else=>0,
                };
                if(self.file!=null and header!=0 and n>4096){
                    try refs.append(self.a,.{.header=pos+8,.offset=self.position+header,.len=n-header,.file=self.file.?});
                    n=header;
                }
                if(n>limit-dest.items.len)return error.IndexTooLarge;
                const buf=try dest.addManyAsSlice(self.a,@intCast(n));
                try self.input.readSliceAll(buf);
                self.position+=n;
                try self.skipTo(b.end);
            }
            std.mem.writeInt(u32,dest.items[pos..][0..4],@intCast(dest.items.len-pos),.big);
        }
    }

    fn tag(comptime name:*const [4]u8) u32 {
        return std.mem.readInt(u32,name,.big);
    }

    fn readIndex(self: *Mp4Stream,''')
s=s.replace('            try stream.readIndex(b.end, &movie);\n            const track = try audioTrack(movie.items, sink.track_id);','''            var refs:std.ArrayList(TableRef)=.empty;
            defer refs.deinit(a);
            const end=if(b.end==math.maxInt(u64) and file!=null)try file.?.getSize() else b.end;
            try stream.movieChildren(end,&movie,&refs,0);
            const track=try audioTrack(movie.items,sink.track_id,refs.items);''')
s+='''
test "seekable table pages cross boundaries without disturbing the media cursor" {
    const io=std.testing.io;
    var tmp=std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file=try tmp.dir.createFile(io,"index",.{.read=true});
    defer file.close(io);
    var bytes:[8192]u8=@splat(0);
    std.mem.writeInt(u32,bytes[4094..4098],998,.big);
    try file.writeStreamingAll(io,&bytes);
    var buf:[128]u8=undefined;
    var reader=file.reader(io,&buf);
    const table=try Table.init(&.{},&.{.{.file=&reader,.header=8,.offset=0,.len=bytes.len}},8,bytes.len);
    var page:Page=.{};
    try std.testing.expectEqual(0,try table.int(u32,0,&page));
    try std.testing.expectEqual(998,try table.int(u32,4094,&page));
    try std.testing.expectEqual(0,reader.logicalPos());
}
'''
p.write_text(s)
