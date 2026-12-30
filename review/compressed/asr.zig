const s=@import("speech");
const std=@import("std");
pub fn main(init:std.process.Init)!void{
    const a=std.heap.page_allocator;
    var args=std.process.Args.Iterator.init(init.minimal.args);
    _=args.skip();
    while(args.next()) |path| {
        const mono=s.audio.ingest.loadMono16kFromFile(a,init.io,path,.{.remove_dc=false}) catch |e| {std.debug.print("{s} {s}\n",.{path,@errorName(e)});continue;};
        defer mono.deinit(a);
        std.debug.print("{s} {d} {d} {d} {x}\n",.{path,mono.original_sample_rate,mono.original_channels,mono.samples.len,std.hash.Wyhash.hash(0,std.mem.sliceAsBytes(mono.samples))});
    }
}
