const std=@import("std");
const audio=@import("audio");
pub fn main(init:std.process.Init)!void{
 const a=std.heap.page_allocator;
 var args=std.process.Args.Iterator.init(init.minimal.args);
 _=args.skip();
 while(args.next())|path|{
 const data=try std.Io.Dir.cwd().readFileAlloc(init.io,path,a,.limited(512*1024*1024));
 defer a.free(data);
 var obj=audio.Audio.loadFromMemory(a,data) catch |e|{std.debug.print("{s} {s}\n",.{path,@errorName(e)});continue;};
 defer obj.deinit();
 for(obj.frames.items) |f|std.debug.print("{s} {d} {d} {d} {x}\n",.{path,f.sample_rate,f.channels,f.num_samples,std.hash.Wyhash.hash(0,f.data)});
 }
}
