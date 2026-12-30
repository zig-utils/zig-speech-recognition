const std=@import("std");
const speech=@import("speech");
const d=speech.decode.diarize;
pub fn main(init:std.process.Init)!void{
 const a=std.heap.page_allocator;
 for([_][]const u8{"one","dan","two","rapid"})|name|{
 const path=try std.fmt.allocPrint(a,"review/fix4/{s}.wav",.{name});
 const pcm=try speech.audio.ingest.loadMono16kFromFile(a,init.io,path,.{});
 defer pcm.deinit(a);
 const spans=try a.alloc(d.SegmentSpan,pcm.samples.len/4000);
 for([_]usize{62,375,500,625,750})|extra|{
 for(spans,0..)|*span,i|span.*=.{.start_ms=@intCast(i*250-|extra),.end_ms=@intCast(@min(pcm.samples.len/16,i*250+250+extra))};
 for([_]f32{0.86,0.8,0.75,0.70,0.65})|threshold|{
 const labels=try d.diarizeWindow(a,pcm.samples,spans,.{.merge_threshold=threshold},null);
 defer a.free(labels);
 std.debug.print("{s} {d} {d:.2} ",.{name,extra,threshold});
 for(labels)|l|std.debug.print("{c}",.{if(l>25)@as(u8,'-') else @as(u8,@intCast(l+65))});
 std.debug.print("\n",.{});
 }
 }
 }
}
