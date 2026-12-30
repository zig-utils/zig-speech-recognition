const s=@import("speech");
const std=@import("std");
pub fn main(init:std.process.Init)!void{
    const a=std.heap.page_allocator;
    const mono=try s.audio.ingest.loadMono16kFromFile(a,init.io,"review/stereo.wav",.{.remove_dc=false});
    defer mono.deinit(a);
    std.debug.print("samples {d} end {d}\n",.{mono.samples.len,mono.samples[mono.samples.len-1]});
}
