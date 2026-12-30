const std = @import("std");
const s=@import("speech");
pub fn main(init:std.process.Init) !void {
const a=std.heap.page_allocator;
var m=(try s.model.MoonshineModel.loadFromFile(a,init.io,"review/ms/model.safetensors")).?;
defer m.deinit(a);
const samples=try std.Io.Dir.cwd().readFileAlloc(init.io,"review/ms/ref.pcm",a,.limited(2_000_000));defer a.free(samples);
const pcm=try a.alloc(f32,samples.len/2);defer a.free(pcm);
for (pcm,0..) |*v,i| v.*=@as(f32,@floatFromInt(std.mem.readInt(i16,samples[2*i..][0..2],.little)))/32768;
const result=try m.transcribeGreedy(a,pcm,1,2,100,4); defer a.free(result);
std.debug.print("{s}\n",.{result});
}
