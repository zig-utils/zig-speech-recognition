const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
const print = std.debug.print;
pub fn main(init: std.process.Init) !void {
    var args = try init.minimal.args.iterateAllocator(a);
    defer args.deinit();
    _ = args.next();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args.next().?, a, .limited(100_000_000));
    defer a.free(bytes);
    var m = try s.model.ggml.loadFromBytesBorrowed(a, bytes);
    defer m.deinit(a);
    const samples = try std.Io.Dir.cwd().readFileAlloc(init.io, args.next().?, a, .limited(2_000_000));
    defer a.free(samples);
    const pcm = try a.alloc(f32, samples.len / 2);
    defer a.free(pcm);
    for (pcm, 0..) |*v, i| v.* = @as(f32, @floatFromInt(std.mem.readInt(i16, samples[2 * i ..][0..2], .little))) / 32768;
    var stream=s.StreamSession.init(a,&m,.{.silence_commit_ms=0});
    defer stream.deinit();
    for(0..3)|_|{
      var i:usize=0;
      while(i<pcm.len):(i+=16000){
        const t=std.Io.Clock.awake.now(init.io).nanoseconds;
        const u=try stream.pushPcm(pcm[i..@min(pcm.len,i+16000)]);
        defer u.deinit(a);
        print("{d} step={d} window={d} context={d} confirmed=[{s}] tentative={s}\n",.{u.audio_cursor_ms,@divTrunc(std.Io.Clock.awake.now(init.io).nanoseconds-t,1000000),stream.pcm_buf.items.len/16,stream.context_samples/16,u.confirmed_text,u.tentative_text});
      }
    }
    const u=try stream.flush();
    defer u.deinit(a);
    print("flush {s}\n",.{u.confirmed_text});
}
