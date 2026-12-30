from pathlib import Path
p=Path("src/audio/ingest.zig")
s=p.read_text().replace('pub const PreprocessOptions = struct {','''/// Dialogue honors a WAV speaker mask, drops LFE, favors front center
/// and follows the left channel during sustained stereo phase cancellation.
pub const Mix = union(enum){mean,dialogue,channel:u8};
pub const PreprocessOptions = struct {
    mix:Mix=.dialogue,''').replace('pub const MonoSink = struct {','pub const MonoSink = struct {\n    mix:Mix=.dialogue,')
s=s.replace('return self.stream(a, target);','return self.stream(a, .{.ctx=target.ctx,.write=target.write,.cancelled=target.cancelled,.mix=opts.mix});').replace('.ctx = &pre, .write = Conditioner.push,','.mix=opts.mix,.ctx = &pre, .write = Conditioner.push,')
s=s.replace('    channel_mask: u32 = 0,','''    channel_mask: u32 = 0,
    mix:Mix=.dialogue,
    stereo:Stereo=.{} ,''')
s=s.replace('var dst = Sink{ .allocator = a, .target = target };','var dst = Sink{ .allocator = a, .target = target, .mix=if(target)|t|t.mix else opts.mix };')
s=s.replace('var dst = Sink{ .allocator = allocator, .target = target };','var dst = Sink{ .allocator = allocator, .target = target, .mix=if(target)|t|t.mix else opts.mix };')
s=s.replace('.target = target, .mix=if(target)|t|t.mix else opts.mix','.target=target,.mix=target.mix',2)
s=s.replace('downmixS16(mono, rest[0 .. n * stride], f.channels);','try mixS16(mono,rest[0..n*stride],f.channels,dst.mix,&dst.stereo);')
s=s.replace('downmixF32(mono, block, channels);','try mixF32(mono,block,channels,self.mix,&self.stereo);')
s=s.replace('            if (frame.is_planar and frame.channels > 1) {','''            if(self.mix==.channel){
                const c=self.mix.channel;
                if(c>=frame.channels)return error.InvalidChannel;
                for(mono,0..)|*v,i|v.*=frame.getSampleF32(start+i,c);
            } else if(self.mix==.dialogue and self.channel_mask!=0 and frame.channels>2){
                for(mono,0..)|*v,i|{
                    var mask=self.channel_mask;
                    var sum:f32=0;
                    var scale:f32=0;
                    for(0..frame.channels)|c|{
                        const bit=@ctz(mask);
                        mask&=mask-1;
                        const w:f32=switch(bit){2=>1,3=>0,0,1=>0.5,else=>0.25};
                        sum+=w*frame.getSampleF32(start+i,@intCast(c));
                        scale+=w;
                    }
                    v.*=sum/@max(1,scale);
                }
            } else if (frame.is_planar and frame.channels > 1) {''')
s=s.replace('                extractFrameToMono(&slice, mono);\n            }','''                extractFrameToMono(&slice, mono);
            }
            if(frame.channels==2 and self.mix==.dialogue){
                for(mono,0..)|*v,i|v.*=self.stereo.protect(v.*,frame.getSampleF32(start+i,0));
            }''')
s=s.replace('    downmixS16(mono, bytes, channels);','    var stereo:Stereo=.{};\n    mixS16(mono,bytes,channels,opts.mix,&stereo) catch |err|{allocator.free(mono);return err;};').replace('    downmixF32(mono, pcm, channels);','    var stereo:Stereo=.{};\n    mixF32(mono,pcm,channels,opts.mix,&stereo) catch |err|{allocator.free(mono);return err;};')
i=s.index('fn downmixS16(')
s=s[:i]+'''const Stereo=struct {
    mid:f32=0,
    side:f32=0,
    // Estimate energy continuously, independent of input chunk boundaries.
    fn protect(self:*Stereo,m:f32,left:f32) f32 {
        const d=left-m;
        self.mid=self.mid*0.995+m*m;
        self.side=self.side*0.995+d*d;
        if(self.side<=1e-12 or self.side<100*self.mid)return m;
        return m+d*std.math.clamp(2-200*self.mid/self.side,0,1);
    }
};
fn mixS16(out:[]f32,bytes:[]const u8,ch:u8,mix:Mix,st:*Stereo) !void{
    if(mix==.channel){
        if(mix.channel>=ch)return error.InvalidChannel;
        for(out,0..)|*v,i|v.*=@as(f32,@floatFromInt(std.mem.readInt(i16,bytes[(i*ch+mix.channel)*2..][0..2],.little)))/32768;
        return;
    }
    downmixS16(out,bytes,ch);
    if(mix==.dialogue and ch==2){
        for(out,0..)|*v,i|v.*=st.protect(v.*,@as(f32,@floatFromInt(std.mem.readInt(i16,bytes[i*4..][0..2],.little)))/32768);
    }
}
fn mixF32(out:[]f32,data:[]const f32,ch:u8,mix:Mix,st:*Stereo) !void{
    if(mix==.channel){
        if(mix.channel>=ch)return error.InvalidChannel;
        for(out,0..)|*v,i|v.*=data[i*ch+mix.channel];
        return;
    }
    downmixF32(out,data,ch);
    if(mix==.dialogue and ch==2){
        for(out,0..)|*v,i|v.*=st.protect(v.*,data[i*2]);
    }
}

'''+s[i:]
s=s.replace('    phase_step: usize = 1,','    phase_step: usize = 1,\n    mix:Mix=.dialogue,\n    stereo:Stereo=.{},').replace('downmixS16(try self.frames.addManyAsSlice(a, 1), self.pending.items, channels);','try mixS16(try self.frames.addManyAsSlice(a, 1), self.pending.items, channels,self.mix,&self.stereo);').replace('downmixS16(try self.frames.addManyAsSlice(a, count), rest[0 .. count * stride], channels);','try mixS16(try self.frames.addManyAsSlice(a, count), rest[0 .. count * stride], channels,self.mix,&self.stereo);')
s+='''
test "stereo polarity cancellation and channel selection" {
    const data=[_]f32{0.75,-0.75,-0.25,0.25}**32;
    var out:[64]f32=undefined;
    var st:Stereo=.{};
    try mixF32(&out,&data,2,.dialogue,&st);
    for(out,0..)|v,i|try std.testing.expectEqual(data[i*2],v);
    try mixF32(&out,&data,2,.{.channel=1},&st);
    for(out,0..)|v,i|try std.testing.expectEqual(data[i*2+1],v);
    try mixF32(&out,&data,2,.mean,&st);
    for(out)|v|try std.testing.expectEqual(0,v);
}
'''
p.write_text(s)
