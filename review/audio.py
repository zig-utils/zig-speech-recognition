p='src/audio/ingest.zig'
s=open(p).read()
i=s.index('    var loaded = audio.Audio')
j=s.index('/// Bulk',i)
s=s[:i]+'''    switch(audio.AudioFormat.fromMagicBytes(bytes)){
        .wav=>{
            var reader=audio.WavReader.fromMemory(allocator,bytes) catch return error.InvalidAudio;
            defer reader.deinit();
            return readFrames(allocator,&reader,reader.header.num_samples orelse return error.InvalidAudio,reader.header.sample_rate,bytes.len,opts);
        },
        .aiff=>{
            var reader=audio.AiffReader.fromMemory(allocator,bytes) catch return error.InvalidAudio;
            const rate=reader.header.sample_rate;
            if(!std.math.isFinite(rate) or rate<1 or rate>std.math.maxInt(u32))return error.InvalidAudio;
            return readFrames(allocator,&reader,reader.header.num_frames,@intFromFloat(rate),bytes.len,opts);
        },
        else=>{},
    }

    // Codecs whose public loader returns an owned frame can still be mixed
    // and resampled without materializing the entire source-rate mono signal.
    var loaded = audio.Audio.loadFromMemory(allocator, bytes) catch return error.InvalidAudio;
    defer loaded.deinit();
    var dst=try Sink.init(allocator,loaded.totalSamples(),loaded.sample_rate,loaded.channels);
    errdefer allocator.free(dst.output);
    defer dst.stream.deinit(allocator);
    for(loaded.frames.items)|*frame|try dst.write(allocator,frame);
    return dst.finish(allocator,opts);
}

fn readFrames(a:std.mem.Allocator,reader:anytype,count:u64,rate:u32,size:usize,opts:PreprocessOptions) !MonoAudio16k{
    const ch=reader.header.channels;
    if(ch==0 or ch>255 or count>size/ch)return error.InvalidAudio;
    var dst=try Sink.init(a,count,rate,@intCast(ch));
    errdefer a.free(dst.output);
    defer dst.stream.deinit(a);
    while(reader.readFrames(8192) catch return error.InvalidAudio)|f|{
        var frame=f;
        defer frame.deinit();
        try dst.write(a,&frame);
    }
    return dst.finish(a,opts);
}

const Sink=struct{
    stream:PcmStream,
    output:[]f32,
    used:usize=0,

    fn init(a:std.mem.Allocator,count:u64,rate:u32,channels:u8) !Sink{
        if(count==0 or rate==0 or channels==0)return error.InvalidAudio;
        const len=(@as(u128,count)*TARGET_SAMPLE_RATE+rate-1)/rate;
        if(len>std.math.maxInt(usize)/4 or len>max_audio_bytes)return error.InvalidAudio;
        const output=try a.alloc(f32,@intCast(len));
        errdefer a.free(output);
        return .{.output=output,.stream=.{.rate=rate,.channels=channels,.filter=if(rate!=TARGET_SAMPLE_RATE)try audio.processing.Resampler.init(a,rate,TARGET_SAMPLE_RATE,1,.best) else null}};
    }

    fn append(self:*Sink,data:[]const f32)!void{
        if(data.len>self.output.len-self.used)return error.InvalidAudio;
        @memcpy(self.output[self.used..][0..data.len],data);
        self.used+=data.len;
    }

    fn write(self:*Sink,a:std.mem.Allocator,frame:*const audio.AudioFrame)!void{
        var start:usize=0;
        while(start<frame.num_samples){
            const n:usize=@intCast(@min(8192,frame.num_samples-start));
            const mono=try self.stream.frames.addManyAsSlice(a,n);
            if(frame.is_planar and frame.channels>1){
                for(mono,0..)|*v,i|{
                    var sum:f32=0;
                    for(0..frame.channels)|c|sum+=frame.getSampleF32(start+i,@intCast(c));
                    v.*=sum/@as(f32,@floatFromInt(frame.channels));
                }
            }else{
                var slice=frame.*;
                slice.data=frame.data[start*frame.channels*frame.format.bytesPerSample()..];
                slice.num_samples=n;
                extractFrameToMono(&slice,mono);
            }
            try validateSamples(mono);
            if(self.stream.filter==null){
                try self.append(mono);
                self.stream.frames.clearRetainingCapacity();
            }else{
                const out=try self.stream.emit(a,false);
                defer a.free(out);
                try self.append(out);
            }
            start+=n;
        }
    }

    fn finish(self:*Sink,a:std.mem.Allocator,opts:PreprocessOptions)!MonoAudio16k{
        const tail=try self.stream.emit(a,true);
        defer a.free(tail);
        try self.append(tail);
        if(self.used!=self.output.len)return error.InvalidAudio;
        try validateSamples(self.output);
        applyPreprocess(self.output,opts);
        return .{.samples=self.output,.original_sample_rate=self.stream.rate,.original_channels=self.stream.channels};
    }
};

'''+s[j:]
s=s.replace('    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_audio_bytes));','''    const file=try std.Io.Dir.cwd().openFile(io,path,.{});
    defer file.close(io);
    const stat=try file.stat(io);
    if(stat.size>max_audio_bytes)return error.StreamTooLong;
    if(stat.size!=0 and stat.kind==.file){
        if(file.createMemoryMap(io,.{.len=@intCast(stat.size),.protection=.{.read=true,.write=false},.populate=false}))|map|{
            var mapped=map;
            defer mapped.destroy(io);
            return loadMono16kFromBytes(allocator,mapped.memory,opts);
        }else |_|{}
    }
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_audio_bytes));''')
s+='''
test "bounded stereo frame ingestion preserves sinc phase across blocks" {
    const a=std.testing.allocator;
    const n=33721;
    const pcm=try a.alloc(i16,n*2);
    defer a.free(pcm);
    for(pcm,0..)|*v,i|v.*=@intCast(@as(i32,@intCast(i%50000))-25000);
    const bytes=std.mem.sliceAsBytes(pcm);
    const ref=try fromRawS16Le(a,bytes,48000,2,.{.remove_dc=false});
    defer ref.deinit(a);
    var dst=try Sink.init(a,n,48000,2);
    defer dst.stream.deinit(a);
    defer a.free(dst.output);
    const frame=audio.AudioFrame.initFromData(a,bytes,n,.s16le,2,48000);
    try dst.write(a,&frame);
    const actual=try dst.finish(a,.{.remove_dc=false});
    for(ref.samples,actual.samples)|x,y|try std.testing.expectApproxEqAbs(x,y,1e-5);
    try std.testing.expect(dst.stream.frames.capacity<n);
}
'''
open(p,'w').write(s)
