from pathlib import Path
p=Path("src/audio/ingest.zig")
s=p.read_text()
i=s.index('        input.toss(12);');j=s.index('    fn readPcm(',i)
s=s[:i]+'''        return readWave(a,input,opts,target);
    }

    fn skip(input:*std.Io.Reader,n:u64,target:?MonoSink) !void {
        var left=n;
        while(left>0){
            if(target)|t|try t.send(&.{});
            const part=@min(left,32768);
            try input.discardAll64(part);
            left-=part;
        }
    }

    fn readWave(a:std.mem.Allocator,input:*std.Io.Reader,opts:PreprocessOptions,target:?MonoSink) !MonoAudio16k {
        const riff=try input.take(12);
        if(!std.mem.eql(u8,riff[8..12],"WAVE"))return error.InvalidAudio;
        const unknown=std.math.maxInt(u32);
        const declared=std.mem.readInt(u32,riff[4..8],.little);
        var left:?u64=if(declared==unknown)null else if(declared>=4)declared-4 else return error.InvalidAudio;
        var dst=Sink{.allocator=a,.target=target};
        defer dst.deinit();
        var sample_format:?audio.SampleFormat=null;
        var extended:?u64=null;
        var payload=false;
        while(left==null or left.?!=0){
            if(target)|t|try t.send(&.{});
            if(left!=null and left.?<8)return error.InvalidAudio;
            var chunk:[8]u8=undefined;
            const n=try input.readSliceShort(&chunk);
            if(n==0 and left==null)break;
            if(n!=8)return error.InvalidAudio;
            const id=chunk[0..4];
            const data=std.mem.eql(u8,id,"data");
            var size:u64=std.mem.readInt(u32,chunk[4..8],.little);
            if(data and size==unknown){
                size=extended orelse if(left)|rem|rem-8 else std.math.maxInt(u64);
                extended=null;
            }
            const open=size==std.math.maxInt(u64) and left==null;
            if(!open and size>std.math.maxInt(u64)-9)return error.InvalidAudio;
            const total=if(open)0 else 8+size+size%2;
            if(left)|rem|{
                if(total>rem)return error.InvalidAudio;
                left=rem-total;
            }
            if(data){
                try feedPcm(&dst,input,sample_format orelse return error.InvalidAudio,size);
                payload=true;
                if(open)break;
                if(size%2!=0)try input.discardAll(1);
                continue;
            }
            var scratch:[40]u8=undefined;
            const prefix:usize=@intCast(@min(size,scratch.len));
            try input.readSliceAll(scratch[0..prefix]);
            if(std.mem.eql(u8,id,"fmt ")){
                if(sample_format!=null or size<16)return error.InvalidAudio;
                var code=std.mem.readInt(u16,scratch[0..2],.little);
                const channels=std.mem.readInt(u16,scratch[2..4],.little);
                const bits=std.mem.readInt(u16,scratch[14..16],.little);
                if(code==0xfffe){
                    if(size<40)return error.InvalidAudio;
                    const extension=std.mem.readInt(u16,scratch[16..18],.little);
                    if(extension<22 or extension>size-18)return error.InvalidAudio;
                    if(!std.mem.eql(u8,scratch[26..40],"\\x00\\x00\\x00\\x00\\x10\\x00\\x80\\x00\\x00\\xaa\\x00\\x38\\x9b\\x71"))return error.InvalidAudio;
                    code=std.mem.readInt(u16,scratch[24..26],.little);
                    const valid=std.mem.readInt(u16,scratch[18..20],.little);
                    if(valid==0 or valid>bits or (code!=1 and (code!=3 or valid!=bits)))return error.InvalidAudio;
                    // Valid PCM bits are left justified in the container.
                    const mask=std.mem.readInt(u32,scratch[20..24],.little);
                    if(mask!=0 and @popCount(mask)!=channels)return error.InvalidAudio;
                    dst.channel_mask=mask;
                }
                const fmt=audio.WavHeader{.format_code=code,.channels=channels,.bits_per_sample=bits,.sample_rate=std.mem.readInt(u32,scratch[4..8],.little),.byte_rate=std.mem.readInt(u32,scratch[8..12],.little),.block_align=std.mem.readInt(u16,scratch[12..14],.little),.data_size=0,.data_offset=0,.num_samples=null};
                if(channels==0 or channels>255 or fmt.sample_rate==0)return error.InvalidAudio;
                sample_format=fmt.getSampleFormat() orelse return error.InvalidAudio;
                if(@as(usize,channels)*sample_format.?.bytesPerSample()!=fmt.block_align)return error.InvalidAudio;
                try dst.stream.configure(a,fmt.sample_rate,@intCast(channels));
            } else if(std.mem.eql(u8,id,"ds64")){
                if(size<28 or payload)return error.InvalidAudio;
                const length=std.mem.readInt(u64,scratch[0..8],.little);
                if(length!=0 and length!=std.math.maxInt(u64)){
                    if(length<4+total)return error.InvalidAudio;
                    left=length-4-total;
                }
                extended=std.mem.readInt(u64,scratch[8..16],.little);
            } else if(std.mem.eql(u8,id,"LIST") and size>=4 and std.mem.eql(u8,scratch[0..4],"wavl"))return error.UnsupportedWaveList;
            try skip(input,size+size%2-prefix,target);
        }
        if(!payload)return error.InvalidAudio;
        return dst.finish(opts);
    }

'''.replace('\\\\x','\\x')+s[j:]
i=s.index('        const stride =',s.index('    fn readPcm('));j=s.index('        const unknown =',i)
s=s[:i]+'''        var dst=Sink{.allocator=a,.target=target};
        defer dst.deinit();
        try dst.stream.configure(a,rate,channels);
        try feedPcm(&dst,input,format,size);
        return dst.finish(opts);
    }

    fn feedPcm(dst:*Sink,input:*std.Io.Reader,format:audio.SampleFormat,size:u64) !void {
        const a=dst.allocator;
        const channels=dst.stream.channels;
        const rate=dst.stream.rate;
        const stride=@as(usize,channels)*format.bytesPerSample();
        if(stride==0 or stride>input.buffer.len)return error.InvalidAudio;
'''+s[j:]
s=s.replace('        return dst.finish(opts);\n    }\n};\n\nfn decodeContainer','    }\n};\n\nfn decodeContainer')
i=s.index('            var reader = audio.WavReader.fromMemory');j=s.index('        },',i)
s=s[:i]+'''            var input=std.Io.Reader.fixed(bytes);
            return ReaderSource.readWave(allocator,&input,opts,target) catch |err|switch(err){error.EndOfStream=>error.InvalidAudio,else=>err};
'''+s[j:]
s=s.replace('    consumer_error: ?anyerror = null,','    consumer_error: ?anyerror = null,\n    channel_mask:u32=0,')
s+=r'''
test "WAV payloads share one clock and reject malformed extensible GUIDs" {
    const a=std.testing.allocator;
    const bytes="RIFF\x32\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x02\x00\x00\x00\x00\x20data\x06\x00\x00\x00\x00\x40\x00\x60\x00\x20";
    const pcm=try loadMono16kFromBytes(a,bytes,.{.remove_dc=false});
    defer pcm.deinit(a);
    try std.testing.expectEqualSlices(f32,&.{0.25,0.5,0.75,0.25},pcm.samples);
    const ext="RIFF\x40\x00\x00\x00WAVEfmt \x28\x00\x00\x00\xfe\xff\x01\x00\x80\x3e\x00\x00\x00\xfa\x00\x00\x04\x00\x20\x00\x16\x00\x18\x00\x04\x00\x00\x00\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71data\x04\x00\x00\x00\x00\x00\x00\x40";
    var buf=ext.*;
    const sample=try loadMono16kFromBytes(a,&buf,.{.remove_dc=false});
    defer sample.deinit(a);
    try std.testing.expectEqualSlices(f32,&.{0.5},sample.samples);
    buf[59]=0;
    try std.testing.expectError(error.InvalidAudio,loadMono16kFromBytes(a,&buf,.{}));
}
'''
p.write_text(s)
