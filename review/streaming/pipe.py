from pathlib import Path
p=Path('src/main.zig')
s=p.read_text()
i=s.index('const AudioInput =')
j=s.index('fn loadModelWithOptionalLora',i)
s=s[:i]+'''fn audioInput(app:*const AppContext,path:[]const u8) speech.audio.ingest.Source {
    if(std.mem.eql(u8,path,"-")) return .{.pipe=.{.file=std.Io.File.stdin(),.io=app.io}};
    return .{.file=.{.io=app.io,.path=path}};
}

'''+s[j:]
s=s.replace('const input = try audioInput(app, audio_path);','const input = audioInput(app, audio_path);').replace('        defer input.deinit(a);\n','').replace('    defer input.deinit(a);\n','').replace('input.source','input')
p.write_text(s)
p=Path('src/audio/ingest.zig')
s=p.read_text().replace('    file: struct { io: std.Io, path: []const u8 },','    file: struct { io: std.Io, path: []const u8 },\n    pipe: FileSource,').replace('            .file => |f| _ = try decodeFile','            .pipe => |f| _=try f.decodePipe(a,.{},target),\n            .file => |f| _ = try decodeFile')
s=s.replace('const FileSource = struct { file: std.Io.File, io: std.Io };','''pub const FileSource = struct {
    file:std.Io.File,
    io:std.Io,

    fn read(self:FileSource,dst:[]u8) !usize {
        return self.file.readStreaming(self.io,&.{dst}) catch |err| switch(err) {
            error.EndOfStream=>0,
            else=>return err,
        };
    }

    fn exact(self:FileSource,dst:[]u8) !void {
        var rest=dst;
        while(rest.len!=0) {
            const n=try self.read(rest);
            if(n==0) return error.InvalidAudio;
            rest=rest[n..];
        }
    }

    fn decodePipe(self:FileSource,a:std.mem.Allocator,opts:PreprocessOptions,target:?MonoSink) !MonoAudio16k {
        var scratch:[32768]u8=undefined;
        try self.exact(scratch[0..12]);
        if(audio.AudioFormat.fromMagicBytes(scratch[0..12])!=.wav) {
            // The container API requires random access to the encoded bytes.
            var input:std.ArrayList(u8)=.empty;
            defer input.deinit(a);
            try input.appendSlice(a,scratch[0..12]);
            while(true) {
                const n=try self.read(&scratch);
                if(n==0) break;
                if(input.items.len+n>256*1024*1024) return error.AudioTooLarge;
                try input.appendSlice(a,scratch[0..n]);
            }
            return decodeContainer(a,input.items,opts,null,target);
        }
        // Walk RIFF chunks without retaining metadata or waiting for EOF.
        var header:?audio.WavHeader=null;
        var extended:?u64=null;
        var remaining:u64=undefined;
        while(true) {
            var chunk:[8]u8=undefined;
            try self.exact(&chunk);
            const size:u64=std.mem.readInt(u32,chunk[4..8],.little);
            const id=chunk[0..4];
            if(std.mem.eql(u8,id,"data")) {
                remaining=if(size==std.math.maxInt(u32)) extended orelse std.math.maxInt(u64) else size;
                break;
            }
            const prefix:usize=@intCast(@min(size,40));
            try self.exact(scratch[0..prefix]);
            if(std.mem.eql(u8,id,"fmt ")) {
                if(size<16) return error.InvalidAudio;
                const code=std.mem.readInt(u16,scratch[0..2],.little);
                if(code==0xfffe and size<40) return error.InvalidAudio;
                header=.{
                    .format_code=if(code==0xfffe)std.mem.readInt(u16,scratch[24..26],.little) else code,
                    .channels=std.mem.readInt(u16,scratch[2..4],.little),
                    .sample_rate=std.mem.readInt(u32,scratch[4..8],.little),
                    .byte_rate=std.mem.readInt(u32,scratch[8..12],.little),
                    .block_align=std.mem.readInt(u16,scratch[12..14],.little),
                    .bits_per_sample=std.mem.readInt(u16,scratch[14..16],.little),
                    .data_size=0,.data_offset=0,.num_samples=null,
                };
            } else if(std.mem.eql(u8,id,"ds64") and size>=24) extended=std.mem.readInt(u64,scratch[8..16],.little);
            var skip=size+size%2-prefix;
            while(skip>0) {
                const n:usize=@intCast(@min(skip,scratch.len));
                try self.exact(scratch[0..n]);
                skip-=n;
            }
        }
        const fmt=header orelse return error.InvalidAudio;
        if(fmt.channels==0 or fmt.channels>255 or fmt.sample_rate==0) return error.InvalidAudio;
        const format=fmt.getSampleFormat() orelse return error.InvalidAudio;
        const stride=@as(usize,fmt.channels)*format.bytesPerSample();
        if(stride==0 or stride!=fmt.block_align) return error.InvalidAudio;
        var dst=Sink{.allocator=a,.target=target};
        defer dst.deinit();
        try dst.stream.configure(a,fmt.sample_rate,@intCast(fmt.channels));
        const unknown=remaining==std.math.maxInt(u64);
        var pending:usize=0;
        while(remaining>0) {
            const capacity:usize=@intCast(@min(remaining,scratch.len-pending));
            const n=try self.read(scratch[pending..][0..capacity]);
            if(n==0) {
                if(!unknown) return error.InvalidAudio;
                break;
            }
            remaining-=n;
            const size=pending+n;
            const complete=size-size%stride;
            const frame=audio.AudioFrame.initFromData(a,scratch[0..complete],complete/stride,format,@intCast(fmt.channels),fmt.sample_rate);
            try dst.write(&frame);
            pending=size-complete;
            std.mem.copyForwards(u8,scratch[0..pending],scratch[complete..size]);
        }
        if(pending!=0) return error.TruncatedPcmFrame;
        return dst.finish(opts);
    }
};''')
s=s.replace('    const stat = try file.stat(io);','    const stat = try file.stat(io);\n    if (stat.kind != .file) return (FileSource{.file=file,.io=io}).decodePipe(allocator,opts,target);')
p.write_text(s)
