from pathlib import Path
p=Path('src/audio/ingest.zig')
s=p.read_text().replace('decodeContainer(allocator, bytes, opts, null)','decodeContainer(allocator, bytes, opts, null, null)')
i=s.index('const FileSource')
s=s[:i]+'''/// A synchronous consumer. The slice is valid until write returns.
pub const MonoSink = struct {
    ctx: *anyopaque,
    write: *const fn (*anyopaque, []const f32) anyerror!void,

    pub fn send(self: MonoSink, samples: []const f32) !void {
        if (samples.len != 0) try self.write(self.ctx, samples);
    }
};

/// Input is borrowed throughout the call. No source-rate or target-rate
/// recording is owned by the streaming path.
pub const Source = union(enum) {
    file: struct { io: std.Io, path: []const u8 },
    bytes: []const u8,
    f32_pcm: struct { samples: []const f32, rate: u32, channels: u8 },
    s16le: struct { bytes: []const u8, rate: u32, channels: u8 },
    mono: []const f32,

    pub fn stream(self: Source, a: std.mem.Allocator, target: MonoSink) !void {
        switch (self) {
            .bytes => |data| _ = try decodeContainer(a,data,.{},null,target),
            .file => |f| _ = try decodeFile(a,f.io,f.path,.{},target),
            .mono => |samples| {
                var rest=samples;
                while (rest.len>0) {
                    const n=@min(8192,rest.len);
                    try validateSamples(rest[0..n]);
                    try target.send(rest[0..n]);
                    rest=rest[n..];
                }
            },
            .f32_pcm => |f| {
                if (f.channels==0 or f.rate==0 or f.samples.len==0) return error.InvalidAudio;
                if (f.samples.len % f.channels != 0) return error.TruncatedPcmFrame;
                var dst=Sink{.allocator=a,.target=target};
                defer dst.deinit();
                try Sink.writeCompressed(&dst,f.samples,.{.sample_rate=f.rate,.channels=f.channels});
                _=try dst.finish(.{});
            },
            .s16le => |f| {
                if (f.channels==0 or f.rate==0 or f.bytes.len==0) return error.InvalidAudio;
                const stride=@as(usize,f.channels)*2;
                if(f.bytes.len%stride!=0) return error.TruncatedPcmFrame;
                var dst=Sink{.allocator=a,.target=target};
                defer dst.deinit();
                try dst.stream.configure(a,f.rate,f.channels);
                var rest=f.bytes;
                while(rest.len!=0) {
                    const n=@min(8192,rest.len/stride);
                    const mono=try dst.stream.frames.addManyAsSlice(a,n);
                    downmixS16(mono,rest[0..n*stride],f.channels);
                    try dst.drain(false);
                    rest=rest[n*stride..];
                }
                _=try dst.finish(.{});
            },
        }
    }

    /// Language detection only consumes the first model window.
    pub fn prefix(self: Source, a: std.mem.Allocator, limit: usize) ![]f32 {
        const Head = struct {
            data: []f32,
            used: usize=0,
            fn write(ctx:*anyopaque, samples:[]const f32) !void {
                const head:*@This()=@ptrCast(@alignCast(ctx));
                const n=@min(samples.len,head.data.len-head.used);
                @memcpy(head.data[head.used..][0..n],samples[0..n]);
                head.used+=n;
                if(head.used==head.data.len) return error.PrefixComplete;
            }
        };
        var head=Head{.data=try a.alloc(f32,limit)};
        errdefer a.free(head.data);
        self.stream(a,.{.ctx=&head,.write=Head.write}) catch |err| if(err!=error.PrefixComplete) return err;
        const result=try a.realloc(head.data,head.used);
        applyPreprocess(result,.{});
        return result;
    }
};

'''+s[i:]
s=s.replace('opts: PreprocessOptions, source: ?FileSource)', 'opts: PreprocessOptions, source: ?FileSource, target: ?MonoSink)').replace('bytes.len, opts, source);','bytes.len, opts, source, target);')
s=s.replace('var dst = Sink{ .allocator = allocator };','var dst = Sink{ .allocator = allocator, .target = target };')
s=s.replace('else => return error.InvalidAudio,\n    };\n    return dst.finish(opts);','else => return dst.consumer_error orelse error.InvalidAudio,\n    };\n    return dst.finish(opts);',1)
s=s.replace('Sink.init(a, count, rate, @intCast(ch))','Sink.init(a, count, rate, @intCast(ch),target)').replace('Sink.init(a, n, 48000, 2)','Sink.init(a, n, 48000, 2,null)').replace('Sink.init(a, decoded.totalSamples(), decoded.sample_rate, decoded.channels)','Sink.init(a, decoded.totalSamples(), decoded.sample_rate, decoded.channels,null)')
s=s.replace('    expected: ?usize = null,','''    expected: ?usize = null,
    target: ?MonoSink = null,
    delivered: usize = 0,
    consumer_error: ?anyerror = null,''').replace('count: u64, rate: u32, channels: u8) !Sink','count: u64, rate: u32, channels: u8, target:?MonoSink) !Sink')
s=s.replace('if (len > max_audio_bytes)','if (len > std.math.maxInt(usize) or (target==null and len > max_audio_bytes))').replace('.expected = @intCast(len) };','.expected = @intCast(len), .target=target };').replace('        try self.output.ensureTotalCapacityPrecise', '        if(target==null) try self.output.ensureTotalCapacityPrecise')
s=s.replace('        if (n > (self.expected orelse max_audio_bytes)', '''        if (self.target) |target| {
            var left=n;
            while(left>0) {
                const size=@min(left,8192);
                try self.output.resize(self.allocator,size);
                self.stream.render(self.output.items);
                try validateSamples(self.output.items);
                target.send(self.output.items) catch |err| {
                    self.consumer_error=err;
                    return err;
                };
                self.delivered=try std.math.add(usize,self.delivered,size);
                left-=size;
            }
            // Even a downsampling block with no output can release old history.
            if(n==0) self.stream.render(&.{});
            return;
        }
        if (n > (self.expected orelse max_audio_bytes)''')
s=s.replace('        if (self.output.items.len == 0 or', '''        if(self.target!=null) {
            if(self.delivered==0 or (self.expected!=null and self.delivered!=self.expected.?)) return error.InvalidAudio;
            return .{.samples=&.{},.original_sample_rate=self.stream.rate,.original_channels=self.stream.channels};
        }
        if (self.output.items.len == 0 or''')
i=s.index('    const file = try std.Io.Dir.cwd().openFile',s.index('pub fn loadMono16kFromFile'))
s=s[:i]+'''    return decodeFile(allocator,io,path,opts,null);
}

fn decodeFile(allocator:std.mem.Allocator,io:std.Io,path:[]const u8,opts:PreprocessOptions,target:?MonoSink) !MonoAudio16k {
'''+s[i:]
s=s.replace('if (stat.size > max_audio_bytes)', 'if (stat.size > std.math.maxInt(usize) or (target==null and stat.size > max_audio_bytes))').replace('if (bytes.len == 0 or bytes.len > max_audio_bytes)', 'if (bytes.len == 0 or (source==null and bytes.len > max_audio_bytes))')
s=s.replace('opts, .{ .file = file, .io = io });','opts, .{ .file = file, .io = io }, target);').replace('        } else |_| {}\n    }\n    const bytes', '        } else |err| if(target!=null) return err;\n    }\n    const bytes',1).replace('    return loadMono16kFromBytes(allocator, bytes, opts);','    return decodeContainer(allocator, bytes, opts,null,target);')
i=s.index('    const inv: f32',s.index('pub fn fromRawS16Le'))
j=s.index('    var out: []f32',i)
k=s.index('pub fn fromPcmF32',j)
l=s.rindex('}',j,k)+1
s=s[:i]+'''    downmixS16(mono,bytes,channels);
'''+s[j:l]+'''

fn downmixS16(mono:[]f32, bytes:[]const u8,channels:u8) void {
    const n_frames=mono.len;
'''+s[i:j].rstrip()+'''
}'''+s[l:]
p.write_text(s)
