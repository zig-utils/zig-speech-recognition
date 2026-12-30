from pathlib import Path
p=Path('src/audio/ingest.zig')
s=p.read_text()
i=s.index('        const input = self.input;',s.index('    fn decodeReader('))
s=s[:i]+'''        if(target)|t|if(t.cancelled)|flag|{
            var buffer:[32768]u8=undefined;
            var guard=Checked{.input=self.input,.flag=flag,.reader=.{.buffer=&buffer,.seek=0,.end=0,.vtable=&.{.stream=Checked.stream}}};
            var source=self;
            source.input=&guard.reader;
            return source.decodeBody(a,reader,opts,target) catch |err|{
                if(flag.load(.acquire))return error.Cancelled;
                return err;
            };
        };
        return self.decodeBody(a,reader,opts,target);
    }

    // Check at source boundaries as well as at PCM delivery. Container
    // parsers can skip arbitrarily many metadata bytes before the first frame.
    const Checked=struct{
        input:*std.Io.Reader,
        flag:*const std.atomic.Value(bool),
        reader:std.Io.Reader,
        fn stream(r:*std.Io.Reader,w:*std.Io.Writer,limit:std.Io.Limit)std.Io.Reader.StreamError!usize{
            const self:*Checked=@fieldParentPtr("reader",r);
            if(self.flag.load(.acquire))return error.ReadFailed;
            return self.input.stream(w,.limited(limit.minInt(32768)));
        }
    };

    fn decodeBody(self: ReaderSource, a: std.mem.Allocator, reader: ?*std.Io.File.Reader, opts: PreprocessOptions, target: ?MonoSink) anyerror!MonoAudio16k {
'''+s[i:]
s+=r'''
test "cancellation stops WebM metadata skipping before the next source transfer" {
    const Input=struct{
        reader:std.Io.Reader,
        cancel:std.atomic.Value(bool)=.init(false),
        calls:usize=0,
        fn read(r:*std.Io.Reader,w:*std.Io.Writer,limit:std.Io.Limit)std.Io.Reader.StreamError!usize{
            const self:*@This()=@fieldParentPtr("reader",r);
            self.calls+=1;
            const bytes="\x1a\x45\xdf\xa3\x10\x30\x00\x00webm";
            if(self.calls>1)return error.EndOfStream;
            self.cancel.store(true,.release);
            return w.write(limit.slice(bytes));
        }
        fn write(_: *anyopaque,_:[]const f32) !void {return error.UnexpectedSamples;}
    };
    var buf:[64]u8=undefined;
    var input=Input{.reader=.{.buffer=&buf,.seek=0,.end=0,.vtable=&.{.stream=Input.read}}};
    const source=Source{.reader=.{.input=&input.reader,.io=std.testing.io}};
    try std.testing.expectError(error.Cancelled,source.stream(std.testing.allocator,.{.ctx=&input,.write=Input.write,.cancelled=&input.cancel}));
    try std.testing.expectEqual(1,input.calls);
}
'''
p.write_text(s)
