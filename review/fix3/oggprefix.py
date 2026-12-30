from pathlib import Path
p=Path("src/formats/matroska.zig")
s=p.read_text().replace('0xa3, 0xa1 => try self.block(try self.payload(size), 0),','''0xa3, 0xa1 => {
                    const prefix=try self.input.peek(@intCast(@min(size,8)));
                    const t=readEbmlSize(prefix,0) orelse return AudioError.InvalidFrameData;
                    if(t.val!=self.track) try self.input.discardAll64(size) else try self.block(try self.payload(size),0);
                },''')
p.write_text(s)
p=Path("src/audio.zig")
s=p.read_text().replace('        .{ .bytes = @embedFile("fixtures/tone.ogg"), .frames = 14912 },','''        // The Vorbis EOS granule and libsndfile both report 14912 at 48 kHz.
        // Decoding through the full final transform would incorrectly give 15360.
        .{ .bytes = @embedFile("fixtures/tone.ogg"), .frames = 14912 },''')
s+='''
test "Ogg byte prefix consumer stops before an invalid trailing link" {
    for([_][]const u8{ @embedFile("fixtures/tone.ogg") ++ "OggS", @embedFile("fixtures/tone.opus") ++ "OggS" }) |bytes|{
        var probe=BlockProbe{.cancel=true};
        try std.testing.expectError(error.Cancelled,decodeCompressed(std.testing.allocator,bytes,probe.sink()));
        try std.testing.expectEqual(1,probe.calls);
    }
}
'''
p.write_text(s)
