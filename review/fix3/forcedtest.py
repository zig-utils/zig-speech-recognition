from pathlib import Path
p=Path("src/decode/stream.zig")
s=p.read_text()
i=s.index('    const tail = (try session.slideAt(');j=s.index('    defer a.free(tail);',i)
s=s[:i]+'''    // Even at a hard cut a later alignment cannot supersede a confirmed
    // boundary. The undecided word must still be visible on the next pass.
    var forced:std.ArrayList(u8)=.empty;
    defer forced.deinit(a);
    const tail=(try session.slideAt("hello again",1,&.{
        .{.text=tokens[0][1..],.start_ms=0,.end_ms=4000,.probability=1},
        .{.text=tokens[1][1..],.start_ms=4000,.end_ms=4800,.probability=1},
    },6000,&forced)).?;
    try std.testing.expectEqual(0,forced.items.len);
'''+s[j:]
p.write_text(s)
