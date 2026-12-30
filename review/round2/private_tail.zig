const std = @import("std");
const s = @import("speech");
const a = std.testing.allocator;
test "redaction while a card is still being spoken" {
    const red = s.decode.redact;
    var r = try red.Redactor.init(a, &.{ .phone, .card });
    defer r.deinit();
    const first = try r.redact(a, "411111111111");
    defer a.free(first);
    const joined = try std.mem.concat(a, u8, &.{ first, " 1111" });
    defer a.free(joined);
    const live = try r.redact(a, joined);
    defer a.free(live);
    const full = try r.redact(a, "411111111111 1111");
    defer a.free(full);
    std.debug.print("\nprivate={s} live={s} full={s}\n", .{ first, live, full });
    try std.testing.expectEqualStrings(full, live);
}
