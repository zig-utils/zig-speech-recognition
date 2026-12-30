const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
fn run(text: []const u8, parts: []const []const u8, one: bool) !void {
    const words = try a.alloc(s.decode.align_mod.WordTiming, parts.len);
    defer a.free(words);
    for (parts, words, 0..) |part, *word, i| word.* = .{ .text = @constCast(part), .start_ms = @intCast(i * 100), .end_ms = @intCast(i * 100 + if (one and i == 0) @as(usize, 0) else 100), .probability = 0.8 };
    var segs = [_]s.Segment{.{ .id = 0, .text = @constCast(text), .speaker = 1, .start_ms = 0, .end_ms = 900, .words = words }};
    const tr = s.Transcript{ .text = @constCast(text), .language = @constCast("en"), .language_prob = 1, .duration_ms = 900, .processing_ms = 1, .rtf = 0.001, .segments = &segs };
    for ([_]s.OutputFormat{ .srt, .vtt, .ass, .html }) |fmt| {
        const out = try s.formats.renderWithOptions(a, tr, fmt, if (fmt == .ass) .{} else .{ .max_words_per_cue = 1, .max_line_width = 18 });
        defer a.free(out);
        const short = if (fmt == .html) out[std.mem.indexOf(u8, out, "<bdi").?..std.mem.indexOf(u8, out, "</bdi>").?] else if (fmt == .ass) out[std.mem.indexOf(u8, out, "Dialogue:").?..] else out;
        const escaped = try std.json.Stringify.valueAlloc(a, .{ text, @tagName(fmt), short }, .{});
        defer a.free(escaped);
        std.debug.print("{s}\n", .{escaped});
    }
}
pub fn main() !void {
    try run("hello (world)", &.{ "hello", "(", "world", ")" }, false);
    try run("one “two”", &.{ "one", "“", "two", "”" }, false);
    try run("Go！ 走：回家", &.{ "Go", "！", "走", "：", "回家" }, false);
    try run("cannot go", &.{ "can", "not", "go" }, false);
    try run("a b c", &.{ "ab", "c" }, false);
    try run("we can", &.{ "we", "can" }, true);
    try run("go now", &.{ "go", " ", "now" }, false);
    try run("alpha beta", &.{ "alpha", "beta" }, false);
    try run("café", &.{}, false);
    try run("दिल्ली नई", &.{}, false);
    try run("First line\nSecond", &.{}, false);
    try run("20% of $50", &.{ "20", "%", "of", "$", "50" }, false);
}
