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
    try run("two -5 degrees", &.{ "two", "-", "5", "degrees" }, false);
    try run("pay −5 today", &.{ "pay", "−", "5", "today" }, false);
    try run("say \"hello\" now", &.{ "say", "\"", "hello", "\"", "now" }, false);
    try run("cost ₹5 today", &.{ "cost", "₹", "5", "today" }, false);
    try run("foo+bar@example.com ok", &.{ "foo", "+", "bar", "@", "example", ".", "com", "ok" }, false);
    try run("user_name ok", &.{ "user", "_", "name", "ok" }, false);
    try run("https://a.org", &.{ "https", ":", "/", "/", "a", ".", "org" }, false);
    try run("one … two", &.{ "one", "…", "two" }, false);
    try run("call (555) 0123", &.{ "call", "(", "555", ")", "0123" }, false);
    try run("I’m ok", &.{ "I", "’", "m", "ok" }, false);
    try run("l’école ouvre", &.{ "l", "’", "école", "ouvre" }, false);
    try run("привет-мир тут", &.{ "привет", "-", "мир", "тут" }, false);
    try run("é here", &.{ "e", "́", "here" }, false);
    try run("café open", &.{ "ca", "fé", "open" }, false);
    try run("日本語。", &.{ "日", "本", "語", "。" }, false);
    try run("go 👍🏽 now", &.{ "go", "👍", "🏽", "now" }, false);
    try run("🇺🇸 flag", &.{ "🇺", "🇸", "flag" }, false);
    try run("👩‍💻 works", &.{ "👩", "‍", "💻", "works" }, false);
    try run("two «oui» ici", &.{ "two", "«", "oui", "»", "ici" }, false);
    try run("1 234,50 €", &.{ "1", " ", "234", ",", "50", "€" }, false);
    try run("10°C today", &.{ "10", "°", "C", "today" }, false);
    try run("A+ B-", &.{ "A", "+", "B", "-" }, false);
    try run("C++ code", &.{ "C", "+", "+", "code" }, false);
    try run("R&D works", &.{ "R", "&", "D", "works" }, false);
    try run("a <3 b", &.{ "a", "<3", "b" }, false);
    try run("a -> b", &.{ "a", "->", "b" }, false);
    try run("a --> b", &.{ "a", "-->", "b" }, false);
    try run("[music] hello", &.{ "[", "music", "]", "hello" }, false);
    try run("fine.Next please", &.{ "fine", ".", "Next", "please" }, false);
    try run("hello,world", &.{ "hello", ",", "world" }, false);
    try run("red blue green end", &.{ "red ", "blue green", "end" }, false);
    try run("12:30 p.m.", &.{ "12", ":", "30", "p", ".", "m", "." }, false);
    try run("555‑1234 call", &.{ "555", "‑", "1234", "call" }, false);
    try run("10–20 now", &.{ "10", "–", "20", "now" }, false);
    try run("foo. \"hi\"", &.{ "foo", ".", "\"", "hi", "\"" }, false);
    try run("A #topic ok", &.{ "A", "#", "topic", "ok" }, false);
    try run("hi @alice now", &.{ "hi", "@", "alice", "now" }, false);
    try run("e.g. hello", &.{ "e", ".", "g", ".", "hello" }, false);
}
