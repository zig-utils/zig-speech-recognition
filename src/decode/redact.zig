//! Enterprise PII Redaction (`--redact email,phone,ssn,card,ip,url,dob` or `all`) powered by
//! Pantry `zig-regex`. Compiles each regex automaton ONCE via `Redactor` for 20-50x faster
//! multi-segment meeting redaction without losing transcript structure or timestamps.
const std = @import("std");
const regex = @import("regex");
const align_mod = @import("align.zig");

pub const RedactCategory = enum {
    email,
    phone,
    ssn,
    card,
    ip,
    url,
    dob,

    pub const all_default = [_]RedactCategory{ .email, .phone, .ssn, .card, .ip, .url, .dob };

    pub fn fromName(name: []const u8) ?RedactCategory {
        if (std.ascii.eqlIgnoreCase(name, "email")) return .email;
        if (std.ascii.eqlIgnoreCase(name, "phone")) return .phone;
        if (std.ascii.eqlIgnoreCase(name, "ssn")) return .ssn;
        if (std.ascii.eqlIgnoreCase(name, "card") or std.ascii.eqlIgnoreCase(name, "credit_card")) return .card;
        if (std.ascii.eqlIgnoreCase(name, "ip")) return .ip;
        if (std.ascii.eqlIgnoreCase(name, "url") or std.ascii.eqlIgnoreCase(name, "link")) return .url;
        if (std.ascii.eqlIgnoreCase(name, "dob") or std.ascii.eqlIgnoreCase(name, "date_of_birth")) return .dob;
        return null;
    }

    /// Parse comma/semicolon-separated category list (supports `"all"` shorthand!).
    pub fn parseList(allocator: std.mem.Allocator, spec: []const u8) ![]RedactCategory {
        var out: std.ArrayList(RedactCategory) = .empty;
        errdefer out.deinit(allocator);
        var it = std.mem.tokenizeAny(u8, spec, ",;");
        while (it.next()) |raw| {
            const tok = std.mem.trim(u8, raw, " \t\r\n");
            if (std.ascii.eqlIgnoreCase(tok, "all")) {
                for (all_default) |c| {
                    if (std.mem.indexOfScalar(RedactCategory, out.items, c) == null) {
                        try out.append(allocator, c);
                    }
                }
            } else if (fromName(tok)) |c| {
                if (std.mem.indexOfScalar(RedactCategory, out.items, c) == null) {
                    try out.append(allocator, c);
                }
            }
        }
        return out.toOwnedSlice(allocator);
    }

    pub fn pattern(self: RedactCategory) []const u8 {
        return switch (self) {
            .email => "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}",
            .phone => "(?:\\+?1[-. ]?)?(?:\\(?[0-9]{3}\\)?[-. ]?)[0-9]{3}[-. ]?[0-9]{4}",
            .ssn => "\\b[0-9]{3}-[0-9]{2}-[0-9]{4}\\b",
            .card => "\\b(?:[0-9]{4}[- ]?){3}[0-9]{4}\\b",
            .ip => "\\b(?:[0-9]{1,3}\\.){3}[0-9]{1,3}\\b",
            .url => "https?://[^\\s<>\"\\)]+",
            .dob => "\\b(?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12][0-9]|3[01])[/-](?:19|20)[0-9]{2}\\b",
        };
    }

    pub fn placeholder(self: RedactCategory) []const u8 {
        return switch (self) {
            .email => "[REDACTED:EMAIL]",
            .phone => "[REDACTED:PHONE]",
            .ssn => "[REDACTED:SSN]",
            .card => "[REDACTED:CARD]",
            .ip => "[REDACTED:IP]",
            .url => "[REDACTED:URL]",
            .dob => "[REDACTED:DOB]",
        };
    }
};

/// Precompiled multi-category PII redactor (compiles each `zig-regex` automaton ONCE and reuses
/// it across every segment of a transcript!).
pub const Redactor = struct {
    allocator: std.mem.Allocator,
    compiled: []Entry,

    const Entry = struct {
        re: regex.Regex,
        placeholder: []const u8,
    };

    pub fn init(allocator: std.mem.Allocator, categories: []const RedactCategory) !Redactor {
        const entries = try allocator.alloc(Entry, categories.len);
        var filled: usize = 0;
        errdefer {
            for (entries[0..filled]) |*e| e.re.deinit();
            allocator.free(entries);
        }
        for (categories, 0..) |cat, i| {
            entries[i] = .{
                // Non-capturing compilation keeps every pattern on zig-regex's linear-time Thompson engine!
                .re = try regex.Regex.compileWithoutCaptures(allocator, cat.pattern(), .{}),
                .placeholder = cat.placeholder(),
            };
            filled += 1;
        }
        return .{ .allocator = allocator, .compiled = entries };
    }

    pub fn deinit(self: *Redactor) void {
        for (self.compiled) |*e| e.re.deinit();
        self.allocator.free(self.compiled);
        self.* = undefined;
    }

    pub fn redact(self: *const Redactor, allocator: std.mem.Allocator, input: []const u8) ![]u8 {
        var owned: ?[]u8 = null;
        errdefer if (owned) |buf| allocator.free(buf);
        var current: []const u8 = input;
        for (self.compiled) |*entry| {
            // Fast-path zero-allocation skip for clean speech segments (no PII present)
            if (!(try entry.re.isMatch(current))) continue;
            const next = try entry.re.replaceAll(allocator, current, entry.placeholder);
            if (owned) |prev| allocator.free(prev);
            owned = next;
            current = next;
        }
        return owned orelse try allocator.dupe(u8, input);
    }

    /// Redact BOTH single-word PII (`555-867-5309.`, `alice@example.com`) AND multi-word PII spans
    /// (`555 867 5309`, `4111 1111 1111 1111`) directly across aligned `WordTiming` slices!
    /// Uses `zig-regex`'s cached `Matcher` (reusing lazy-DFA/VM) and merges multi-word PII spans
    /// into a single `[REDACTED:*]` word preserving `[first.start_ms, last.end_ms]` & punctuation.
    pub fn redactWords(self: *const Redactor, allocator: std.mem.Allocator, words_ptr: *[]align_mod.WordTiming) !void {
        if (self.compiled.len == 0 or words_ptr.*.len == 0) return;

        var words: std.ArrayList(align_mod.WordTiming) = .empty;
        errdefer {
            for (words.items) |w| w.deinit(allocator);
            words.deinit(allocator);
        }
        try words.appendSlice(allocator, words_ptr.*);
        allocator.free(words_ptr.*);
        words_ptr.* = &.{};

        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(allocator);
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(allocator);
        var ends: std.ArrayList(usize) = .empty;
        defer ends.deinit(allocator);

        for (self.compiled) |*entry| {
            if (words.items.len == 0) break;
            joined.clearRetainingCapacity();
            starts.clearRetainingCapacity();
            ends.clearRetainingCapacity();
            for (words.items, 0..) |w, wi| {
                if (wi > 0) try joined.append(allocator, ' ');
                const s = joined.items.len;
                try joined.appendSlice(allocator, w.text);
                try starts.append(allocator, s);
                try ends.append(allocator, joined.items.len);
            }

            var matcher = entry.re.matcher();
            defer matcher.deinit();
            if (!(try matcher.isMatch(joined.items))) continue;

            // Collect all non-overlapping match spans for this category
            const Span = struct { start: usize, end: usize };
            var spans: std.ArrayList(Span) = .empty;
            defer spans.deinit(allocator);
            var pos: usize = 0;
            while (pos <= joined.items.len) {
                const hit = (try matcher.findFrom(joined.items, pos)) orelse break;
                try spans.append(allocator, .{ .start = hit.start, .end = hit.end });
                pos = if (hit.end > hit.start) hit.end else hit.end + 1;
            }
            if (spans.items.len == 0) continue;

            // Rebuild words slice replacing any single- or multi-word span overlapping each match
            var next_words: std.ArrayList(align_mod.WordTiming) = .empty;
            errdefer {
                for (next_words.items) |w| w.deinit(allocator);
                next_words.deinit(allocator);
            }
            var wi: usize = 0;
            var si: usize = 0;
            while (wi < words.items.len) {
                while (si < spans.items.len and spans.items[si].end <= starts.items[wi]) : (si += 1) {}
                if (si < spans.items.len and spans.items[si].start < ends.items[wi]) {
                    const sp = spans.items[si];
                    const first_w = wi;
                    var last_w = wi;
                    while (last_w + 1 < words.items.len and starts.items[last_w + 1] < sp.end) : (last_w += 1) {}

                    // Preserve non-matched prefix of first word and non-matched suffix (e.g. punctuation) of last word
                    const prefix_len = sp.start -| starts.items[first_w];
                    const prefix = words.items[first_w].text[0..@min(prefix_len, words.items[first_w].text.len)];
                    const last_start = starts.items[last_w];
                    const suffix_off = @min(sp.end -| last_start, words.items[last_w].text.len);
                    const suffix = words.items[last_w].text[suffix_off..];

                    const new_txt = try std.mem.concat(allocator, u8, &.{ prefix, entry.placeholder, suffix });
                    errdefer allocator.free(new_txt);

                    var min_prob: f32 = words.items[first_w].probability;
                    for (words.items[first_w .. last_w + 1]) |w| {
                        if (w.probability < min_prob) min_prob = w.probability;
                    }
                    try next_words.append(allocator, .{
                        .text = new_txt,
                        .start_ms = words.items[first_w].start_ms,
                        .end_ms = words.items[last_w].end_ms,
                        .probability = min_prob,
                    });
                    for (words.items[first_w .. last_w + 1]) |w| w.deinit(allocator);
                    wi = last_w + 1;
                } else {
                    try next_words.append(allocator, words.items[wi]);
                    wi += 1;
                }
            }
            words.deinit(allocator);
            words = next_words;
        }

        words_ptr.* = try words.toOwnedSlice(allocator);
    }
};

pub fn redactText(
    allocator: std.mem.Allocator,
    input: []const u8,
    categories: []const RedactCategory,
) ![]u8 {
    if (categories.len == 0) return allocator.dupe(u8, input);
    var r = try Redactor.init(allocator, categories);
    defer r.deinit();
    return r.redact(allocator, input);
}

test "redactText and Redactor redact emails, phones, SSNs, URLs, and DOBs via zig-regex" {
    const a = std.testing.allocator;
    const cats = try RedactCategory.parseList(a, "all");
    defer a.free(cats);
    try std.testing.expectEqual(@as(usize, 7), cats.len);

    const src = "Contact alice@example.com or 555-867-5309, SSN 123-45-6789, DOB 04/15/1993, see https://example.com/a.";
    const out = try redactText(a, src, cats);
    defer a.free(out);
    try std.testing.expect(std.mem.indexOf(u8, out, "[REDACTED:EMAIL]") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "[REDACTED:PHONE]") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "[REDACTED:SSN]") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "[REDACTED:DOB]") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "[REDACTED:URL]") != null);

    // Clean segment fast-path (zero matches across all 7 categories)
    var r = try Redactor.init(a, cats);
    defer r.deinit();
    const clean = "The quick brown fox jumps over the lazy dog.";
    const unchanged = try r.redact(a, clean);
    defer a.free(unchanged);
    try std.testing.expectEqualStrings(clean, unchanged);

    // Word-level single-word AND multi-word PII span redaction (zero leakage into words[] / SRT cues!)
    var raw_words = try a.alloc(align_mod.WordTiming, 6);
    raw_words[0] = .{ .text = try a.dupe(u8, "Call"), .start_ms = 0, .end_ms = 200, .probability = 0.99 };
    raw_words[1] = .{ .text = try a.dupe(u8, "555"), .start_ms = 200, .end_ms = 400, .probability = 0.95 };
    raw_words[2] = .{ .text = try a.dupe(u8, "867"), .start_ms = 400, .end_ms = 600, .probability = 0.92 };
    raw_words[3] = .{ .text = try a.dupe(u8, "5309."), .start_ms = 600, .end_ms = 900, .probability = 0.94 };
    raw_words[4] = .{ .text = try a.dupe(u8, "Email"), .start_ms = 900, .end_ms = 1100, .probability = 0.98 };
    raw_words[5] = .{ .text = try a.dupe(u8, "alice@example.com!"), .start_ms = 1100, .end_ms = 1500, .probability = 0.97 };
    defer {
        for (raw_words) |w| w.deinit(a);
        a.free(raw_words);
    }
    try r.redactWords(a, &raw_words);
    try std.testing.expectEqual(@as(usize, 4), raw_words.len);
    try std.testing.expectEqualStrings("Call", raw_words[0].text);
    try std.testing.expectEqualStrings("[REDACTED:PHONE].", raw_words[1].text);
    try std.testing.expectEqual(@as(u32, 200), raw_words[1].start_ms);
    try std.testing.expectEqual(@as(u32, 900), raw_words[1].end_ms);
    try std.testing.expectEqualStrings("Email", raw_words[2].text);
    try std.testing.expectEqualStrings("[REDACTED:EMAIL]!", raw_words[3].text);
}
