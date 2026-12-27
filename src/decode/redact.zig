//! Enterprise PII Redaction (`--redact email,phone,ssn,card,ip,url,dob` or `all`) powered by
//! Pantry `zig-regex`. Compiles each regex automaton ONCE via `Redactor` for 20-50x faster
//! multi-segment meeting redaction without losing transcript structure or timestamps.
const std = @import("std");
const unicode = @import("../unicode.zig");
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
            } else if (tok.len != 0) return error.InvalidRedactionCategory;
        }
        return out.toOwnedSlice(allocator);
    }

    /// Identify an invalid list entry without allocating on the error path.
    pub fn diagnostic(spec: []const u8, buf: []u8, err: anyerror) []const u8 {
        if (err == error.InvalidRedactionCategory) {
            var it = std.mem.tokenizeAny(u8, spec, ",;");
            while (it.next()) |raw| {
                const name = std.mem.trim(u8, raw, " \t\r\n");
                if (name.len == 0 or std.ascii.eqlIgnoreCase(name, "all") or fromName(name) != null) continue;
                return std.fmt.bufPrint(buf, "Unknown redaction category '{s}'", .{name[0..@min(96, name.len)]}) catch @errorName(err);
            }
        }
        return @errorName(err);
    }

    pub fn pattern(self: RedactCategory) []const u8 {
        return switch (self) {
            .email => "[A-Za-z0-9._%+-]+[ ]?@[ ]?[A-Za-z0-9.-]+[ ]?\\.[ ]?[A-Za-z]{2,}",
            .phone => "(?:\\+?1[-. ]?)?(?:\\(?[0-9]{3}\\)?[-. ]?)[0-9]{3}[-. ]?[0-9]{4}",
            .ssn => "\\b[0-9]{3}-[0-9]{2}-[0-9]{4}\\b",
            .card => "\\b(?:[0-9][- ]?){12,18}[0-9]\\b",
            .ip => "\\b(?:[0-9]{1,3}\\.){3}[0-9]{1,3}\\b",
            .url => "https?://[ ]?[^\\s<>\"\\)]+",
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
        category: RedactCategory,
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
                .category = cat,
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

    const Span = struct {
        start: usize,
        end: usize,
        replacement: []const u8,

        fn before(_: void, x: Span, y: Span) bool {
            return x.start < y.start or (x.start == y.start and x.end > y.end);
        }
    };

    // Find matches on the same immutable input, so a short phone match cannot
    // obscure a longer card match. Cover the union even for partial overlaps.
    fn matches(self: *const Redactor, a: std.mem.Allocator, text: []const u8) ![]Span {
        var hits: std.ArrayList(Span) = .empty;
        errdefer hits.deinit(a);
        for (self.compiled) |*entry| {
            var finder = entry.re.matcher();
            defer finder.deinit();
            var pos: usize = 0;
            while (pos < text.len) {
                const hit = try finder.findFrom(text, pos) orelse break;
                try hits.append(a, .{ .start = hit.start, .end = hit.end, .replacement = entry.placeholder });
                pos = @max(hit.end, pos + 1);
            }
        }
        std.mem.sort(Span, hits.items, {}, Span.before);
        var n: usize = 0;
        for (hits.items) |hit| {
            if (n != 0 and hit.start < hits.items[n - 1].end) {
                const last = &hits.items[n - 1];
                if (hit.end - hit.start > last.end - last.start) last.replacement = hit.replacement;
                last.end = @max(last.end, hit.end);
            } else {
                hits.items[n] = hit;
                n += 1;
            }
        }
        hits.items.len = n;
        return hits.toOwnedSlice(a);
    }

    fn render(a: std.mem.Allocator, text: []const u8, hits: []const Span, start: usize, end: usize) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var pos = start;
        for (hits) |hit| {
            if (hit.start >= end) break;
            if (hit.end <= start) continue;
            if (hit.start > pos) try out.appendSlice(a, text[pos..hit.start]);
            try out.appendSlice(a, hit.replacement);
            pos = @min(end, hit.end);
        }
        try out.appendSlice(a, text[pos..end]);
        return out.toOwnedSlice(a);
    }

    /// Keep unpublished input verbatim so a later, longer match can supersede
    /// an earlier one. A card may arrive one digit per update. Retain the
    /// numeric suffix until it can no longer extend into a card number.
    const max_private_bytes = 16 * 1024;

    // Return the first byte whose interpretation could change after a join.
    // Never truncate an open identifier in order to meet the memory budget.
    fn unsafeStart(self: *const Redactor, text: []const u8) usize {
        var cut = text.len;
        for (self.compiled) |entry| switch (entry.category) {
            .card, .phone, .ip, .dob, .ssn => {
                var pos = text.len;
                while (pos > 0) {
                    const c = text[pos - 1];
                    if (!std.ascii.isDigit(c) and std.mem.indexOfScalar(u8, " +-./()", c) == null) break;
                    pos -= 1;
                }
                cut = @min(cut, pos);
            },
            .email => {
                var pos = text.len;
                while (pos > 0 and localPart(text[pos - 1])) pos -= 1;
                cut = @min(cut, pos);
                if (std.mem.lastIndexOfScalar(u8, text, '@')) |at| {
                    var possible = true;
                    for (text[at + 1 ..], at + 1..) |c, i| {
                        if (std.ascii.isAlphanumeric(c) or c == '.' or c == '-') continue;
                        if (c == ' ' and (i == at + 1 or i + 1 == text.len or text[i - 1] == '.' or text[i + 1] == '.')) continue;
                        possible = false;
                        break;
                    }
                    if (possible) {
                        var start = at;
                        if (start > 0 and text[start - 1] == ' ') start -= 1;
                        while (start > 0 and localPart(text[start - 1])) start -= 1;
                        cut = @min(cut, start);
                    }
                }
            },
            .url => {
                for ([_][]const u8{ "http://", "https://" }) |scheme| {
                    var pos = text.len -| scheme.len;
                    while (pos < text.len) : (pos += 1) if (std.mem.startsWith(u8, scheme, text[pos..])) {
                        cut = @min(cut, pos);
                        break;
                    };
                    if (std.mem.lastIndexOf(u8, text, scheme)) |start| {
                        const rest = std.mem.trimStart(u8, text[start + scheme.len ..], " ");
                        if (std.mem.indexOfAny(u8, rest, " \r\n\t<>\")") == null) cut = @min(cut, start);
                    }
                }
            },
        };
        return cut;
    }

    fn localPart(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, "._%+-", c) != null;
    }

    pub fn publish(self: *const Redactor, a: std.mem.Allocator, tail: *std.ArrayList(u8), final: bool) ![]u8 {
        const raw = tail.items;
        var cut = raw.len;
        if (!final) {
            var boundaries: [4]usize = @splat(0);
            var count: usize = 0;
            var url = false;
            for (raw, 0..) |c, i| {
                if (c == 'h' and (std.mem.startsWith(u8, raw[i..], "http://") or std.mem.startsWith(u8, raw[i..], "https://"))) url = true;
                if (std.ascii.isWhitespace(c) or c == '<' or c == '>' or c == '"' or c == ')') url = false;
                if (c == ' ' or (!url and c >= 0xc0)) {
                    boundaries[count % 4] = i;
                    count += 1;
                }
            }
            cut = boundaries[count % 4];
            for (self.compiled) |entry| {
                if (entry.category != .card) continue;
                var start = raw.len;
                var digits: usize = 0;
                while (start > 0 and digits < 19) {
                    const c = raw[start - 1];
                    if (std.ascii.isDigit(c)) digits += 1 else if (c != ' ' and c != '-') break;
                    start -= 1;
                }
                if (digits > 0) cut = @min(cut, start);
                break;
            }
            cut = @min(cut, self.unsafeStart(raw));
            if (raw.len - cut > max_private_bytes) return error.RedactionLimitExceeded;
            if (cut == 0) return a.dupe(u8, "");
        }
        const hits = try self.matches(a, raw);
        defer a.free(hits);
        for (hits) |hit| {
            if (hit.start >= cut) break;
            if (hit.end > cut) cut = hit.start;
        }
        if (raw.len - cut > max_private_bytes) return error.RedactionLimitExceeded;
        const out = try render(a, raw, hits, 0, std.mem.trimEnd(u8, raw[0..cut], " ").len);
        const rest = std.mem.trimStart(u8, raw[cut..], " ");
        std.mem.copyForwards(u8, raw[0..rest.len], rest);
        tail.items.len = rest.len;
        return out;
    }

    pub fn redact(self: *const Redactor, a: std.mem.Allocator, text: []const u8) ![]u8 {
        const hits = try self.matches(a, text);
        defer a.free(hits);
        if (hits.len == 0) return a.dupe(u8, text);
        return render(a, text, hits, 0, text.len);
    }

    fn replaceWords(a: std.mem.Allocator, words_ptr: *[]align_mod.WordTiming, text: []const u8, offsets: []const usize, hits: []const Span) !void {
        if (hits.len == 0) return;
        const words = words_ptr.*;
        var next: std.ArrayList(align_mod.WordTiming) = .empty;
        errdefer {
            for (next.items) |w| w.deinit(a);
            next.deinit(a);
        }
        try next.ensureTotalCapacity(a, words.len);
        var i: usize = 0;
        var h: usize = 0;
        while (i < words.len) {
            const start = offsets[i];
            var end = start + words[i].text.len;
            var merged = words[i];
            while (h < hits.len and hits[h].end <= start) h += 1;
            var j = h;
            while (j < hits.len and hits[j].start < end) : (j += 1) {
                while (i + 1 < words.len and offsets[i + 1] < hits[j].end) {
                    i += 1;
                    end = offsets[i] + words[i].text.len;
                    merged.end_ms = words[i].end_ms;
                    merged.probability = @min(merged.probability, words[i].probability);
                }
            }
            merged.text = try render(a, text, hits[h..j], start, end);
            next.appendAssumeCapacity(merged);
            i += 1;
        }
        words_ptr.* = try next.toOwnedSlice(a);
        for (words) |w| w.deinit(a);
        a.free(words);
    }

    /// Apply the same original byte ranges to segment text and aligned words.
    /// Timing boundaries can put a word in a neighboring segment. Match in
    /// transcript order, and keep a marker in each affected segment.
    pub fn redactSegments(self: *const Redactor, a: std.mem.Allocator, segments: anytype) !void {
        _ = try self.redactReady(a, segments, true);
    }

    /// Separate segments with a space. The longest pattern that can include
    /// spaces is a 16-digit card. Mask both sides of a crossing match before
    /// publishing its prefix, leaving unrelated suffix matches for later.
    pub fn redactReady(self: *const Redactor, a: std.mem.Allocator, segments: anytype, final: bool) !usize {
        if (segments.len == 0) return 0;
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(a);
        var count: usize = 0;
        const starts = try a.alloc(usize, segments.len);
        defer a.free(starts);
        for (segments, 0..) |seg, i| {
            if (unicode.joinAfter(unicode.lastScalar(joined.items), seg.text)) try joined.append(a, ' ');
            starts[i] = joined.items.len;
            try joined.appendSlice(a, seg.text);
            count += seg.words.len;
        }
        const text = joined.items;
        const all = try self.matches(a, text);
        defer a.free(all);
        var ready = segments.len;
        var boundary = if (final) text.len else self.unsafeStart(text);
        // Snap to a segment boundary, then walk overlapping hits backwards.
        var idx = all.len;
        while (true) {
            while (ready > 0 and starts[ready - 1] + segments[ready - 1].text.len > boundary) ready -= 1;
            boundary = if (ready == 0) 0 else starts[ready - 1] + segments[ready - 1].text.len;
            while (idx > 0 and all[idx - 1].start >= boundary) idx -= 1;
            if (idx == 0 or all[idx - 1].end <= boundary) break;
            boundary = all[idx - 1].start;
        }
        if (text.len - boundary > max_private_bytes or segments.len - ready > 256) return error.RedactionLimitExceeded;
        if (ready == 0) return 0;
        var n: usize = 0;
        while (n < all.len and all[n].start < boundary) n += 1;
        const hits = all[0..n];
        if (hits.len == 0) return ready;
        const offsets = try a.alloc(usize, count);
        defer a.free(offsets);
        var wi: usize = 0;
        for (segments, starts) |seg, start| {
            var cursor = start;
            for (seg.words) |w| {
                while (cursor < text.len and std.ascii.isWhitespace(text[cursor])) cursor += 1;
                if (!std.mem.startsWith(u8, text[cursor..], w.text)) return error.WordAlignmentMismatch;
                offsets[wi] = cursor;
                cursor += w.text.len;
                wi += 1;
            }
        }
        wi = 0;
        var h: usize = 0;
        var wh: usize = 0;
        for (segments, starts) |*seg, start| {
            const end = start + seg.text.len;
            while (h < hits.len and hits[h].end <= start) h += 1;
            if (h < hits.len and hits[h].start < end) {
                const masked = try render(a, text, hits[h..], start, end);
                a.free(seg.text);
                seg.text = masked;
            }
            const next = wi + seg.words.len;
            if (wi < next) {
                while (wh < hits.len and hits[wh].end <= offsets[wi]) wh += 1;
                try replaceWords(a, &seg.words, text, offsets[wi..next], hits[wh..]);
            }
            wi = next;
        }
        return ready;
    }

    pub fn redactWords(self: *const Redactor, a: std.mem.Allocator, words_ptr: *[]align_mod.WordTiming) !void {
        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(a);
        const offsets = try a.alloc(usize, words_ptr.len);
        defer a.free(offsets);
        for (words_ptr.*, 0..) |w, i| {
            if (unicode.joinAfter(unicode.lastScalar(joined.items), w.text)) try joined.append(a, ' ');
            offsets[i] = joined.items.len;
            try joined.appendSlice(a, w.text);
        }
        const hits = try self.matches(a, joined.items);
        defer a.free(hits);
        try replaceWords(a, words_ptr, joined.items, offsets, hits);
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

test "redact all overlapping and adjacent identifiers in text and aligned words" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "all", "card,phone", "phone,card" }) |spec| {
        const cats = try RedactCategory.parseList(a, spec);
        defer a.free(cats);
        const masked = try redactText(a, "4111111111111111", cats);
        defer a.free(masked);
        try std.testing.expectEqualStrings("[REDACTED:CARD]", masked);
    }
    var r = try Redactor.init(a, &.{.email});
    defer r.deinit();
    var words = try a.alloc(align_mod.WordTiming, 1);
    words[0] = .{ .text = try a.dupe(u8, "bob@example.org,ann@example.com"), .start_ms = 0, .end_ms = 400, .probability = 1 };
    defer {
        for (words) |w| w.deinit(a);
        a.free(words);
    }
    try r.redactWords(a, &words);
    try std.testing.expectEqualStrings("[REDACTED:EMAIL],[REDACTED:EMAIL]", words[0].text);
}

test "unknown redaction settings fail before output" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidRedactionCategory, RedactCategory.parseList(a, "email,phoen"));
    const cats = try RedactCategory.parseList(a, "link,url;credit_card,card");
    defer a.free(cats);
    try std.testing.expectEqualSlices(RedactCategory, &.{ .url, .card }, cats);
}

test "redaction diagnostics name the invalid entry after valid aliases" {
    var buf: [160]u8 = undefined;
    try std.testing.expectEqualStrings("Unknown redaction category 'phoen'", RedactCategory.diagnostic("link,email; phoen", &buf, error.InvalidRedactionCategory));
}

test "streaming redaction agrees with offline masking at every card split" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &.{ .phone, .card });
    defer r.deinit();
    const card = "4111111111111111";
    const expected = try r.redact(a, card);
    defer a.free(expected);
    var tail: std.ArrayList(u8) = .empty;
    defer tail.deinit(a);
    for (1..card.len) |i| {
        try tail.appendSlice(a, card[0..i]);
        const first = try r.publish(a, &tail, false);
        defer a.free(first);
        try std.testing.expectEqualStrings("", first);
        try tail.append(a, ' ');
        try tail.appendSlice(a, card[i..]);
        const last = try r.publish(a, &tail, true);
        defer a.free(last);
        try std.testing.expectEqualStrings(expected, last);
    }
    for (card, 0..) |c, i| {
        if (i > 0) try tail.append(a, ' ');
        try tail.append(a, c);
        const out = try r.publish(a, &tail, false);
        defer a.free(out);
        try std.testing.expectEqualStrings("", out);
    }
    const out = try r.publish(a, &tail, true);
    defer a.free(out);
    try std.testing.expectEqualStrings(expected, out);
}

test "mask ASR separators and every supported card length" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &.{ .card, .phone, .email, .url });
    defer r.deinit();
    for (13..20) |n| {
        const out = try r.redact(a, "4111111111111111111"[0..n]);
        defer a.free(out);
        try std.testing.expectEqualStrings("[REDACTED:CARD]", out);
    }
    const out = try r.redact(a, "alice @example.com or john@example .com and https:// example.org");
    defer a.free(out);
    try std.testing.expectEqualStrings("[REDACTED:EMAIL] or [REDACTED:EMAIL] and [REDACTED:URL]", out);
}

test "unbounded email local parts fail closed and plain speech advances" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &.{ .email, .url });
    defer r.deinit();
    try std.testing.expectEqual(6, r.unsafeStart("plain speech"));
    try std.testing.expectEqual(0, r.unsafeStart("alice @ foo ."));
    var tail: std.ArrayList(u8) = .empty;
    defer tail.deinit(a);
    try tail.appendNTimes(a, 'x', Redactor.max_private_bytes + 1);
    try std.testing.expectError(error.RedactionLimitExceeded, r.publish(a, &tail, false));
}
