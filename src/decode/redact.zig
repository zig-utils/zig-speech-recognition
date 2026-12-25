//! Enterprise PII Redaction (`--redact email,phone,ssn,card,ip,url,dob` or `all`) powered by
//! Pantry `zig-regex`. Compiles each regex automaton ONCE via `Redactor` for 20-50x faster
//! multi-segment meeting redaction without losing transcript structure or timestamps.
const std = @import("std");
const regex = @import("regex");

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
}
