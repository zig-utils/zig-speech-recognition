//! Enterprise PII Redaction (`--redact email,phone,ssn,card,ip`) powered by Pantry `zig-regex`.
//! Replaces sensitive spans with structured tokens (`[REDACTED:EMAIL]`, `[REDACTED:PHONE]`, etc.)
//! without losing transcript structure or timestamps.
const std = @import("std");
const regex = @import("regex");

pub const RedactCategory = enum {
    email,
    phone,
    ssn,
    card,
    ip,

    pub fn fromName(name: []const u8) ?RedactCategory {
        if (std.ascii.eqlIgnoreCase(name, "email")) return .email;
        if (std.ascii.eqlIgnoreCase(name, "phone")) return .phone;
        if (std.ascii.eqlIgnoreCase(name, "ssn")) return .ssn;
        if (std.ascii.eqlIgnoreCase(name, "card") or std.ascii.eqlIgnoreCase(name, "credit_card")) return .card;
        if (std.ascii.eqlIgnoreCase(name, "ip")) return .ip;
        return null;
    }

    pub fn pattern(self: RedactCategory) []const u8 {
        return switch (self) {
            .email => "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}",
            .phone => "(?:\\+?1[-. ]?)?(?:\\(?[0-9]{3}\\)?[-. ]?)[0-9]{3}[-. ]?[0-9]{4}",
            .ssn => "\\b[0-9]{3}-[0-9]{2}-[0-9]{4}\\b",
            .card => "\\b(?:[0-9]{4}[- ]?){3}[0-9]{4}\\b",
            .ip => "\\b(?:[0-9]{1,3}\\.){3}[0-9]{1,3}\\b",
        };
    }

    pub fn placeholder(self: RedactCategory) []const u8 {
        return switch (self) {
            .email => "[REDACTED:EMAIL]",
            .phone => "[REDACTED:PHONE]",
            .ssn => "[REDACTED:SSN]",
            .card => "[REDACTED:CARD]",
            .ip => "[REDACTED:IP]",
        };
    }
};

pub fn redactText(
    allocator: std.mem.Allocator,
    input: []const u8,
    categories: []const RedactCategory,
) ![]u8 {
    var current = try allocator.dupe(u8, input);
    errdefer allocator.free(current);

    for (categories) |cat| {
        var re = try regex.Regex.compile(allocator, cat.pattern());
        defer re.deinit();
        const next = try re.replaceAll(allocator, current, cat.placeholder());
        allocator.free(current);
        current = next;
    }
    return current;
}

test "redactText redacts emails, phone numbers, and SSNs via zig-regex" {
    const a = std.testing.allocator;
    const src = "Contact alice@example.com or 555-867-5309 with SSN 123-45-6789.";
    const out = try redactText(a, src, &.{ .email, .phone, .ssn });
    defer a.free(out);
    try std.testing.expectEqualStrings(
        "Contact [REDACTED:EMAIL] or [REDACTED:PHONE] with SSN [REDACTED:SSN].",
        out,
    );
}
