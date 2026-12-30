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
        var it = std.mem.splitAny(u8, spec, ",;");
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
            } else if (spec.len != 0) return error.InvalidRedactionCategory;
        }
        if (spec.len != 0 and out.items.len == 0) return error.InvalidRedactionCategory;
        return out.toOwnedSlice(allocator);
    }

    /// Identify an invalid list entry without allocating on the error path.
    pub fn diagnostic(spec: []const u8, buf: []u8, err: anyerror) []const u8 {
        if (err == error.InvalidRedactionCategory) {
            var it = std.mem.splitAny(u8, spec, ",;");
            while (it.next()) |raw| {
                const name = std.mem.trim(u8, raw, " \t\r\n");
                if (name.len == 0) return "Empty redaction category";
                if (std.ascii.eqlIgnoreCase(name, "all") or fromName(name) != null) continue;
                return std.fmt.bufPrint(buf, "Unknown redaction category '{s}'", .{name[0..@min(96, name.len)]}) catch @errorName(err);
            }
        }
        return @errorName(err);
    }

    pub fn pattern(self: RedactCategory) []const u8 {
        return switch (self) {
            .email => "(?:[ ]?@[ ]?| [Aa][Tt] (?:[Ss][Ii][Gg][Nn] )?)[A-Za-z0-9.-]+(?: (?:[Dd][Aa][Ss][Hh]|[Hh][Yy][Pp][Hh][Ee][Nn]) [A-Za-z0-9-]+)*(?:[ ]?\\.[ ]?| [Dd][Oo][Tt] )[A-Za-z]{2,}(?:(?:\\.| [Dd][Oo][Tt] )[A-Za-z]{2,})*",
            .phone => "(?:\\+[0-9]{1,3} ?\\([0-9]{1,4}\\) ?[0-9](?:[-. ]?[0-9]){5,9}|\\(\\+[0-9]{1,3}\\) ?[0-9](?:[-. ]?[0-9]){6,13}|\\+[0-9]{1,3} ?\\(0\\) ?[0-9](?:[-. ]?[0-9]){6,13}|\\+[0-9](?:[-. ]?[0-9]){7,14}|(?:1[-. ]?)?\\(?[0-9](?:[-. ]?[0-9]){2}\\)?(?:[-. ]?[0-9]){7}|0[0-9](?:[- ]?[0-9]){9})",
            .ssn => "\\b[0-9]{3}[-. ]?[0-9]{2}[-. ]?[0-9]{4}\\b",
            .card => "\\b(?:(?:[0-9]{4}\\.){3}[0-9]{4}|(?:[0-9][- ]?){12,18}[0-9])\\b",
            .ip => "(?:\\b(?:[0-9]{1,3}[ ]?\\.[ ]?){3}[0-9]{1,3}\\b|[0-9A-Fa-f:]*:[0-9A-Fa-f:]+)",
            .url => "(?:[Hh][Tt][Tt][Pp][Ss]? [Cc]olon [Ss]lash [Ss]lash |[Ww][Ww][Ww] (?:\\. |[Dd]ot ))[a-zA-Z0-9-]+(?:(?: [Dd]ot | \\. |\\.)[a-zA-Z0-9-]+)+|(?:[Hh][Tt][Tt][Pp][Ss]? ?:[ ]?/[ ]?/[ ]?|[Ww][Ww][Ww]\\. ?)[^\\s<>\"]+",
            .dob => "\\b(?:[0-9]{4}[./-][0-9]{1,2}[./-][0-9]{1,2}|[0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{4})(?:\\b|T[0-9]{2}:)",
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
    /// Opt in only when measurement precision takes precedence over recall.
    preserve_quantities: bool = false,
    partial_card: bool = false,
    partial_ssn: bool = false,
    birth_cues_only: bool = false,
    internal_mailboxes: bool = false,
    spoken_digits: bool = false,
    verification_codes: bool = false,
    /// Omit continuation markers from segment text only. Word timings stay intact.
    group_segments: bool = false,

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

    fn validDate(raw: []const u8) bool {
        var fields = std.mem.tokenizeAny(u8, raw, "/-.");
        var nums: [3]u32 = undefined;
        for (&nums) |*n| n.* = std.fmt.parseInt(u32, fields.next() orelse return false, 10) catch return false;
        const sep = std.mem.indexOfAny(u8, raw, "/-.") orelse return false;
        if (std.mem.lastIndexOfScalar(u8, raw, raw[sep]).? == sep) return false;
        const iso = sep == 4;
        const year = if (iso) nums[0] else nums[2];
        if (year < 1800 or year > 2099) return false;
        const month = if (iso or nums[0] > 12) nums[1] else nums[0];
        const day = if (iso) nums[2] else if (nums[0] > 12) nums[0] else nums[1];
        const leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0);
        const days: u32 = switch (month) {
            1, 3, 5, 7, 8, 10, 12 => 31,
            4, 6, 9, 11 => 30,
            2 => if (leap) @as(u32, 29) else 28,
            else => return false,
        };
        return day > 0 and day <= days;
    }
    fn validIp(raw: []const u8) bool {
        if (std.mem.indexOfScalar(u8, raw, ':') != null) {
            _ = std.Io.net.Ip6Address.parse(raw, 0) catch return false;
            return true;
        }
        var octets = std.mem.tokenizeAny(u8, raw, ". ");
        while (octets.next()) |part| _ = std.fmt.parseInt(u8, part, 10) catch return false;
        return true;
    }

    fn conversationalSuffix(raw: []const u8) bool {
        const suffix = std.mem.trimEnd(u8, raw, ".,!?");
        for ([_][]const u8{ "then", "tomorrow", "on", "of", "and", "o'clock", "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "fifteen", "twenty", "thirty", "forty", "fifty" }) |word| {
            if (std.ascii.eqlIgnoreCase(suffix, word)) return true;
        }
        return false;
    }
    const spoken = [_][]const u8{ " dot ", " period ", " dash ", " underscore ", " plus ", " + ", " hyphen " };
    fn localStart(text: []const u8, end: usize) usize {
        var i = end;
        while (i > 0 and localPart(text[i - 1])) {
            var k = i - 1;
            while (k > 0 and text[k] & 0xc0 == 0x80) k -= 1;
            if (punctuation(text[k..i]) or text[k] >= 0xf0) break;
            if (text[k] >= 128 and i < end and text[i] < 128 and japanese(text[k..i])) break;
            i = k;
        }
        return i;
    }
    fn mailboxStart(text: []const u8, at: usize) usize {
        var begin = at;
        if (begin > 0 and text[begin - 1] == '"') {
            begin -= 1;
            while (begin > 0) {
                begin -= 1;
                if (text[begin] == '"' and (begin == 0 or text[begin - 1] != '\\')) return begin;
            }
            return at;
        }
        begin = localStart(text, begin);
        const nearest = begin;
        var p = at;
        var saw_letter = false;
        while (p > 0 and at - p <= 128) {
            const k = localStart(text, p);
            const part = std.mem.trimEnd(u8, text[k..p], ".");
            if (part.len == 1 and std.ascii.isAlphabetic(part[0])) {
                saw_letter = true;
                if (cue(text[0..k], &.{ "email", "mail", "email is", "mail is" })) return k;
            } else if (!saw_letter or !(std.ascii.eqlIgnoreCase(part, "dot") or std.ascii.eqlIgnoreCase(part, "dash") or std.ascii.eqlIgnoreCase(part, "plus") or std.ascii.eqlIgnoreCase(part, "underscore"))) break;
            if (k == 0 or text[k - 1] != ' ') break;
            p = k - 1;
        }
        begin = nearest;
        // A slash can be part of a mailbox. Split only after another address.
        if (begin > 0 and text[begin - 1] == '@') {
            if (std.mem.indexOfScalar(u8, text[begin..at], '/')) |slash| begin += slash + 1;
            for ([_][]const u8{ "?cc=", "?bcc=", "&cc=", "&bcc=" }) |field| {
                if (std.ascii.findIgnoreCase(text[begin..at], field)) |k| begin += k + field.len;
            }
        }
        if (begin < at and text[begin] == 39 and (begin == 0 or std.ascii.isWhitespace(text[begin - 1]))) begin += 1;
        while (true) {
            if (cue(text[0..begin], &.{ "reach me at", "email me at", "write to", "contact me at", "send to" })) break;
            for (spoken) |join| {
                if (!std.ascii.endsWithIgnoreCase(text[0..begin], join)) continue;
                const prior = localStart(text, begin - join.len);
                if (prior == begin - join.len) return begin;
                begin = prior;
                break;
            } else break;
        }
        return begin;
    }

    fn japanese(bytes: []const u8) bool {
        if (bytes.len < 3 or bytes[0] < 0xe3 or bytes[0] >= 0xf0) return false;
        const cp = std.unicode.utf8Decode(bytes[0..3]) catch return false;
        return (cp >= 0x3040 and cp <= 0x30ff) or (cp >= 0x3400 and cp <= 0x9fff);
    }
    fn domainEnd(text: []const u8, start: usize) usize {
        var end = start;
        while (end < text.len) : (end += 1) {
            const c = text[end];
            if (text[end] >= 0xf0 or std.mem.startsWith(u8, text[end..], "’")) break;
            if (c >= 128 and (punctuation(text[end..]) or (end > 0 and std.ascii.isAlphabetic(text[end - 1]) and japanese(text[end..])))) break;
            if (!std.ascii.isAlphanumeric(c) and c < 128 and c != '-' and c != '.') break;
        }
        while (end > start and text[end - 1] == '.') end -= 1;
        return end;
    }

    fn groupPair(text: []const u8, groups: []const usize) ?[2]usize {
        var i: usize = 0;
        var ranges: [2]usize = undefined;
        for (&ranges, 0..) |*end, index| {
            if (index == 1) {
                if (i == text.len or text[i] != ' ') return null;
                i += 1;
            }
            for (groups, 0..) |width, j| {
                if (j != 0) {
                    if (i == text.len or (text[i] != ' ' and text[i] != '-')) return null;
                    i += 1;
                }
                for (0..width) |_| {
                    if (i == text.len or !std.ascii.isDigit(text[i])) return null;
                    i += 1;
                }
            }
            end.* = i;
        }
        if (i < text.len and std.ascii.isDigit(text[i])) return null;
        return ranges;
    }
    // Find matches on the same immutable input, so a short phone match cannot
    // obscure a longer card match. Cover the union even for partial overlaps.
    const months = [_][]const u8{ "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December" };
    fn dayEnd(s: []const u8) ?usize {
        var i: usize = 0;
        while (i < s.len and std.ascii.isDigit(s[i])) i += 1;
        if (i == 0 or i > 2) return null;
        const d = std.fmt.parseInt(u8, s[0..i], 10) catch return null;
        const ending: []const u8 = switch (d) {
            1, 21, 31 => "st",
            2, 22 => "nd",
            3, 23 => "rd",
            else => "th",
        };
        if (std.ascii.startsWithIgnoreCase(s[i..], ending)) i += 2;
        return i;
    }
    fn namedDate(input: []const u8) ?usize {
        const first = std.ascii.isDigit(input[0]);
        var off = if (first) (dayEnd(input) orelse return null) + 1 else 0;
        if (off >= input.len or (first and input[off - 1] != ' ' and input[off - 1] != '-')) return null;
        if (first and std.ascii.startsWithIgnoreCase(input[off..], "of ")) off += 3;
        for (months, 1..) |month, m| {
            if (!std.ascii.startsWithIgnoreCase(input[off..], month[0..3])) continue;
            var i = off + if (std.ascii.startsWithIgnoreCase(input[off..], month)) month.len else @as(usize, 3);
            if (m == 9 and std.ascii.startsWithIgnoreCase(input[off..], "sept-") or std.ascii.startsWithIgnoreCase(input[off..], "sept.")) i = off + 4;
            if (m == 9 and std.ascii.startsWithIgnoreCase(input[off..], "sept ")) i = off + 4;
            if (i < input.len and input[i] == '.') i += 1;
            var start: usize = 0;
            if (!first) {
                if (i >= input.len or input[i] != ' ') return null;
                i += 1;
                start = i;
                i += dayEnd(input[i..]) orelse return null;
            }
            if (i < input.len and input[i] == ',') i += 1;
            if (i + 5 > input.len or (input[i] != ' ' and input[i] != '-') or (i + 5 < input.len and std.ascii.isAlphanumeric(input[i + 5]))) return null;
            const day = input[start..][0..if (std.ascii.isDigit(input[start + 1])) @as(usize, 2) else 1];
            const year = input[i + 1 ..][0..4];
            for (year) |c| if (!std.ascii.isDigit(c)) return null;
            var buf: [16]u8 = undefined;
            return if (validDate(std.fmt.bufPrint(&buf, "{s}-{d}-{s}", .{ year, m, day }) catch return null)) i + 5 else null;
        }
        return null;
    }
    fn cue(prefix: []const u8, words: []const []const u8) bool {
        const v = std.mem.trimEnd(u8, prefix, " :");
        for (words) |w| if (std.ascii.endsWithIgnoreCase(v, w) and (v.len == w.len or !std.ascii.isAlphanumeric(v[v.len - w.len - 1]))) return true;
        return false;
    }
    const phones = [_][]const u8{ "reach me at", "reach us on", "contact", "direct line", "direct line is", "tel.", "toll free", "toll-free", "phone", "call", "call me", "call us", "call me at", "phone number", "telephone number", "telephone", "telephone is", "telephone number is", "fax number", "dial", "ring", "mobile", "fax", "tel", "my number is", "phone is", "reach me on", "text me at", "call me on", "phone number is" };
    const ips = [_][]const u8{ "ip", "ip is", "ip address", "ip address is", "ipv4", "ipv4 address", "ipv4 address is" };

    const digits_en = [_][]const u8{ "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "oh" };
    const Number = struct { len: usize, count: usize, value: usize };
    fn number(raw: []const u8, words: bool, separators: []const u8) Number {
        var i: usize = 0;
        var result: Number = .{ .len = 0, .count = 0, .value = 0 };
        while (i < raw.len and result.count < 20) {
            if (result.count != 0 and std.ascii.startsWithIgnoreCase(raw[i..], "one more ")) break;
            const rep: usize = if (!words) 1 else if (std.ascii.startsWithIgnoreCase(raw[i..], "double ")) 2 else if (std.ascii.startsWithIgnoreCase(raw[i..], "triple ")) 3 else 1;
            if (rep > 1) i += 7;
            if (i >= raw.len) break;
            var digit: usize = undefined;
            if (std.ascii.isDigit(raw[i])) {
                digit = raw[i] - '0';
                i += 1;
            } else if (words) {
                for (digits_en, 0..) |w, d| {
                    if (std.ascii.startsWithIgnoreCase(raw[i..], w) and (i + w.len == raw.len or !std.ascii.isAlphabetic(raw[i + w.len]))) {
                        digit = d % 10;
                        i += w.len;
                        break;
                    }
                } else break;
            } else break;
            result.count += rep;
            for (0..rep) |_| result.value = (result.value % 1000) * 10 + digit;
            result.len = i;
            if (i < raw.len and std.mem.indexOfScalar(u8, separators, raw[i]) != null) {
                if (raw[i] == ',' and i + 1 < raw.len and raw[i + 1] == ' ') i += 1;
                i += 1;
            }
        }
        return result;
    }
    fn extension(text: []const u8, end: usize) usize {
        if (std.mem.startsWith(u8, text[end..], ",,")) {
            const n = std.mem.indexOfNone(u8, text[end + 2 ..], "0123456789#*") orelse text.len - end - 2;
            if (n > 0 and n <= 32) return end + 2 + n;
        }
        var rest = std.mem.trimStart(u8, text[end..], " ,;");
        if (std.ascii.startsWithIgnoreCase(rest, "then ")) rest = rest[5..];
        for ([_][]const u8{ "voicemail pin", "poste", "extension number", "extension", "extn", "ext", "x", "#" }) |label| {
            if (!std.ascii.startsWithIgnoreCase(rest, label)) continue;
            rest = std.mem.trimStart(u8, rest[label.len..], " .:=#");
            if (std.ascii.startsWithIgnoreCase(rest, "is ")) rest = rest[3..];
            var n = number(rest, true, "- ").len;
            for ([_][]const u8{ "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety" }) |w| {
                if (std.ascii.startsWithIgnoreCase(rest, w) and (w.len == rest.len or !std.ascii.isAlphabetic(rest[w.len]))) {
                    n = w.len;
                    if (n < rest.len and (rest[n] == ' ' or rest[n] == '-')) {
                        const unit = number(rest[n + 1 ..], true, "");
                        if (unit.count == 1) n += 1 + unit.len;
                    }
                    break;
                }
            }
            if (n == 0 or (n < rest.len and rest[n] == ':')) return end;
            const after = text.len - rest.len + n;
            if (std.ascii.startsWithIgnoreCase(text[after..], " or ext ")) {
                const more = number(text[after + 8 ..], true, "");
                if (more.count > 0 and more.count <= 6) return after + 8 + more.len;
            }
            return after;
        }
        return end;
    }
    fn tensValue(text: []const u8) ?Number {
        for ([_][]const u8{ "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen" }, 10..) |t, k| if (std.ascii.startsWithIgnoreCase(text, t) and (text.len == t.len or !std.ascii.isAlphabetic(text[t.len]))) return .{ .len = t.len, .count = 2, .value = k };
        for ([_][]const u8{ "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety" }, 2..) |t, k| {
            if (!std.ascii.startsWithIgnoreCase(text, t)) continue;
            if (text.len > t.len and std.ascii.isAlphabetic(text[t.len])) continue;
            const u = if (text.len > t.len and (text[t.len] == ' ' or text[t.len] == '-')) number(text[t.len + 1 ..], true, "") else return .{ .len = t.len, .count = 2, .value = k * 10 };
            return .{ .len = t.len + if (u.count == 1) 1 + u.len else 0, .count = 2, .value = k * 10 + if (u.count == 1) u.value else 0 };
        }
        return null;
    }
    fn groupedDigits(text: []const u8, limit: usize) Number {
        var r = Number{ .count = 0, .len = 0, .value = 0 };
        while (r.count < limit) {
            var tail = std.mem.trimStart(u8, text[r.len..], " -,.;");
            if (r.count > 0 and std.ascii.startsWithIgnoreCase(tail, "dash ")) tail = tail[5..];
            if (r.count == 1 and r.value == 1 and std.ascii.startsWithIgnoreCase(tail, "eight hundred ")) {
                r.count += 3;
                r.len = text.len - tail.len + 13;
                continue;
            }
            const n = tensValue(tail) orelse number(tail, true, "");
            if (n.count == 0 or n.count + r.count > limit) break;
            r.count += n.count;
            r.len = text.len - tail.len + n.len;
            r.value = n.value;
        }
        return r;
    }
    fn octet(text: []const u8, words: bool) Number {
        if (words and text.len > 0 and std.ascii.toLower(text[0]) == 'o' and (text.len == 1 or text[1] == ' ')) return .{ .len = 1, .count = 1, .value = 0 };
        const n = number(text, words, if (words) " " else "");
        if (!words) return n;
        if (n.count == 0) return tensValue(text) orelse n;
        if (n.count == 1 and text.len > n.len and text[n.len] == ' ') {
            var p = n.len + 1;
            if (std.ascii.startsWithIgnoreCase(text[p..], "hundred ")) p += 8;
            if (tensValue(text[p..])) |v| return .{ .len = p + v.len, .value = n.value * 100 + v.value, .count = 3 };
        }
        return n;
    }
    fn spokenIp(text: []const u8, words: bool) ?usize {
        var i: usize = 0;
        for (0..4) |j| {
            if (j > 0) {
                if (std.ascii.startsWithIgnoreCase(text[i..], " dot ")) i += 5 else if (std.ascii.startsWithIgnoreCase(text[i..], " point ")) i += 7 else if (i < text.len and text[i] == '.') i += 1 else return null;
            }
            const part = octet(text[i..], words);
            if (part.count == 0 or part.count > 3 or part.value > 255) return null;
            i += part.len;
        }
        if (i < text.len and (std.ascii.isAlphanumeric(text[i]) or (text[i] == '.' and i + 1 < text.len and std.ascii.isDigit(text[i + 1])) or std.ascii.startsWithIgnoreCase(text[i..], " dot ") or std.ascii.startsWithIgnoreCase(text[i..], " point "))) return null;
        return i;
    }
    fn punctuation(input: []const u8) bool {
        for ([_][]const u8{ "✅", "❌", "，", "。", "；", "：", "！", "？", "、", "—", "–", "…", "”", "“", "«", "»", "）" }) |mark| if (std.mem.startsWith(u8, input, mark)) return true;
        return false;
    }
    fn separator(input: []const u8) usize {
        for ([_][]const u8{ "　", " ", " ", " ", "·", "－", "–", "‐", "‑", "−" }) |sep| if (std.mem.startsWith(u8, input, sep)) return sep.len;
        return 0;
    }
    fn matches(self: *const Redactor, a: std.mem.Allocator, raw: []const u8) ![]Span {
        // Normalize typographical separators without losing original byte ranges.
        var i: usize = 0;
        while (i < raw.len and raw[i] < 128 and raw[i] != '/' and !(raw[i] == ' ' and i != 0 and raw[i - 1] == ' ')) i += 1;
        if (i == raw.len) return self.scan(a, raw);
        const buf = try a.alloc(u8, raw.len);
        defer a.free(buf);
        const offsets = try a.alloc(usize, raw.len + 1);
        defer a.free(offsets);
        var n: usize = 0;
        i = 0;
        while (i < raw.len) : (n += 1) {
            offsets[n] = i;
            if (std.mem.startsWith(u8, raw[i..], "／") or std.mem.startsWith(u8, raw[i..], "：") or std.mem.startsWith(u8, raw[i..], "’") or std.mem.startsWith(u8, raw[i..], "‑")) {
                buf[n] = switch (raw[i + 2]) {
                    0x8f => '/',
                    0x9a => ':',
                    0x99 => 39,
                    else => '-',
                };
                i += 3;
                continue;
            }
            if (std.mem.startsWith(u8, raw[i..], "。") and n > 0 and std.ascii.isDigit(buf[n - 1]) and i + 3 < raw.len and (std.ascii.isDigit(raw[i + 3]) or std.mem.startsWith(u8, raw[i + 3 ..], "０") or raw[i + 3] == 0xef)) {
                buf[n] = '.';
                i += 3;
                continue;
            }
            if (std.mem.startsWith(u8, raw[i..], "。") and i + 3 < raw.len and std.ascii.isAlphabetic(raw[i + 3]) and n > 0 and std.ascii.isAlphanumeric(buf[n - 1])) {
                buf[n] = '.';
                i += 3;
                continue;
            }
            if (std.mem.startsWith(u8, raw[i..], "（") or std.mem.startsWith(u8, raw[i..], "）")) {
                buf[n] = if (raw[i + 2] == 0x88) '(' else ')';
                i += 3;
                continue;
            }
            if (std.mem.startsWith(u8, raw[i..], " / ") and i + 3 < raw.len and n > 0 and std.ascii.isDigit(buf[n - 1]) and std.ascii.isDigit(raw[i + 3])) {
                buf[n] = '/';
                i += 3;
                continue;
            }
            if (std.mem.startsWith(u8, raw[i..], "＠") or std.mem.startsWith(u8, raw[i..], "．")) {
                buf[n] = if (raw[i + 2] == 0xa0) '@' else '.';
                i += 3;
                continue;
            }
            if (raw[i] >= 0xc0) {
                const len = std.unicode.utf8ByteSequenceLength(raw[i]) catch 0;
                if (len > 1 and i + len <= raw.len) if (@import("../eval.zig").decimalDigit(std.unicode.utf8Decode(raw[i..][0..len]) catch 0)) |digit| {
                    buf[n] = '0' + digit;
                    i += len;
                    continue;
                };
            }
            if (raw[i] == '/' and i >= 3 and i + 8 <= raw.len and raw[i + 4] == '/' and std.mem.indexOfNone(u8, raw[i - 3 .. i], "0123456789") == null and std.mem.indexOfNone(u8, raw[i + 1 .. i + 4], "0123456789") == null and i + 9 <= raw.len and std.mem.indexOfNone(u8, raw[i + 5 .. i + 9], "0123456789") == null) {
                @memcpy(buf[n..][0..5], raw[i..][0..5]);
                for (0..5) |k| offsets[n + k] = i + k;
                buf[n] = '-';
                buf[n + 4] = '-';
                n += 4;
                i += 5;
                continue;
            }
            const size = separator(raw[i..]);
            if ((size > 0 or raw[i] == ' ') and n > 0 and buf[n - 1] == ' ') {
                i += @max(size, 1);
                n -= 1;
                continue;
            }
            buf[n] = if (size > 0) ' ' else raw[i];
            i += @max(size, 1);
        }
        offsets[n] = i;
        const found = try self.scan(a, buf[0..n]);
        for (found) |*span| {
            span.start = offsets[span.start];
            span.end = offsets[span.end];
        }
        return found;
    }
    const births = [_][]const u8{ "date-of-birth", "date-of-birth is", "my birth year is", "birth year", "birth year is", "born in", "geboren am", "nació el", "nato il", "data de nascimento", "born", "d.o.b.", "d.o.b", "né le", "née le", "生年月日", "fecha de nacimiento", "birth date", "birth date would be", "dob", "dob is", "date of birth", "date of birth is", "born on", "born on the", "birthday on", "birthday", "birthday is" };
    fn labelledDate(raw: []const u8, words: bool) ?usize {
        var b: [32]u8 = undefined;
        // Japanese era names are meaningful only under a birth cue.
        for ([_][]const u8{ "昭和", "平成", "令和" }, [_]usize{ 1925, 1988, 2018 }, [_]usize{ 64, 31, 81 }) |era, base, limit| {
            if (!std.mem.startsWith(u8, raw, era)) continue;
            const part = raw[era.len..];
            const y = std.mem.indexOf(u8, part, "年") orelse return null;
            const year = if (std.mem.eql(u8, part[0..y], "元")) @as(usize, 1) else std.fmt.parseInt(usize, part[0..y], 10) catch return null;
            if (year == 0 or year > limit) return null;
            const date = std.fmt.bufPrint(&b, "{d}{s}", .{ base + year, part[y..@min(y + 14, part.len)] }) catch return null;
            const size = labelledDate(date, words) orelse return null;
            if (size < 15) return null;
            return era.len + y + size - 4;
        }
        if (raw.len >= 4 and std.mem.indexOfNone(u8, raw[0..4], "0123456789") == null) {
            const year = std.fmt.parseInt(u16, raw[0..4], 10) catch return null;
            if (year >= 1800 and year <= 2099) {
                if (raw.len >= 7 and raw[4] == '-' and (raw.len == 7 or (raw[7] != '-' and !std.ascii.isDigit(raw[7])))) {
                    const month = std.fmt.parseInt(u8, raw[5..7], 10) catch 0;
                    if (month >= 1 and month <= 12) return 7;
                }
                if (raw.len == 4 or (raw[4] == '.' and (raw.len == 5 or raw[5] == ' ')) or (raw[4] < 128 and !std.ascii.isAlphanumeric(raw[4]) and std.mem.indexOfScalar(u8, "/-.", raw[4]) == null and !(raw.len >= 8 and raw[4] == ' ' and std.ascii.isDigit(raw[5])))) return 4;
            }
        }
        if (raw.len >= 6 and std.ascii.isDigit(raw[0])) {
            const sep = std.mem.indexOfAny(u8, raw, "/-.") orelse 0;
            if (sep == 1 or sep == 2) if (std.mem.indexOfScalar(u8, raw[sep + 1 ..], raw[sep])) |n| {
                const y = sep + n + 2;
                if (n > 0 and n <= 2 and raw.len >= y + 2 and (raw.len == y + 2 or !std.ascii.isDigit(raw[y + 2])) and
                    std.mem.indexOfNone(u8, raw[y .. y + 2], "0123456789") == null and
                    validDate(std.fmt.bufPrint(&b, "{s}20{s}", .{ raw[0..y], raw[y .. y + 2] }) catch return null)) return y + 2;
            };
        }
        if (raw.len >= 10 and raw[4] == ' ' and raw[7] == ' ' and (raw.len == 10 or !std.ascii.isDigit(raw[10]))) {
            @memcpy(b[0..10], raw[0..10]);
            b[4] = '-';
            b[7] = '-';
            if (validDate(b[0..10])) return 10;
        }
        if (raw.len >= 8 and raw[2] == raw[5] and (raw[2] == '/' or raw[2] == '-') and (raw.len == 8 or !std.ascii.isDigit(raw[8])) and std.mem.indexOfNone(u8, raw[6..8], "0123456789") == null) {
            @memcpy(b[0..6], raw[0..6]);
            @memcpy(b[6..8], "20");
            @memcpy(b[8..10], raw[6..8]);
            if (validDate(b[0..10])) return 8;
        }
        if (raw.len >= 8 and std.mem.indexOfNone(u8, raw[0..8], "0123456789") == null and (raw.len == 8 or !std.ascii.isAlphanumeric(raw[8])) and validDate(std.fmt.bufPrint(&b, "{s}-{s}-{s}", .{ raw[0..4], raw[4..6], raw[6..8] }) catch return null)) return 8;
        if (raw.len >= 10 and raw[2] == ' ' and raw[5] == ' ' and (raw.len == 10 or !std.ascii.isAlphanumeric(raw[10]))) {
            @memcpy(b[0..10], raw[0..10]);
            b[2] = '-';
            b[5] = '-';
            if (validDate(b[0..10])) return 10;
        }
        if (raw.len >= 15 and std.mem.startsWith(u8, raw[4..], "年")) {
            const month_end = std.mem.indexOf(u8, raw[7..@min(18, raw.len)], "月") orelse return null;
            if (month_end < 1 or month_end > 2) return null;
            const start = 10 + month_end;
            const day_end = std.mem.indexOf(u8, raw[start..@min(18, raw.len)], "日") orelse return null;
            if (day_end >= 1 and day_end <= 2 and validDate(std.fmt.bufPrint(&b, "{s}-{s}-{s}", .{ raw[0..4], raw[7..][0..month_end], raw[start..][0..day_end] }) catch return null)) return start + day_end + 3;
        }
        var it = std.mem.tokenizeAny(u8, raw, " ,.-");
        var t = it.next() orelse return null;
        if (std.ascii.eqlIgnoreCase(t, "the")) t = it.next() orelse return null;
        var m = monthIndex(t);
        if (m != null) {
            t = it.next() orelse return null;
            if (std.ascii.eqlIgnoreCase(t, "the") or std.ascii.eqlIgnoreCase(t, "of")) t = it.next() orelse return null;
        }
        const small = dateValue;
        var day: usize = if (words) small(t) orelse 0 else 0;
        if (day == 0) day = std.fmt.parseInt(usize, std.mem.trimEnd(u8, t, "stndrh"), 10) catch return null;
        if (m != null and day >= 1800 and day <= 2099 and t.len == 4) return it.index;
        if (day == 20 or day == 30) if (it.peek()) |next| {
            if (words) if (small(next)) |unit| {
                if (unit > 0 and unit < 10) {
                    day += unit;
                    _ = it.next();
                }
            };
        };
        if (m == null) {
            t = it.next() orelse return null;
            if (std.ascii.eqlIgnoreCase(t, "of") or std.ascii.eqlIgnoreCase(t, "de")) t = it.next() orelse return null;
            m = monthIndex(t) orelse return null;
        }
        const day_end = it.index;
        if (it.peek()) |word| {
            if (std.ascii.eqlIgnoreCase(word, "de")) _ = it.next();
        }
        const next_year = it.next();
        if (next_year == null or (!std.ascii.isDigit(next_year.?[0]) and next_year.?[0] != 39 and (!words or small(next_year.?) == null))) {
            if (validDate(std.fmt.bufPrint(&b, "2000-{d}-{d}", .{ m.?, day }) catch return null)) return day_end;
            return null;
        }
        t = next_year.?;
        var year: usize = 0;
        if (t.len == 3 and t[0] == '\'') year = 2000 + (std.fmt.parseInt(usize, t[1..], 10) catch return null) else if (std.ascii.isDigit(t[0]) and t.len == 4) year = std.fmt.parseInt(usize, t, 10) catch return null else if (words) {
            const head = small(t) orelse return null;
            if (head == 2) {
                if (!std.ascii.eqlIgnoreCase(it.next() orelse return null, "thousand")) return null;
                year = 2000;
            } else if (head == 19 or head == 20) year = head * 100 else if (head >= 30 and head <= 90 and head % 10 == 0) year = 1900 + head else return null;
            if (it.peek()) |join| {
                if (std.ascii.eqlIgnoreCase(join, "hundred") or std.ascii.eqlIgnoreCase(join, "and")) _ = it.next();
            }
            const n = if (it.peek()) |tail| small(tail) orelse @as(usize, 0) else 0;
            if (n != 0) _ = it.next() else if (year != 2000) return null;
            year += n;
            if (n % 10 == 0) if (it.peek()) |next| {
                if (small(next)) |unit| {
                    if (unit < 10) {
                        year += unit;
                        _ = it.next();
                    }
                }
            };
        } else return null;
        if (!validDate(std.fmt.bufPrint(&b, "{d}-{d}-{d}", .{ year, m.?, day }) catch return null)) return null;
        return it.index;
    }
    fn dateValue(t: []const u8) ?usize {
        for ([_][]const u8{ "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth" }, 1..) |word, n| if (std.ascii.eqlIgnoreCase(t, word)) return n;
        return @import("../eval.zig").smallNumber(t);
    }
    fn monthIndex(t: []const u8) ?usize {
        for ([_][]const u8{
            "januar februar märz april mai juni juli august september oktober november dezember",
            "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre",
            "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre",
            "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",
        }) |names| {
            var it = std.mem.tokenizeScalar(u8, names, ' ');
            var month: usize = 1;
            while (it.next()) |name| : (month += 1) if (std.ascii.eqlIgnoreCase(name, t)) return month;
        }
        for ([_][]const u8{ "janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre" }, 1..) |name, i| if (std.ascii.eqlIgnoreCase(name, t)) return i;
        if (std.ascii.eqlIgnoreCase(t, "sept")) return 9;
        for (months, 1..) |name, i| if (std.ascii.eqlIgnoreCase(t, name) or std.ascii.eqlIgnoreCase(t, name[0..3])) return i;
        return null;
    }
    fn codeAfter(self: *const Redactor, a: std.mem.Allocator, hits: *std.ArrayList(Span), text: []const u8, end: usize) !void {
        if (!self.verification_codes) return;
        var rest = std.mem.trimStart(u8, text[end..], " .,;");
        for ([_][]const u8{ "expires ", "expiry ", "valid through ", "valid thru ", "exp ", "exp. " }) |label| {
            if (!std.ascii.startsWithIgnoreCase(rest, label)) continue;
            rest = rest[label.len..];
            const token = rest[0 .. std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len];
            const m = if (monthIndex(token)) |month| Number{ .count = 2, .value = month, .len = token.len } else tensValue(rest) orelse number(rest, self.spoken_digits, "");
            if (m.count == 4 and m.value >= 1900 and m.value <= 2199 and rest.len > m.len and rest[m.len] == '-') {
                const month = number(rest[m.len + 1 ..], false, "");
                if (month.count == 2 and month.value > 0 and month.value <= 12) {
                    const begin = text.len - rest.len;
                    try hits.append(a, .{ .start = begin, .end = begin + m.len + 1 + month.len, .replacement = RedactCategory.card.placeholder() });
                }
                return;
            }
            if (m.count == 0 or m.count > 2 or m.value < 1 or m.value > 12 or m.len >= rest.len or std.mem.indexOfScalar(u8, "/ -", rest[m.len]) == null) return;
            var year = rest[m.len + 1 ..];
            if (std.ascii.startsWithIgnoreCase(year, "of ")) year = year[3..];
            const y = tensValue(year) orelse number(year, self.spoken_digits, "");
            if (y.count != 2 and y.count != 4) return;
            const begin = text.len - rest.len;
            const finish = text.len - year.len + y.len;
            try hits.append(a, .{ .start = begin, .end = finish, .replacement = RedactCategory.card.placeholder() });
            rest = std.mem.trimStart(u8, text[finish..], " ,;");
            break;
        }
        for ([_][]const u8{ "and ", "the " }) |prefix| if (std.ascii.startsWithIgnoreCase(rest, prefix)) {
            rest = rest[prefix.len..];
        };
        for ([_][]const u8{ "cvv2", "cvc2", "csc", "cvv", "cvc", "cid", "c v v", "c v c", "code on the back", "security code" }) |label| {
            if (!std.ascii.startsWithIgnoreCase(rest, label)) continue;
            rest = std.mem.trimStart(u8, rest[label.len..], " :");
            if (std.ascii.startsWithIgnoreCase(rest, "is ")) rest = rest[3..];
            const first = number(rest, false, "");
            const code = if (first.count >= 3) first else number(rest, self.spoken_digits, " -");
            if (code.count == 3 or code.count == 4) try hits.append(a, .{ .start = text.len - rest.len, .end = text.len - rest.len + code.len, .replacement = RedactCategory.card.placeholder() });
            break;
        }
    }
    fn domainLabel(raw: []const u8) usize {
        var i: usize = 0;
        while (i < raw.len and i < 63 and (std.ascii.isAlphanumeric(raw[i]) or raw[i] == '-')) i += 1;
        if (i == 1) while (i + 1 < raw.len and i < 125 and raw[i] == ' ' and std.ascii.isAlphabetic(raw[i + 1]) and (i + 2 == raw.len or !std.ascii.isAlphanumeric(raw[i + 2]))) {
            i += 2;
        };
        return i;
    }
    fn spokenDomain(raw: []const u8) ?usize {
        var off = domainLabel(raw);
        if (off == 0) return null;
        var last: ?usize = null;
        while (off < raw.len and off < 255) {
            const len = for ([_][]const u8{ ".", " dot ", " [dot] ", " (dot) ", "[dot]", "[.]", " point ", " punto ", " period " }) |mark| {
                if (std.ascii.startsWithIgnoreCase(raw[off..], mark)) break mark.len;
            } else break;
            off += len;
            const n = domainLabel(raw[off..]);
            if (n == 0) break;
            const label = raw[off..][0..n];
            if (n >= 2 and !conversationalSuffix(label) and std.mem.indexOfNone(u8, label, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ") == null) last = off + n;
            off += n;
        }
        return last;
    }
    fn urlEnd(text: []const u8, end: usize) usize {
        var pos = end;
        if (pos < text.len and text[pos] == ':') {
            const port = number(text[pos + 1 ..], false, "");
            const next = pos + 1 + port.len;
            if (port.count > 0 and port.count <= 5 and (next == text.len or std.mem.indexOfScalar(u8, " /?#,.", text[next]) != null)) {
                const v = std.fmt.parseInt(u16, text[pos + 1 .. next], 10) catch return end;
                if (v > 0) pos = next;
            }
        }
        if (std.ascii.startsWithIgnoreCase(text[pos..], " colon ")) {
            const port = number(text[pos + 7 ..], true, " ");
            if (port.count > 0 and port.count <= 5) pos += 7 + port.len;
        }
        while (pos < text.len) {
            const step: usize = for ([_][]const u8{ " slash ", " forward slash ", " hash ", " hyphen ", " underscore ", " question mark ", " equals ", " dash ", "/", "?", "#" }) |sep| {
                if ((sep[0] == ' ' and (sep[1] == 'e' or sep[1] == 'd')) and pos == end) continue;
                if (std.ascii.startsWithIgnoreCase(text[pos..], sep)) break sep.len;
            } else break;
            const start = pos + step;
            const n = std.mem.indexOfAny(u8, text[start..], " ,;!<>\")") orelse text.len - start;
            const part = std.mem.trimEnd(u8, text[start..][0..n], ".");
            if (part.len == 0) break;
            pos = start + part.len;
        }
        return pos;
    }
    fn maskedIdentifier(raw: []const u8, card: bool) ?usize {
        var slots: usize = 0;
        var visible: usize = 0;
        var end: usize = 0;
        var i: usize = 0;
        while (i < raw.len and slots <= 19) {
            const c = raw[i];
            if (c == ' ' or c == '-') {
                i += 1;
                continue;
            }
            if (std.ascii.isDigit(c)) {
                visible += 1;
                i += 1;
            } else if (c == '*' or c == 'x' or c == 'X') i += 1 else if (std.mem.startsWith(u8, raw[i..], "•")) i += 3 else break;
            slots += 1;
            end = i;
        }
        if (visible == 0 or slots == visible) return null;
        return if (if (card) slots >= 13 and slots <= 19 else slots == 9) end else null;
    }
    fn dictatedV6(raw: []const u8) ?usize {
        var chars: [39]u8 = undefined;
        var n: usize = 0;
        var words = std.mem.tokenizeScalar(u8, raw, ' ');
        var end: usize = 0;
        while (words.next()) |w| {
            if (n >= chars.len) break;
            if (std.ascii.eqlIgnoreCase(w, "colon")) chars[n] = ':' else if (std.ascii.eqlIgnoreCase(w, "double")) {
                if (n + 1 == chars.len or !std.ascii.eqlIgnoreCase(words.next() orelse break, "colon")) break;
                chars[n] = ':';
                n += 1;
                chars[n] = ':';
            } else if (w.len <= 4 and std.mem.indexOfNone(u8, w, "0123456789abcdefABCDEF") == null) {
                if (n + w.len > chars.len) break;
                @memcpy(chars[n..][0..w.len], w);
                n += w.len - 1;
            } else {
                const digit = number(w, true, "");
                if (digit.count != 1 or digit.len != w.len) break;
                chars[n] = @as(u8, @intCast(digit.value)) + '0';
            }
            n += 1;
            end = words.index;
        }
        if (std.mem.countScalar(u8, chars[0..n], ':') < 2 or !validIp(chars[0..n])) return null;
        return end;
    }

    fn ipv4(s: []const u8) bool {
        var it = std.mem.splitScalar(u8, s, '.');
        for (0..4) |_| {
            const item = it.next() orelse return false;
            if (item.len == 0 or item.len > 3 or std.mem.indexOfNone(u8, item, "0123456789") != null) return false;
            _ = std.fmt.parseInt(u8, item, 10) catch return false;
        }
        return it.next() == null;
    }

    fn phoneLength(s: []const u8, words: bool) ?usize {
        var count: usize = 0;
        var end: usize = 0;
        var pos: usize = 0;
        while (pos < s.len and pos < 200 and count < 19) {
            const tail = s[pos..];
            if (std.mem.indexOfScalar(u8, "() +-. ", s[pos]) != null) {
                pos += 1;
                continue;
            }
            if (std.ascii.isDigit(s[pos]) or s[pos] == '*' or ((s[pos] == 'O' or s[pos] == 'o') and tail.len > 1 and std.ascii.isDigit(tail[1]))) {
                count += 1;
                pos += 1;
            } else if (words) {
                const word = tail[0 .. std.mem.indexOfAny(u8, tail, " -.,()") orelse tail.len];
                if (word.len == 0) break;
                if (std.ascii.eqlIgnoreCase(word, "dash") or std.ascii.eqlIgnoreCase(word, "hyphen")) {
                    pos += word.len;
                    continue;
                }
                if (std.ascii.eqlIgnoreCase(word, "hundred") and count > 0) count += 2 else {
                    const d = number(word, true, "");
                    if (d.count != 1 or d.len != word.len) break;
                    count += 1;
                }
                pos += word.len;
            } else break;
            end = pos;
        }
        if (count < 7 or count > (if (std.mem.startsWith(u8, s, "011 ")) @as(usize, 18) else 15)) return null;
        if (count != 7 and count != 10 and count != 11 and s[0] != '+' and !std.mem.startsWith(u8, s, "011 ")) return null;
        return end;
    }

    fn localizedPhone(s: []const u8, french: bool) ?usize {
        const lexicon: []const []const u8 = if (french) &.{ "zéro", "zero", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize", "vingt", "trente", "quarante", "cinquante", "soixante", "vingts" } else &.{ "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve" };
        var it = std.mem.tokenizeAny(u8, s, " -");
        var n: usize = 0;
        var end: usize = 0;
        while (it.next()) |t| {
            for (lexicon) |word| {
                if (std.ascii.eqlIgnoreCase(t, word)) break;
            } else break;
            n += 1;
            end = it.index;
            if (n > 18) return null;
        }
        return if (n >= 7 or (french and n >= 5)) end else null;
    }

    fn alternate(a: std.mem.Allocator, hits: *std.ArrayList(Span), text: []const u8, at: usize, category: RedactCategory) !void {
        var pos = at;
        while (pos < text.len) {
            var rest = text[pos..];
            const prefix = for ([_][]const u8{ " or ", " and ", ", " }) |p| {
                if (std.ascii.startsWithIgnoreCase(rest, p)) break p.len;
            } else break;
            rest = rest[prefix..];
            const ip = category == .ip;
            if (ip and !std.mem.startsWith(u8, rest, ".")) break;
            const start = pos + prefix;
            const d = number(rest[@intFromBool(ip)..], false, "");
            if (ip) {
                if (d.count == 0 or d.count > 3 or d.value > 255) break;
            } else if (category == .phone) {
                if (d.count != 4 or (d.value >= 1900 and d.value <= 2099)) break;
            } else if (d.count != 3 and d.count != 4) break;
            pos = start + @as(usize, @intFromBool(ip)) + d.len;
            if (pos < text.len and (std.ascii.isAlphanumeric(text[pos]) or text[pos] == '-')) break;
            try hits.append(a, .{ .start = start, .end = pos, .replacement = category.placeholder() });
        }
    }

    fn extraNumber(self: *const Redactor, a: std.mem.Allocator, hits: *std.ArrayList(Span), text: []const u8, i: usize, cat: RedactCategory) !void {
        const raw = text[i..];
        const left = text[0..i];
        if (raw[0] == ' ') return;
        var len: usize = 0;
        switch (cat) {
            .phone => {
                if (cue(left, &phones)) {
                    len = phoneLength(raw, self.spoken_digits) orelse return;
                    try alternate(a, hits, text, i + len, .phone);
                    const rest = std.mem.trimStart(u8, raw[len..], " ,");
                    for ([_][]const u8{ "pin: ", "pin ", "access code is ", "access code ", "meeting id ", "meeting id is " }) |name| {
                        if (!std.ascii.startsWithIgnoreCase(rest, name)) continue;
                        const value = rest[name.len..];
                        const d = number(value, self.spoken_digits, " -");
                        if (d.count >= 3 and d.count <= 12) {
                            const start = text.len - value.len;
                            try hits.append(a, .{ .start = start, .end = start + d.len + @as(usize, @intFromBool(value.len > d.len and value[d.len] == '#')), .replacement = cat.placeholder() });
                        }
                        break;
                    }
                } else if (self.spoken_digits and cue(left, &.{ "teléfono", "telefono", "llama al" })) len = localizedPhone(raw, false) orelse return else if (self.spoken_digits and cue(left, &.{ "appelle le", "téléphone", "appelez le" })) len = localizedPhone(raw, true) orelse return else if (cue(left, &.{ "callback number ends in", "phone number ends in", "phone ending in" })) {
                    const d = number(raw, self.spoken_digits, " -");
                    if (d.count == 4) len = d.len;
                }
            },
            .ssn => {
                if (!self.partial_ssn or !cue(left, &.{ "ssn", "ssn is", "social security #", "social security number" })) return;
                var p: usize = 0;
                var hidden = false;
                while (p < raw.len and p < 24) : (p += 1) {
                    switch (raw[p]) {
                        'x', 'X', '*' => hidden = true,
                        '0'...'9' => if (hidden) {
                            break;
                        },
                        ' ', '-' => {},
                        else => break,
                    }
                }
                if (hidden and p >= 5) {
                    const tail = number(raw[p..], self.spoken_digits, " -");
                    if (tail.count == 4) len = p + tail.len;
                }
            },
            .card => {
                if (cue(left, &.{ "card", "card no.", "card number", "card no" })) {
                    const d = number(raw, false, "/");
                    if (d.count >= 13 and d.count <= 19) len = d.len;
                }
                if (self.partial_card and cue(left, &.{ "card number starts with", "card starts with", "card prefix" })) {
                    const d = number(raw, self.spoken_digits, " -");
                    if (d.count == 6 or d.count == 8) len = d.len;
                }
                if (self.partial_card and cue(left, &.{ "visa", "mastercard", "amex", "discover" })) {
                    const d = number(raw, false, "");
                    if (d.count == 4 and (d.value < 1900 or d.value > 2099)) len = d.len;
                }
            },
            else => return,
        }
        if (len != 0) try hits.append(a, .{ .start = i, .end = i + len, .replacement = cat.placeholder() });
    }

    fn scan(self: *const Redactor, a: std.mem.Allocator, text: []const u8) ![]Span {
        var hits: std.ArrayList(Span) = .empty;
        errdefer hits.deinit(a);
        for (self.compiled) |*entry| {
            if (entry.category == .url) for (text, 0..) |_, i| {
                if (i != 0 and text[i - 1] != ' ') continue;
                const raw = text[i..];
                if (std.ascii.startsWithIgnoreCase(raw, "tel:")) {
                    const offset: usize = if (raw.len > 4 and raw[4] == '+') 5 else 4;
                    const digits = number(raw[offset..], false, "-");
                    if (digits.count >= 7 and digits.count <= 15) try hits.append(a, .{ .start = i, .end = i + offset + digits.len, .replacement = entry.placeholder });
                    continue;
                }
                if (std.ascii.startsWithIgnoreCase(raw, "file:///") or std.ascii.startsWithIgnoreCase(raw, "ftps://")) {
                    const token = std.mem.trimEnd(u8, raw[0 .. std.mem.indexOfAny(u8, raw, " \t\r\n<>\"") orelse raw.len], ".,;!)");
                    if (token.len > 8) try hits.append(a, .{ .start = i, .end = i + token.len, .replacement = entry.placeholder });
                    continue;
                }
                const relative = std.mem.startsWith(u8, raw, "//");
                const begin = i + @as(usize, if (relative) 2 else 0);
                const labelled = cue(text[0..i], &.{ "visit", "url", "host", "open", "go", "go to", "browse", "profile is" });
                if (labelled or std.ascii.findIgnoreCase(raw[0..@min(raw.len, 255)], " slash ") != null) {
                    if (spokenDomain(raw)) |size| {
                        const finish = urlEnd(text, i + size);
                        if (finish > i + size or labelled) try hits.append(a, .{ .start = i, .end = finish, .replacement = entry.placeholder });
                    }
                }
                const end = domainEnd(text, begin);
                const dot = std.mem.lastIndexOfScalar(u8, text[begin..end], '.') orelse continue;
                const path = urlEnd(text, end);
                if (!relative and !labelled and (path == end or dot + 1 >= end - begin or !std.ascii.isAlphabetic(text[begin + dot + 1]))) continue;
                if (dot != 0 and end - begin - dot >= 3) try hits.append(a, .{ .start = i, .end = urlEnd(text, end), .replacement = entry.placeholder });
            };
            if (entry.category == .email or entry.category == .url) for (text, 0..) |c, i| {
                if (entry.category == .email) {
                    const step = for ([_][]const u8{ " at sign ", " at ", " [at] ", " (at) ", "[at]", " arobase ", " arroba " }) |marker| {
                        if (std.ascii.startsWithIgnoreCase(text[i..], marker)) break marker.len;
                    } else continue;
                    const begin = mailboxStart(text, i);
                    if (begin == i or (step == 4 and !cue(text[0..begin], &.{ "email", "mail", "email is", "mail is", "write to", "contact", "reach", "reach me at", "email me at", "send to" }))) continue;
                    if (spokenDomain(text[i + step ..])) |n| try hits.append(a, .{ .start = begin, .end = i + step + n, .replacement = entry.placeholder });
                } else if (std.ascii.isAlphabetic(c) and (i == 0 or text[i - 1] == ' ')) {
                    const scheme = for ([_][]const u8{ "h t t p s colon slash slash ", "h t t p colon slash slash " }) |p| {
                        if (std.ascii.startsWithIgnoreCase(text[i..], p)) break p.len;
                    } else @as(usize, 0);
                    if (scheme == 0 and !cue(text[0..i], &.{ "visit", "go", "go to", "open", "website", "look at" })) continue;
                    if (spokenDomain(text[i + scheme ..])) |n| try hits.append(a, .{ .start = i, .end = urlEnd(text, i + scheme + n), .replacement = entry.placeholder });
                }
            };
            // Tokenize literal email domains independently of the ASCII spoken grammar.
            if (entry.category == .email) for (text, 0..) |c, at| {
                if (c != '@') continue;
                const local = at - @as(usize, @intFromBool(at > 0 and text[at - 1] == ' '));
                const begin = mailboxStart(text, local);
                if (begin == local) continue;
                const start = at + 1 + @as(usize, @intFromBool(at + 1 < text.len and text[at + 1] == ' '));
                if (start < text.len and text[start] == '[') if (std.mem.indexOfScalar(u8, text[start + 1 ..], ']')) |size| {
                    const literal = text[start + 1 ..][0..size];
                    const addr = if (std.ascii.startsWithIgnoreCase(literal, "IPv6:")) literal[5..] else literal;
                    if ((std.mem.countScalar(u8, addr, '.') == 3 or std.mem.indexOfScalar(u8, addr, ':') != null) and validIp(addr))
                        try hits.append(a, .{ .start = begin, .end = start + size + 2, .replacement = entry.placeholder });
                };
                const end = domainEnd(text, start);
                const dot = std.mem.lastIndexOfScalar(u8, text[start..end], '.') orelse {
                    if (self.internal_mailboxes and end > start and cue(text[0..begin], &.{ "email", "mail", "email is" })) try hits.append(a, .{ .start = begin, .end = end, .replacement = entry.placeholder });
                    continue;
                };
                if (dot == 0 or end - start - dot < 3) continue;
                try hits.append(a, .{ .start = begin, .end = end, .replacement = entry.placeholder });
            };
            if (entry.category == .phone or entry.category == .dob or entry.category == .ip or entry.category == .ssn or entry.category == .card) for (text, 0..) |c, i| {
                if (i > 0 and std.ascii.isAlphanumeric(text[i - 1])) continue;
                try self.extraNumber(a, &hits, text, i, entry.category);
                if ((entry.category == .card and self.partial_card and cue(text[0..i], &.{ "card", "visa", "mastercard", "amex" })) or
                    (entry.category == .ssn and self.partial_ssn and cue(text[0..i], &.{ "ssn", "social security #", "social security", "social security number" })))
                {
                    if (maskedIdentifier(text[i..], entry.category == .card)) |n| {
                        try hits.append(a, .{ .start = i, .end = i + n, .replacement = entry.placeholder });
                        if (entry.category == .card) try self.codeAfter(a, &hits, text, i + n);
                    }
                }
                if (entry.category == .card and self.verification_codes and cue(text[0..i], &.{ "cvv2", "cvc2", "csc", "csc is", "cvv2 is", "cvc2 is", "card pin", "card pin is", "card verification value", "card verification value is", "security code on the back is", "three digits on the back of my card are", "cvv", "cvc", "cvv is", "cvc is", "c v v", "c v c", "cid", "cid is" })) {
                    const digits = number(text[i..], self.spoken_digits, " -");
                    if (digits.count == 3 or digits.count == 4) {
                        try hits.append(a, .{ .start = i, .end = i + digits.len, .replacement = entry.placeholder });
                        try alternate(a, &hits, text, i + digits.len, .card);
                    }
                }
                if (entry.category == .ip and self.spoken_digits and cue(text[0..i], &ips)) {
                    if (dictatedV6(text[i..])) |n| try hits.append(a, .{ .start = i, .end = i + n, .replacement = entry.placeholder });
                }
                if (entry.category == .card and self.partial_card and cue(text[0..i], &.{ "card ending with", "credit card ends with", "card ends with", "payment method ending in", "payment method ends in", "card ending in", "card ends in", "last four of my card", "card last four", "visa ending in", "mastercard ending in", "amex ending in", "discover ending in" })) {
                    const digits = number(text[i..], self.spoken_digits, " -");
                    if (digits.count == 4) {
                        try hits.append(a, .{ .start = i, .end = i + digits.len, .replacement = entry.placeholder });
                        try self.codeAfter(a, &hits, text, i + digits.len);
                    }
                }
                if (entry.category == .ssn and self.partial_ssn and cue(text[0..i], &.{ "ssn", "social security number" }) and std.ascii.startsWithIgnoreCase(text[i..], "xxx-xx-")) {
                    const digits = number(text[i + 7 ..], false, "");
                    if (digits.count == 4) try hits.append(a, .{ .start = i, .end = i + 7 + digits.len, .replacement = entry.placeholder });
                }
                if (entry.category == .card and cue(text[0..i], &.{ "card", "card number", "card is", "card number is" })) {
                    const run = if (self.spoken_digits) groupedDigits(text[i..], 20) else number(text[i..], false, " -,");
                    if (run.count >= 13 and run.count <= 19) {
                        try hits.append(a, .{ .start = i, .end = i + run.len, .replacement = entry.placeholder });
                        try self.codeAfter(a, &hits, text, i + run.len);
                    }
                }
                if (entry.category == .ssn and self.partial_ssn and cue(text[0..i], &.{ "last 4 of my ssn", "last 4 of ssn", "ssn suffix", "last four digits of social security are", "last four digits of my ssn are", "ssn ending in", "ssn last four digits are", "last four of my ssn", "last four of ssn", "ssn last four" })) {
                    const n = number(text[i..], self.spoken_digits, " -");
                    if (n.count == 4) try hits.append(a, .{ .start = i, .end = i + n.len, .replacement = entry.placeholder });
                }
                if (entry.category == .ssn and cue(text[0..i], &.{ "ssn", "ssn is", "s s n", "social security", "social security number", "social security number is" })) {
                    const run = number(text[i..], self.spoken_digits, " -/,");
                    if (self.spoken_digits and run.count < 9) {
                        const grouped = groupedDigits(text[i..], 10);
                        if (grouped.count == 9) try hits.append(a, .{ .start = i, .end = i + grouped.len, .replacement = entry.placeholder });
                    }
                    if (run.count == 9) try hits.append(a, .{ .start = i, .end = i + run.len, .replacement = entry.placeholder });
                }
                if (entry.category == .phone) {
                    const cued = cue(text[0..i], &phones);
                    if (cue(text[0..i], &.{ "dial extension", "call extension", "dial ext", "call ext" })) {
                        const ext = number(text[i..], self.spoken_digits, " -");
                        if (ext.count >= 2 and ext.count <= 6) try hits.append(a, .{ .start = i, .end = i + ext.len, .replacement = entry.placeholder });
                    }
                    if (cue(text[0..i], &.{"area code"}) and i + 12 <= text.len and std.mem.indexOfNone(u8, text[i .. i + 3], "0123456789") == null and std.ascii.startsWithIgnoreCase(text[i + 3 ..], ", number ")) {
                        const digits = number(text[i + 12 ..], false, " -");
                        if (digits.count == 7) try hits.append(a, .{ .start = i, .end = extension(text, i + 12 + digits.len), .replacement = entry.placeholder });
                    }
                    if (cued and self.spoken_digits and std.ascii.startsWithIgnoreCase(text[i..], "plus ")) {
                        const international = groupedDigits(text[i + 5 ..], 16);
                        if (international.count >= 8 and international.count <= 15) try hits.append(a, .{ .start = i, .end = extension(text, i + 5 + international.len), .replacement = entry.placeholder });
                    }
                    if (cued and c == '(' and i + 5 <= text.len and text[i + 1] == '0' and text[i + 4] == ')' and std.ascii.isDigit(text[i + 2]) and std.ascii.isDigit(text[i + 3])) {
                        const tail = std.mem.trimStart(u8, text[i + 5 ..], " ");
                        const digits = number(tail, false, " -");
                        if (digits.count == 8) try hits.append(a, .{ .start = i, .end = extension(text, text.len - tail.len + digits.len), .replacement = entry.placeholder });
                    }
                    if (cued and self.spoken_digits) {
                        const grouped = groupedDigits(text[i..], 12);
                        if ((grouped.count == 8 and (std.ascii.findIgnoreCase(text[i..][0..grouped.len], "double ") != null or std.ascii.findIgnoreCase(text[i..][0..grouped.len], "triple ") != null)) or (grouped.count == 9 and grouped.value >= 10) or grouped.count == 10 or (grouped.count == 11 and std.ascii.startsWithIgnoreCase(text[i..], "one "))) try hits.append(a, .{ .start = i, .end = extension(text, i + grouped.len), .replacement = entry.placeholder });
                    }
                    if (cued or std.mem.startsWith(u8, text[i..], "00")) {
                        const run = number(text[i..], cued and self.spoken_digits, " -,;");
                        if (cued and (run.count == 7 or run.count == 10)) {
                            const next = i + run.len;
                            for ([_][]const u8{ " then ", " or text ", " or ", " and ", " or call " }) |bridge| {
                                if (!std.ascii.startsWithIgnoreCase(text[next..], bridge)) continue;
                                const p = next + bridge.len;
                                const following = number(text[p..], self.spoken_digits, " -,.");
                                if (following.count == 7 or following.count == 10 or (following.count == 4 and std.mem.eql(u8, bridge, " or ") and (following.value < 1900 or following.value > 2099))) try hits.append(a, .{ .start = p, .end = extension(text, p + following.len), .replacement = entry.placeholder });
                            }
                        }
                        if (cued and text.len >= i + 13 and std.mem.startsWith(u8, text[i..], "1-8") and text[i + 5] == '-' and text[i + 3] == text[i + 4] and std.mem.indexOfScalar(u8, "0345678", text[i + 3]) != null) {
                            var p = i + 6;
                            while (p < text.len and std.ascii.isAlphabetic(text[p])) p += 1;
                            if (p == i + 13) try hits.append(a, .{ .start = i, .end = p, .replacement = entry.placeholder });
                        }
                        if ((cued and (run.count == 7 or run.count == 10)) or (std.mem.startsWith(u8, text[i..], "00") and run.count >= 10 and run.count <= 17)) try hits.append(a, .{ .start = i, .end = extension(text, i + run.len), .replacement = entry.placeholder });
                        if (cued and i + 14 <= text.len and std.mem.eql(u8, text[i + 3 ..][0..2], ", ") and std.mem.eql(u8, text[i + 8 ..][0..2], ", ")) {
                            const part = text[i .. i + 14];
                            for (part, 0..) |v, k| {
                                if (k != 3 and k != 4 and k != 8 and k != 9 and !std.ascii.isDigit(v)) break;
                            } else if (i + 14 == text.len or !std.ascii.isDigit(text[i + 14])) try hits.append(a, .{ .start = i, .end = extension(text, i + 14), .replacement = entry.placeholder });
                        }
                    }
                }
                if (entry.category == .ip and cue(text[0..i], &ips)) {
                    var start = i;
                    while (spokenIp(text[start..], self.spoken_digits)) |len| {
                        var finish = start + len;
                        if (std.ascii.startsWithIgnoreCase(text[finish..], " slash ")) {
                            const prefix = number(text[finish + 7 ..], false, "");
                            if (prefix.count > 0 and prefix.count <= 2 and prefix.value <= 32) finish += 7 + prefix.len;
                        }
                        try hits.append(a, .{ .start = start, .end = finish, .replacement = entry.placeholder });
                        start = finish;
                        if (std.ascii.startsWithIgnoreCase(text[start..], " and ")) start += 5 else if (std.ascii.startsWithIgnoreCase(text[start..], " or ")) start += 4 else if (std.mem.startsWith(u8, text[start..], ", ")) start += 2 else break;
                    }
                }
                if (entry.category == .dob and (std.ascii.isAlphanumeric(c) or c >= 0xc0)) {
                    const labelled = cue(text[0..i], &births);
                    if (labelled) if (labelledDate(text[i..], self.spoken_digits)) |size| {
                        try hits.append(a, .{ .start = i, .end = i + size, .replacement = entry.placeholder });
                    };
                    if (!self.birth_cues_only or labelled) if (namedDate(text[i..])) |size| try hits.append(a, .{ .start = i, .end = i + size, .replacement = entry.placeholder });
                }
                if (entry.category == .phone and std.ascii.isDigit(c) and i + 8 <= text.len and cue(text[0..i], &phones)) {
                    const part = text[i..][0..8];
                    if ((part[3] == ' ' or part[3] == '-' or part[3] == '.') and (i + 8 == text.len or !std.ascii.isDigit(text[i + 8]))) {
                        for (part, 0..) |digit, k| {
                            if (k != 3 and !std.ascii.isDigit(digit)) break;
                        } else try hits.append(a, .{ .start = i, .end = extension(text, i + 8), .replacement = entry.placeholder });
                    }
                }
            };
            var finder = entry.re.matcher();
            defer finder.deinit();
            var pos: usize = 0;
            while (pos < text.len) {
                const hit = try finder.findFrom(text, pos) orelse break;
                pos = @max(hit.end, pos + 1);
                var start = hit.start;
                var end = hit.end;
                const value = text[start..end];
                if (entry.category == .phone or entry.category == .card) {
                    const full = std.mem.trimEnd(u8, text[start..][0 .. std.mem.indexOfAny(u8, text[start..], " ,/;\n") orelse text.len - start], ".");
                    if (ipv4(full) and (cue(text[0..start], &.{ "ip", "ip is", "address" }) or (start != 0 and text[start - 1] == '/') or (start + full.len < text.len and text[start + full.len] == '/'))) continue;
                    if (std.mem.indexOfScalar(u8, value, ' ')) |sep| {
                        if (ipv4(value[0..sep]) and ipv4(value[sep + 1 ..])) continue;
                    }
                }
                if (entry.category == .phone or entry.category == .card or entry.category == .ssn) {
                    const ssns = groupPair(text[start..], &.{ 3, 2, 4 });
                    if (ssns orelse groupPair(text[start..], &.{ 3, 3, 4 })) |bounds| {
                        const category: RedactCategory = if (ssns != null) .ssn else .phone;
                        for (self.compiled) |enabled| {
                            if (enabled.category != category) continue;
                            try hits.append(a, .{ .start = start, .end = start + bounds[0], .replacement = enabled.placeholder });
                            try hits.append(a, .{ .start = start + bounds[0] + 1, .end = start + bounds[1], .replacement = enabled.placeholder });
                            break;
                        } else {
                            // Only skip the broad match if a more specific category is enabled.
                            try hits.append(a, .{ .start = start, .end = end, .replacement = entry.placeholder });
                            continue;
                        }
                        pos = start + bounds[1];
                        continue;
                    }
                }
                switch (entry.category) {
                    .email => {
                        if (std.ascii.startsWithIgnoreCase(value, " at ") and std.mem.indexOf(u8, value, ". ") != null) continue;
                        start = mailboxStart(text, start);
                        if (start == hit.start) continue;
                        if (std.ascii.startsWithIgnoreCase(value, " at ") and cue(text[0..hit.start], &.{ "i was", "we were", "they were", "she was", "he was" })) continue;
                        if (std.ascii.startsWithIgnoreCase(value, " at ") and (std.ascii.eqlIgnoreCase(text[start..hit.start], "look") or std.ascii.endsWithIgnoreCase(text[0..hit.start], "reach me"))) continue;
                        if (std.ascii.startsWithIgnoreCase(value, " at ") and (std.ascii.endsWithIgnoreCase(text[0..hit.start], "visit us") or std.ascii.endsWithIgnoreCase(text[0..hit.start], "find us"))) continue;
                        if (std.ascii.startsWithIgnoreCase(value, " at ") and std.ascii.findIgnoreCase(value, " dot ") != null) {
                            const suffix = value[(std.mem.lastIndexOfScalar(u8, value, ' ') orelse 0) + 1 ..];
                            if (conversationalSuffix(suffix)) continue;
                        }
                        end = @max(end, domainEnd(text, end));
                    },
                    .phone => if (value.len >= 13 and value[10] == ' ' and validDate(value[0..10]) and end < text.len and text[end] == ':') continue else if ((hit.end < text.len and std.ascii.isDigit(text[hit.end])) or (start > 0 and std.ascii.isDigit(text[start - 1]))) continue,
                    .ip => {
                        if (self.preserve_quantities and cue(text[0..start], &.{ "version", "version is", "release version" })) continue;
                        if (std.mem.indexOfScalar(u8, value, ':')) |colon| {
                            if (end < text.len and text[end] == '.') {
                                var tail = end;
                                while (tail < text.len and (text[tail] == '.' or std.ascii.isDigit(text[tail]))) tail += 1;
                                while (tail > end and text[tail - 1] == '.') tail -= 1;
                                if (!validIp(text[start..tail])) {
                                    pos = start + colon + 1;
                                    continue;
                                }
                                end = tail;
                            }
                        }
                        if (!validIp(text[start..end])) {
                            if (std.mem.indexOfScalar(u8, value, ':')) |colon| pos = start + colon + 1;
                            continue;
                        }
                        if (end < text.len and text[end] == '/') {
                            const bits = number(text[end + 1 ..], false, "");
                            const max_bits: usize = if (std.mem.indexOfScalar(u8, value, ':') != null) 128 else 32;
                            if (bits.count > 0 and bits.count <= 3 and bits.value <= max_bits) end += 1 + bits.len;
                        }
                        if (end < text.len and text[end] == '%' and std.mem.indexOfScalar(u8, value, ':') != null) {
                            end += 1;
                            while (end < text.len and (std.ascii.isAlphanumeric(text[end]) or text[end] == '_' or text[end] == '-')) end += 1;
                            if (end < text.len and text[end] == '/') {
                                const prefix = number(text[end + 1 ..], false, "");
                                if (prefix.count > 0 and prefix.count <= 3 and prefix.value <= 128) end += 1 + prefix.len;
                            }
                        }
                    },
                    .url => {
                        if (std.mem.indexOfScalar(u8, value, ',')) |comma| {
                            const host = if (std.mem.indexOf(u8, value, "//")) |k| k + 2 else 0;
                            if (comma > host and std.mem.indexOfAny(u8, value[host..comma], "/?#") == null) end = start + comma;
                        }
                        if (std.ascii.findIgnoreCase(text[start..end], ";then")) |sep| {
                            if (start + sep + 5 == end) end = start + sep;
                        }
                        var depth: usize = 0;
                        for (text[start..end], 0..) |c, i| {
                            if (c >= 128 and punctuation(value[i..])) {
                                end = start + i;
                                break;
                            }
                            if (c == '(') depth += 1;
                            if (c == ')') {
                                if (depth == 0) {
                                    end = start + i;
                                    break;
                                }
                                depth -= 1;
                            }
                        }
                        while (end > start and std.mem.indexOfScalar(u8, ".,;!?", text[end - 1]) != null) end -= 1;
                        end = urlEnd(text, end);
                    },
                    .dob => {
                        if (self.preserve_quantities and cue(text[0..start], &.{ "build", "version", "release" }) and end < text.len and text[end] == '.' and end + 1 < text.len and std.ascii.isDigit(text[end + 1])) continue;
                        if (value.len > 4 and value[value.len - 4] == 'T') {
                            if (end + 2 > text.len or !std.ascii.isDigit(text[end]) or !std.ascii.isDigit(text[end + 1])) continue;
                            const hour = std.fmt.parseInt(u8, text[end - 3 .. end - 1], 10) catch continue;
                            const minute = std.fmt.parseInt(u8, text[end .. end + 2], 10) catch continue;
                            if (hour > 23 or minute > 59) continue;
                            end -= 4;
                        }
                        if (!validDate(text[start..end]) or (self.birth_cues_only and !cue(text[0..start], &births))) continue;
                        if (self.birth_cues_only and text.len - end >= 6 and text[end] == 'T' and text[end + 3] == ':' and
                            (std.fmt.parseInt(u8, text[end + 1 .. end + 3], 10) catch 255) < 24 and
                            (std.fmt.parseInt(u8, text[end + 4 .. end + 6], 10) catch 255) < 60)
                        {
                            var time_end = end + 6;
                            if (text.len - time_end >= 3 and text[time_end] == ':' and std.ascii.isDigit(text[time_end + 1]) and std.ascii.isDigit(text[time_end + 2])) time_end += 3;
                            if (time_end < text.len and text[time_end] == 'Z') time_end += 1;
                            end = time_end;
                        }
                    },
                    .ssn => {
                        if (value.len == 9 and std.ascii.endsWithIgnoreCase(text[0..start], "account ")) continue;
                        if (self.preserve_quantities and value.len == 9 and cue(text[0..start], &.{ "tracking number", "tracking" })) continue;
                        if (value.len == 9 and cue(text[0..start], &.{ "employee id", "employee number" })) {
                            try hits.append(a, .{ .start = start, .end = end, .replacement = "[REDACTED:ID]" });
                            continue;
                        }
                    },
                    .card => {
                        if (self.preserve_quantities and cue(text[0..start], &.{ "isbn", "isbn is", "isbn-13" })) continue;
                        if (value.len >= 13 and value[3] == '-' and value[7] == '-' and value[12] == ' ' and text.len >= start + 23 and validDate(text[start + 13 ..][0..10])) continue;
                        if (end + 3 <= text.len and text[end] == '/' and value.len >= 16 and value[value.len - 3] == ' ' and std.ascii.isDigit(text[end + 1]) and std.ascii.isDigit(text[end + 2])) {
                            const month = std.fmt.parseInt(u8, text[end - 2 .. end], 10) catch 0;
                            if (month >= 1 and month <= 12) end -= 3;
                        }
                    },
                }
                if (entry.category == .ip and ipv4(value)) try alternate(a, &hits, text, end, .ip);
                if (entry.category == .card) try self.codeAfter(a, &hits, text, end);
                if (entry.category == .phone) {
                    if (self.preserve_quantities and value.len == 10 and cue(text[0..start], &.{ "utc timestamp", "build number is", "build number" }) and std.mem.indexOfNone(u8, value, "0123456789") == null) continue;
                    if (self.preserve_quantities and cue(text[0..start], &.{ "unix time", "epoch time", "unix timestamp" }) and std.ascii.startsWithIgnoreCase(text[end..], " seconds")) continue;
                    if (self.preserve_quantities and !cue(text[0..start], &.{"phone reference number"}) and cue(text[0..start], &.{ "order", "order number", "invoice", "invoice number", "reference number", "ticket id", "reference id" })) continue;
                    if (self.preserve_quantities and cue(text[0..start], &.{ "total", "quantity" }) and std.ascii.startsWithIgnoreCase(text[end..], " units")) continue;
                    end = extension(text, end);
                }
                pos = end;
                try hits.append(a, .{ .start = start, .end = end, .replacement = entry.placeholder });
            }
        }
        std.mem.sort(Span, hits.items, {}, Span.before);
        var n: usize = 0;
        for (hits.items) |hit| {
            if (n != 0 and hit.start < hits.items[n - 1].end) {
                const last = &hits.items[n - 1];
                if (hit.end - hit.start > last.end - last.start or (hit.start == last.start and hit.end == last.end and std.mem.eql(u8, hit.replacement, RedactCategory.phone.placeholder()))) last.replacement = hit.replacement;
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
        if (start == end) return a.alloc(u8, 0);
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
                if (entry.category == .dob) {
                    // Keep partial day-first dates until the month is complete.
                    var p = text.len -| 32;
                    while (p < text.len) : (p += 1) if (std.ascii.isDigit(text[p])) {
                        const d = dayEnd(text[p..]) orelse continue;
                        if (std.ascii.startsWithIgnoreCase(text[p + d ..], " of ") or std.ascii.startsWithIgnoreCase(" of ", text[p + d ..])) cut = @min(cut, p);
                    };
                    var j = text.len -| 20;
                    while (j < text.len) : (j += 1) {
                        if (j > 0 and std.ascii.isAlphabetic(text[j - 1])) continue;
                        for (months) |m| if (std.ascii.startsWithIgnoreCase(m, text[j..]) or (std.ascii.startsWithIgnoreCase(text[j..], m) and std.mem.indexOfNone(u8, text[j + m.len ..], " ,0123456789") == null)) {
                            cut = @min(cut, j);
                            break;
                        };
                    }
                }
                if (entry.category == .ip) if (std.mem.lastIndexOfScalar(u8, text, '%')) |zone| {
                    if (std.mem.indexOfAny(u8, text[zone..], " \t\r\n") == null) {
                        var begin = zone;
                        while (begin > 0 and (std.ascii.isHex(text[begin - 1]) or text[begin - 1] == ':' or text[begin - 1] == '.')) begin -= 1;
                        cut = @min(cut, begin);
                    }
                };
                var pos = text.len;
                while (pos > 0) {
                    const c = text[pos - 1];
                    if (entry.category == .ip and (std.ascii.isHex(c) or c == ':')) {
                        pos -= 1;
                        continue;
                    }
                    if (c >= 128) {
                        var k = pos - 1;
                        while (k > 0 and text[k] & 0xc0 == 0x80) k -= 1;
                        if (pos - k > 4 or (std.unicode.utf8ByteSequenceLength(text[k]) catch 0) != pos - k) break;
                        if (separator(text[k..pos]) == 0 and @import("../eval.zig").decimalDigit(std.unicode.utf8Decode(text[k..pos]) catch 0) == null) break;
                        pos = k;
                        continue;
                    }
                    if (entry.category == .ip and std.mem.indexOfScalar(u8, "dot", std.ascii.toLower(c)) != null) {
                        pos -= 1;
                        continue;
                    }
                    if (entry.category == .phone and std.mem.indexOfScalar(u8, "extnsioumbr;=,:#", std.ascii.toLower(c)) != null) {
                        pos -= 1;
                        continue;
                    }
                    if (!std.ascii.isDigit(c) and std.mem.indexOfScalar(u8, " +-./()", c) == null) break;
                    pos -= 1;
                }
                // Hold the introductory label with the candidate, including when
                // the backwards scan stopped partway through "phone" or "address".
                const labels: []const []const u8 = switch (entry.category) {
                    .ip => &ips,
                    .ssn => &.{ "ssn", "ssn is", "s s n", "social security", "social security number", "social security number is" },
                    .phone => &phones,
                    else => &.{},
                };
                for (labels) |label| {
                    var begin = pos -| label.len;
                    while (begin <= pos and begin < text.len) : (begin += 1) {
                        if (begin > 0 and std.ascii.isAlphanumeric(text[begin - 1])) continue;
                        if (std.ascii.startsWithIgnoreCase(text[begin..], label) or std.ascii.startsWithIgnoreCase(label, text[begin..])) {
                            pos = begin;
                            break;
                        }
                    }
                }
                cut = @min(cut, pos);
            },
            .email => {
                var pos = text.len;
                while (pos > 0 and localPart(text[pos - 1])) pos -= 1;
                cut = @min(cut, pos);
                // A spelled local part needs its cue retained until the domain closes.
                var initial = text.len -| 96;
                while (initial < text.len) : (initial += 1) {
                    if (!std.ascii.startsWithIgnoreCase(text[initial..], "email ")) continue;
                    const rest = text[initial + 6 ..];
                    if (rest.len >= 2 and rest[1] == ' ') cut = @min(cut, initial);
                }
                var quote: ?usize = null;
                for (text, 0..) |c, i| if (c == '"' and (i == 0 or text[i - 1] != '\\')) {
                    if (quote) |open| {
                        if (std.mem.trim(u8, text[i + 1 ..], " ").len == 0) cut = @min(cut, open);
                        quote = null;
                    } else quote = i;
                };
                if (quote) |open| cut = @min(cut, open);
                // A spoken address can span several callbacks. Hold the local
                // token through "at domain dot tld" and multi-label suffixes.
                var seek: usize = text.len;
                var words: usize = 0;
                while (seek > 0 and words < 10) {
                    seek -= 1;
                    if (text[seek] != ' ') continue;
                    words += 1;
                    for (spoken) |label| if (std.ascii.startsWithIgnoreCase(text[seek..], label) or std.ascii.startsWithIgnoreCase(label, text[seek..])) {
                        cut = @min(cut, mailboxStart(text, seek));
                    };
                    if (std.ascii.startsWithIgnoreCase(text[seek..], " dot ") or std.ascii.startsWithIgnoreCase(" dot ", text[seek..]) or std.ascii.startsWithIgnoreCase(text[seek..], " at ") or std.ascii.startsWithIgnoreCase(" at ", text[seek..])) {
                        const begin = mailboxStart(text, seek);
                        cut = @min(cut, begin);
                    }
                }
                if (std.mem.lastIndexOfScalar(u8, text, '@')) |at| {
                    var possible = true;
                    for (text[at + 1 ..], at + 1..) |c, i| {
                        if (c >= 128 or std.ascii.isAlphanumeric(c) or c == '.' or c == '-') continue;
                        if (c == ' ' and (i == at + 1 or i + 1 == text.len or text[i - 1] == '.' or text[i + 1] == '.')) continue;
                        if (c == ' ' and (std.ascii.startsWithIgnoreCase(" dot ", text[i..]) or std.ascii.startsWithIgnoreCase(text[i..], " dot ") or (i >= 4 and std.ascii.eqlIgnoreCase(text[i - 4 .. i], " dot")))) continue;
                        possible = false;
                        break;
                    }
                    if (possible) {
                        var start = at;
                        if (start > 0 and text[start - 1] == ' ') start -= 1;
                        start = mailboxStart(text, start);
                        cut = @min(cut, start);
                    }
                }
            },
            .url => {
                for ([_][]const u8{ "http : / /", "https : / /", "http: / /", "https: / /", "http :/ /", "https :/ /", "http:/ /", "https:/ /", "http://", "https://", "http ://", "https ://", "http : //", "https : //", "http: //", "https: //", "www." }) |scheme| {
                    var pos = text.len -| scheme.len;
                    while (pos < text.len) : (pos += 1) if (std.ascii.startsWithIgnoreCase(scheme, text[pos..])) {
                        cut = @min(cut, pos);
                        break;
                    };
                    var from: usize = 0;
                    while (std.ascii.findIgnoreCasePos(text, from, scheme)) |start| {
                        from = start + scheme.len;
                        const rest = std.mem.trimStart(u8, text[start + scheme.len ..], " ");
                        if (std.mem.indexOfAny(u8, rest, " \r\n\t<>\"") == null) cut = @min(cut, start);
                    }
                }
            },
        };
        return cut;
    }

    // A match can depend on words before its first masked byte. Retain that
    // context until the whole match can leave the private buffer together.
    fn stableCut(self: *const Redactor, text: []const u8, initial: usize, hits: []const Span) usize {
        var cut = initial;
        var i = text.len;
        var tokens: usize = 0;
        while (i > 0 and tokens < 32) {
            i -= 1;
            if (i != 0 and text[i - 1] != ' ') continue;
            tokens += 1;
            const word = text[i..][0 .. std.mem.indexOfAny(u8, text[i..], " :") orelse text.len - i];
            for (self.compiled) |entry| {
                if (entry.category == .email and tokens <= 32 and (std.ascii.startsWithIgnoreCase(text[i..], "i was ") or std.ascii.startsWithIgnoreCase(text[i..], "we were ") or std.ascii.startsWithIgnoreCase(text[i..], "they were ") or std.ascii.startsWithIgnoreCase(text[i..], "she was ") or std.ascii.startsWithIgnoreCase(text[i..], "he was "))) cut = @min(cut, i);
                if (entry.category == .url and tokens <= 16 and std.ascii.startsWithIgnoreCase(text[i + word.len ..], " dot ")) cut = @min(cut, i);
                const labels: []const []const u8 = switch (entry.category) {
                    .ssn => &.{ "ssn", "social", "s", "last", "tracking", "employee" },
                    .email => &.{ "write", "contact", "reach", "email", "mail", "send", "escribe", "pour" },
                    .ip => &.{ "host", "addresses", "address", "from", "build", "version", "ip", "ipv4" },
                    .phone => &.{ "isbn-10", "isbn-13", "callback", "contact", "utc", "build", "teléfono", "llama", "appelle", "appelez", "téléphone", "area", "direct", "toll", "reference", "unix", "epoch", "call", "phone", "my", "reach", "text", "tel", "telephone", "fax", "ring", "mobile", "dial" },
                    .url => &.{ "profile", "url", "host", "file", "look", "http", "https", "www", "visit", "go", "open", "website", "h" },
                    .card => &.{ "isbn-13", "payment", "cvv2", "cvc2", "csc", "security", "three", "card", "cvv", "cvc", "cid", "c", "visa", "amex", "discover", "mastercard", "isbn", "last" },
                    .dob => &.{ "geboren", "nació", "nato", "data", "date-of-birth", "dob", "d.o.b.", "né", "née", "fecha", "build", "version", "birthday", "birth", "born", "date" },
                };
                if (entry.category == .dob and std.mem.startsWith(u8, word, "生年月日") and tokens <= 5) cut = @min(cut, i);
                if (entry.category == .dob and tokens <= 5 and dayEnd(word) != null) cut = @min(cut, i);
                for (labels) |label| {
                    if (!std.ascii.eqlIgnoreCase(word, label)) continue;
                    const limit: usize = switch (entry.category) {
                        .email => 32,
                        .url => 32,
                        .dob => 18,
                        else => if (self.spoken_digits or std.mem.indexOfAny(u8, text[i..], "0123456789") != null) 24 else 4,
                    };
                    if (tokens <= limit) cut = @min(cut, i);
                }
            }
        }
        // Keep context for expiry and verification fields across callbacks.
        if (self.verification_codes) for (hits) |hit| {
            if (std.mem.eql(u8, hit.replacement, RedactCategory.card.placeholder()) and text.len - hit.end <= 80) cut = @min(cut, hit.start);
        };
        var idx = hits.len;
        while (idx > 0) {
            idx -= 1;
            const hit = hits[idx];
            if (hit.end <= cut) {
                // Do not discard the cue while a second destination is
                // incomplete or would be separated from the first match.
                if (std.mem.eql(u8, hit.replacement, RedactCategory.ip.placeholder()) or std.mem.eql(u8, hit.replacement, RedactCategory.phone.placeholder())) {
                    const rest = text[hit.end..];
                    for ([_][]const u8{ ", ", " and ", " or ", " then ", " or text ", " or call " }) |join| {
                        if (std.ascii.startsWithIgnoreCase(rest, join) or std.ascii.startsWithIgnoreCase(join, rest)) {
                            const next = if (idx + 1 < hits.len) hits[idx + 1] else null;
                            if ((next != null and next.?.start == hit.end + join.len and next.?.end > cut) or (next == null and rest.len < 96)) cut = @min(cut, hit.start);
                        }
                    }
                }
                if (hit.end <= cut) break;
            }
            if (self.verification_codes and idx > 0 and std.mem.eql(u8, hit.replacement, RedactCategory.card.placeholder()) and hit.start - hits[idx - 1].end < 20 and cue(text[hits[idx - 1].end..hit.start], &.{ "cvv", "cvv is", "cvc", "cvc is" })) cut = @min(cut, hits[idx - 1].start);
            var p = hit.start;
            for (0..4) |_| {
                if (p == 0) break;
                p -= 1;
                while (p > 0 and text[p - 1] != ' ') p -= 1;
                if (cue(text[p..hit.start], &.{ "card", "card is", "card number", "card number is" }) or cue(text[p..hit.start], &.{ "look at", "visit", "go to", "open", "website" }) or cue(text[p..hit.start], &phones) or cue(text[p..hit.start], &ips) or cue(text[p..hit.start], &.{ "ssn", "ssn is", "social security number", "social security number is", "email", "mail", "email is" })) cut = @min(cut, p);
            }
            if (hit.start < cut) cut = hit.start;
        }
        while (cut > 0 and cut < text.len and !std.ascii.isWhitespace(text[cut - 1]) and !std.ascii.isWhitespace(text[cut]) and ((text[cut] < 128 and text[cut - 1] < 128) or std.mem.startsWith(u8, text[cut..], "»") or std.mem.startsWith(u8, text[cut..], "”"))) cut -= 1;
        for ([_][]const u8{ "«", "“" }) |opening| {
            if (std.mem.endsWith(u8, text[0..cut], opening)) cut -= opening.len;
        }
        return cut;
    }
    fn localPart(c: u8) bool {
        return c >= 128 or std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, "._%+-'!#$&*/=?^{}|~", c) != null;
    }

    pub fn publish(self: *const Redactor, a: std.mem.Allocator, tail: *std.ArrayList(u8), final: bool) ![]u8 {
        // An incremental byte stream can stop inside a multibyte scalar.
        // Keep the incomplete suffix in the caller's buffer for the next push.
        if (!final and tail.items.len != 0) {
            var start = tail.items.len - 1;
            while (start != 0 and tail.items[start] & 0xc0 == 0x80) start -= 1;
            if ((std.unicode.utf8ByteSequenceLength(tail.items[start]) catch 0) > tail.items.len - start) return a.alloc(u8, 0);
        }
        const raw = tail.items;
        var cut = raw.len;
        if (!final) {
            var boundaries: [4]usize = @splat(0);
            var count: usize = 0;
            var url = false;
            for (raw, 0..) |c, i| {
                if (std.ascii.toLower(c) == 'h' and (std.ascii.startsWithIgnoreCase(raw[i..], "http://") or std.ascii.startsWithIgnoreCase(raw[i..], "https://"))) url = true;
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
        if (!final) cut = self.stableCut(raw, cut, hits);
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

    /// Mask both sides of a crossing match before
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
        var boundary = if (final) text.len else self.stableCut(text, self.unsafeStart(text), all);
        // Snap to a segment boundary, then walk overlapping hits backwards.
        var idx = all.len;
        while (true) {
            while (ready > 0 and starts[ready - 1] + segments[ready - 1].text.len > boundary) ready -= 1;
            boundary = if (ready == 0) 0 else starts[ready - 1] + segments[ready - 1].text.len;
            while (idx > 0 and all[idx - 1].start >= boundary) idx -= 1;
            if (idx == 0 or all[idx - 1].end <= boundary) break;
            boundary = self.stableCut(text, all[idx - 1].start, all[0..idx]);
        }
        if (text.len - boundary > max_private_bytes) return error.RedactionLimitExceeded;
        if (segments.len - ready > 256) return error.RedactionSegmentLimitExceeded;
        if (ready == 0) return 0;
        var n: usize = 0;
        while (n < all.len and all[n].start < boundary) n += 1;
        const hits = all[0..n];
        if (hits.len == 0) return ready;
        const offsets = try a.alloc(usize, count);
        defer a.free(offsets);
        if (@hasField(@TypeOf(segments[0]), "redaction_continuation")) {
            if (self.group_segments) {
                var s: usize = 0;
                for (hits) |hit| {
                    while (s + 1 < ready and starts[s + 1] <= hit.start) s += 1;
                    var k = s + 1;
                    while (k < ready and starts[k] < hit.end) : (k += 1) {
                        segments[k].redaction_continuation = true;
                        if (starts[k] + segments[k].text.len <= hit.end) segments[s].display_end_ms = segments[k].end_ms;
                    }
                }
            }
        }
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
                const masked = try render(a, text, hits[h..], if (self.group_segments and hits[h].start < start) @min(end, hits[h].end) else start, end);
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

test "recognition punctuation, regional identifiers and negative controls" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &RedactCategory.all_default);
    defer r.deinit();
    for ([_][]const u8{ "212 555 0 1 2 3", "212 555 0123 ext 456", "+44 20 7946 0123", "Alice at example.com", "alice at example dot org", "résumé@example.org", "o'neil@example.org", "123 45 6789", "123456789", "192. 0. 2. 1", "2001:db8::1", "1996-02-29", "31/12/1995", "HtTPS://example.org/profile" }) |raw| {
        const out = try r.redact(a, raw);
        defer a.free(out);
        try std.testing.expectEqualStrings("", if (std.mem.startsWith(u8, out, "[REDACTED:") and out[out.len - 1] == ']') "" else out);
    }
    for ([_][]const u8{ "meet at noon", "account 123456789", "999.999.999.999", "1995-02-29", "31/04/1995", "1 2 3 4" }) |raw| {
        const out = try r.redact(a, raw);
        defer a.free(out);
        try std.testing.expectEqualStrings(raw, out);
    }
    try std.testing.expectError(error.InvalidRedactionCategory, RedactCategory.parseList(a, " ; , "));
}

test "hold spoken domains and Unicode local parts at every character boundary" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &.{.email});
    defer r.deinit();
    for ([_][]const u8{ "résumé @ example dot org", "o'neil at example dot org", "first dot last at example dot com" }) |address| {
        for (address, 0..) |c, i| {
            if (c & 0xc0 == 0x80) continue;
            try std.testing.expectEqual(0, r.unsafeStart(address[0..i]));
        }
        const out = try r.redact(a, address);
        defer a.free(out);
        try std.testing.expectEqualStrings("[REDACTED:EMAIL]", out);
    }
}

test "private segment limit is distinct from private byte limit" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &.{.phone});
    defer r.deinit();
    const Part = struct { text: []const u8 = "1", words: []align_mod.WordTiming = &.{} };
    var parts: [257]Part = @splat(.{});
    try std.testing.expectEqual(0, try r.redactReady(a, parts[0..256], false));
    try std.testing.expectError(error.RedactionSegmentLimitExceeded, r.redactReady(a, &parts, false));
}

test "structured identifiers, quoted mailboxes and balanced URL boundaries" {
    const a = std.testing.allocator;
    var red = try Redactor.init(a, &RedactCategory.all_default);
    defer red.deinit();
    for ([_][]const u8{ "IP:192.0.2.1", "::ffff:192.0.2.128", "fe80::1%en0", "2/29/2000", "31/1/1988", "1995/12-25", "\"first last\"@example.org", "JANE@exämple.org", "alice@example.xn--p1ai", "visit us at example.org", "+44 (0)20 7946 0123", "(+1) 212-555-0199", "123.45.6789", "111 22 3333 444 55 6666", "212 555 0199 212 555 0198", "https://example.org/one(two)/private.", "www.example.org/a", "https : //example.org/a" }, [_][]const u8{ "IP:[REDACTED:IP]", "[REDACTED:IP]", "[REDACTED:IP]", "[REDACTED:DOB]", "[REDACTED:DOB]", "1995/12-25", "[REDACTED:EMAIL]", "[REDACTED:EMAIL]", "[REDACTED:EMAIL]", "visit us at example.org", "[REDACTED:PHONE]", "[REDACTED:PHONE]", "[REDACTED:SSN]", "[REDACTED:SSN] [REDACTED:SSN]", "[REDACTED:PHONE] [REDACTED:PHONE]", "[REDACTED:URL].", "[REDACTED:URL]", "[REDACTED:URL]" }) |input, expected| {
        const out = try red.redact(a, input);
        defer a.free(out);
        try std.testing.expectEqualStrings(expected, out);
    }
}

test "keep contextual masks through split introductions and Unicode digits" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &.{ .ip, .phone });
    defer r.deinit();
    for ([_][]const u8{ "IP address 192 dot 168 dot 0 dot 1", "call me at 555-0100 ext. 7 5", "phone: ５５５－０１００" }) |input| {
        const expected = try r.redact(a, input);
        defer a.free(expected);
        try std.testing.expect(std.mem.indexOf(u8, expected, "[REDACTED:") != null);
        for (input, 0..) |c, split| {
            if (c & 0xc0 == 0x80) continue;
            var tail: std.ArrayList(u8) = .empty;
            defer tail.deinit(a);
            try tail.appendSlice(a, input[0..split]);
            const first = try r.publish(a, &tail, false);
            defer a.free(first);
            try std.testing.expectEqualStrings("", first);
            try tail.appendSlice(a, input[split..]);
            const last = try r.publish(a, &tail, true);
            defer a.free(last);
            try std.testing.expectEqualStrings(expected, last);
        }
    }
}

test "structured identifiers survive arbitrary publication boundaries" {
    const a = std.testing.allocator;
    var red = try Redactor.init(a, &RedactCategory.all_default);
    defer red.deinit();
    for ([_][]const u8{ "Call +1 (202) 555-0110 ext. 123456789", "Call +1 202 555 0123 extension number 456", "IP address is 10 dot 0 dot 0 dot 1", "SSN is 1 2 3 4 5 6 7 8 9", "Email j o e at example dot com", "Born 31st of January 2020", "Open HTTPS : / / example.org/a?b=c" }) |input| {
        const expected = try red.redact(a, input);
        defer a.free(expected);
        try std.testing.expect(std.mem.indexOf(u8, expected, "[REDACTED:") != null);
        for (0..input.len) |i| {
            var tail: std.ArrayList(u8) = .empty;
            defer tail.deinit(a);
            try tail.appendSlice(a, input[0..i]);
            const early = try red.publish(a, &tail, false);
            defer a.free(early);
            try tail.appendSlice(a, input[i..]);
            const end = try red.publish(a, &tail, true);
            defer a.free(end);
            const combined = try std.mem.concat(a, u8, &.{ early, if (early.len != 0 and end.len != 0) @as([]const u8, " ") else "", end });
            defer a.free(combined);
            try std.testing.expectEqualStrings(expected, combined);
        }
    }
    red.preserve_quantities = true;
    const qty = "Total 123 456 7890 units";
    const out = try red.redact(a, qty);
    defer a.free(out);
    try std.testing.expectEqualStrings(qty, out);
}

test "cued identifiers survive multiple commits and an empty flush" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &RedactCategory.all_default);
    defer r.deinit();
    r.verification_codes = true;
    r.spoken_digits = true;
    for ([_][]const u8{ "Call 555 1234 then extension 21", "IP address is 10 dot 0 dot 0 dot 1", "IP is one nine two point one six eight point zero point one", "SSN 1 2 3 4 5 6 7 8 9", "email j o h n dot s m i t h at foo dash bar dot org", "Card 4111 1111 1111 1111. CVV is 123", "https colon slash slash example dot org" }) |id| {
        const input = try std.mem.concat(a, u8, &.{ "Please note ", id, " and call me next week when we have a moment to chat about the picnic and the school trip in July." });
        defer a.free(input);
        const expected = try r.redact(a, input);
        defer a.free(expected);
        try std.testing.expect(std.mem.indexOf(u8, expected, "[REDACTED:") != null);
        try std.testing.expect(std.mem.indexOfAny(u8, expected, "0123456789") == null);
        for ([_]usize{ 1, 3, 8, 15, 24 }) |step| {
            var tail: std.ArrayList(u8) = .empty;
            defer tail.deinit(a);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            var i: usize = 0;
            while (true) {
                const final = i == input.len;
                const end = @min(i + step, input.len);
                try tail.appendSlice(a, input[i..end]);
                const part = try r.publish(a, &tail, final);
                defer a.free(part);
                if (part.len != 0) {
                    if (out.items.len != 0) try out.append(a, ' ');
                    try out.appendSlice(a, part);
                    try std.testing.expect(std.mem.startsWith(u8, expected, out.items));
                }
                if (final) break;
                i = end;
            }
            try std.testing.expectEqualStrings(expected, out.items);
        }
    }
}

test "cross-segment display grouping preserves distinct identifiers" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &.{.ssn});
    defer r.deinit();
    r.group_segments = true;
    const Part = struct { text: []u8, words: []align_mod.WordTiming = &.{} };
    var parts: [6]Part = undefined;
    for (&parts, [_][]const u8{ "111", "22", "3333", "444", "55", "6666" }) |*part, raw| {
        part.* = .{ .text = try a.dupe(u8, raw) };
    }
    defer for (parts) |part| a.free(part.text);
    try r.redactSegments(a, &parts);
    for (parts, 0..) |part, i| try std.testing.expectEqualStrings(if (i % 3 == 0) "[REDACTED:SSN]" else "", part.text);
}

pub fn validateModifiers(categories: []const RedactCategory, spoken: bool, codes: bool) !void {
    var digits = false;
    var card = false;
    for (categories) |cat| {
        if (cat == .card) card = true;
        if (cat != .email and cat != .url) digits = true;
    }
    if ((spoken and !digits) or (codes and !card)) return error.InvalidArgument;
}

test "contextual masking agrees across character pushes and finalization" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &RedactCategory.all_default);
    defer r.deinit();
    r.spoken_digits = true;
    r.verification_codes = true;
    r.partial_card = true;
    for ([_][]const u8{
        "Text 202‑555‑0145 now",
        "My address is «sam@example.org».",
        "Look at example dot org slash getting dash started",
        "Card ending in 1111",
        "IP address is 192 dot 168 dot 0 dot 1, 10 dot 0 dot 0 dot 1",
        "Card four one one one one one one one one one one one one one one one",
        "Card 4111 1111 1111 1111 CVV one two three",
        "born on the 5th of May 1990",
        "SSN one two three, four five, six seven eight nine one more time",
    }) |prefix| {
        const text = try std.mem.concat(a, u8, &.{ prefix, " and please call me next Thursday after lunch." });
        defer a.free(text);
        const batch = try r.redact(a, text);
        defer a.free(batch);
        try std.testing.expect(std.mem.indexOf(u8, batch, "[REDACTED:") != null);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        for (0..text.len + 1) |i| {
            if (i < text.len) try buf.append(a, text[i]);
            const part = try r.publish(a, &buf, i == text.len);
            defer a.free(part);
            if (part.len == 0) continue;
            if (out.items.len > 0) try out.append(a, ' ');
            try out.appendSlice(a, part);
        }
        try std.testing.expectEqualStrings(batch, out.items);
    }
}

test "optional narrow policies retain ordinary text" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &.{ .email, .ssn, .dob, .phone });
    defer r.deinit();
    r.partial_ssn = true;
    r.birth_cues_only = true;
    r.internal_mailboxes = true;
    r.preserve_quantities = true;
    for ([_][2][]const u8{
        .{ "SSN ending in 1234", "SSN ending in [REDACTED:SSN]" },
        .{ "DOB 1990-05-01T09:30:00Z", "DOB [REDACTED:DOB]" },
        .{ "Meeting on 1990-05-01T09:30Z", "Meeting on 1990-05-01T09:30Z" },
        .{ "Meeting on May 1, 1990", "Meeting on May 1, 1990" },
        .{ "Email sam@office", "Email [REDACTED:EMAIL]" },
        .{ "Order 1234567890", "Order 1234567890" },
    }) |example| {
        const actual = try r.redact(a, example[0]);
        defer a.free(actual);
        try std.testing.expectEqualStrings(example[1], actual);
    }
}

test "card suffix masking covers aligned words without changing contact controls" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &.{ .phone, .ip, .card });
    defer r.deinit();
    r.partial_card = true;
    r.group_segments = true;
    r.preserve_quantities = true;
    const words = try a.alloc(align_mod.WordTiming, 1);
    words[0] = .{ .start_ms = 0, .end_ms = 500, .probability = 1, .text = try a.dupe(u8, "Card ending in 1111") };
    const Part = struct { text: []u8, words: []align_mod.WordTiming };
    var parts = [_]Part{.{ .text = try a.dupe(u8, words[0].text), .words = words }};
    defer {
        for (parts[0].words) |w| w.deinit(a);
        a.free(parts[0].words);
        a.free(parts[0].text);
    }
    try r.redactSegments(a, &parts);
    try std.testing.expectEqualStrings("Card ending in [REDACTED:CARD]", parts[0].text);
    try std.testing.expectEqualStrings(parts[0].text, parts[0].words[0].text);
    const text = try r.redact(a, "Reference number 2024123456. Phone 2024123456. Version 1.2.3.4. IP 1.2.3.4");
    defer a.free(text);
    try std.testing.expectEqualStrings("Reference number 2024123456. Phone [REDACTED:PHONE]. Version 1.2.3.4. IP [REDACTED:IP]", text);
}

test "mask contact alternatives and local dates while retaining non-contact numbers" {
    const a = std.testing.allocator;
    var r = try Redactor.init(a, &RedactCategory.all_default);
    defer r.deinit();
    r.preserve_quantities = true;
    r.verification_codes = true;
    r.spoken_digits = true;
    for ([_][2][]const u8{
        .{ "Fax +1 (202) 555-0180 or 0191", "Fax [REDACTED:PHONE] or [REDACTED:PHONE]" },
        .{ "Contact ann@example.org;ben@example.org", "Contact [REDACTED:EMAIL];[REDACTED:EMAIL]" },
        .{ "DOB 1989年7月4日", "DOB [REDACTED:DOB]" },
        .{ "Our build number is 2026122801", "Our build number is 2026122801" },
        .{ "Card 4111 1111 1111 1111, CVC2 999", "Card [REDACTED:CARD], CVC2 [REDACTED:CARD]" },
        .{ "I was at example dot com yesterday.", "I was at example dot com yesterday." },
    }) |pair| {
        const text = try r.redact(a, pair[0]);
        defer a.free(text);
        try std.testing.expectEqualStrings(pair[1], text);
    }
}
