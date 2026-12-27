//! Hotword / Custom Vocabulary Prefix-Trie Logit Booster (`--hotword`).
//! Tokenizes user-supplied domain terms (names, acronyms, medical/legal/code jargon)
//! into BPE token sequences (both bare and leading-space variants), tracks active prefix
//! matches at every decoder step, and boosts valid next continuations cleanly!
const std = @import("std");
const tok_mod = @import("../model/tokenizer.zig");

pub const HotwordTrie = struct {
    const Set = std.AutoHashMapUnmanaged(u32, void);
    sequences: [][]u32,
    // Keys borrow bytes from sequences. Every set includes the continuations
    // of its proper suffixes, so decoding only needs the longest match.
    prefixes: std.StringHashMap(Set),
    max_prefix: usize,
    boost: f32 = 2.5,

    pub fn init(
        allocator: std.mem.Allocator,
        tokenizer: *const tok_mod.Tokenizer,
        phrases: []const []const u8,
        boost: f32,
    ) !HotwordTrie {
        var seqs: std.ArrayList([]u32) = .empty;
        errdefer {
            for (seqs.items) |s| allocator.free(s);
            seqs.deinit(allocator);
        }

        const addUnique = struct {
            fn push(a: std.mem.Allocator, list: *std.ArrayList([]u32), tok: *const tok_mod.Tokenizer, s: []const u8) !void {
                const enc = try tok.encode(a, s);
                errdefer a.free(enc);
                if (enc.len == 0) {
                    a.free(enc);
                    return;
                }
                try list.append(a, enc);
            }
        }.push;

        for (phrases) |raw_phrase| {
            const phrase = std.mem.trim(u8, raw_phrase, " \t\r\n");
            if (phrase.len == 0) continue;

            // Variant 1 & 2: exact bare + leading-space phrase
            try addUnique(allocator, &seqs, tokenizer, phrase);
            const spaced_str = try std.fmt.allocPrint(allocator, " {s}", .{phrase});
            defer allocator.free(spaced_str);
            try addUnique(allocator, &seqs, tokenizer, spaced_str);

            // Variant 3 & 4: lowercase bare + leading-space phrase (improves mid-sentence recall!)
            const lower_str = try allocator.alloc(u8, phrase.len);
            defer allocator.free(lower_str);
            for (phrase, 0..) |c, i| lower_str[i] = std.ascii.toLower(c);
            if (!std.mem.eql(u8, lower_str, phrase)) {
                try addUnique(allocator, &seqs, tokenizer, lower_str);
                const lower_spaced = try std.fmt.allocPrint(allocator, " {s}", .{lower_str});
                defer allocator.free(lower_spaced);
                try addUnique(allocator, &seqs, tokenizer, lower_spaced);
            }

            // Variant 5 & 6: Title-Case bare + leading-space phrase (improves sentence-start recall!)
            if (phrase.len > 0 and std.ascii.isLower(phrase[0])) {
                const title_str = try allocator.dupe(u8, phrase);
                defer allocator.free(title_str);
                title_str[0] = std.ascii.toUpper(title_str[0]);
                try addUnique(allocator, &seqs, tokenizer, title_str);
                const title_spaced = try std.fmt.allocPrint(allocator, " {s}", .{title_str});
                defer allocator.free(title_spaced);
                try addUnique(allocator, &seqs, tokenizer, title_spaced);
            }
        }

        var index = std.StringHashMap(Set).init(allocator);
        errdefer freeIndex(allocator, &index);
        var longest: usize = 0;
        for (seqs.items) |seq| {
            longest = @max(longest, seq.len - 1);
            for (seq, 0..) |id, i| {
                const slot = try index.getOrPut(std.mem.sliceAsBytes(seq[0..i]));
                if (!slot.found_existing) slot.value_ptr.* = .empty;
                try slot.value_ptr.put(allocator, id, {});
            }
        }
        var it = index.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            var skip: usize = @sizeOf(u32);
            while (skip < key.len) : (skip += @sizeOf(u32)) {
                const suffix = index.get(key[skip..]) orelse continue;
                var tokens = suffix.keyIterator();
                while (tokens.next()) |tok| try entry.value_ptr.put(allocator, tok.*, {});
            }
        }
        return .{ .sequences = try seqs.toOwnedSlice(allocator), .prefixes = index, .max_prefix = longest, .boost = boost };
    }

    fn freeIndex(a: std.mem.Allocator, index: *std.StringHashMap(Set)) void {
        var it = index.valueIterator();
        while (it.next()) |set| set.deinit(a);
        index.deinit();
    }

    pub fn deinit(self: *HotwordTrie, allocator: std.mem.Allocator) void {
        freeIndex(allocator, &self.prefixes);
        for (self.sequences) |s| allocator.free(s);
        allocator.free(self.sequences);
        self.* = undefined;
    }

    pub fn applyBias(self: *const HotwordTrie, history: []const u32, logits: []f32) void {
        if (self.boost == 0) return;
        const initial = self.prefixes.get("") orelse return;
        var continuations: Set = .empty;
        var i = history.len -| self.max_prefix;
        while (i < history.len) : (i += 1) {
            continuations = self.prefixes.get(std.mem.sliceAsBytes(history[i..])) orelse continue;
            break;
        }
        var it = continuations.keyIterator();
        while (it.next()) |id| {
            if (id.* < logits.len) logits[id.*] += self.boost;
        }
        var starts = initial.keyIterator();
        while (starts.next()) |id| {
            if (id.* < logits.len and !continuations.contains(id.*)) logits[id.*] += self.boost * 0.5;
        }
    }
};

test "HotwordTrie boosts initial and continuation BPE tokens without double-boosting shared prefixes" {
    const a = std.testing.allocator;
    var tok = try tok_mod.Tokenizer.initSynthetic(a, 256);
    defer tok.deinit(a);

    var trie = try HotwordTrie.init(a, &tok, &.{ "Zig", "Zebra" }, 3.0);
    defer trie.deinit(a);

    var logits: [256]f32 = @splat(0.0);
    const hist = [_]u32{'Z'};
    trie.applyBias(&hist, &logits);
    // 'Z' is shared by BOTH "Zig" and "Zebra" -> boosted ONCE (0.5 * 3.0 = 1.5, NOT 3.0!)
    // 'i' and 'e' (continuations after 'Z') each get +3.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), logits['Z'], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), logits['i'], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), logits['e'], 1e-4);
}

test "more than 128 hotword continuations receive exactly one boost" {
    const a = std.testing.allocator;
    const pieces = try a.alloc([]u8, 133);
    var phrases: [130][]const u8 = undefined;
    // Use alphabetic pieces so each continuation is one pre-tokenized word.
    for (pieces[0..129], 0..) |*piece, i| {
        piece.* = try a.dupe(u8, &.{ @intCast('a' + i / 26), @intCast('a' + i % 26) });
        phrases[i] = try std.fmt.allocPrint(a, "!{s}", .{piece.*});
    }
    defer for (phrases[0..129]) |phrase| a.free(phrase);
    phrases[129] = phrases[128];
    pieces[129] = try a.dupe(u8, "!");
    pieces[130] = try a.dupe(u8, " ");
    pieces[131] = try a.dupe(u8, " !");
    pieces[132] = try a.dupe(u8, "z");
    var tok = try tok_mod.Tokenizer.initFromTokens(a, pieces, 256);
    defer tok.deinit(a);
    var trie = try HotwordTrie.init(a, &tok, &phrases, 3);
    defer trie.deinit(a);
    var logits: [256]f32 = @splat(0);
    trie.applyBias(&.{129}, &logits);
    for (logits[0..129]) |v| try std.testing.expectEqual(@as(f32, 3), v);
}
