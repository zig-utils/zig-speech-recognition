//! Hotword / Custom Vocabulary Prefix-Trie Logit Booster (`--hotword`).
//! Tokenizes user-supplied domain terms (names, acronyms, medical/legal/code jargon)
//! into BPE token sequences (both bare and leading-space variants), tracks active prefix
//! matches at every decoder step, and boosts valid next continuations cleanly!
const std = @import("std");
const tok_mod = @import("../model/tokenizer.zig");

fn upperBasic(cp: u21) u21 {
    if (cp >= 'a' and cp <= 'z') return cp - 32;
    if ((cp >= 0x00E0 and cp <= 0x00F6) or (cp >= 0x00F8 and cp <= 0x00FE)) return cp - 32;
    if (cp >= 0x0430 and cp <= 0x044F) return cp - 32;
    if ((cp >= 0x03B1 and cp <= 0x03C1) or (cp >= 0x03C3 and cp <= 0x03CB)) return cp - 32;
    return switch (cp) {
        0x00FF => 0x0178,
        0x0153 => 0x0152,
        0x0451 => 0x0401,
        else => cp,
    };
}

/// Uppercase the first scalar. Whole scalars are rewritten, so `ñora` becomes
/// `Ñora` and stays valid UTF-8.
fn capitalize(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var it = (try std.unicode.Utf8View.init(text)).iterator();
    const first = it.nextCodepoint() orelse return a.dupe(u8, text);
    var buf: [4]u8 = undefined;
    const n = try std.unicode.utf8Encode(upperBasic(first), &buf);
    return std.mem.concat(a, u8, &.{ buf[0..n], text[it.i..] });
}

pub const HotwordTrie = struct {
    const Set = std.AutoHashMapUnmanaged(u32, void);
    const Node = struct {
        edges: std.AutoHashMapUnmanaged(u32, usize) = .empty,
        next: Set = .empty,
        fail: usize = 0,
    };
    sequences: [][]u32,
    nodes: []Node,
    max_prefix: usize,
    boost: f32 = 2.5,
    tokenizer_calls: usize = 0,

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

        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        var calls: usize = 0;
        const addUnique = struct {
            fn push(counter: *usize, a: std.mem.Allocator, unique: *std.StringHashMap(void), list: *std.ArrayList([]u32), tok: *const tok_mod.Tokenizer, s: []const u8) !void {
                counter.* += 1;
                const enc = try tok.encode(a, s);
                errdefer a.free(enc);
                if (enc.len == 0 or (try unique.getOrPut(std.mem.sliceAsBytes(enc))).found_existing) {
                    a.free(enc);
                    return;
                }
                try list.append(a, enc);
            }
        }.push;

        var inputs = std.StringHashMap(void).init(allocator);
        defer inputs.deinit();
        for (phrases) |raw_phrase| {
            const phrase = std.mem.trim(u8, raw_phrase, " \t\r\n");
            if (phrase.len == 0 or (try inputs.getOrPut(phrase)).found_existing) continue;

            // Variant 1 & 2: exact bare + leading-space phrase
            try addUnique(&calls, allocator, &seen, &seqs, tokenizer, phrase);
            const spaced_str = try std.fmt.allocPrint(allocator, " {s}", .{phrase});
            defer allocator.free(spaced_str);
            try addUnique(&calls, allocator, &seen, &seqs, tokenizer, spaced_str);

            // Variant 3 & 4: lowercase bare + leading-space phrase (improves mid-sentence recall!)
            const lower_str = try @import("../casefold.zig").normalize(allocator, phrase, false);
            defer allocator.free(lower_str);
            if (!std.mem.eql(u8, lower_str, phrase)) {
                try addUnique(&calls, allocator, &seen, &seqs, tokenizer, lower_str);
                const lower_spaced = try std.fmt.allocPrint(allocator, " {s}", .{lower_str});
                defer allocator.free(lower_spaced);
                try addUnique(&calls, allocator, &seen, &seqs, tokenizer, lower_spaced);
            }

            // Variant 5 & 6: sentence-start spellings, bare and with a leading space.
            // Capitalize both the caller's casing and the lowercase form, so `barangay
            // San Isidro` keeps its names and `ÁNGELES` also gains `Ángeles`.
            for ([_][]const u8{ phrase, lower_str }) |spelling| {
                const title_str = try capitalize(allocator, spelling);
                defer allocator.free(title_str);
                if (std.mem.eql(u8, title_str, phrase)) continue;
                try addUnique(&calls, allocator, &seen, &seqs, tokenizer, title_str);
                const title_spaced = try std.fmt.allocPrint(allocator, " {s}", .{title_str});
                defer allocator.free(title_spaced);
                try addUnique(&calls, allocator, &seen, &seqs, tokenizer, title_spaced);
            }
        }

        var nodes: std.ArrayList(Node) = .empty;
        errdefer {
            freeNodes(allocator, nodes.items);
            nodes.deinit(allocator);
        }
        try nodes.append(allocator, .{});
        var longest: usize = 0;
        for (seqs.items) |seq| {
            longest = @max(longest, seq.len - 1);
            var at: usize = 0;
            for (seq, 0..) |id, i| {
                try nodes.items[at].next.put(allocator, id, {});
                if (i + 1 == seq.len) break;
                const entry = try nodes.items[at].edges.getOrPut(allocator, id);
                if (!entry.found_existing) {
                    entry.value_ptr.* = nodes.items.len;
                    at = nodes.items.len;
                    try nodes.append(allocator, .{});
                } else at = entry.value_ptr.*;
            }
        }
        // Breadth-first failure links avoid rehashing every suffix of every prefix.
        var queue: std.ArrayList(usize) = .empty;
        defer queue.deinit(allocator);
        try queue.append(allocator, 0);
        var qi: usize = 0;
        while (qi < queue.items.len) : (qi += 1) {
            const parent = queue.items[qi];
            var it = nodes.items[parent].edges.iterator();
            while (it.next()) |edge| {
                const child = edge.value_ptr.*;
                try queue.append(allocator, child);
                if (parent == 0) continue;
                const f = advance(nodes.items, nodes.items[parent].fail, edge.key_ptr.*);
                nodes.items[child].fail = f;
                if (f != 0) {
                    var inherited = nodes.items[f].next.keyIterator();
                    while (inherited.next()) |id| try nodes.items[child].next.put(allocator, id.*, {});
                }
            }
        }
        const owned = try seqs.toOwnedSlice(allocator);
        errdefer {
            for (owned) |seq| allocator.free(seq);
            allocator.free(owned);
        }
        return .{ .tokenizer_calls = calls, .sequences = owned, .nodes = try nodes.toOwnedSlice(allocator), .max_prefix = longest, .boost = boost };
    }

    fn advance(nodes: []const Node, start: usize, id: u32) usize {
        var at = start;
        while (true) {
            if (nodes[at].edges.get(id)) |next| return next;
            if (at == 0) return 0;
            at = nodes[at].fail;
        }
    }
    fn freeNodes(a: std.mem.Allocator, nodes: []Node) void {
        for (nodes) |*node| {
            node.edges.deinit(a);
            node.next.deinit(a);
        }
    }

    pub fn deinit(self: *HotwordTrie, allocator: std.mem.Allocator) void {
        freeNodes(allocator, self.nodes);
        allocator.free(self.nodes);
        for (self.sequences) |s| allocator.free(s);
        allocator.free(self.sequences);
        self.* = undefined;
    }

    pub fn applyBias(self: *const HotwordTrie, history: []const u32, logits: []f32) void {
        var at: usize = 0;
        for (history[history.len -| self.max_prefix..]) |id| at = advance(self.nodes, at, id);
        self.applyState(at, logits);
    }

    pub fn step(self: *const HotwordTrie, state: usize, id: u32) usize {
        return advance(self.nodes, state, id);
    }

    pub fn applyState(self: *const HotwordTrie, at: usize, logits: []f32) void {
        if (self.boost == 0) return;
        const initial = self.nodes[0].next;
        const continuations: Set = if (at == 0) .empty else self.nodes[at].next;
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
    try std.testing.expectEqual(258, trie.sequences.len);
    var logits: [256]f32 = @splat(0);
    trie.applyBias(&.{129}, &logits);
    for (logits[0..129]) |v| try std.testing.expectEqual(@as(f32, 3), v);
}

test "hotword branches share a prefix but retain independent rollback states" {
    const a = std.testing.allocator;
    var tok = try tok_mod.Tokenizer.initSynthetic(a, 256);
    defer tok.deinit(a);
    var trie = try HotwordTrie.init(a, &tok, &.{ "Zig", "Zebra", "igloo" }, 3);
    defer trie.deinit(a);
    const parent = trie.step(0, 'Z');
    for ("ieX") |branch| {
        const child = trie.step(parent, branch);
        var replay: [256]f32 = @splat(0);
        var incremental: [256]f32 = @splat(0);
        trie.applyBias(&.{ 'Z', branch }, &replay);
        trie.applyState(child, &incremental);
        try std.testing.expectEqualSlices(f32, &replay, &incremental);
    }
}

fn byteTokenizer(a: std.mem.Allocator) !tok_mod.Tokenizer {
    const raw = try a.alloc([]u8, 256);
    for (raw, 0..) |*piece, i| piece.* = try a.dupe(u8, &.{@intCast(i)});
    return tok_mod.Tokenizer.initFromTokens(a, raw, 300);
}

test "Philippine place names keep valid UTF-8 in every hotword variant" {
    const a = std.testing.allocator;
    var tok = try byteTokenizer(a);
    defer tok.deinit(a);
    var trie = try HotwordTrie.init(a, &tok, &.{ "Parañaque", "Lapu-Lapu", "barangay San Isidro", "ÁNGELES", "ñora", "Dumaguete" }, 3);
    defer trie.deinit(a);
    var spellings = std.StringHashMap(void).init(a);
    defer {
        var it = spellings.keyIterator();
        while (it.next()) |k| a.free(k.*);
        spellings.deinit();
    }
    for (trie.sequences) |seq| {
        var bytes: std.ArrayList(u8) = .empty;
        for (seq) |id| try bytes.appendSlice(a, tok.tokenBytes(id));
        // Every complete hotword sequence is whole scalars, never a split byte.
        try std.testing.expect(std.unicode.utf8ValidateSlice(bytes.items));
        try spellings.put(try bytes.toOwnedSlice(a), {});
    }
    for ([_][]const u8{ "Parañaque", " Parañaque", "parañaque", " parañaque", "Lapu-Lapu", " lapu-lapu", "barangay San Isidro", "Barangay San Isidro", " Barangay San Isidro", "ÁNGELES", " ángeles", "Ñora", " ñora", " Dumaguete", " dumaguete" }) |want| {
        if (!spellings.contains(want)) {
            std.debug.print("missing hotword spelling '{s}'\n", .{want});
            return error.TestExpectedEqual;
        }
    }
    try std.testing.expect(!spellings.contains("paraÑaque"));
}

test "hotword bias completes a multibyte letter after its lead byte" {
    const a = std.testing.allocator;
    var tok = try byteTokenizer(a);
    defer tok.deinit(a);
    var trie = try HotwordTrie.init(a, &tok, &.{"Parañaque"}, 3);
    defer trie.deinit(a);
    // " Para" then the lead byte of ñ (C3 B1): only the continuation byte
    // receives the full boost, so the boosted path cannot stop mid-scalar.
    const history = [_]u32{ ' ', 'P', 'a', 'r', 'a', 0xC3 };
    var logits: [300]f32 = @splat(0);
    trie.applyBias(&history, &logits);
    try std.testing.expectEqual(@as(f32, 3), logits[0xB1]);
    for (logits, 0..) |v, id| if (id != 0xB1) try std.testing.expect(v < 3);
    // The lowercase variant shares the trie and continues the same way.
    var lower: [300]f32 = @splat(0);
    trie.applyBias(&.{ ' ', 'p', 'a', 'r', 'a', 0xC3 }, &lower);
    try std.testing.expectEqual(@as(f32, 3), lower[0xB1]);
    // After the full word, nothing is a continuation; starts get half boost.
    var done: [300]f32 = @splat(0);
    trie.applyBias(&.{ ' ', 'P', 'a', 'r', 'a', 0xC3, 0xB1, 'a', 'q', 'u', 'e' }, &done);
    try std.testing.expectEqual(@as(f32, 1.5), done[' ']);
    try std.testing.expectEqual(@as(f32, 0), done[0xB1]);
}

test "invalid UTF-8 hotwords are rejected instead of boosting stray bytes" {
    const a = std.testing.allocator;
    var tok = try byteTokenizer(a);
    defer tok.deinit(a);
    try std.testing.expectError(error.InvalidUtf8, HotwordTrie.init(a, &tok, &.{"Para\xc3"}, 3));
}

test "case variants preserve original accented and Greek hotwords once" {
    const a = std.testing.allocator;
    const pieces = [_][]const u8{ " ", "\xc3", "\x89", "\xa9", "\xce", "\x91", "\xb1", "É", "é", "Α", "α" };
    const raw = try a.alloc([]u8, pieces.len);
    for (raw, pieces) |*dst, src| dst.* = try a.dupe(u8, src);
    var tok = try tok_mod.Tokenizer.initFromTokens(a, raw, 64);
    defer tok.deinit(a);
    var trie = try HotwordTrie.init(a, &tok, &.{ "é", "É", "α" }, 2);
    defer trie.deinit(a);
    try std.testing.expectEqual(8, trie.sequences.len);
    var logits: [64]f32 = @splat(0);
    trie.applyBias(&.{}, &logits);
    for (logits[7..11]) |boost| try std.testing.expectEqual(1, boost);
}
