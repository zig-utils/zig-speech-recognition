//! Hotword / Custom Vocabulary Prefix-Trie Logit Booster (`--hotword`).
//! Tokenizes user-supplied domain terms (names, acronyms, medical/legal/code jargon)
//! into BPE token sequences (both bare and leading-space variants), tracks active prefix
//! matches at every decoder step, and boosts valid next continuations cleanly!
const std = @import("std");
const tok_mod = @import("../model/tokenizer.zig");

pub const HotwordTrie = struct {
    sequences: [][]u32,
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
                if (enc.len == 0) {
                    a.free(enc);
                    return;
                }
                for (list.items) |existing| {
                    if (std.mem.eql(u32, existing, enc)) {
                        a.free(enc);
                        return;
                    }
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
        }

        return .{
            .sequences = try seqs.toOwnedSlice(allocator),
            .boost = boost,
        };
    }

    pub fn deinit(self: *HotwordTrie, allocator: std.mem.Allocator) void {
        for (self.sequences) |s| allocator.free(s);
        allocator.free(self.sequences);
        self.* = undefined;
    }

    /// Apply additive logit boosts for every hotword sequence whose prefix matches the tail
    /// of `history` (including depth 0 for the starting token of each hotword!).
    pub fn applyBias(self: *const HotwordTrie, history: []const u32, logits: []f32) void {
        if (self.sequences.len == 0 or self.boost == 0.0) return;
        for (self.sequences) |seq| {
            if (seq.len == 0) continue;
            // Starting token gets a modest initial boost (0.5x), continuations get full 1.0x boost
            if (seq[0] < logits.len) {
                logits[seq[0]] += self.boost * 0.5;
            }
            const max_prefix = @min(history.len, seq.len - 1);
            var matched_len: usize = 1;
            while (matched_len <= max_prefix) : (matched_len += 1) {
                const tail = history[history.len - matched_len ..];
                if (std.mem.eql(u32, tail, seq[0..matched_len])) {
                    const next_tok = seq[matched_len];
                    if (next_tok < logits.len) {
                        logits[next_tok] += self.boost;
                    }
                }
            }
        }
    }
};

test "HotwordTrie boosts initial and continuation BPE tokens accurately" {
    const a = std.testing.allocator;
    var tok = try tok_mod.Tokenizer.initSynthetic(a, 256);
    defer tok.deinit(a);

    var trie = try HotwordTrie.init(a, &tok, &.{"Zig"}, 3.0);
    defer trie.deinit(a);

    var logits: [256]f32 = @splat(0.0);
    const hist = [_]u32{'Z'};
    trie.applyBias(&hist, &logits);
    // 'Z' gets 0.5 * 3.0 = 1.5, 'i' (continuation after 'Z') gets +3.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), logits['Z'], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), logits['i'], 1e-4);
}
