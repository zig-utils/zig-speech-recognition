//! Hotword / Custom Vocabulary Prefix-Trie Logit Booster (`--hotword`).
//! Tokenizes user-supplied domain terms (names, acronyms, medical/legal/code jargon)
//! into BPE token sequences (both bare and leading-space variants), tracks active prefix
//! matches at every decoder step, and boosts valid next continuations cleanly!
const std = @import("std");
const tok_mod = @import("../model/tokenizer.zig");

pub const HotwordTrie = struct {
    sequences: [][]u32,
    /// Deduplicated starting tokens across all hotword sequences (prevents Nx over-boosting
    /// when multiple hotwords share a prefix token!).
    init_tokens: []u32,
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

        // Build sorted deduplicated starting-token table
        var init_toks: std.ArrayList(u32) = .empty;
        errdefer init_toks.deinit(allocator);
        for (seqs.items) |seq| {
            if (seq.len == 0) continue;
            var dup = false;
            for (init_toks.items) |t| {
                if (t == seq[0]) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try init_toks.append(allocator, seq[0]);
        }

        return .{
            .sequences = try seqs.toOwnedSlice(allocator),
            .init_tokens = try init_toks.toOwnedSlice(allocator),
            .boost = boost,
        };
    }

    pub fn deinit(self: *HotwordTrie, allocator: std.mem.Allocator) void {
        for (self.sequences) |s| allocator.free(s);
        allocator.free(self.sequences);
        allocator.free(self.init_tokens);
        self.* = undefined;
    }

    /// Apply deduplicated additive logit boosts for every hotword sequence whose prefix matches
    /// the tail of `history` (each unique token boosted ONCE — max of initial 0.5x or continuation 1.0x!).
    pub fn applyBias(self: *const HotwordTrie, history: []const u32, logits: []f32) void {
        if (self.sequences.len == 0 or self.boost == 0.0) return;

        // Track boosted continuation tokens (full 1.0x boost, deduplicated!)
        var cont_toks: [128]u32 = undefined;
        var n_cont: usize = 0;

        if (history.len > 0) {
            for (self.sequences) |seq| {
                if (seq.len < 2) continue;
                const max_prefix = @min(history.len, seq.len - 1);
                var matched_len: usize = 1;
                while (matched_len <= max_prefix) : (matched_len += 1) {
                    const tail = history[history.len - matched_len ..];
                    if (std.mem.eql(u32, tail, seq[0..matched_len])) {
                        const next_tok = seq[matched_len];
                        if (next_tok < logits.len) {
                            var seen = false;
                            for (cont_toks[0..n_cont]) |ct| {
                                if (ct == next_tok) {
                                    seen = true;
                                    break;
                                }
                            }
                            if (!seen) {
                                logits[next_tok] += self.boost;
                                if (n_cont < cont_toks.len) {
                                    cont_toks[n_cont] = next_tok;
                                    n_cont += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Apply modest 0.5x boost to each unique starting token (skipping tokens already boosted at 1.0x!)
        const half_boost = self.boost * 0.5;
        for (self.init_tokens) |tok| {
            if (tok >= logits.len) continue;
            var already = false;
            for (cont_toks[0..n_cont]) |ct| {
                if (ct == tok) {
                    already = true;
                    break;
                }
            }
            if (!already) logits[tok] += half_boost;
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
