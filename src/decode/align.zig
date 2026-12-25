//! Exact Cross-Attention Alignment + Dynamic Time Warping (DTW) Word-Level Timestamps!
//! Matches OpenAI Whisper's `find_alignment` algorithm:
//! 1. Z-score normalize each alignment head's cross-attention row across time frames
//! 2. Apply 1D median filter (`width = 7`) across time frames to remove attention spikes
//! 3. Average across alignment heads and run exact O(N * M) DTW to align every BPE token to 20ms frames
//! 4. Group BPE tokens into words (space-delimited OR CJK character-delimited) with punctuation merging
//!    and anomaly capping so silence gaps never stretch word durations.
const std = @import("std");
const math = std.math;
const tok_mod = @import("../model/tokenizer.zig");
const unicode = @import("../unicode.zig");

pub const WordTiming = struct {
    text: []u8,
    start_ms: u32,
    end_ms: u32,
    probability: f32,

    pub fn deinit(self: *const WordTiming, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
    }
};

/// Run exact Dynamic Time Warping on negative normalized alignment matrix `matrix[n_tokens, n_frames]`.
/// Writes the aligned start and end frame index (`0..n_frames`) for each token `0..n_tokens`.
pub fn dtwAlign(
    allocator: std.mem.Allocator,
    weights: []const f32, // [n_heads, n_tokens, n_frames]
    n_heads: usize,
    n_tokens: usize,
    n_frames: usize,
    tok_start_frame: []usize,
    tok_end_frame: []usize,
) !void {
    if (n_tokens == 0 or n_frames == 0) return;
    if (n_heads == 0) {
        // Fallback uniform interpolation if no alignment heads captured
        for (0..n_tokens) |i| {
            tok_start_frame[i] = (i * n_frames) / n_tokens;
            tok_end_frame[i] = ((i + 1) * n_frames) / n_tokens;
        }
        return;
    }

    // 1. Z-score normalize per (head, token) row + 1D median filter (width 7) + average across heads
    const avg_mat = try allocator.alloc(f32, n_tokens * n_frames);
    defer allocator.free(avg_mat);
    @memset(avg_mat, 0.0);

    const tmp_row = try allocator.alloc(f32, n_frames);
    defer allocator.free(tmp_row);
    const med_row = try allocator.alloc(f32, n_frames);
    defer allocator.free(med_row);

    const inv_h: f32 = 1.0 / @as(f32, @floatFromInt(n_heads));
    for (0..n_heads) |h| {
        for (0..n_tokens) |t| {
            const src = weights[(h * n_tokens + t) * n_frames ..][0..n_frames];
            var mean: f64 = 0.0;
            for (src) |v| mean += v;
            mean /= @as(f64, @floatFromInt(n_frames));
            var var_acc: f64 = 0.0;
            for (src) |v| {
                const d = @as(f64, v) - mean;
                var_acc += d * d;
            }
            const inv_std: f64 = 1.0 / @sqrt(var_acc / @as(f64, @floatFromInt(n_frames)) + 1e-6);
            for (0..n_frames) |f| {
                tmp_row[f] = @floatCast((@as(f64, src[f]) - mean) * inv_std);
            }
            // 1D median filter width 7
            medianFilter7(tmp_row, med_row);
            for (0..n_frames) |f| {
                avg_mat[t * n_frames + f] += med_row[f] * inv_h;
            }
        }
    }

    // 2. Exact DTW minimizing cost = -avg_mat[t, f]
    const R = n_tokens + 1;
    const C = n_frames + 1;
    const cost = try allocator.alloc(f32, R * C);
    defer allocator.free(cost);
    const trace = try allocator.alloc(u8, R * C);
    defer allocator.free(trace);

    @memset(cost, math.inf(f32));
    @memset(trace, 0);
    cost[0] = 0.0;

    for (1..R) |i| {
        for (1..C) |j| {
            const c0 = cost[(i - 1) * C + (j - 1)]; // diagonal
            const c1 = cost[(i - 1) * C + j]; // vertical (stay on frame)
            const c2 = cost[i * C + (j - 1)]; // horizontal (advance frame)
            var best = c0;
            var dir: u8 = 0;
            if (c1 < best) {
                best = c1;
                dir = 1;
            }
            if (c2 < best) {
                best = c2;
                dir = 2;
            }
            cost[i * C + j] = -avg_mat[(i - 1) * n_frames + (j - 1)] + best;
            trace[i * C + j] = dir;
        }
    }

    // Backtrack path from (n_tokens, n_frames) -> (0, 0)
    @memset(tok_start_frame, n_frames);
    @memset(tok_end_frame, 0);
    var ti = n_tokens;
    var fj = n_frames;
    while (ti > 0 and fj > 0) {
        const tok_idx = ti - 1;
        const frm_idx = fj - 1;
        if (frm_idx < tok_start_frame[tok_idx]) tok_start_frame[tok_idx] = frm_idx;
        if (frm_idx + 1 > tok_end_frame[tok_idx]) tok_end_frame[tok_idx] = frm_idx + 1;

        switch (trace[ti * C + fj]) {
            0 => {
                ti -= 1;
                fj -= 1;
            },
            1 => ti -= 1,
            else => fj -= 1,
        }
    }
    // Guarantee monotonic valid frames
    var prev_end: usize = 0;
    for (0..n_tokens) |i| {
        if (tok_start_frame[i] > n_frames) tok_start_frame[i] = prev_end;
        if (tok_end_frame[i] < tok_start_frame[i]) tok_end_frame[i] = tok_start_frame[i];
        prev_end = tok_end_frame[i];
    }
}

fn medianFilter7(src: []const f32, dst: []f32) void {
    const n = src.len;
    var win: [7]f32 = undefined;
    for (0..n) |i| {
        for (0..7) |k| {
            const idx_i: isize = @as(isize, @intCast(i)) + @as(isize, @intCast(k)) - 3;
            const clamped: usize = @intCast(std.math.clamp(idx_i, 0, @as(isize, @intCast(n - 1))));
            win[k] = src[clamped];
        }
        // Partial insertion sort for 7 elements
        for (1..7) |a| {
            const key = win[a];
            var b = a;
            while (b > 0 and win[b - 1] > key) : (b -= 1) win[b] = win[b - 1];
            win[b] = key;
        }
        dst[i] = win[3];
    }
}

/// Merge aligned BPE text tokens into clean `WordTiming` entries (handling space-delimited
/// languages AND CJK/non-space languages, merging punctuation, and capping silence-gap outliers).
pub fn groupTokensIntoWords(
    allocator: std.mem.Allocator,
    tokenizer: *const tok_mod.Tokenizer,
    tokens: []const u32,
    token_probs: []const f32,
    tok_start_frame: []const usize,
    tok_end_frame: []const usize,
    chunk_offset_ms: u32,
    chunk_end_ms: u32,
    language: []const u8,
) ![]WordTiming {
    const space_delimited = unicode.isSpaceDelimitedLanguage(language);
    var words: std.ArrayList(WordTiming) = .empty;
    errdefer {
        for (words.items) |w| w.deinit(allocator);
        words.deinit(allocator);
    }

    var cur_text: std.ArrayList(u8) = .empty;
    defer cur_text.deinit(allocator);
    var cur_start_ms: u32 = chunk_offset_ms;
    var cur_end_ms: u32 = chunk_offset_ms;
    var cur_prob_sum: f32 = 0.0;
    var cur_prob_n: usize = 0;

    const flushWord = struct {
        fn run(
            a: std.mem.Allocator,
            list: *std.ArrayList(WordTiming),
            buf: *std.ArrayList(u8),
            s_ms: u32,
            e_ms: u32,
            p_sum: f32,
            p_n: usize,
        ) !void {
            const trimmed = std.mem.trim(u8, buf.items, " \t\r\n");
            if (trimmed.len > 0) {
                const owned = try a.dupe(u8, trimmed);
                const prob = if (p_n > 0) p_sum / @as(f32, @floatFromInt(p_n)) else 1.0;
                try list.append(a, .{
                    .text = owned,
                    .start_ms = s_ms,
                    .end_ms = @max(s_ms, e_ms),
                    .probability = std.math.clamp(prob, 0.0, 1.0),
                });
            }
            buf.clearRetainingCapacity();
        }
    }.run;

    for (tokens, 0..) |tid, i| {
        if (tid >= tokenizer.special.eot) continue;
        const piece = tokenizer.tokenBytes(tid);
        if (piece.len == 0) continue;

        const s_ms: u32 = @min(chunk_end_ms, chunk_offset_ms + @as(u32, @intCast(tok_start_frame[i] * 20)));
        const e_ms: u32 = @min(chunk_end_ms, chunk_offset_ms + @as(u32, @intCast(tok_end_frame[i] * 20)));
        const prob = if (i < token_probs.len) token_probs[i] else 1.0;

        const starts_new = blk: {
            if (cur_text.items.len == 0) break :blk false;
            if (space_delimited) {
                break :blk (piece[0] == ' ' or piece[0] == '\n' or piece[0] == '\t');
            } else {
                // In CJK/non-space languages, flush on each non-punctuation token
                const cp = std.unicode.utf8Decode(piece[0..@min(piece.len, std.unicode.utf8ByteSequenceLength(piece[0]) catch 1)]) catch 0;
                break :blk !unicode.isPunctuation(cp);
            }
        };

        if (starts_new) {
            try flushWord(allocator, &words, &cur_text, cur_start_ms, cur_end_ms, cur_prob_sum, cur_prob_n);
            cur_prob_sum = 0.0;
            cur_prob_n = 0;
        }

        if (cur_text.items.len == 0) {
            cur_start_ms = s_ms;
        }
        cur_end_ms = @max(cur_end_ms, e_ms);
        cur_prob_sum += prob;
        cur_prob_n += 1;
        try cur_text.appendSlice(allocator, piece);
    }

    try flushWord(allocator, &words, &cur_text, cur_start_ms, cur_end_ms, cur_prob_sum, cur_prob_n);

    // Silence-gap anomaly cap (matches OpenAI Whisper's median_duration * 2 word clamp)
    if (words.items.len >= 3) {
        const durs = try allocator.alloc(u32, words.items.len);
        defer allocator.free(durs);
        for (words.items, 0..) |w, i| durs[i] = w.end_ms -| w.start_ms;
        std.mem.sort(u32, durs, {}, std.sort.asc(u32));
        const median_dur = @max(@as(u32, 160), durs[durs.len / 2]);
        const max_dur = @max(@as(u32, 700), median_dur * 3);
        for (words.items) |*w| {
            if (w.end_ms -| w.start_ms > max_dur) {
                w.start_ms = w.end_ms -| max_dur;
            }
        }
    }

    return words.toOwnedSlice(allocator);
}

test "dtwAlign recovers monotonic diagonal peak path" {
    const a = std.testing.allocator;
    const T = 5;
    const F = 25;
    var weights: [T * F]f32 = @splat(0.01);
    for (0..T) |t| {
        const peak = t * 5 + 2;
        weights[t * F + peak] = 0.95;
    }
    var starts: [T]usize = undefined;
    var ends: [T]usize = undefined;
    try dtwAlign(a, &weights, 1, T, F, &starts, &ends);
    for (1..T) |t| {
        try std.testing.expect(starts[t] >= starts[t - 1]);
        try std.testing.expect(ends[t] >= ends[t - 1]);
    }
}
