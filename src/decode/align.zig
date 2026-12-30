//! Exact Cross-Attention Alignment + Dynamic Time Warping (DTW) Word-Level Timestamps!
//! Matches OpenAI Whisper's `find_alignment` algorithm:
//! 1. Z-score normalize each head at each frame across all token queries
//! 2. Apply 1D median filter (`width = 7`) across time frames to remove attention spikes
//! 3. Average across alignment heads and run exact O(N * M) DTW to align every BPE token to 20ms frames
//! 4. Group BPE tokens into words (space-delimited OR CJK character-delimited) with punctuation merging
//!    and anomaly capping so silence gaps never stretch word durations.
const std = @import("std");
const builtin = @import("builtin");
const math = std.math;
const tok_mod = @import("../model/tokenizer.zig");
const unicode = @import("../unicode.zig");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const WordTiming = struct {
    text: []u8,
    start_ms: u32,
    end_ms: u32,
    probability: f32,
    approximate: bool = false,
    segment_index: usize = 0,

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
    return dtwAlignStrided(allocator, weights, n_heads, n_tokens, n_frames, n_tokens, 0, n_frames, tok_start_frame, tok_end_frame);
}

/// Zero-copy strided DTW alignment operating directly on raw cross-attention capture buffers
/// `[n_heads, head_stride_toks, row_stride]` starting at token row `tok_offset` (eliminates
/// trimming allocations and copies in `Transcriber.zig`), with SIMD Z-score normalization,
/// branchless 13-comparator median-of-7 network, and L1-resident O(n_frames) 2-row DP cost!
pub fn dtwAlignStrided(
    allocator: std.mem.Allocator,
    weights: []const f32,
    n_heads: usize,
    n_tokens: usize,
    n_frames: usize,
    head_stride_toks: usize,
    tok_offset: usize,
    row_stride: usize,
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

    // Crop and renormalize each probability row before computing per-frame
    // statistics. Include control queries in the statistics, then select only
    // the prediction rows that participate in the DTW path.
    if (tok_offset + n_tokens > head_stride_toks or n_frames > row_stride) return error.InvalidAlignment;
    const avg_mat = try allocator.alloc(f32, n_tokens * n_frames);
    defer allocator.free(avg_mat);
    @memset(avg_mat, 0.0);

    const tmp_row = try allocator.alloc(f32, n_frames);
    defer allocator.free(tmp_row);
    const med_row = try allocator.alloc(f32, n_frames);
    defer allocator.free(med_row);

    const inv_h: f32 = 1.0 / @as(f32, @floatFromInt(n_heads));
    const inv_h_v: Vec = @splat(inv_h);
    const stats = try allocator.alloc(f64, 2 * n_frames + head_stride_toks);
    defer allocator.free(stats);
    const means = stats[0..n_frames];
    const inv_std = stats[n_frames .. 2 * n_frames];
    const scale = stats[2 * n_frames ..];
    const count: f64 = @floatFromInt(head_stride_toks);
    for (0..n_heads) |h| {
        const base = h * head_stride_toks * row_stride;
        @memset(means, 0);
        @memset(inv_std, 0);
        for (0..head_stride_toks) |t| {
            const src = weights[base + t * row_stride ..][0..n_frames];
            var mass: f64 = 0;
            for (src) |v| mass += v;
            scale[t] = if (mass > 0) 1 / mass else 0;
            for (src, means, inv_std) |v, *sum, *sq| {
                const p = v * scale[t];
                sum.* += p;
                sq.* += p * p;
            }
        }
        for (means, inv_std) |*mean, *inv| {
            mean.* /= count;
            const variance = inv.* / count - mean.* * mean.*;
            inv.* = if (variance > 1e-20) 1 / @sqrt(variance) else 0;
        }
        for (0..n_tokens) |t| {
            const index = tok_offset + t;
            const src = weights[base + index * row_stride ..][0..n_frames];
            for (tmp_row, src, means, inv_std) |*out, v, mean, inv| out.* = @floatCast((v * scale[index] - mean) * inv);
            // Branchless 13-comparator 1D median filter width 7
            medianFilter7(tmp_row, med_row);
            const dst_row = avg_mat[t * n_frames .. (t + 1) * n_frames];
            var f: usize = 0;
            while (f + VecLen <= n_frames) : (f += VecLen) {
                const dv: Vec = dst_row[f..][0..VecLen].*;
                const mv: Vec = med_row[f..][0..VecLen].*;
                dst_row[f..][0..VecLen].* = @mulAdd(Vec, mv, inv_h_v, dv);
            }
            while (f < n_frames) : (f += 1) {
                dst_row[f] += med_row[f] * inv_h;
            }
        }
    }

    // 2. Exact DTW minimizing cost = -avg_mat[t, f] using O(n_frames) 2-row rolling cost (4x less RAM!)
    const R = n_tokens + 1;
    const C = n_frames + 1;
    const prev_cost = try allocator.alloc(f32, C);
    defer allocator.free(prev_cost);
    const cur_cost = try allocator.alloc(f32, C);
    defer allocator.free(cur_cost);
    const trace = try allocator.alloc(u8, R * C);
    defer allocator.free(trace);

    @memset(prev_cost, math.inf(f32));
    @memset(trace, 0);
    prev_cost[0] = 0.0;

    var p_row = prev_cost;
    var c_row = cur_cost;
    for (1..R) |i| {
        c_row[0] = math.inf(f32);
        const avg_row = avg_mat[(i - 1) * n_frames .. i * n_frames];
        const tr_row = trace[i * C .. (i + 1) * C];
        for (1..C) |j| {
            const c0 = p_row[j - 1]; // diagonal
            const c1 = p_row[j]; // vertical (stay on frame)
            const c2 = c_row[j - 1]; // horizontal (advance frame)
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
            c_row[j] = -avg_row[j - 1] + best;
            tr_row[j] = dir;
        }
        const swap = p_row;
        p_row = c_row;
        c_row = swap;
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
    // Consecutive jump times define half-open intervals. Vertical steps
    // produce a zero-duration token instead of claiming a frame twice.
    if (n_frames >= n_tokens) {
        // Constrain each jump to leave a frame for every remaining token.
        for (1..n_tokens) |i| tok_start_frame[i] = std.math.clamp(tok_start_frame[i], tok_start_frame[i - 1] + 1, n_frames - (n_tokens - i));
    }
    for (0..n_tokens) |i| tok_end_frame[i] = if (i + 1 < n_tokens) tok_start_frame[i + 1] else n_frames;
}

inline fn sortPair(comptime T: type, a: *T, b: *T) void {
    const lo = @min(a.*, b.*);
    const hi = @max(a.*, b.*);
    a.* = lo;
    b.* = hi;
}

/// Optimal 13-comparator branchless median-of-7 network (works on both scalar `f32` AND
/// `@Vector(VecLen, f32)`, compiling to branchless SIMD `fmin`/`fmax` across 4 or 8 frames at once!).
inline fn medianOf7Generic(comptime T: type, v_in: [7]T) T {
    var v = v_in;
    sortPair(T, &v[0], &v[5]);
    sortPair(T, &v[0], &v[3]);
    sortPair(T, &v[1], &v[6]);
    sortPair(T, &v[2], &v[4]);
    sortPair(T, &v[0], &v[1]);
    sortPair(T, &v[3], &v[5]);
    sortPair(T, &v[2], &v[6]);
    sortPair(T, &v[2], &v[3]);
    sortPair(T, &v[3], &v[6]);
    sortPair(T, &v[4], &v[5]);
    sortPair(T, &v[1], &v[4]);
    sortPair(T, &v[1], &v[3]);
    sortPair(T, &v[3], &v[4]);
    return v[3];
}

inline fn medianOf7(v_in: [7]f32) f32 {
    return medianOf7Generic(f32, v_in);
}

fn medianFilter7(src: []const f32, dst: []f32) void {
    const n = src.len;
    if (n == 0) return;
    if (n <= 3) {
        @memcpy(dst, src);
        return;
    }
    if (n < 7) {
        for (0..n) |i| {
            var win: [7]f32 = undefined;
            for (0..7) |k| {
                const idx = @abs(@as(isize, @intCast(i + k)) - 3);
                win[k] = src[if (idx < n) idx else 2 * (n - 1) - idx];
            }
            dst[i] = medianOf7(win);
        }
        return;
    }
    // Left boundary (0..3)
    for (0..3) |i| {
        var win: [7]f32 = undefined;
        for (0..7) |k| {
            const idx_i: isize = @as(isize, @intCast(i)) + @as(isize, @intCast(k)) - 3;
            win[k] = src[@abs(idx_i)];
        }
        dst[i] = medianOf7(win);
    }
    // Interior SIMD fast path: processes `VecLen` frames per branchless 13-comparator network!
    var i: usize = 3;
    const interior_end = n - 3;
    while (i + VecLen <= interior_end) : (i += VecLen) {
        var v: [7]Vec = undefined;
        inline for (0..7) |k| {
            v[k] = src[i - 3 + k ..][0..VecLen].*;
        }
        dst[i..][0..VecLen].* = medianOf7Generic(Vec, v);
    }
    while (i < interior_end) : (i += 1) {
        dst[i] = medianOf7(src[i - 3 ..][0..7].*);
    }
    // Right boundary (n-3..n)
    for (n - 3..n) |bi| {
        var win: [7]f32 = undefined;
        for (0..7) |k| {
            const idx = bi + k - 3;
            win[k] = src[if (idx < n) idx else 2 * (n - 1) - idx];
        }
        dst[bi] = medianOf7(win);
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
                const owned = try tok_mod.validText(a, trimmed);
                errdefer a.free(owned);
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

        // A token may contain several complete scalars or only a fragment.
        // Divide its interval among scalar starts and keep continuation bytes
        // attached to the preceding scalar across token boundaries.
        var units: usize = 0;
        if (!space_delimited) for (piece) |byte| {
            if (byte & 0xc0 != 0x80) units += 1;
        };
        var offset: usize = 0;
        var unit: usize = 0;
        while (offset < piece.len) {
            var end = offset + 1;
            if (space_delimited) end = piece.len else while (end < piece.len and piece[end] & 0xc0 == 0x80) end += 1;
            const fragment = piece[offset..end];
            const continuation = fragment[0] & 0xc0 == 0x80;
            const boundary = if (space_delimited) std.ascii.isWhitespace(fragment[0]) else blk: {
                if (continuation) break :blk false;
                const width = std.unicode.utf8ByteSequenceLength(fragment[0]) catch break :blk true;
                var buf: [4]u8 = undefined;
                var used: usize = 0;
                for (tokens[i..], 0..) |next, idx| {
                    const part = if (idx == 0) fragment else tokenizer.tokenBytes(next);
                    const n = @min(width - used, part.len);
                    @memcpy(buf[used..][0..n], part[0..n]);
                    used += n;
                    if (used == width) break;
                }
                if (used != width) break :blk true;
                const cp = std.unicode.utf8Decode(buf[0..used]) catch break :blk true;
                break :blk !unicode.isPunctuation(cp) and !(cp >= 0x300 and cp <= 0x36f);
            };
            if (cur_text.items.len > 0 and boundary) {
                try flushWord(allocator, &words, &cur_text, cur_start_ms, cur_end_ms, cur_prob_sum, cur_prob_n);
                cur_prob_sum = 0;
                cur_prob_n = 0;
            }
            const duration: usize = e_ms -| s_ms;
            if (cur_text.items.len == 0) cur_start_ms = s_ms + @as(u32, @intCast(unit * duration / @max(1, units)));
            if (!continuation) unit += 1;
            cur_end_ms = if (units < 2) e_ms else s_ms + @as(u32, @intCast(unit * duration / units));
            if (offset == 0 or cur_prob_n == 0) {
                cur_prob_sum += prob;
                cur_prob_n += 1;
            }
            try cur_text.appendSlice(allocator, fragment);
            offset = end;
        }
    }

    try flushWord(allocator, &words, &cur_text, cur_start_ms, cur_end_ms, cur_prob_sum, cur_prob_n);

    // Silence-gap anomaly cap (matches OpenAI Whisper's median_duration * 2 word clamp)
    if (words.items.len >= 3) {
        const durs = try allocator.alloc(u32, words.items.len);
        defer allocator.free(durs);
        for (words.items, 0..) |w, i| durs[i] = w.end_ms -| w.start_ms;
        std.mem.sort(u32, durs, {}, std.sort.asc(u32));
        // @min with a compile-time 700 infers u10. Keep room for both
        // multiplications when long, deliberate words set the median.
        const median_dur: u32 = @min(700, durs[durs.len / 2]);
        const max_dur = 2 * median_dur;
        if (max_dur > 0) for (words.items, 0..) |*w, i| {
            if (w.end_ms -| w.start_ms <= max_dur) continue;
            if (sentenceEnd(w.text)) {
                w.end_ms = w.start_ms + max_dur;
            } else if (i == 0 or w.end_ms -| words.items[i - 1].end_ms > max_dur * 2 or sentenceEnd(words.items[i - 1].text)) {
                w.start_ms = w.end_ms -| max_dur;
            }
        };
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

    // Exhaustive verification of 13-comparator medianOf7 across all 7! = 5040 permutations!
    var perm = [7]u8{ 0, 1, 2, 3, 4, 5, 6 };
    while (true) {
        var vf: [7]f32 = undefined;
        for (0..7) |k| vf[k] = @floatFromInt(perm[k]);
        try std.testing.expectEqual(@as(f32, 3.0), medianOf7(vf));
        // Next lexicographical permutation
        var i: usize = 5;
        while (perm[i] >= perm[i + 1]) {
            if (i == 0) return;
            i -= 1;
        }
        var j: usize = 6;
        while (perm[j] <= perm[i]) j -= 1;
        std.mem.swap(u8, &perm[i], &perm[j]);
        std.mem.reverse(u8, perm[i + 1 ..]);
    }
}

test "split UTF-8 pieces retain one timed CJK scalar" {
    const a = std.testing.allocator;
    const pieces = try a.alloc([]u8, 2);
    pieces[0] = try a.dupe(u8, "\xe4\xb8");
    pieces[1] = try a.dupe(u8, "\xad");
    var tok = try tok_mod.Tokenizer.initFromTokens(a, pieces, 64);
    defer tok.deinit(a);
    const words = try groupTokensIntoWords(a, &tok, &.{ 0, 1 }, &.{ 1, 1 }, &.{ 0, 1 }, &.{ 1, 2 }, 0, 40, "zh");
    defer {
        for (words) |w| w.deinit(a);
        a.free(words);
    }
    try std.testing.expectEqual(@as(usize, 1), words.len);
    try std.testing.expectEqualStrings("中", words[0].text);
    try std.testing.expectEqual(@as(u32, 40), words[0].end_ms);
}

test "DTW jump intervals and cropped probabilities are independent of padding mass" {
    const a = std.testing.allocator;
    var starts: [3]usize = undefined;
    var ends: [3]usize = undefined;
    try dtwAlign(a, &.{ 1, 1, 1 }, 1, 3, 1, &starts, &ends);
    try std.testing.expectEqualSlices(usize, &.{ 0, 0, 1 }, &ends);
    var x: [3 * 9]f32 = undefined;
    for (0..3) |i| for (0..9) |j| {
        x[i * 9 + j] = if (j / 3 == i) 0.25 else 0.03125;
    };
    try dtwAlignStrided(a, &x, 1, 3, 8, 3, 0, 9, &starts, &ends);
    const expected = starts;
    for (x[0..8]) |*v| v.* *= 0.125;
    x[8] = 0.9;
    try dtwAlignStrided(a, &x, 1, 3, 8, 3, 0, 9, &starts, &ends);
    try std.testing.expectEqualSlices(usize, &expected, &starts);
    var filtered: [7]f32 = undefined;
    medianFilter7(&.{ 1, 2, 3, 4, 5, 6, 7 }, &filtered);
    try std.testing.expectEqual(3, filtered[0]);
    try std.testing.expectEqual(5, filtered[6]);
}
fn sentenceEnd(text: []const u8) bool {
    for ([_][]const u8{ ".", "!", "?", "。", "！", "？" }) |mark| if (std.mem.endsWith(u8, text, mark)) return true;
    return false;
}

test "multi-scalar tokens yield individual CJK timings" {
    const a = std.testing.allocator;
    const pieces = try a.alloc([]u8, 1);
    pieces[0] = try a.dupe(u8, "你好。");
    var tok = try tok_mod.Tokenizer.initFromTokens(a, pieces, 64);
    defer tok.deinit(a);
    const words = try groupTokensIntoWords(a, &tok, &.{0}, &.{1}, &.{0}, &.{6}, 0, 120, "zh");
    defer {
        for (words) |w| w.deinit(a);
        a.free(words);
    }
    try std.testing.expectEqual(2, words.len);
    try std.testing.expectEqualStrings("好。", words[1].text);
    try std.testing.expectEqual(words[0].end_ms, words[1].start_ms);
}

/// Reserve a millisecond for every remaining word when the interval permits.
/// If the clock is too coarse, expose the estimate instead of inventing time.
pub fn fitInterval(words: []WordTiming, start: u32, end: u32, estimated: bool) void {
    const dense = words.len > end -| start;
    var cursor = start;
    for (words, 0..) |*word, i| {
        const last = end - if (dense) @as(u32, 0) else @as(u32, @intCast(words.len - i - 1));
        const width: u32 = if (dense) 0 else 1;
        const lo = std.math.clamp(word.start_ms, cursor, last - width);
        const hi = std.math.clamp(word.end_ms, lo + width, last);
        word.approximate = estimated or dense or word.end_ms <= lo or word.start_ms >= hi;
        word.start_ms = lo;
        word.end_ms = hi;
        cursor = hi;
    }
}

test "timestamp cuts preserve ordered durations, flag infeasible intervals" {
    var words = [_]WordTiming{ .{ .text = &.{}, .start_ms = 0, .end_ms = 2, .probability = 1 }, .{ .text = &.{}, .start_ms = 88, .end_ms = 99, .probability = 1 } };
    fitInterval(&words, 30, 32, false);
    try std.testing.expectEqual(31, words[0].end_ms);
    try std.testing.expectEqual(31, words[1].start_ms);
    try std.testing.expectEqual(32, words[1].end_ms);
    fitInterval(&words, 0, 1, false);
    for (words) |word| try std.testing.expect(word.approximate);
}
