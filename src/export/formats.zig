//! Rich ASR Exporters:
//! - `txt`: clean plain text
//! - `json`: compact OpenAI `{"text": "..."}`
//! - `verbose_json`: full OpenAI Whisper API schema (`task`, `language`, `duration`, `text`,
//!   `segments[]`, `words[]`, `speaker`, `rtf`)
//! - `srt`: SubRip subtitles with speaker prefix and line-wrapping
//! - `vtt`: WebVTT with `<v SPEAKER_00>` voice tags
//! - `tsv`: Whisper-compatible tab-separated `start\tend\ttext`
//! - `lrc`: Synced lyrics `[mm:ss.xx]`
//! - `ass`: Advanced SubStation Alpha with karaoke `\kf` word-level highlight!
const std = @import("std");
const transcriber = @import("../decode/Transcriber.zig");

pub const Transcript = transcriber.Transcript;

pub const OutputFormat = enum {
    txt,
    json,
    verbose_json,
    jsonl,
    md,
    srt,
    vtt,
    tsv,
    lrc,
    ass,

    pub fn fromName(name: []const u8) ?OutputFormat {
        if (std.ascii.eqlIgnoreCase(name, "txt") or std.ascii.eqlIgnoreCase(name, "text")) return .txt;
        if (std.ascii.eqlIgnoreCase(name, "json")) return .json;
        if (std.ascii.eqlIgnoreCase(name, "verbose_json")) return .verbose_json;
        if (std.ascii.eqlIgnoreCase(name, "jsonl") or std.ascii.eqlIgnoreCase(name, "ndjson")) return .jsonl;
        if (std.ascii.eqlIgnoreCase(name, "md") or std.ascii.eqlIgnoreCase(name, "markdown")) return .md;
        if (std.ascii.eqlIgnoreCase(name, "srt")) return .srt;
        if (std.ascii.eqlIgnoreCase(name, "vtt") or std.ascii.eqlIgnoreCase(name, "webvtt")) return .vtt;
        if (std.ascii.eqlIgnoreCase(name, "tsv")) return .tsv;
        if (std.ascii.eqlIgnoreCase(name, "lrc")) return .lrc;
        if (std.ascii.eqlIgnoreCase(name, "ass") or std.ascii.eqlIgnoreCase(name, "ssa")) return .ass;
        return null;
    }

    pub fn fileExtension(self: OutputFormat) []const u8 {
        return switch (self) {
            .txt => "txt",
            .json, .verbose_json => "json",
            .jsonl => "jsonl",
            .md => "md",
            .srt => "srt",
            .vtt => "vtt",
            .tsv => "tsv",
            .lrc => "lrc",
            .ass => "ass",
        };
    }

    pub fn contentType(self: OutputFormat) []const u8 {
        return switch (self) {
            .json, .verbose_json => "application/json; charset=utf-8",
            .jsonl => "application/x-ndjson; charset=utf-8",
            .md => "text/markdown; charset=utf-8",
            .vtt => "text/vtt; charset=utf-8",
            else => "text/plain; charset=utf-8",
        };
    }
};

pub fn appendJsonStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => try out.print(a, "\\u{x:0>4}", .{c}),
            else => try out.append(a, c),
        }
    }
    try out.append(a, '"');
}

pub fn render(allocator: std.mem.Allocator, t: Transcript, fmt: OutputFormat) ![]u8 {
    return switch (fmt) {
        .txt => renderTxt(allocator, t),
        .json => renderJson(allocator, t),
        .verbose_json => renderVerboseJson(allocator, t),
        .jsonl => renderJsonl(allocator, t),
        .md => renderMarkdown(allocator, t),
        .srt => renderSrt(allocator, t),
        .vtt => renderVtt(allocator, t),
        .tsv => renderTsv(allocator, t),
        .lrc => renderLrc(allocator, t),
        .ass => renderAss(allocator, t),
    };
}

pub fn renderJsonl(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (t.segments) |seg| {
        try out.print(allocator, "{{\"id\":{d},\"start\":{d:.3},\"end\":{d:.3},\"text\":", .{
            seg.id,
            @as(f64, @floatFromInt(seg.start_ms)) / 1000.0,
            @as(f64, @floatFromInt(seg.end_ms)) / 1000.0,
        });
        try appendJsonStr(allocator, &out, seg.text);
        if (seg.speaker) |spk| {
            try out.print(allocator, ",\"speaker\":\"SPEAKER_{d:0>2}\"", .{spk});
        }
        try out.print(allocator, ",\"avg_logprob\":{d:.4}}}\n", .{seg.avg_logprob});
    }
    return out.toOwnedSlice(allocator);
}

pub fn renderMarkdown(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(allocator, "# Transcript\n\n- **Language**: `{s}` ({d:.1}%)\n- **Duration**: {d:.2}s\n- **RTF**: {d:.3}\n\n", .{
        t.language,
        t.language_prob * 100.0,
        @as(f64, @floatFromInt(t.duration_ms)) / 1000.0,
        t.rtf,
    });
    var last_spk: ?u32 = null;
    for (t.segments) |seg| {
        const m = seg.start_ms / 60_000;
        const s = (seg.start_ms % 60_000) / 1000;
        if (seg.speaker) |spk| {
            if (last_spk == null or last_spk.? != spk) {
                try out.print(allocator, "### SPEAKER_{d:0>2}\n\n", .{spk});
                last_spk = spk;
            }
        }
        try out.print(allocator, "- **`[{d:0>2}:{d:0>2}]`** {s}\n", .{ m, s, seg.text });
    }
    return out.toOwnedSlice(allocator);
}

pub fn renderTxt(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, t.text);
    try out.append(allocator, '\n');
    return out.toOwnedSlice(allocator);
}

pub fn renderJson(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"text\":");
    try appendJsonStr(allocator, &out, t.text);
    try out.appendSlice(allocator, "}\n");
    return out.toOwnedSlice(allocator);
}

pub fn renderVerboseJson(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "{\"task\":\"transcribe\",\"language\":");
    try appendJsonStr(allocator, &out, t.language);
    try out.print(allocator, ",\"language_probability\":{d:.4},\"duration\":{d:.3},\"processing_ms\":{d},\"rtf\":{d:.4},\"text\":", .{
        t.language_prob,
        @as(f64, @floatFromInt(t.duration_ms)) / 1000.0,
        t.processing_ms,
        t.rtf,
    });
    try appendJsonStr(allocator, &out, t.text);

    // Segments
    try out.appendSlice(allocator, ",\"segments\":[");
    for (t.segments, 0..) |seg, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.print(allocator, "{{\"id\":{d},\"start\":{d:.3},\"end\":{d:.3},\"text\":", .{
            seg.id,
            @as(f64, @floatFromInt(seg.start_ms)) / 1000.0,
            @as(f64, @floatFromInt(seg.end_ms)) / 1000.0,
        });
        try appendJsonStr(allocator, &out, seg.text);
        if (seg.speaker) |spk| {
            try out.print(allocator, ",\"speaker\":\"SPEAKER_{d:0>2}\"", .{spk});
        }
        try out.print(allocator, ",\"avg_logprob\":{d:.4},\"compression_ratio\":{d:.3},\"no_speech_prob\":{d:.4}", .{
            seg.avg_logprob,
            seg.compression_ratio,
            seg.no_speech_prob,
        });
        if (seg.words.len > 0) {
            try out.appendSlice(allocator, ",\"words\":[");
            for (seg.words, 0..) |w, wi| {
                if (wi > 0) try out.append(allocator, ',');
                try out.appendSlice(allocator, "{\"word\":");
                try appendJsonStr(allocator, &out, w.text);
                try out.print(allocator, ",\"start\":{d:.3},\"end\":{d:.3},\"probability\":{d:.4}}}", .{
                    @as(f64, @floatFromInt(w.start_ms)) / 1000.0,
                    @as(f64, @floatFromInt(w.end_ms)) / 1000.0,
                    w.probability,
                });
            }
            try out.append(allocator, ']');
        }
        try out.append(allocator, '}');
    }

    // Flat OpenAI top-level words array (when word timestamps enabled)
    var has_words = false;
    for (t.segments) |seg| if (seg.words.len > 0) {
        has_words = true;
        break;
    };
    if (has_words) {
        try out.appendSlice(allocator, "],\"words\":[");
        var first_w = true;
        for (t.segments) |seg| {
            for (seg.words) |w| {
                if (!first_w) try out.append(allocator, ',');
                first_w = false;
                try out.appendSlice(allocator, "{\"word\":");
                try appendJsonStr(allocator, &out, w.text);
                try out.print(allocator, ",\"start\":{d:.3},\"end\":{d:.3}}}", .{
                    @as(f64, @floatFromInt(w.start_ms)) / 1000.0,
                    @as(f64, @floatFromInt(w.end_ms)) / 1000.0,
                });
            }
        }
    }
    try out.appendSlice(allocator, "]}\n");
    return out.toOwnedSlice(allocator);
}

fn formatTimestamp(buf: []u8, ms: u32, sep: u8) []const u8 {
    const h = ms / 3_600_000;
    const m = (ms % 3_600_000) / 60_000;
    const s = (ms % 60_000) / 1000;
    const rem = ms % 1000;
    return std.fmt.bufPrint(buf, "{d:0>2}:{d:0>2}:{d:0>2}{c}{d:0>3}", .{ h, m, s, sep, rem }) catch "00:00:00,000";
}

fn appendWrappedCaption(a: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8, max_cols: usize) !void {
    if (text.len <= max_cols or max_cols == 0) {
        try out.appendSlice(a, text);
        return;
    }
    var col: usize = 0;
    var it = std.mem.tokenizeScalar(u8, text, ' ');
    while (it.next()) |word| {
        if (col == 0) {
            try out.appendSlice(a, word);
            col = word.len;
        } else if (col + 1 + word.len <= max_cols) {
            try out.append(a, ' ');
            try out.appendSlice(a, word);
            col += 1 + word.len;
        } else {
            try out.append(a, '\n');
            try out.appendSlice(a, word);
            col = word.len;
        }
    }
}

pub fn renderSrt(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var sbuf: [24]u8 = undefined;
    var ebuf: [24]u8 = undefined;

    for (t.segments, 0..) |seg, i| {
        try out.print(allocator, "{d}\n{s} --> {s}\n", .{
            i + 1,
            formatTimestamp(&sbuf, seg.start_ms, ','),
            formatTimestamp(&ebuf, seg.end_ms, ','),
        });
        if (seg.speaker) |spk| {
            try out.print(allocator, "[SPEAKER_{d:0>2}] ", .{spk});
        }
        try appendWrappedCaption(allocator, &out, seg.text, 42);
        try out.appendSlice(allocator, "\n\n");
    }
    return out.toOwnedSlice(allocator);
}

pub fn renderVtt(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var sbuf: [24]u8 = undefined;
    var ebuf: [24]u8 = undefined;

    try out.appendSlice(allocator, "WEBVTT\n\n");
    for (t.segments) |seg| {
        try out.print(allocator, "{s} --> {s}\n", .{
            formatTimestamp(&sbuf, seg.start_ms, '.'),
            formatTimestamp(&ebuf, seg.end_ms, '.'),
        });
        if (seg.speaker) |spk| {
            try out.print(allocator, "<v SPEAKER_{d:0>2}>", .{spk});
            try appendWrappedCaption(allocator, &out, seg.text, 42);
            try out.appendSlice(allocator, "</v>\n\n");
        } else {
            try appendWrappedCaption(allocator, &out, seg.text, 42);
            try out.appendSlice(allocator, "\n\n");
        }
    }
    return out.toOwnedSlice(allocator);
}

pub fn renderTsv(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "start\tend\ttext\n");
    for (t.segments) |seg| {
        try out.print(allocator, "{d}\t{d}\t{s}\n", .{ seg.start_ms, seg.end_ms, seg.text });
    }
    return out.toOwnedSlice(allocator);
}

pub fn renderLrc(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (t.segments) |seg| {
        const m = seg.start_ms / 60_000;
        const s = (seg.start_ms % 60_000) / 1000;
        const cs = (seg.start_ms % 1000) / 10;
        try out.print(allocator, "[{d:0>2}:{d:0>2}.{d:0>2}]{s}\n", .{ m, s, cs, seg.text });
    }
    return out.toOwnedSlice(allocator);
}

pub fn renderAss(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator,
        \\[Script Info]
        \\ScriptType: v4.00+
        \\PlayResX: 1920
        \\PlayResY: 1080
        \\
        \\[V4+ Styles]
        \\Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
        \\Style: Default,Arial,48,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,1,2,40,40,40,1
        \\
        \\[Events]
        \\Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
        \\
    );
    for (t.segments) |seg| {
        const sh = seg.start_ms / 3_600_000;
        const sm = (seg.start_ms % 3_600_000) / 60_000;
        const ss = (seg.start_ms % 60_000) / 1000;
        const scs = (seg.start_ms % 1000) / 10;
        const eh = seg.end_ms / 3_600_000;
        const em = (seg.end_ms % 3_600_000) / 60_000;
        const es = (seg.end_ms % 60_000) / 1000;
        const ecs = (seg.end_ms % 1000) / 10;

        try out.print(allocator, "Dialogue: 0,{d}:{d:0>2}:{d:0>2}.{d:0>2},{d}:{d:0>2}:{d:0>2}.{d:0>2},Default,", .{
            sh, sm, ss, scs, eh, em, es, ecs,
        });
        if (seg.speaker) |spk| {
            try out.print(allocator, "SPEAKER_{d:0>2}", .{spk});
        }
        try out.appendSlice(allocator, ",0,0,0,,");
        if (seg.words.len > 0) {
            for (seg.words, 0..) |w, wi| {
                const dur_cs = @max(@as(u32, 1), (w.end_ms -| w.start_ms) / 10);
                if (wi > 0) try out.append(allocator, ' ');
                try out.print(allocator, "{{\\kf{d}}}{s}", .{ dur_cs, w.text });
            }
        } else {
            try out.appendSlice(allocator, seg.text);
        }
        try out.append(allocator, '\n');
    }
    return out.toOwnedSlice(allocator);
}

test "jsonl and markdown exporters format segments and speakers cleanly" {
    const a = std.testing.allocator;
    var segs = [_]transcriber.Segment{.{
        .id = 0,
        .start_ms = 1200,
        .end_ms = 3400,
        .text = try a.dupe(u8, "Hello world."),
        .speaker = 1,
        .avg_logprob = -0.15,
    }};
    defer segs[0].deinit(a);
    const tr = Transcript{
        .text = @constCast("Hello world."),
        .language = @constCast("en"),
        .language_prob = 0.99,
        .duration_ms = 4000,
        .processing_ms = 100,
        .rtf = 0.025,
        .segments = &segs,
    };

    const jl = try render(a, tr, .jsonl);
    defer a.free(jl);
    try std.testing.expect(std.mem.indexOf(u8, jl, "\"speaker\":\"SPEAKER_01\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, jl, "\"text\":\"Hello world.\"") != null);

    const md = try render(a, tr, .md);
    defer a.free(md);
    try std.testing.expect(std.mem.indexOf(u8, md, "### SPEAKER_01") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "[00:01]") != null);
}
