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
const unicode = @import("../unicode.zig");
const transcriber = @import("../decode/Transcriber.zig");

pub const Transcript = transcriber.Transcript;

pub const OutputFormat = enum {
    txt,
    json,
    verbose_json,
    jsonl,
    md,
    html,
    srt,
    vtt,
    tsv,
    csv,
    lrc,
    ass,

    pub fn fromName(name: []const u8) ?OutputFormat {
        if (std.ascii.eqlIgnoreCase(name, "txt") or std.ascii.eqlIgnoreCase(name, "text")) return .txt;
        if (std.ascii.eqlIgnoreCase(name, "json")) return .json;
        if (std.ascii.eqlIgnoreCase(name, "verbose_json")) return .verbose_json;
        if (std.ascii.eqlIgnoreCase(name, "jsonl") or std.ascii.eqlIgnoreCase(name, "ndjson")) return .jsonl;
        if (std.ascii.eqlIgnoreCase(name, "md") or std.ascii.eqlIgnoreCase(name, "markdown")) return .md;
        if (std.ascii.eqlIgnoreCase(name, "html") or std.ascii.eqlIgnoreCase(name, "htm")) return .html;
        if (std.ascii.eqlIgnoreCase(name, "srt")) return .srt;
        if (std.ascii.eqlIgnoreCase(name, "vtt") or std.ascii.eqlIgnoreCase(name, "webvtt")) return .vtt;
        if (std.ascii.eqlIgnoreCase(name, "tsv")) return .tsv;
        if (std.ascii.eqlIgnoreCase(name, "csv")) return .csv;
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
            .html => "html",
            .srt => "srt",
            .vtt => "vtt",
            .tsv => "tsv",
            .csv => "csv",
            .lrc => "lrc",
            .ass => "ass",
        };
    }

    pub fn contentType(self: OutputFormat) []const u8 {
        return switch (self) {
            .json, .verbose_json => "application/json; charset=utf-8",
            .jsonl => "application/x-ndjson; charset=utf-8",
            .md => "text/markdown; charset=utf-8",
            .html => "text/html; charset=utf-8",
            .vtt => "text/vtt; charset=utf-8",
            .csv => "text/csv; charset=utf-8",
            else => "text/plain; charset=utf-8",
        };
    }
};

pub fn appendJsonStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.ensureUnusedCapacity(a, s.len + 2);
    out.appendAssumeCapacity('"');
    try appendEscaped(a, out, s);
    try out.append(a, '"');
}
fn appendEscaped(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var span_start: usize = 0;
    for (s, 0..) |c, i| {
        const esc: ?[]const u8 = switch (c) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => null,
            else => continue,
        };
        if (i > span_start) try out.appendSlice(a, s[span_start..i]);
        if (esc) |e| {
            try out.appendSlice(a, e);
        } else {
            try out.print(a, "\\u{x:0>4}", .{c});
        }
        span_start = i + 1;
    }
    if (span_start < s.len) try out.appendSlice(a, s[span_start..]);
}

pub const RenderOptions = struct {
    /// Maximum characters per wrapped caption line in SRT/VTT (0 = no wrap; default 42 broadcast).
    max_line_width: usize = 42,
    /// Optional max words per timed SRT/VTT cue when word timestamps are available (0 = segment-level cues).
    max_words_per_cue: usize = 0,
};

pub fn render(allocator: std.mem.Allocator, t: Transcript, fmt: OutputFormat) ![]u8 {
    return renderWithOptions(allocator, t, fmt, .{});
}

pub fn renderWithOptions(allocator: std.mem.Allocator, t: Transcript, fmt: OutputFormat, opts: RenderOptions) ![]u8 {
    return switch (fmt) {
        .txt => renderTxt(allocator, t),
        .json => renderJson(allocator, t),
        .verbose_json => renderVerboseJson(allocator, t),
        .jsonl => renderJsonl(allocator, t),
        .md => renderMarkdown(allocator, t),
        .html => renderHtml(allocator, t),
        .srt => renderSrtWithOptions(allocator, t, opts),
        .vtt => renderVttWithOptions(allocator, t, opts),
        .tsv => renderTsv(allocator, t),
        .csv => renderCsv(allocator, t),
        .lrc => renderLrc(allocator, t),
        .ass => renderAss(allocator, t),
    };
}

fn appendHtmlEscaped(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var span_start: usize = 0;
    for (s, 0..) |c, i| {
        const esc: []const u8 = switch (c) {
            '&' => "&amp;",
            '<' => "&lt;",
            '>' => "&gt;",
            '"' => "&quot;",
            else => continue,
        };
        if (i > span_start) try out.appendSlice(a, s[span_start..i]);
        try out.appendSlice(a, esc);
        span_start = i + 1;
    }
    if (span_start < s.len) try out.appendSlice(a, s[span_start..]);
}

/// Self-contained searchable HTML5 transcript viewer with speaker badges, timestamps, and word confidence tooltips.
pub fn renderHtml(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, 2560 + t.text.len * 3 + t.segments.len * 180);
    try out.appendSlice(allocator,
        \\<!DOCTYPE html>
        \\<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
        \\<title>Transcript — zig-speech-recognition</title>
        \\<style>
        \\:root{--bg:#0f1117;--fg:#e6edf3;--mut:#8b949e;--card:#161b22;--bd:#30363d;--acc:#58a6ff}
        \\body{font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--fg);max-width:860px;margin:2rem auto;padding:0 1rem;line-height:1.6}
        \\header{display:flex;flex-wrap:wrap;gap:1rem;align-items:center;justify-content:space-between;border-bottom:1px solid var(--bd);padding-bottom:1rem;margin-bottom:1.25rem}
        \\.meta{color:var(--mut);font-size:.9rem}
        \\input,select{background:var(--card);color:var(--fg);border:1px solid var(--bd);border-radius:8px;padding:.45rem .8rem}
        \\input{width:200px}
        \\button{background:var(--card);color:var(--fg);border:1px solid var(--bd);border-radius:8px;padding:.45rem .75rem;cursor:pointer;font-size:.85rem}
        \\button:hover{border-color:var(--acc);color:var(--acc)}
        \\.tools{display:flex;flex-wrap:wrap;gap:.5rem;align-items:center}
        \\.seg{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:.85rem 1rem;margin-bottom:.75rem}
        \\.ts{font-family:ui-monospace,monospace;font-size:.82rem;color:var(--acc);margin-right:.6rem}
        \\.spk{display:inline-block;font-size:.75rem;font-weight:600;padding:.1rem .5rem;border-radius:999px;background:#1f6feb33;color:#79c0ff;margin-right:.5rem}
        \\.w{cursor:default;border-radius:3px;padding:0 1px}.w:hover{background:#388bfd33}
        \\.w-low{border-bottom:1px dotted #f85149}.w-med{border-bottom:1px dotted #d29922}
        \\</style></head><body><header><div><h1 style="margin:0;font-size:1.25rem">Transcript</h1><div class="meta">
    );
    try out.print(allocator, "Language: <b>{s}</b> ({d:.1}%) &middot; Duration: <b>{d:.2}s</b> &middot; Processing: <b>{d}ms</b> (<b>RTF {d:.3}</b>)", .{
        t.language,
        t.language_prob * 100.0,
        @as(f64, @floatFromInt(t.duration_ms)) / 1000.0,
        t.processing_ms,
        t.rtf,
    });
    if (t.timings.encode_ms > 0.0 or t.timings.decode_ms > 0.0) {
        try out.print(allocator, " &middot; Stages: mel {d:.1}ms, enc {d:.1}ms, dec {d:.1}ms", .{
            t.timings.mel_ms,
            t.timings.encode_ms,
            t.timings.decode_ms,
        });
    }
    var max_spk: u32 = 0;
    var has_spk = false;
    for (t.segments) |seg| {
        if (seg.speaker) |spk| {
            has_spk = true;
            if (spk > max_spk) max_spk = spk;
        }
    }
    try out.appendSlice(allocator, "</div></div><div class=\"tools\"><input id=\"q\" type=\"search\" placeholder=\"Filter transcript...\" oninput=\"flt()\">");
    if (has_spk) {
        try out.appendSlice(allocator, "<select id=\"spk\" onchange=\"flt()\"><option value=\"\">All speakers</option>");
        var si: u32 = 0;
        while (si <= max_spk and si < 32) : (si += 1) {
            try out.print(allocator, "<option value=\"SPEAKER_{d:0>2}\">SPEAKER_{d:0>2}</option>", .{ si, si });
        }
        try out.appendSlice(allocator, "</select>");
    }
    try out.appendSlice(allocator,
        \\<button onclick="const txt=vis().map(e=>e.dataset.text).join('\n');navigator.clipboard?.writeText(txt);this.textContent='Copied!';setTimeout(()=>this.textContent='Copy',1200)">Copy</button>
        \\<button onclick="dl('transcript.txt',vis().map(e=>e.dataset.text).join('\n')+'\n')">TXT</button>
        \\<button onclick="dl('transcript.srt',vis().map((e,i)=>(i+1)+'\n'+e.dataset.srt+'\n'+e.dataset.text+'\n').join('\n'))">SRT</button>
        \\</div></header><main>
        \\
    );
    var sbuf: [24]u8 = undefined;
    var ebuf: [24]u8 = undefined;
    for (t.segments) |seg| {
        const sm = seg.start_ms / 60_000;
        const ss = (seg.start_ms % 60_000) / 1000;
        const em = seg.end_ms / 60_000;
        const es = (seg.end_ms % 60_000) / 1000;
        try out.appendSlice(allocator, "<article class=\"seg\" data-text=\"");
        try appendHtmlEscaped(allocator, &out, seg.text);
        try out.print(allocator, "\" data-srt=\"{s} --&gt; {s}\"", .{
            formatTimestamp(&sbuf, seg.start_ms, ','),
            formatTimestamp(&ebuf, seg.end_ms, ','),
        });
        if (seg.speaker) |spk| {
            try out.print(allocator, " data-spk=\"SPEAKER_{d:0>2}\"", .{spk});
        }
        try out.print(allocator, "><span class=\"ts\">{d:0>2}:{d:0>2} &rarr; {d:0>2}:{d:0>2}</span>", .{ sm, ss, em, es });
        if (seg.speaker) |spk| {
            try out.print(allocator, "<span class=\"spk\">SPEAKER_{d:0>2}</span>", .{spk});
        }
        if (seg.words.len > 0) {
            for (seg.words, 0..) |w, wi| {
                if (wi > 0) try out.append(allocator, ' ');
                const cls: []const u8 = if (w.probability < 0.5) "w w-low" else if (w.probability < 0.8) "w w-med" else "w";
                try out.print(allocator, "<span class=\"{s}\" title=\"{d:.2}s–{d:.2}s ({d:.0}%)\">", .{
                    cls,
                    @as(f64, @floatFromInt(w.start_ms)) / 1000.0,
                    @as(f64, @floatFromInt(w.end_ms)) / 1000.0,
                    w.probability * 100.0,
                });
                try appendHtmlEscaped(allocator, &out, w.text);
                try out.appendSlice(allocator, "</span>");
            }
        } else {
            try appendHtmlEscaped(allocator, &out, seg.text);
        }
        try out.appendSlice(allocator, "</article>\n");
    }
    try out.appendSlice(allocator,
        \\</main><script>
        \\function vis(){return [...document.querySelectorAll('.seg')].filter(e=>e.style.display!=='none')}
        \\function flt(){const v=document.getElementById('q').value.toLowerCase(),s=document.getElementById('spk')?.value||'';document.querySelectorAll('.seg').forEach(e=>{const okT=e.textContent.toLowerCase().includes(v),okS=!s||e.dataset.spk===s;e.style.display=(okT&&okS)?'':'none'})}
        \\function dl(n,c){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([c],{type:'text/plain;charset=utf-8'}));a.download=n;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
        \\</script></body></html>
        \\
    );
    return out.toOwnedSlice(allocator);
}

pub fn renderJsonl(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, t.text.len + t.segments.len * 128);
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
        try out.print(allocator, ",\"avg_logprob\":{d:.4}", .{seg.avg_logprob});
        if (seg.words.len > 0) {
            try out.appendSlice(allocator, ",\"words\":[");
            for (seg.words, 0..) |w, wi| {
                if (wi > 0) try out.append(allocator, ',');
                try out.appendSlice(allocator, "{\"word\":");
                try appendJsonStr(allocator, &out, w.text);
                try out.print(allocator, ",\"start\":{d:.3},\"end\":{d:.3},\"probability\":{d:.4},\"approximate\":{}}}", .{
                    @as(f64, @floatFromInt(w.start_ms)) / 1000.0,
                    @as(f64, @floatFromInt(w.end_ms)) / 1000.0,
                    w.probability,
                    w.approximate,
                });
            }
            try out.append(allocator, ']');
        }
        try out.appendSlice(allocator, "}\n");
    }
    return out.toOwnedSlice(allocator);
}

pub fn renderMarkdown(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, 128 + t.text.len + t.segments.len * 32);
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
    try out.ensureTotalCapacity(allocator, t.text.len + 1);
    out.appendSliceAssumeCapacity(t.text);
    out.appendAssumeCapacity('\n');
    return out.toOwnedSlice(allocator);
}

pub fn renderJson(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, t.text.len + 16);
    try out.appendSlice(allocator, "{\"text\":");
    try appendJsonStr(allocator, &out, t.text);
    try out.appendSlice(allocator, "}\n");
    return out.toOwnedSlice(allocator);
}

pub fn renderVerboseJson(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out = try verboseBuffer(allocator, t, null);
    errdefer out.deinit(allocator);
    return out.toOwnedSlice(allocator);
}

pub fn renderVerboseJsonZ(allocator: std.mem.Allocator, t: Transcript) ![:0]u8 {
    var out = try verboseBuffer(allocator, t, null);
    errdefer out.deinit(allocator);
    return out.toOwnedSliceSentinel(allocator, 0);
}

pub const JsonOutput = struct {
    ctx: *anyopaque,
    write: *const fn (*anyopaque, []const u8) anyerror!void,
    fn drain(self: JsonOutput, buf: *std.ArrayList(u8)) !void {
        if (buf.items.len != 0) try self.write(self.ctx, buf.items);
        buf.clearRetainingCapacity();
    }
};

/// Write the compact object as a series of borrowed byte slices. No
/// delimiter is included, so the caller controls the surrounding framing.
pub fn streamVerboseJson(allocator: std.mem.Allocator, t: Transcript, output: JsonOutput) !void {
    var buf = try verboseBuffer(allocator, t, output);
    defer buf.deinit(allocator);
    try output.drain(&buf);
}

fn verboseBuffer(allocator: std.mem.Allocator, t: Transcript, output: ?JsonOutput) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, if (output != null) 8192 else 384 + t.text.len * 2 + t.segments.len * 192);

    try out.appendSlice(allocator, "{\"task\":");
    try appendJsonStr(allocator, &out, if (t.task.len > 0) t.task else "transcribe");
    try out.appendSlice(allocator, ",\"language\":");
    try appendJsonStr(allocator, &out, t.language);
    try out.print(allocator, ",\"language_probability\":{d:.4},\"duration\":{d:.3},\"processing_ms\":{d},\"rtf\":{d:.4},\"timings\":{{\"wall_ms\":{d:.2},\"input_ms\":{d:.2},\"queue_ms\":{d:.2},\"inference_ms\":{d:.2},\"publish_ms\":{d:.2},\"vad_ms\":{d:.2},\"mel_ms\":{d:.2},\"encode_ms\":{d:.2},\"cross_kv_ms\":{d:.2},\"decode_ms\":{d:.2},\"align_ms\":{d:.2},\"diarize_ms\":{d:.2},\"draft_ms\":{d:.2},\"retry_ms\":{d:.2},\"other_ms\":{d:.2}}},\"text\":", .{
        t.language_prob,
        @as(f64, @floatFromInt(t.duration_ms)) / 1000.0,
        t.processing_ms,
        t.rtf,
        t.timings.wall_ms,
        t.timings.input_ms,
        t.timings.queue_ms,
        t.timings.inference_ms,
        t.timings.publish_ms,
        t.timings.vad_ms,
        t.timings.mel_ms,
        t.timings.encode_ms,
        t.timings.cross_kv_ms,
        t.timings.decode_ms,
        t.timings.align_ms,
        t.timings.diarize_ms,
        t.timings.draft_ms,
        t.timings.retry_ms,
        t.timings.other_ms,
    });
    if (output) |dest| {
        try out.append(allocator, '"');
        var rest = t.text;
        while (rest.len > 0) {
            const n = @min(rest.len, 4096);
            try appendEscaped(allocator, &out, rest[0..n]);
            if (out.items.len >= 4096) try dest.drain(&out);
            rest = rest[n..];
        }
        try out.append(allocator, '"');
    } else try appendJsonStr(allocator, &out, t.text);

    // Segments
    try out.appendSlice(allocator, ",\"segments\":[");
    for (t.segments, 0..) |seg, i| {
        if (output) |dest| if (out.items.len >= 4096) try dest.drain(&out);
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
                if (output) |dest| if (out.items.len >= 4096) try dest.drain(&out);
                try out.appendSlice(allocator, "{\"word\":");
                try appendJsonStr(allocator, &out, w.text);
                try out.print(allocator, ",\"start\":{d:.3},\"end\":{d:.3},\"probability\":{d:.4},\"approximate\":{}}}", .{
                    @as(f64, @floatFromInt(w.start_ms)) / 1000.0,
                    @as(f64, @floatFromInt(w.end_ms)) / 1000.0,
                    w.probability,
                    w.approximate,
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
                if (output) |dest| if (out.items.len >= 4096) try dest.drain(&out);
                try out.appendSlice(allocator, "{\"word\":");
                try appendJsonStr(allocator, &out, w.text);
                try out.print(allocator, ",\"start\":{d:.3},\"end\":{d:.3},\"probability\":{d:.4},\"approximate\":{}}}", .{
                    @as(f64, @floatFromInt(w.start_ms)) / 1000.0,
                    @as(f64, @floatFromInt(w.end_ms)) / 1000.0,
                    w.probability,
                    w.approximate,
                });
            }
        }
    }
    try out.appendSlice(allocator, if (output == null) "]}\n" else "]}");
    return out;
}

fn formatTimestamp(buf: []u8, ms: u32, sep: u8) []const u8 {
    const h = ms / 3_600_000;
    const m = (ms % 3_600_000) / 60_000;
    const s = (ms % 60_000) / 1000;
    const rem = ms % 1000;
    return std.fmt.bufPrint(buf, "{d:0>2}:{d:0>2}:{d:0>2}{c}{d:0>3}", .{ h, m, s, sep, rem }) catch "00:00:00,000";
}

// The generated ranges distinguish zero-width marks and wide/full-width
// characters. Joined emoji and paired flags occupy a single display unit.
fn cells(cp: u21) usize {
    if (cp < 128) return if (cp < 32) 0 else 1;
    const table = @embedFile("../display.dat");
    var lo: usize = 0;
    var hi: usize = table.len / 5;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (std.mem.readInt(u32, table[mid * 5 ..][0..4], .little) <= cp) lo = mid else hi = mid;
    }
    return table[lo * 5 + 4];
}

fn captionUnit(text: []const u8) !struct { bytes: usize, width: usize } {
    var len: usize = 0;
    var width: usize = 0;
    var join = false;
    var regional = false;
    while (len < text.len) {
        const n = try std.unicode.utf8ByteSequenceLength(text[len]);
        if (n > text.len - len) return error.InvalidUtf8;
        const cp = try std.unicode.utf8Decode(text[len..][0..n]);
        const size = cells(cp);
        const flag = cp >= 0x1f1e6 and cp <= 0x1f1ff;
        if (len > 0 and size != 0 and !join and !(regional and flag)) break;
        width = @max(width, size);
        if (cp == 0xfe0f or cp == 0x20e3 or (regional and flag)) width = 2;
        regional = flag and !regional;
        join = cp == 0x200d;
        len += n;
    }
    return .{ .bytes = len, .width = width };
}

fn appendWrappedCaption(a: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8, max_cols: usize) !void {
    if (text.len <= max_cols or max_cols == 0) {
        try out.appendSlice(a, text);
        return;
    }
    var col: usize = 0;
    var it = std.mem.tokenizeScalar(u8, text, ' ');
    while (it.next()) |word| {
        var width: usize = 0;
        var scan = word;
        while (scan.len != 0) {
            const unit = try captionUnit(scan);
            width += unit.width;
            scan = scan[unit.bytes..];
        }
        if (col > 0) {
            if (col + 1 + width > max_cols) {
                try out.append(a, '\n');
                col = 0;
            } else {
                try out.append(a, ' ');
                col += 1;
            }
        }
        var rest = word;
        while (rest.len > 0) {
            const unit = try captionUnit(rest);
            if (col != 0 and col + unit.width > max_cols) {
                try out.append(a, '\n');
                col = 0;
            }
            try out.appendSlice(a, rest[0..unit.bytes]);
            rest = rest[unit.bytes..];
            col += unit.width;
        }
    }
}

pub fn renderSrt(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    return renderSrtWithOptions(allocator, t, .{});
}

pub fn renderSrtWithWidth(allocator: std.mem.Allocator, t: Transcript, max_line_width: usize) ![]u8 {
    return renderSrtWithOptions(allocator, t, .{ .max_line_width = max_line_width });
}

pub fn renderSrtWithOptions(allocator: std.mem.Allocator, t: Transcript, opts: RenderOptions) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, t.text.len + t.segments.len * 48);
    var sbuf: [24]u8 = undefined;
    var ebuf: [24]u8 = undefined;
    var cue_idx: usize = 1;
    var joined: std.ArrayList(u8) = .empty;
    defer joined.deinit(allocator);

    for (t.segments) |seg| {
        if (opts.max_words_per_cue > 0 and seg.words.len > opts.max_words_per_cue) {
            var wi: usize = 0;
            while (wi < seg.words.len) : (wi += opts.max_words_per_cue) {
                const w_end = @min(seg.words.len, wi + opts.max_words_per_cue);
                const slice = seg.words[wi..w_end];
                joined.clearRetainingCapacity();
                for (slice, 0..) |w, k| {
                    if (k > 0 and unicode.joinAfter(unicode.lastScalar(joined.items), w.text)) try joined.append(allocator, ' ');
                    try joined.appendSlice(allocator, w.text);
                }
                try out.print(allocator, "{d}\n{s} --> {s}\n", .{
                    cue_idx,
                    formatTimestamp(&sbuf, slice[0].start_ms, ','),
                    formatTimestamp(&ebuf, slice[slice.len - 1].end_ms, ','),
                });
                cue_idx += 1;
                if (seg.speaker) |spk| try out.print(allocator, "[SPEAKER_{d:0>2}] ", .{spk});
                try appendWrappedCaption(allocator, &out, joined.items, opts.max_line_width);
                try out.appendSlice(allocator, "\n\n");
            }
            continue;
        }
        try out.print(allocator, "{d}\n{s} --> {s}\n", .{
            cue_idx,
            formatTimestamp(&sbuf, seg.start_ms, ','),
            formatTimestamp(&ebuf, seg.end_ms, ','),
        });
        cue_idx += 1;
        if (seg.speaker) |spk| {
            try out.print(allocator, "[SPEAKER_{d:0>2}] ", .{spk});
        }
        try appendWrappedCaption(allocator, &out, seg.text, opts.max_line_width);
        try out.appendSlice(allocator, "\n\n");
    }
    return out.toOwnedSlice(allocator);
}

fn appendVttCaption(a: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8, width: usize) !void {
    var wrapped: std.ArrayList(u8) = .empty;
    defer wrapped.deinit(a);
    try appendWrappedCaption(a, &wrapped, text, width);
    var lines = std.mem.tokenizeAny(u8, wrapped.items, "\r\n");
    var first = true;
    while (lines.next()) |line| {
        if (!first) try out.append(a, '\n');
        first = false;
        try appendHtmlEscaped(a, out, line);
    }
}

pub fn renderVtt(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    return renderVttWithOptions(allocator, t, .{});
}

pub fn renderVttWithWidth(allocator: std.mem.Allocator, t: Transcript, max_line_width: usize) ![]u8 {
    return renderVttWithOptions(allocator, t, .{ .max_line_width = max_line_width });
}

pub fn renderVttWithOptions(allocator: std.mem.Allocator, t: Transcript, opts: RenderOptions) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, 16 + t.text.len + t.segments.len * 48);
    var sbuf: [24]u8 = undefined;
    var ebuf: [24]u8 = undefined;
    var joined: std.ArrayList(u8) = .empty;
    defer joined.deinit(allocator);

    try out.appendSlice(allocator, "WEBVTT\n\n");
    for (t.segments) |seg| {
        if (opts.max_words_per_cue > 0 and seg.words.len > opts.max_words_per_cue) {
            var wi: usize = 0;
            while (wi < seg.words.len) : (wi += opts.max_words_per_cue) {
                const w_end = @min(seg.words.len, wi + opts.max_words_per_cue);
                const slice = seg.words[wi..w_end];
                joined.clearRetainingCapacity();
                for (slice, 0..) |w, k| {
                    if (k > 0 and unicode.joinAfter(unicode.lastScalar(joined.items), w.text)) try joined.append(allocator, ' ');
                    try joined.appendSlice(allocator, w.text);
                }
                try out.print(allocator, "{s} --> {s}\n", .{
                    formatTimestamp(&sbuf, slice[0].start_ms, '.'),
                    formatTimestamp(&ebuf, slice[slice.len - 1].end_ms, '.'),
                });
                if (seg.speaker) |spk| {
                    try out.print(allocator, "<v SPEAKER_{d:0>2}>", .{spk});
                    try appendVttCaption(allocator, &out, joined.items, opts.max_line_width);
                    try out.appendSlice(allocator, "</v>\n\n");
                } else {
                    try appendVttCaption(allocator, &out, joined.items, opts.max_line_width);
                    try out.appendSlice(allocator, "\n\n");
                }
            }
            continue;
        }
        try out.print(allocator, "{s} --> {s}\n", .{
            formatTimestamp(&sbuf, seg.start_ms, '.'),
            formatTimestamp(&ebuf, seg.end_ms, '.'),
        });
        if (seg.speaker) |spk| {
            try out.print(allocator, "<v SPEAKER_{d:0>2}>", .{spk});
            try appendVttCaption(allocator, &out, seg.text, opts.max_line_width);
            try out.appendSlice(allocator, "</v>\n\n");
        } else {
            try appendVttCaption(allocator, &out, seg.text, opts.max_line_width);
            try out.appendSlice(allocator, "\n\n");
        }
    }
    return out.toOwnedSlice(allocator);
}

pub fn renderTsv(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, 24 + t.text.len + t.segments.len * 20);
    try out.appendSlice(allocator, "start\tend\ttext\n");
    for (t.segments) |seg| {
        try out.print(allocator, "{d}\t{d}\t", .{ seg.start_ms, seg.end_ms });
        var span_start: usize = 0;
        for (seg.text, 0..) |c, i| {
            if (c == '\t' or c == '\n' or c == '\r') {
                if (i > span_start) try out.appendSlice(allocator, seg.text[span_start..i]);
                try out.append(allocator, ' ');
                span_start = i + 1;
            }
        }
        if (span_start < seg.text.len) try out.appendSlice(allocator, seg.text[span_start..]);
        try out.append(allocator, '\n');
    }
    return out.toOwnedSlice(allocator);
}

/// RFC 4180 CSV exporter (`start_ms,end_ms,speaker,avg_logprob,text`) for Excel / Pandas / SQL ingestion.
pub fn renderCsv(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, 48 + t.text.len + t.segments.len * 44);
    try out.appendSlice(allocator, "start_ms,end_ms,speaker,avg_logprob,text\n");
    for (t.segments) |seg| {
        try out.print(allocator, "{d},{d},", .{ seg.start_ms, seg.end_ms });
        if (seg.speaker) |spk| {
            try out.print(allocator, "SPEAKER_{d:0>2}", .{spk});
        }
        try out.print(allocator, ",{d:.4},\"", .{seg.avg_logprob});
        var span_start: usize = 0;
        for (seg.text, 0..) |c, i| {
            if (c == '"') {
                if (i > span_start) try out.appendSlice(allocator, seg.text[span_start..i]);
                try out.appendSlice(allocator, "\"\"");
                span_start = i + 1;
            } else if (c == '\n' or c == '\r') {
                if (i > span_start) try out.appendSlice(allocator, seg.text[span_start..i]);
                try out.append(allocator, ' ');
                span_start = i + 1;
            }
        }
        if (span_start < seg.text.len) try out.appendSlice(allocator, seg.text[span_start..]);
        try out.appendSlice(allocator, "\"\n");
    }
    return out.toOwnedSlice(allocator);
}

pub fn renderLrc(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, t.text.len + t.segments.len * 16);
    for (t.segments) |seg| {
        const m = seg.start_ms / 60_000;
        const s = (seg.start_ms % 60_000) / 1000;
        const cs = (seg.start_ms % 1000) / 10;
        try out.print(allocator, "[{d:0>2}:{d:0>2}.{d:0>2}]{s}\n", .{ m, s, cs, seg.text });
    }
    return out.toOwnedSlice(allocator);
}

fn appendAssText(a: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8) !void {
    for (text, 0..) |c, i| {
        switch (c) {
            '\r' => if (i + 1 == text.len or text[i + 1] != '\n') try out.appendSlice(a, "\\N"),
            '\n' => try out.appendSlice(a, "\\N"),
            '{', '}' => {
                try out.append(a, '\\');
                try out.append(a, c);
            },
            '\\' => {
                try out.append(a, c);
                // A zero-width space separates a spoken backslash from a control letter.
                if (i + 1 < text.len and std.mem.indexOfScalar(u8, "Nnh", text[i + 1]) != null)
                    try out.appendSlice(a, "\u{200b}");
            },
            else => try out.append(a, c),
        }
    }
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
                try out.print(allocator, "{{\\kf{d}}}", .{dur_cs});
                try appendAssText(allocator, &out, w.text);
            }
        } else {
            try appendAssText(allocator, &out, seg.text);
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

    const html = try render(a, tr, .html);
    defer a.free(html);
    try std.testing.expect(std.mem.indexOf(u8, html, "<!DOCTYPE html>") != null);
    try std.testing.expect(std.mem.indexOf(u8, html, "SPEAKER_01") != null);
    try std.testing.expect(std.mem.indexOf(u8, html, "id=\"spk\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, html, "transcript.srt") != null);

    const csv = try render(a, tr, .csv);
    defer a.free(csv);
    try std.testing.expect(std.mem.indexOf(u8, csv, "start_ms,end_ms,speaker,avg_logprob,text\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, csv, "1200,3400,SPEAKER_01,-0.1500,\"Hello world.\"") != null);
}

test "bulk-slice escaping and verbose_json translate task field" {
    const a = std.testing.allocator;
    const raw_text = "A & B <\"quoted\">\tline1\nline2\\end\x07";
    var segs = [_]transcriber.Segment{.{
        .id = 0,
        .start_ms = 0,
        .end_ms = 1500,
        .text = try a.dupe(u8, raw_text),
    }};
    defer segs[0].deinit(a);
    const tr = Transcript{
        .text = @constCast(raw_text),
        .task = "translate",
        .language = @constCast("en"),
        .language_prob = 0.98,
        .duration_ms = 1500,
        .processing_ms = 42,
        .rtf = 0.028,
        .segments = &segs,
    };

    const vj = try render(a, tr, .verbose_json);
    defer a.free(vj);
    try std.testing.expect(std.mem.startsWith(u8, vj, "{\"task\":\"translate\",\"language\":\"en\""));
    try std.testing.expect(std.mem.indexOf(u8, vj, "A & B <\\\"quoted\\\">\\tline1\\nline2\\\\end\\u0007") != null);

    const html = try render(a, tr, .html);
    defer a.free(html);
    try std.testing.expect(std.mem.indexOf(u8, html, "A &amp; B &lt;&quot;quoted&quot;&gt;") != null);

    const csv = try render(a, tr, .csv);
    defer a.free(csv);
    try std.testing.expect(std.mem.indexOf(u8, csv, "\"A & B <\"\"quoted\"\">\tline1 line2\\end\x07\"") != null);

    const tsv = try render(a, tr, .tsv);
    defer a.free(tsv);
    try std.testing.expect(std.mem.indexOf(u8, tsv, "0\t1500\tA & B <\"quoted\"> line1 line2\\end\x07\n") != null);
}

test "caption markup is escaped independently of renderer controls" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendVttCaption(a, &out, "<v A> & -->\n\nok", 42);
    try std.testing.expectEqualStrings("&lt;v A&gt; &amp; --&gt;\nok", out.items);
    out.clearRetainingCapacity();
    try appendAssText(a, &out, "{tag}\\N\r\nok");
    try std.testing.expectEqualStrings("\\{tag\\}\\\u{200b}N\\Nok", out.items);
}

test "caption width measures display cells and wraps continuous scripts" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendWrappedCaption(a, &out, "café 你好世界", 4);
    try std.testing.expectEqualStrings("café\n你好\n世界", out.items);
    out.clearRetainingCapacity();
    try appendWrappedCaption(a, &out, "こんにちは世界", 4);
    try std.testing.expectEqualStrings("こん\nにち\nは世\n界", out.items);
}

test "caption wrapping preserves combining and joined emoji sequences" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendWrappedCaption(a, &out, "e\u{301}e\u{301}👩🏽‍💻🇵🇹界", 2);
    try std.testing.expectEqualStrings("e\u{301}e\u{301}\n👩🏽‍💻\n🇵🇹\n界", out.items);
}

test "streamed completion preserves escaped text across output chunks" {
    const a = std.testing.allocator;
    var body: [19001]u8 = @splat('a');
    body[4095] = '\n';
    body[4096] = '"';
    const tr = Transcript{ .text = &body, .language = @constCast("en"), .language_prob = 1, .duration_ms = 1, .processing_ms = 1, .rtf = 1, .segments = &.{} };
    const expected = try renderVerboseJson(a, tr);
    defer a.free(expected);
    const Capture = struct {
        out: std.ArrayList(u8) = .empty,
        count: usize = 0,
        fn write(raw: *anyopaque, bytes: []const u8) !void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.count += 1;
            try self.out.appendSlice(std.testing.allocator, bytes);
        }
    };
    var capture: Capture = .{};
    defer capture.out.deinit(a);
    try streamVerboseJson(a, tr, .{ .ctx = &capture, .write = Capture.write });
    try std.testing.expect(capture.count >= 4);
    try std.testing.expectEqualStrings(expected[0 .. expected.len - 1], capture.out.items);
}
