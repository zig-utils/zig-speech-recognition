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
    tsv_speakers,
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
        if (std.ascii.eqlIgnoreCase(name, "tsv_speakers")) return .tsv_speakers;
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
            .tsv, .tsv_speakers => "tsv",
            .csv => "csv",
            .lrc => "lrc",
            .ass => "ass",
        };
    }

    pub fn discardsAnnotations(self: OutputFormat, words: bool, speakers: bool) bool {
        return (speakers and (self == .txt or self == .tsv or self == .lrc)) or (words and switch (self) {
            .txt, .csv, .tsv, .tsv_speakers, .md, .lrc => true,
            else => false,
        });
    }
    pub fn contentType(self: OutputFormat) []const u8 {
        return switch (self) {
            .json, .verbose_json => "application/json; charset=utf-8",
            .jsonl => "application/x-ndjson; charset=utf-8",
            .md => "text/markdown; charset=utf-8",
            .html => "text/html; charset=utf-8",
            .vtt => "text/vtt; charset=utf-8",
            .tsv, .tsv_speakers => "text/tab-separated-values; charset=utf-8",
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

pub const CueStats = struct {
    too_short: usize = 0,
    peak_characters_per_second: f64 = 0,
    speaker_collisions: usize = 0,
    missing_alignment: usize = 0,
    indivisible_phrases: usize = 0,
};
pub const RenderOptions = struct {
    markdown_hours: bool = false,
    table_display_bounds: bool = false,
    explicit_tsv_units: bool = false,
    lossless_csv: bool = false,
    lyric_speakers: bool = false,
    cue_stats: ?*CueStats = null,
    minimum_cue_ms: u32 = 100,
    validate_text: bool = false,
    strict_cues: bool = false,
    /// Display cells per wrapped SRT, VTT and HTML caption line (0 disables wrapping).
    max_line_width: usize = 42,
    /// Optional max words per timed SRT, VTT or HTML cue when word timestamps are available (0 = segment-level cues).
    max_words_per_cue: usize = 0,
};

pub fn render(allocator: std.mem.Allocator, t: Transcript, fmt: OutputFormat) ![]u8 {
    return renderWithOptions(allocator, t, fmt, .{});
}

pub fn renderWithOptions(allocator: std.mem.Allocator, t: Transcript, fmt: OutputFormat, opts: RenderOptions) ![]u8 {
    if (fmt != .srt and fmt != .vtt and fmt != .html and (opts.max_words_per_cue != 0 or opts.max_line_width != 42)) return error.InvalidArgument;
    if (opts.validate_text or opts.cue_stats != null) {
        var at: usize = 0;
        for (t.segments) |seg| {
            if (seg.text.len == 0) continue;
            if (opts.validate_text) for (seg.text) |c| {
                if (std.ascii.isWhitespace(c)) continue;
                while (at < t.text.len and std.ascii.isWhitespace(t.text[at])) at += 1;
                if (at == t.text.len or t.text[at] != c) return error.InconsistentTranscript;
                at += 1;
            };
            if (opts.cue_stats) |stats| {
                const ms = (seg.display_end_ms orelse seg.end_ms) -| seg.start_ms;
                if (ms < opts.minimum_cue_ms) stats.too_short += 1;
                var chars: usize = 0;
                for (seg.text) |c| {
                    if (c & 0xc0 != 0x80) chars += 1;
                }
                const rate = @as(f64, @floatFromInt(chars)) * 1000 / @as(f64, @floatFromInt(@max(1, ms)));
                stats.peak_characters_per_second = @max(rate, stats.peak_characters_per_second);
            }
        }
        if (opts.validate_text) for (t.text[at..]) |c| {
            if (!std.ascii.isWhitespace(c)) return error.InconsistentTranscript;
        };
    }
    return switch (fmt) {
        .txt => renderTxt(allocator, t),
        .json => renderJson(allocator, t),
        .verbose_json => renderVerboseJson(allocator, t),
        .jsonl => renderJsonl(allocator, t),
        .md => renderMarkdownOptions(allocator, t, opts),
        .html => renderHtmlWithOptions(allocator, t, opts),
        .srt => renderSrtWithOptions(allocator, t, opts),
        .vtt => renderVttWithOptions(allocator, t, opts),
        .tsv => renderTsvColumns(allocator, t, false, opts),
        .tsv_speakers => renderTsvColumns(allocator, t, true, opts),
        .csv => renderCsvOptions(allocator, t, opts),
        .lrc => renderLrcOptions(allocator, t, opts),
        .ass => renderAssMeasured(allocator, t, opts.cue_stats),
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
    return renderHtmlWithOptions(allocator, t, .{});
}
fn renderHtmlWithOptions(allocator: std.mem.Allocator, t: Transcript, opts: RenderOptions) ![]u8 {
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
        \\.seg{overflow-wrap:anywhere;background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:.85rem 1rem;margin-bottom:.75rem}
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
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    var unknown = false;
    for (t.segments) |seg| if (seg.speaker) |id| {
        try ids.append(allocator, id);
    } else {
        unknown = true;
    };
    std.mem.sort(u32, ids.items, {}, std.sort.asc(u32));
    try out.appendSlice(allocator, "</div></div><div class=\"tools\"><input aria-label=\"Filter transcript\" id=\"q\" type=\"search\" placeholder=\"Filter transcript...\" oninput=\"flt()\">");
    if (ids.items.len != 0) {
        try out.appendSlice(allocator, "<select aria-label=\"Filter by speaker\" id=\"spk\" onchange=\"flt()\"><option value=\"\">All speakers</option>");
        if (unknown) try out.appendSlice(allocator, "<option value=\"unknown\">Unknown</option>");
        for (ids.items, 0..) |si, i| {
            if (i != 0 and si == ids.items[i - 1]) continue;
            try out.print(allocator, "<option value=\"SPEAKER_{d:0>2}\">SPEAKER_{d:0>2}</option>", .{ si, si });
        }
        try out.appendSlice(allocator, "</select>");
    }
    try out.appendSlice(allocator,
        \\<button onclick="copyTranscript(this)">Copy</button>
        \\<button onclick="dl('transcript.txt',text()+'\n')">TXT</button>
        \\<button data-timed onclick="downloadSrt()">SRT</button>
        \\<output id="count" aria-live="polite"></output><span id="status" role="status"></span>
        \\</div></header><main dir="auto" lang="
    );
    try appendHtmlEscaped(allocator, &out, if (t.language.len == 0) "und" else t.language);
    try out.appendSlice(allocator, "\" data-text=\"");
    try appendHtmlEscaped(allocator, &out, t.text);
    try out.appendSlice(allocator, "\">\n");
    var pieces: std.ArrayList(Piece) = .empty;
    defer pieces.deinit(allocator);
    var subtitle: std.ArrayList(u8) = .empty;
    defer subtitle.deinit(allocator);
    for (t.segments) |*seg| {
        if (seg.redaction_continuation and seg.text.len == 0) continue;
        var single = t;
        single.segments = seg[0..1];
        single.text = seg.text;
        subtitle.clearRetainingCapacity();
        try appendSrt(allocator, &subtitle, single, opts);
        const captions = subtitle.items;
        const sm = seg.start_ms / 60_000;
        const ss = (seg.start_ms % 60_000) / 1000;
        const em = (seg.display_end_ms orelse seg.end_ms) / 60_000;
        const es = ((seg.display_end_ms orelse seg.end_ms) % 60_000) / 1000;
        try out.appendSlice(allocator, "<article dir=\"ltr\" class=\"seg\" data-srt=\"");
        try appendHtmlEscaped(allocator, &out, captions);
        try out.append(allocator, '"');
        if (seg.speaker == null) try out.appendSlice(allocator, " data-spk=\"unknown\"");
        if (seg.speaker) |spk| {
            try out.print(allocator, " data-spk=\"SPEAKER_{d:0>2}\"", .{spk});
        }
        try out.print(allocator, "><span class=\"ts\">{d:0>2}:{d:0>2}.{d:0>3} &rarr; {d:0>2}:{d:0>2}.{d:0>3}</span>", .{ sm, ss, seg.start_ms % 1000, em, es, (seg.display_end_ms orelse seg.end_ms) % 1000 });
        if (seg.speaker) |spk| {
            try out.print(allocator, "<span class=\"spk\">SPEAKER_{d:0>2}</span>", .{spk});
        }
        if (!seg.confidence_available) try out.appendSlice(allocator, "<small title=\"Recognition confidence unavailable\">Confidence unavailable</small> ");
        try out.appendSlice(allocator, "<bdi dir=\"auto\">");
        const parts = try aligned(allocator, &pieces, seg.*);
        if (parts.len > 0) {
            for (parts, 0..) |part, wi| {
                const w = seg.words[part.index];
                try appendHtmlEscaped(allocator, &out, seg.text[if (wi > 0) parts[wi - 1].end else 0..part.start]);
                const cls: []const u8 = if (w.probability < 0.5) "w w-low" else if (w.probability < 0.8) "w w-med" else "w";
                try out.print(allocator, "<span class=\"{s}\" title=\"{s}{d:.2}s–{d:.2}s ({d:.0}%)\">", .{
                    cls,
                    if (w.approximate) @as([]const u8, "Estimated timing · ") else "",
                    @as(f64, @floatFromInt(w.start_ms)) / 1000.0,
                    @as(f64, @floatFromInt(w.end_ms)) / 1000.0,
                    w.probability * 100.0,
                });
                if (w.approximate) try out.appendSlice(allocator, "<span style=\"position:absolute;clip-path:inset(100%)\">Estimated timing </span>");
                try appendHtmlEscaped(allocator, &out, part.text(seg.*));
                try out.appendSlice(allocator, "</span>");
            }
            try appendHtmlEscaped(allocator, &out, seg.text[parts[parts.len - 1].end..]);
        } else {
            try appendHtmlEscaped(allocator, &out, seg.text);
        }
        try out.appendSlice(allocator, "</bdi></article>\n");
    }
    try out.appendSlice(allocator,
        \\</main><script>
        \\const rows=[...document.querySelectorAll('.seg')]
        \\const fold=s=>s.normalize('NFC').toLowerCase().replaceAll('ß','ss').replaceAll('ς','σ').normalize('NFC').replace(/\s+/gu,' ').trim()
        \\// Index the original text once, excluding accessible timing labels.
        \\for(const row of rows){
        \\  const body=row.querySelector('bdi')
        \\  row.dataset.text=Array.from(body.childNodes,n=>n.nodeType===3?n.data:n.lastChild?.textContent||'').join('')
        \\}
        \\const searchText=rows.map(e=>fold(e.dataset.text))
        \\for(const row of rows){
        \\  if(!row.querySelector('.w'))continue
        \\  const details=document.createElement('details'),title=document.createElement('summary')
        \\  title.textContent='Word timing and confidence'
        \\  details.append(title)
        \\  details.ontoggle=()=>{
        \\    if(!details.open||details.childElementCount>1)return
        \\    const list=document.createElement('ol')
        \\    for(const word of row.querySelectorAll('.w')){
        \\      const item=document.createElement('li')
        \\      item.textContent=word.textContent+' · '+word.title
        \\      list.append(item)
        \\    }
        \\    details.append(list)
        \\  }
        \\  row.append(details)
        \\}
        \\function vis(){return rows.filter(e=>e.style.display!=='none')}
        \\let viewRevision=0
        \\function flt(){
        \\  viewRevision++
        \\  document.getElementById('status').textContent=''
        \\  const v=fold(document.getElementById('q').value),s=document.getElementById('spk')?.value||''
        \\  let count=0
        \\  rows.forEach((e,i)=>{
        \\    const show=searchText[i].includes(v)&&(!s||e.dataset.spk===s)
        \\    if(show)count++
        \\    const display=show?'':'none'
        \\    if(e.style.display!==display)e.style.display=display
        \\  })
        \\  for(const b of document.querySelectorAll('header button'))b.disabled=(count===0&&('timed' in b.dataset||!text()))||b.dataset.copying==='1'
        \\  document.getElementById('count').textContent=count+' of '+rows.length+' segments'
        \\}
        \\function text(){
        \\  if(!document.getElementById('q').value&&!document.getElementById('spk')?.value)return document.querySelector('main').dataset.text
        \\  const shown=vis()
        \\  if(rows.length&&shown.length===rows.length)return document.querySelector('main').dataset.text
        \\  return shown.map(e=>e.dataset.text).join('\n')
        \\}
        \\async function copyTranscript(button){
        \\  const status=document.getElementById('status')
        \\  if(!text())return
        \\  button.disabled=true;button.dataset.copying="1"
        \\  status.textContent=''
        \\  const revision=viewRevision
        \\  try{await navigator.clipboard.writeText(text());if(revision===viewRevision)status.textContent='Copied'}
        \\  catch{if(revision===viewRevision)status.textContent='Unable to copy. Download TXT instead.'}
        \\  finally{delete button.dataset.copying;button.disabled=!text()}
        \\}
        \\function downloadSrt(){
        \\  if(!vis().length)return
        \\  let i=0
        \\  const cues=vis().flatMap(e=>e.dataset.srt.split('\n\n')).filter(Boolean)
        \\  dl('transcript.srt',cues.map(c=>c.replace(/^\d+\n/,()=>++i+'\n')+'\n\n').join(''))
        \\}
        \\flt()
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
    for (t.segments) |seg| try appendSegmentJson(allocator, &out, seg);
    return out.toOwnedSlice(allocator);
}
fn appendWarnings(a: std.mem.Allocator, out: *std.ArrayList(u8), seg: transcriber.Segment) !void {
    try out.print(a, ",\"warning_flags\":{d},\"candidate_margin\":", .{seg.warning_flags});
    if (seg.candidate_margin) |margin| try out.print(a, "{d:.4}", .{margin}) else try out.appendSlice(a, "null");
}
pub fn appendSegmentJson(allocator: std.mem.Allocator, out: *std.ArrayList(u8), seg: transcriber.Segment) !void {
    try out.print(allocator, "{{\"id\":{d},\"start\":{d:.3},\"end\":{d:.3},\"text\":", .{
        seg.id,
        @as(f64, @floatFromInt(seg.start_ms)) / 1000.0,
        @as(f64, @floatFromInt(seg.end_ms)) / 1000.0,
    });
    try appendJsonStr(allocator, out, seg.text);
    if (seg.redaction_continuation) try out.appendSlice(allocator, ",\"redaction_continuation\":true");
    if (seg.display_end_ms) |ms| try out.print(allocator, ",\"display_end_ms\":{d}", .{ms});
    try appendWarnings(allocator, out, seg);
    if (!seg.confidence_available) try out.appendSlice(allocator, ",\"confidence_version\":1,\"confidence_available\":false,\"confidence_logprob\":null") else try out.print(allocator, ",\"confidence_version\":1,\"confidence_available\":true,\"confidence_logprob\":{d:.4}", .{seg.avg_logprob});
    if (seg.speaker) |spk| {
        try out.print(allocator, ",\"speaker\":\"SPEAKER_{d:0>2}\"", .{spk});
    }
    try out.print(allocator, ",\"avg_logprob\":{d:.4},\"compression_ratio\":{d:.3},\"no_speech_prob\":{d:.4}", .{ seg.avg_logprob, seg.compression_ratio, seg.no_speech_prob });
    if (seg.words.len > 0) {
        try out.appendSlice(allocator, ",\"words\":[");
        for (seg.words, 0..) |w, wi| {
            if (wi > 0) try out.append(allocator, ',');
            try out.appendSlice(allocator, "{\"word\":");
            try appendJsonStr(allocator, out, w.text);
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

pub fn renderMarkdown(allocator: std.mem.Allocator, t: Transcript) ![]u8 {
    return renderMarkdownOptions(allocator, t, .{});
}
fn renderMarkdownOptions(allocator: std.mem.Allocator, t: Transcript, opts: RenderOptions) ![]u8 {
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
        if (std.mem.trim(u8, seg.text, " \t\r\n").len == 0) continue;
        const m = seg.start_ms / 60_000;
        const s = (seg.start_ms % 60_000) / 1000;
        if (seg.speaker) |spk| {
            if (last_spk == null or last_spk.? != spk) {
                try out.print(allocator, "### SPEAKER_{d:0>2}\n\n", .{spk});
                last_spk = spk;
            }
        } else if (last_spk != null) {
            try out.appendSlice(allocator, "\n### Unknown\n\n");
            last_spk = null;
        }
        if (opts.markdown_hours) try out.print(allocator, "- **`[{d:0>2}:{d:0>2}:{d:0>2}.{d:0>3}]`** ", .{ m / 60, m % 60, s, seg.start_ms % 1000 }) else try out.print(allocator, "- **`[{d:0>2}:{d:0>2}.{d:0>3}]`** ", .{ m, s, seg.start_ms % 1000 });
        for (seg.text, 0..) |c, i| {
            if (c == '\r' and i + 1 < seg.text.len and seg.text[i + 1] == '\n') continue;
            if (c == '\n' or c == '\r') {
                try out.appendSlice(allocator, "<br>\n  ");
                continue;
            }
            if (std.mem.indexOfScalar(u8, "\\`*_{}[]()#+-!<>|~&", c) != null) try out.append(allocator, '\\');
            try out.append(allocator, c);
        }
        try out.append(allocator, '\n');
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
    if (t.speaker_stats) |stats| {
        try out.appendSlice(allocator, ",\"speaker_stats\":");
        try out.print(allocator, "{{\"requested\":{d},\"usable_windows\":{d},\"ambiguous_windows\":{d},\"clusters\":{d},\"assigned\":{d},\"unlabeled_segment_ms\":{d}}}", .{ stats.requested, stats.usable_windows, stats.ambiguous_windows, stats.clusters, stats.assigned, stats.unlabeled_segment_ms });
    }
    try out.print(allocator, ",\"language_probability\":{d:.4},\"segment_count\":{d},\"duration\":{d:.3},\"processing_ms\":{d},\"rtf\":{d:.4},\"timings\":{{\"expanded_ms\":{d:.2},\"expanded_passes\":{d},\"joint_searches\":{d},\"joint_beam_size\":{d},\"low_confidence_windows\":{d},\"expanded_encode_ms\":{d:.2},\"expanded_decode_ms\":{d:.2},\"early_boundary_retries\":{d},\"implausible_text_retries\":{d},\"quality_retries\":{d},\"loop_retries\":{d},\"detached_tail_expansions\":{d},\"expanded_sampling_schedules\":{d},\"expanded_beam_size\":{d},\"expanded_best_of\":1,\"expanded_initial_temperature\":0", .{
        t.language_prob,
        @max(t.segment_count, t.segments.len),
        @as(f64, @floatFromInt(t.duration_ms)) / 1000.0,
        t.processing_ms,
        t.rtf,
        t.timings.expanded_ms,
        t.timings.expanded_passes,
        t.timings.joint_searches,
        t.timings.joint_beam_size,
        t.timings.low_confidence_windows,
        t.timings.expanded_encode_ms,
        t.timings.expanded_decode_ms,
        t.timings.early_boundary_retries,
        t.timings.implausible_text_retries,
        t.timings.quality_retries,
        t.timings.loop_retries,
        t.timings.detached_tail_expansions,
        t.timings.expanded_sampling_schedules,
        t.timings.expanded_beam_size,
    });
    const window_stats = try std.json.Stringify.valueAlloc(allocator, t.timings.windows, .{});
    defer allocator.free(window_stats);
    try out.print(allocator, ",\"windows\":{s}", .{window_stats});
    try out.print(allocator, ",\"command_retries\":{d},\"search_disagreements\":{d},\"count_disagreements\":{d},\"uncertain_commands\":{d}", .{ t.timings.command_retries, t.timings.search_disagreements, t.timings.count_disagreements, t.timings.uncertain_commands });
    try out.print(allocator, ",\"wall_ms\":{d:.2},\"input_ms\":{d:.2},\"queue_ms\":{d:.2},\"dispatch_ms\":{d:.2},\"reacquire_ms\":{d:.2},\"inference_ms\":{d:.2},\"publish_ms\":{d:.2},\"vad_ms\":{d:.2},\"mel_ms\":{d:.2},\"encode_ms\":{d:.2},\"cross_kv_ms\":{d:.2},\"decode_ms\":{d:.2},\"align_ms\":{d:.2},\"diarize_ms\":{d:.2},\"draft_ms\":{d:.2},\"retry_ms\":{d:.2},\"other_ms\":{d:.2}}},\"text\":", .{
        t.timings.wall_ms,
        t.timings.input_ms,
        t.timings.queue_ms,
        t.timings.dispatch_ms,
        t.timings.reacquire_ms,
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
        if (seg.redaction_continuation) try out.appendSlice(allocator, ",\"redaction_continuation\":true");
        if (seg.display_end_ms) |ms| try out.print(allocator, ",\"display_end_ms\":{d}", .{ms});
        try appendWarnings(allocator, &out, seg);
        if (!seg.confidence_available) try out.appendSlice(allocator, ",\"confidence_version\":1,\"confidence_available\":false,\"confidence_logprob\":null") else try out.print(allocator, ",\"confidence_version\":1,\"confidence_available\":true,\"confidence_logprob\":{d:.4}", .{seg.avg_logprob});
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
        // A virama can form a conjunct without an explicit joiner.
        join = cp == 0x200d or switch (cp) {
            0x094d, 0x09cd, 0x0a4d, 0x0acd, 0x0b4d, 0x0bcd, 0x0c4d, 0x0ccd, 0x0d4d => true,
            else => false,
        };
        len += n;
    }
    return .{ .bytes = len, .width = width };
}

fn appendWrappedCaption(a: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8, max_cols: usize) !void {
    var lines = std.mem.tokenizeAny(u8, text, "\r\n");
    var first = true;
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t");
        if (trimmed.len == 0) continue;
        if (!first) try out.append(a, '\n');
        first = false;
        const offset = out.items.len;
        try appendWrappedLine(a, out, trimmed, max_cols);
        for (out.items[offset..]) |*c| if (c.* == '\t') {
            c.* = ' ';
        };
    }
    if (first) try out.appendSlice(a, "\u{a0}");
}

fn appendWrappedLine(a: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8, max_cols: usize) !void {
    if (text.len <= max_cols or max_cols == 0) {
        try out.appendSlice(a, text);
        return;
    }
    // Keep the original spaces and tabs when the line fits in display cells.
    var measured: usize = 0;
    var pending = text;
    while (pending.len != 0 and measured <= max_cols) {
        const unit = try captionUnit(pending);
        measured += unit.width;
        pending = pending[unit.bytes..];
    }
    if (measured <= max_cols) return out.appendSlice(a, text);
    var col: usize = 0;
    var it = std.mem.tokenizeAny(u8, text, " \t");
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
        if (width <= max_cols - col) {
            try out.appendSlice(a, word);
            col += width;
            continue;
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

// Timing labels can split a word or contain spaces that disagree with
// the transcript. Align visible bytes once and render original slices.
const Piece = struct {
    index: usize,
    start: usize,
    end: usize,
    fn text(self: Piece, seg: transcriber.Segment) []const u8 {
        return seg.text[self.start..self.end];
    }
};
fn aligned(a: std.mem.Allocator, buf: *std.ArrayList(Piece), seg: transcriber.Segment) ![]const Piece {
    return alignPieces(a, buf, seg, false);
}
fn alignPieces(a: std.mem.Allocator, buf: *std.ArrayList(Piece), seg: transcriber.Segment, cues: bool) ![]const Piece {
    buf.clearRetainingCapacity();
    var pos: usize = 0;
    var last = seg.start_ms;
    for (seg.words, 0..) |w, i| {
        var start: ?usize = null;
        for (w.text) |c| {
            if (std.ascii.isWhitespace(c)) continue;
            while (pos < seg.text.len and std.ascii.isWhitespace(seg.text[pos])) pos += 1;
            if (pos == seg.text.len or seg.text[pos] != c) return &.{};
            if (start == null) start = pos;
            pos += 1;
        }
        if (start) |offset| {
            if (w.start_ms < last or w.end_ms < w.start_ms or w.end_ms > seg.end_ms) return &.{};
            if (w.start_ms == w.end_ms) {
                if (!cues) return &.{};
                if (buf.items.len != 0) buf.items[buf.items.len - 1].end = pos;
                continue;
            }
            last = w.end_ms;
            try buf.append(a, .{ .index = i, .start = if (cues and buf.items.len == 0) 0 else offset, .end = pos });
        }
    }
    return if (std.mem.trim(u8, seg.text[pos..], " \r\n\t").len == 0) buf.items else &.{};
}

fn punctuation(text: []const u8) bool {
    const view = std.unicode.Utf8View.init(text) catch return false;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| switch (cp) {
        'a'...'z', 'A'...'Z', '0'...'9' => return false,
        0...47, 58...64, 91...96, 123...127, 0xbf, 0xa1, 0x2000...0x206f, 0x3001, 0x3002, 0xff01, 0xff0c, 0xff1f, 0x60c, 0x61f => {},
        else => if (!unicode.isPunctuation(cp) and cp != '％' and cp != '€' and cp != '£' and cp != '¥') return false,
    };
    return true;
}

fn captionPrefix(text: []const u8) bool {
    for ([_][]const u8{ "¿", "¡", "(", "[", "{", "“", "‘", "「", "《", "（", "«", "‹", "\"", "'", "-", "−", "+", "@", "#", "$", "£", "€", "¥", "₽", "₩", "₹", "₺", "₫", "₪", "₿", "฿", "₱" }) |p| if (std.mem.eql(u8, text, p)) return true;
    return false;
}
fn captionMark(text: []const u8) bool {
    return punctuation(text) or captionPrefix(text) or std.mem.eql(u8, text, "°") or std.mem.eql(u8, text, "»") or std.mem.eql(u8, text, "›");
}
fn joinedPiece(seg: transcriber.Segment, parts: []const Piece, start: usize, i: usize) bool {
    if (i == start or parts[i - 1].end != parts[i].start) return false;
    const right = parts[i].text(seg);
    const cp = unicode.lastScalar(parts[i - 1].text(seg)) orelse return false;
    const first = std.unicode.utf8ByteSequenceLength(right[0]) catch return false;
    if (first > right.len) return false;
    const next = std.unicode.utf8Decode(right[0..first]) catch return false;
    if (cells(next) == 0 or cp == 0x200d or (next >= 0x1f3fb and next <= 0x1f3ff)) return true;
    if (cp >= 0x1f1e6 and cp <= 0x1f1ff and next >= 0x1f1e6 and next <= 0x1f1ff) return true;
    var p = i;
    while (p > start and parts[p - 1].end == parts[p].start and captionMark(parts[p - 1].text(seg))) p -= 1;
    if (p == start or parts[p - 1].end != parts[p].start) return false;
    const left = parts[p - 1].text(seg);
    const join = seg.text[parts[p - 1].end..parts[i].start];
    const numeric = std.ascii.isDigit(left[left.len - 1]) and std.ascii.isDigit(right[0]);
    if (join.len == 0) return !unicode.isCjkOrNonSpaced(cp) and !unicode.isCjkOrNonSpaced(next) and cp < 0x1f000 and next < 0x1f000;
    if (std.mem.eql(u8, join, ".")) return left.len == 1 or !std.ascii.isUpper(right[0]);
    if (std.mem.eql(u8, join, "°")) return right[0] == 'C' or right[0] == 'F';
    for ([_][]const u8{ ",", ":", " ", " ", "–" }) |sep| if (std.mem.eql(u8, join, sep)) return numeric;
    for ([_][]const u8{ "@", "-", "‑", "‐", "/", "'", "’", "+", "_", "&", "://" }) |sep| if (std.mem.eql(u8, join, sep)) return true;
    return false;
}
fn cuePieces(a: std.mem.Allocator, buf: *std.ArrayList(Piece), seg: transcriber.Segment, opts: RenderOptions) ![]const Piece {
    if (opts.max_words_per_cue == 0) return &.{};
    const parts = try alignPieces(a, buf, seg, true);
    if (parts.len == 0 and seg.text.len != 0) {
        if (opts.cue_stats) |stats| stats.missing_alignment += 1;
        if (opts.strict_cues) return error.MissingWordTimings;
    }
    for (parts) |piece| {
        var words = std.mem.tokenizeAny(u8, piece.text(seg), " \t\r\n");
        var n: usize = 0;
        while (words.next() != null) n += 1;
        if (n > opts.max_words_per_cue) {
            if (opts.cue_stats) |stats| stats.indivisible_phrases += 1;
            if (opts.strict_cues) return error.IndivisibleWordTiming;
        }
    }
    return parts;
}
fn cueEnd(seg: transcriber.Segment, pieces: []const Piece, start: usize, limit: usize) usize {
    var count: usize = 0;
    var pending: ?usize = null;
    for (pieces[start..], start..) |part, i| {
        const text = part.text(seg);
        if (captionMark(text)) {
            if (captionPrefix(text) and (i == start or pieces[i - 1].end < part.start) and i + 1 < pieces.len and part.end == pieces[i + 1].start and pending == null) pending = i;
            continue;
        }
        const joined = joinedPiece(seg, pieces, start, i);
        if (!joined) {
            var words = std.mem.tokenizeAny(u8, text, " \r\t\n");
            var n: usize = 0;
            while (words.next() != null) n += 1;
            // A single indivisible timing may contain a phrase. Never invent intermediate times.
            if (count > 0 and count + n > limit) return pending orelse i;
            count += n;
        }
        pending = null;
    }
    return pieces.len;
}
fn captionWidth(text: []const u8) !usize {
    var scan = text;
    var width: usize = 0;
    while (scan.len > 0) {
        const unit = try captionUnit(scan);
        width += unit.width;
        scan = scan[unit.bytes..];
    }
    return width;
}

fn srtCaption(a: std.mem.Allocator, out: *std.ArrayList(u8), speaker: ?u32, text: []const u8, width: usize) !void {
    if (speaker) |id| {
        const combined = try std.fmt.allocPrint(a, "[SPEAKER_{d:0>2}] {s}", .{ id, text });
        defer a.free(combined);
        const label = combined.len - text.len - 1;
        if (width == 0 or label <= width) return srtCaption(a, out, null, combined, width);
        try out.appendSlice(a, combined[0..label]);
        try out.append(a, '\n');
    }
    // Wrap visible characters before encoding literal markup for SRT readers.
    if (std.mem.indexOfAny(u8, text, "<>&") == null) return appendWrappedCaption(a, out, text, width);
    var wrapped: std.ArrayList(u8) = .empty;
    defer wrapped.deinit(a);
    try appendWrappedCaption(a, &wrapped, text, width);
    for (wrapped.items) |c| switch (c) {
        '<' => try out.appendSlice(a, "&lt;"),
        '>' => try out.appendSlice(a, "&gt;"),
        '&' => try out.appendSlice(a, "&amp;"),
        else => try out.append(a, c),
    };
}

pub fn renderSrtWithOptions(allocator: std.mem.Allocator, t: Transcript, opts: RenderOptions) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try appendSrt(allocator, &out, t, opts);
    return out.toOwnedSlice(allocator);
}
fn appendSrt(allocator: std.mem.Allocator, out: *std.ArrayList(u8), t: Transcript, opts: RenderOptions) !void {
    try out.ensureTotalCapacity(allocator, t.text.len + t.segments.len * 48);
    var sbuf: [24]u8 = undefined;
    var ebuf: [24]u8 = undefined;
    var cue_idx: usize = 1;
    var pieces: std.ArrayList(Piece) = .empty;
    defer pieces.deinit(allocator);

    for (t.segments) |seg| {
        if (seg.redaction_continuation and seg.text.len == 0) continue;
        const parts = try cuePieces(allocator, &pieces, seg, opts);
        if (parts.len != 0) {
            var wi: usize = 0;
            while (wi < parts.len) {
                const w_end = cueEnd(seg, parts, wi, opts.max_words_per_cue);
                defer wi = w_end;
                const first = parts[wi];
                const last = parts[w_end - 1];
                const text = seg.text[first.start..last.end];
                try out.print(allocator, "{d}\n{s} --> {s}\n", .{
                    cue_idx,
                    formatTimestamp(&sbuf, seg.words[first.index].start_ms, ','),
                    formatTimestamp(&ebuf, if (w_end == parts.len) seg.display_end_ms orelse seg.words[last.index].end_ms else seg.words[last.index].end_ms, ','),
                });
                cue_idx += 1;
                try srtCaption(allocator, out, seg.speaker, text, opts.max_line_width);
                try out.appendSlice(allocator, "\n\n");
            }
            continue;
        }
        try out.print(allocator, "{d}\n{s} --> {s}\n", .{
            cue_idx,
            formatTimestamp(&sbuf, @min(seg.start_ms, std.math.maxInt(u32) - 1), ','),
            formatTimestamp(&ebuf, @max(seg.display_end_ms orelse seg.end_ms, seg.start_ms +| 1), ','),
        });
        cue_idx += 1;
        try srtCaption(allocator, out, seg.speaker, seg.text, opts.max_line_width);
        try out.appendSlice(allocator, "\n\n");
    }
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
    var pieces: std.ArrayList(Piece) = .empty;
    defer pieces.deinit(allocator);

    try out.appendSlice(allocator, "WEBVTT\n\n");
    for (t.segments) |seg| {
        if (seg.redaction_continuation and seg.text.len == 0) continue;
        const parts = try cuePieces(allocator, &pieces, seg, opts);
        if (parts.len != 0) {
            var wi: usize = 0;
            while (wi < parts.len) {
                const w_end = cueEnd(seg, parts, wi, opts.max_words_per_cue);
                defer wi = w_end;
                const first = parts[wi];
                const last = parts[w_end - 1];
                const text = seg.text[first.start..last.end];
                try out.print(allocator, "{s} --> {s}\n", .{
                    formatTimestamp(&sbuf, seg.words[first.index].start_ms, '.'),
                    formatTimestamp(&ebuf, if (w_end == parts.len) seg.display_end_ms orelse seg.words[last.index].end_ms else seg.words[last.index].end_ms, '.'),
                });
                if (seg.speaker) |spk| {
                    try out.print(allocator, "<v SPEAKER_{d:0>2}>", .{spk});
                    try appendVttCaption(allocator, &out, text, opts.max_line_width);
                    try out.appendSlice(allocator, "</v>\n\n");
                } else {
                    try appendVttCaption(allocator, &out, text, opts.max_line_width);
                    try out.appendSlice(allocator, "\n\n");
                }
            }
            continue;
        }
        try out.print(allocator, "{s} --> {s}\n", .{
            formatTimestamp(&sbuf, @min(seg.start_ms, std.math.maxInt(u32) - 1), '.'),
            formatTimestamp(&ebuf, @max(seg.display_end_ms orelse seg.end_ms, seg.start_ms +| 1), '.'),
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
    return renderTsvColumns(allocator, t, false, .{});
}
fn renderTsvColumns(allocator: std.mem.Allocator, t: Transcript, speakers: bool, opts: RenderOptions) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, 24 + t.text.len + t.segments.len * 20);
    try out.appendSlice(allocator, if (speakers or opts.explicit_tsv_units or opts.table_display_bounds) "start_ms\tend_ms\t" else "start\tend\t");
    if (opts.table_display_bounds) try out.appendSlice(allocator, "display_end_ms\tredaction_continuation\t");
    try out.appendSlice(allocator, if (speakers) "speaker\ttext\n" else "text\n");
    for (t.segments) |seg| {
        try out.print(allocator, "{d}\t{d}\t", .{ seg.start_ms, seg.end_ms });
        if (opts.table_display_bounds) try out.print(allocator, "{d}\t{}\t", .{ seg.display_end_ms orelse seg.end_ms, seg.redaction_continuation });
        if (speakers) {
            if (seg.speaker) |id| try out.print(allocator, "SPEAKER_{d:0>2}", .{id});
            try out.append(allocator, '\t');
        }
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
    return renderCsvOptions(allocator, t, .{});
}
fn renderCsvOptions(allocator: std.mem.Allocator, t: Transcript, opts: RenderOptions) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, 48 + t.text.len + t.segments.len * 44);
    try out.appendSlice(allocator, if (opts.table_display_bounds) "start_ms,end_ms,display_end_ms,redaction_continuation,speaker,avg_logprob,text\n" else "start_ms,end_ms,speaker,avg_logprob,text\n");
    for (t.segments) |seg| {
        try out.print(allocator, "{d},{d},", .{ seg.start_ms, seg.end_ms });
        if (opts.table_display_bounds) try out.print(allocator, "{d},{},", .{ seg.display_end_ms orelse seg.end_ms, seg.redaction_continuation });
        if (seg.speaker) |spk| {
            try out.print(allocator, "SPEAKER_{d:0>2}", .{spk});
        }
        if (seg.confidence_available) try out.print(allocator, ",{d:.4},\"", .{seg.avg_logprob}) else try out.appendSlice(allocator, ",,\"");
        var span_start: usize = 0;
        for (seg.text, 0..) |c, i| {
            if (c == '"') {
                if (i > span_start) try out.appendSlice(allocator, seg.text[span_start..i]);
                try out.appendSlice(allocator, "\"\"");
                span_start = i + 1;
            } else if (!opts.lossless_csv and (c == '\n' or c == '\r')) {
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
    return renderLrcOptions(allocator, t, .{});
}
const joiner = "\u{2060}";
fn lyricNeedsEscape(text: []const u8) bool {
    return std.mem.startsWith(u8, text, joiner) or std.mem.startsWith(u8, std.mem.trimStart(u8, text, " \r\n\t"), "[");
}
/// Decode one generated segment after removing its timestamp and any speaker label.
pub fn unescapeLyric(text: []const u8) []const u8 {
    if (std.mem.startsWith(u8, text, joiner) and lyricNeedsEscape(text[joiner.len..])) return text[joiner.len..];
    return text;
}
fn renderLrcOptions(allocator: std.mem.Allocator, t: Transcript, opts: RenderOptions) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, t.text.len + t.segments.len * 16);
    var last_tick: ?u32 = null;
    for (t.segments) |seg| {
        if (std.mem.trim(u8, seg.text, " \t\r\n").len == 0) continue;
        const m = seg.start_ms / 60_000;
        const s = (seg.start_ms % 60_000) / 1000;
        const cs = (seg.start_ms % 1000) / 10;
        const tick = seg.start_ms / 10;
        if (last_tick == tick) {
            out.items[out.items.len - 1] = ' ';
        } else try out.print(allocator, "[{d:0>2}:{d:0>2}.{d:0>2}]", .{ m, s, cs });
        last_tick = tick;
        if (opts.lyric_speakers) if (seg.speaker) |id| {
            try out.print(allocator, "SPEAKER_{d:0>2}: ", .{id});
        };
        if (lyricNeedsEscape(seg.text)) try out.appendSlice(allocator, joiner);
        var lines = std.mem.tokenizeAny(u8, seg.text, "\r\n");
        var first = true;
        while (lines.next()) |line| {
            if (!first) try out.append(allocator, ' ');
            first = false;
            try out.appendSlice(allocator, line);
        }
        try out.append(allocator, '\n');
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
    return renderAssMeasured(allocator, t, null);
}
fn renderAssMeasured(allocator: std.mem.Allocator, t: Transcript, stats: ?*CueStats) ![]u8 {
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
    var i: usize = 0;
    while (i < t.segments.len) {
        const first = t.segments[i];
        const start = @as(u64, first.start_ms) / 10;
        var end = @max(start + 1, @as(u64, first.display_end_ms orelse first.end_ms) / 10);
        // Merge events that share a display tick. Never shift subsequent events forward.
        var j = i + 1;
        while (j < t.segments.len and @as(u64, t.segments[j].start_ms) / 10 < end) : (j += 1) {
            end = @max(end, @as(u64, t.segments[j].end_ms) / 10);
        }
        const sh = start / 360000;
        const sm = start / 6000 % 60;
        const ss = start / 100 % 60;
        const scs = start % 100;
        const eh = end / 360000;
        const em = end / 6000 % 60;
        const es = end / 100 % 60;
        const ecs = end % 100;
        try out.print(allocator, "Dialogue: 0,{d}:{d:0>2}:{d:0>2}.{d:0>2},{d}:{d:0>2}:{d:0>2}.{d:0>2},Default,", .{
            sh, sm, ss, scs, eh, em, es, ecs,
        });
        const mixed = for (t.segments[i + 1 .. j]) |seg| {
            if (seg.text.len > 0 and seg.speaker != first.speaker) break true;
        } else false;
        if (mixed) {
            if (stats) |v| v.speaker_collisions += 1;
        }
        if (mixed) try out.appendSlice(allocator, "MIXED") else if (first.speaker) |spk| {
            try out.print(allocator, "SPEAKER_{d:0>2}", .{spk});
        }
        try out.appendSlice(allocator, ",0,0,0,,");
        for (t.segments[i..j], 0..) |seg, index| {
            if (seg.redaction_continuation and seg.text.len == 0) continue;
            if (index == 0 and mixed) {
                if (seg.speaker) |spk| try out.print(allocator, "SPEAKER_{d:0>2}: ", .{spk}) else try out.appendSlice(allocator, "Unknown: ");
            }
            if (index != 0) {
                try out.appendSlice(allocator, "\\N");
                if (seg.speaker != t.segments[i + index - 1].speaker) {
                    if (seg.speaker) |spk| try out.print(allocator, "SPEAKER_{d:0>2}: ", .{spk}) else try out.appendSlice(allocator, "Unknown: ");
                }
            }
            var pieces: std.ArrayList(Piece) = .empty;
            defer pieces.deinit(allocator);
            const parts = try aligned(allocator, &pieces, seg);
            if (parts.len > 0) {
                for (parts, 0..) |part, wi| {
                    const w = seg.words[part.index];
                    const onset = std.math.clamp((@as(u64, w.start_ms) + 5) / 10, start, end - 1);
                    const dur_cs = std.math.clamp((@as(u64, w.end_ms) + 5) / 10, onset + 1, end) - onset;
                    try out.print(allocator, "{{\\kt{d}}}", .{onset - start});
                    if (wi > 0) try appendAssText(allocator, &out, seg.text[parts[wi - 1].end..part.start]);
                    try out.print(allocator, "{{\\kf{d}}}", .{dur_cs});
                    try appendAssText(allocator, &out, part.text(seg));
                }
            } else {
                try appendAssText(allocator, &out, seg.text);
            }
        }
        i = j;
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
    try std.testing.expect(std.mem.indexOf(u8, md, "[00:01.200]") != null);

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

test "caption lines preserve whitespace and Indic conjuncts" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendWrappedCaption(a, &out, "é  é", 4);
    try std.testing.expectEqualStrings("é  é", out.items);
    for ([_][]const u8{ "क्ष", "ক্ষ" }) |cluster| {
        const unit = try captionUnit(cluster);
        try std.testing.expectEqual(cluster.len, unit.bytes);
    }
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

test "karaoke pauses, short events, CJK, sparse speakers and multiline lyrics" {
    const a = std.testing.allocator;
    var words = [_]@import("../decode/align.zig").WordTiming{ .{ .text = @constCast("你"), .start_ms = 400, .end_ms = 555, .probability = 0.9, .approximate = true }, .{ .text = @constCast("好"), .start_ms = 1400, .end_ms = 1600, .probability = 0.5 } };
    var segs = [_]transcriber.Segment{ .{ .id = 0, .text = @constCast("你好"), .speaker = 34, .start_ms = 0, .end_ms = 1650, .words = &words }, .{ .id = 1, .text = @constCast("a\r\n\nb"), .start_ms = 1650, .end_ms = 1653 } };
    const tr = Transcript{ .text = @constCast("你好 a\nb"), .language = @constCast("zh"), .language_prob = 1, .duration_ms = 1653, .processing_ms = 100, .rtf = 0.06, .segments = &segs };
    const ass = try renderAss(a, tr);
    defer a.free(ass);
    try std.testing.expect(std.mem.indexOf(u8, ass, "你{\\kt140}{\\kf20}好") != null);
    try std.testing.expect(std.mem.indexOf(u8, ass, "0:00:01.65,0:00:01.66") != null);
    const html = try renderHtml(a, tr);
    defer a.free(html);
    try std.testing.expect(std.mem.indexOf(u8, html, "<option value=\"SPEAKER_34\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, html, "<option value=\"SPEAKER_01\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, html, "Estimated timing") != null);
    const lyrics = try renderLrc(a, tr);
    defer a.free(lyrics);
    try std.testing.expect(std.mem.endsWith(u8, lyrics, "a b\n"));
}

test "dense events, multiline captions and unlabelled text survive export" {
    const a = std.testing.allocator;
    var segs: [100]transcriber.Segment = undefined;
    for (&segs, 0..) |*seg, i| seg.* = .{ .id = @intCast(i), .text = @constCast("go"), .start_ms = @intCast(i * 3), .end_ms = @intCast(i * 3 + 3), .confidence_available = false };
    const t = Transcript{ .text = @constCast("go go"), .language = @constCast("fr"), .language_prob = 1, .duration_ms = 300, .processing_ms = 1, .rtf = 0, .segments = &segs };
    const ass = try renderAss(a, t);
    defer a.free(ass);
    try std.testing.expectEqual(100, std.mem.count(u8, ass, "go"));
    try std.testing.expectEqual(30, std.mem.count(u8, ass, "Dialogue:"));
    try std.testing.expect(std.mem.indexOf(u8, ass, ",0:00:00.30,Default") != null);
    try std.testing.expectError(error.InvalidArgument, renderWithOptions(a, t, .ass, .{ .max_line_width = 14 }));
    const lrc = try renderLrc(a, t);
    defer a.free(lrc);
    try std.testing.expectEqual(30, std.mem.count(u8, lrc, "["));
    try std.testing.expectEqual(100, std.mem.count(u8, lrc, "go"));
    segs[0].speaker = 1;
    segs[1].text = @constCast("abc\r\n \n123\n12:56\n# hi");
    segs[2].speaker = 1;
    const md = try renderMarkdown(a, t);
    defer a.free(md);
    try std.testing.expectEqual(2, std.mem.count(u8, md, "### SPEAKER_01"));
    try std.testing.expect(std.mem.indexOf(u8, md, "### Unknown") != null and std.mem.indexOf(u8, md, "\\# hi") != null);
    const csv = try renderCsv(a, t);
    defer a.free(csv);
    try std.testing.expect(std.mem.indexOf(u8, csv, "0,3,SPEAKER_01,,\"go\"") != null);
    const tsv = try render(a, t, .tsv_speakers);
    defer a.free(tsv);
    try std.testing.expect(std.mem.startsWith(u8, tsv, "start_ms\tend_ms\tspeaker\ttext\n0\t3\tSPEAKER_01\tgo"));
    for ([_]OutputFormat{ .srt, .vtt }) |fmt| {
        const result = try renderWithOptions(a, t, fmt, .{ .max_line_width = 5 });
        defer a.free(result);
        try std.testing.expect(std.mem.indexOf(u8, result, "abc\n123\n12:56\n# hi") != null);
    }
    const html = try renderHtml(a, t);
    defer a.free(html);
    for ([_][]const u8{ "lang=\"fr\" data-text=\"go go\"", "await navigator.clipboard.writeText", "fold(e.dataset.text)", "00:00.003", "aria-label=\"Filter by speaker\"" }) |part| try std.testing.expect(std.mem.indexOf(u8, html, part) != null);
}

test "complete text wins over partial alignment and punctuation follows words" {
    const a = std.testing.allocator;
    var words = [_]@import("../decode/align.zig").WordTiming{
        .{ .text = @constCast("Hello"), .start_ms = 0, .end_ms = 150, .probability = 1 },
        .{ .text = @constCast(","), .start_ms = 150, .end_ms = 200, .probability = 1 },
        .{ .text = @constCast("world"), .start_ms = 200, .end_ms = 500, .probability = 1 },
    };
    var segs = [_]transcriber.Segment{.{ .id = 0, .start_ms = 0, .end_ms = 500, .text = @constCast("Hello, world again"), .words = &words, .speaker = 1, .confidence_available = false }};
    const t = Transcript{ .text = segs[0].text, .language = @constCast("en"), .language_prob = 1, .duration_ms = 500, .processing_ms = 1, .rtf = 0, .segments = &segs };
    for ([_]OutputFormat{ .html, .srt, .vtt, .ass }) |fmt| {
        const bytes = try renderWithOptions(a, t, fmt, .{ .max_words_per_cue = if (fmt == .ass) 0 else 1 });
        defer a.free(bytes);
        try std.testing.expect(std.mem.indexOf(u8, bytes, "Hello, world again") != null);
    }
    var stats: CueStats = .{};
    try std.testing.expectError(error.MissingWordTimings, renderWithOptions(a, t, .vtt, .{ .strict_cues = true, .max_words_per_cue = 1, .cue_stats = &stats }));
    try std.testing.expectEqual(1, stats.missing_alignment);
    segs[0].text = @constCast("Hello, world");
    const cues = try renderWithOptions(a, t, .srt, .{ .max_line_width = 6, .max_words_per_cue = 1 });
    defer a.free(cues);
    try std.testing.expectEqual(2, std.mem.count(u8, cues, "[SPEAKER_01]"));
    try std.testing.expect(std.mem.indexOf(u8, cues, "Hello,") != null);
    words[0].text = segs[0].text;
    segs[0].words = words[0..1];
    try std.testing.expectError(error.IndivisibleWordTiming, renderWithOptions(a, t, .srt, .{ .strict_cues = true, .max_words_per_cue = 1, .cue_stats = &stats }));
    try std.testing.expectEqual(1, stats.indivisible_phrases);
    const unwrapped = try renderSrtWithWidth(a, t, 0);
    defer a.free(unwrapped);
    try std.testing.expect(std.mem.indexOf(u8, unwrapped, "Hello, world") != null);
    words[0].text = @constCast("Hello");
    segs[0].words = &words;
    segs[0].text = @constCast("[12:00.00] <b>& -->");
    const srt = try renderSrt(a, t);
    defer a.free(srt);
    try std.testing.expect(std.mem.indexOf(u8, srt, "&lt;b&gt;&amp; --&gt;") != null);
    const lrc = try renderLrc(a, t);
    defer a.free(lrc);
    try std.testing.expect(std.mem.indexOf(u8, lrc, "][") == null);
    const json = try renderVerboseJson(a, t);
    defer a.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"confidence_logprob\":null") != null);
}

test "every public format parses and renders" {
    const a = std.testing.allocator;
    const t = Transcript{ .text = &.{}, .language = @constCast("und"), .language_prob = 0, .duration_ms = 0, .processing_ms = 0, .rtf = 0, .segments = &.{} };
    inline for (std.meta.tags(OutputFormat)) |fmt| {
        try std.testing.expectEqual(fmt, OutputFormat.fromName(@tagName(fmt)).?);
        const bytes = try render(a, t, fmt);
        a.free(bytes);
    }
}

test "cue limits keep internal punctuation, timed phrases and visible words intact" {
    const a = std.testing.allocator;
    const cases = [_]struct { text: []const u8, parts: []const []const u8, cut: usize }{
        .{ .text = "12:30 p.m.", .parts = &.{ "12", ":", "30", "p", ".", "m", "." }, .cut = 3 },
        .{ .text = "1,234.50 kg", .parts = &.{ "1", ",", "234", ".", "50", "kg" }, .cut = 5 },
        .{ .text = "it's nice", .parts = &.{ "it", "'", "s", "nice" }, .cut = 3 },
        .{ .text = "a@a.com here", .parts = &.{ "a", "@", "a", ".", "com", "here" }, .cut = 5 },
        .{ .text = "¿Hola? ¡Bien!", .parts = &.{ "¿", "Hola", "?", "¡", "Bien", "!" }, .cut = 3 },
        .{ .text = "one two three four", .parts = &.{ "one two", "three four" }, .cut = 1 },
    };
    var buf: std.ArrayList(Piece) = .empty;
    defer buf.deinit(a);
    var words: [8]@import("../decode/align.zig").WordTiming = undefined;
    for (cases) |case| {
        for (case.parts, 0..) |word, i| words[i] = .{ .text = @constCast(word), .start_ms = @intCast(i * 100), .end_ms = @intCast((i + 1) * 100), .probability = 1 };
        const seg = transcriber.Segment{ .id = 0, .start_ms = 0, .end_ms = 800, .text = @constCast(case.text), .words = words[0..case.parts.len] };
        const pieces = try alignPieces(a, &buf, seg, true);
        try std.testing.expectEqual(case.cut, cueEnd(seg, pieces, 0, 1));
        try std.testing.expectEqual(pieces.len, cueEnd(seg, pieces, case.cut, 1));
    }
}

/// One player-compatible file. Add offset_ms to recover recording times.
pub const SubtitlePart = struct {
    offset_ms: u32,
    bytes: []u8,
    pub fn free(a: std.mem.Allocator, parts: []SubtitlePart) void {
        for (parts) |p| a.free(p.bytes);
        a.free(parts);
    }
};
/// Partition SRT at cue boundaries. A single cue too long for a file is an error.
pub fn renderSrtParts(a: std.mem.Allocator, t: Transcript, limit_ms: u32, opts: RenderOptions) ![]SubtitlePart {
    if (limit_ms == 0 or limit_ms >= 360000000) return error.InvalidArgument;
    var parts: std.ArrayList(SubtitlePart) = .empty;
    errdefer {
        for (parts.items) |p| a.free(p.bytes);
        parts.deinit(a);
    }
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var offset: u32 = 0;
    var index: usize = 0;
    var pieces: std.ArrayList(Piece) = .empty;
    defer pieces.deinit(a);
    for (t.segments) |seg| {
        if (seg.redaction_continuation and seg.text.len == 0) continue;
        const spans = try cuePieces(a, &pieces, seg, opts);
        var wi: usize = 0;
        while (true) {
            const next = if (spans.len == 0) 0 else cueEnd(seg, spans, wi, opts.max_words_per_cue);
            const start = if (next == 0) seg.start_ms else seg.words[spans[wi].index].start_ms;
            const end = if (next == 0) seg.display_end_ms orelse seg.end_ms else if (next == spans.len) seg.display_end_ms orelse seg.words[spans[next - 1].index].end_ms else seg.words[spans[next - 1].index].end_ms;
            if (end < start or start < offset or end - start > limit_ms) return error.InvalidCueSpan;
            if (end - offset > limit_ms) {
                if (buf.items.len > 0) {
                    try parts.ensureUnusedCapacity(a, 1);
                    parts.appendAssumeCapacity(.{ .offset_ms = offset, .bytes = try buf.toOwnedSlice(a) });
                }
                index = 0;
                offset = start;
            }
            var left: [24]u8 = undefined;
            var right: [24]u8 = undefined;
            index += 1;
            try buf.print(a, "{d}\n{s} --> {s}\n", .{ index, formatTimestamp(&left, start - offset, ','), formatTimestamp(&right, end - offset, ',') });
            try srtCaption(a, &buf, seg.speaker, if (next == 0) seg.text else seg.text[spans[wi].start..spans[next - 1].end], opts.max_line_width);
            try buf.appendSlice(a, "\n\n");
            if (next == spans.len) break;
            wi = next;
        }
    }
    if (buf.items.len > 0) {
        try parts.ensureUnusedCapacity(a, 1);
        parts.appendAssumeCapacity(.{ .offset_ms = offset, .bytes = try buf.toOwnedSlice(a) });
    }
    return parts.toOwnedSlice(a);
}

test "long recordings, grouped bounds and speaker collisions have explicit rendering policies" {
    const a = std.testing.allocator;
    var segs = [_]transcriber.Segment{
        .{ .id = 0, .start_ms = 1, .end_ms = 4, .speaker = 0, .text = @constCast("a\nb") },
        .{ .id = 1, .start_ms = 5, .end_ms = 10, .display_end_ms = 90, .speaker = 1, .text = @constCast("mask") },
        .{ .id = 2, .start_ms = 10, .end_ms = 90, .redaction_continuation = true, .text = @constCast("") },
        .{ .id = 3, .start_ms = 360000000, .end_ms = 360000100, .text = @constCast("finish") },
    };
    const t = Transcript{ .segments = &segs, .text = @constCast("a b mask finish"), .language = @constCast("en"), .language_prob = 1, .duration_ms = 360000100, .processing_ms = 1, .rtf = 0 };
    const opts = RenderOptions{ .table_display_bounds = true, .explicit_tsv_units = true, .markdown_hours = true, .lyric_speakers = true, .lossless_csv = true };
    var stats: CueStats = .{};
    const ass = try renderWithOptions(a, t, .ass, .{ .cue_stats = &stats, .validate_text = true });
    defer a.free(ass);
    try std.testing.expectEqual(1, stats.speaker_collisions);
    try std.testing.expectEqual(2, stats.too_short);
    try std.testing.expect(stats.peak_characters_per_second >= 500);
    var inconsistent = t;
    inconsistent.text = @constCast("a b finish");
    try std.testing.expectError(error.InconsistentTranscript, renderWithOptions(a, inconsistent, .txt, .{ .validate_text = true }));
    inline for (.{ "[00:12]", joiner ++ "literal", " [MASK]" }) |text| try std.testing.expectEqualStrings(text, unescapeLyric(joiner ++ text));
    const csv = try renderWithOptions(a, t, .csv, opts);
    defer a.free(csv);
    try std.testing.expect(std.mem.indexOf(u8, csv, "a\nb") != null);
    const tsv = try renderWithOptions(a, t, .tsv, opts);
    defer a.free(tsv);
    try std.testing.expect(std.mem.startsWith(u8, tsv, "start_ms\tend_ms\tdisplay_end_ms\tredaction_continuation"));
    try std.testing.expect(std.mem.indexOf(u8, tsv, "5\t10\t90\tfalse") != null);
    const md = try renderWithOptions(a, t, .md, opts);
    defer a.free(md);
    try std.testing.expect(std.mem.indexOf(u8, md, "100:00:00.000") != null);
    try std.testing.expectEqual(3, std.mem.count(u8, md, "- **`["));
    const lyrics = try renderWithOptions(a, t, .lrc, opts);
    defer a.free(lyrics);
    try std.testing.expect(std.mem.indexOf(u8, lyrics, "SPEAKER_00: a b SPEAKER_01: mask\n") != null);
    const parts = try renderSrtParts(a, t, 100, opts);
    defer SubtitlePart.free(a, parts);
    try std.testing.expectEqual(2, parts.len);
    try std.testing.expectEqual(360000000, parts[1].offset_ms);
    try std.testing.expect(std.mem.indexOf(u8, parts[1].bytes, "00:00:00,000 --> 00:00:00,100") != null);
    try std.testing.expectError(error.InvalidCueSpan, renderSrtParts(a, t, 99, opts));
}
