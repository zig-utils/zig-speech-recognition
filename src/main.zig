//! `asr` CLI powered by `zig-cli`, `zig-http`, `zig-mime`, `zig-audio`, and `zig-regex`:
//! - `asr transcribe <audio> -m <model> [...]`
//! - `asr translate  <audio> -m <model> [...]`
//! - `asr detect     <audio> -m <model>`
//! - `asr stream     -m <model> [--rate 16000 --step-ms 1000]`  (reads raw s16le PCM from stdin)
//! - `asr serve      -m <model> [--host 127.0.0.1 --port 8080]` (OpenAI HTTP/SSE server)
//! - `asr train      -m <model> --manifest <tsv> -o <lora.safetensors>`
//! - `asr eval       --ref <text_or_file> --hyp <text_or_file>` (or `--manifest` + `-m <model>`)
//! - `asr models     [list | get <preset> -o <dir> | info <file> | quantize <in> <out> --type q8_0]`
//! - `asr version`
const std = @import("std");
const cli = @import("cli");
const speech = @import("speech");
const server_mod = @import("server.zig");

const AppContext = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    environ_map: *const std.process.Environ.Map,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,
    clip_buffer: [4096]u8 = undefined,
    clip_len: usize = 0,
    reported_failure: bool = false,
    failed_row: ?struct { manifest: []const u8, line: usize } = null,
    fn rememberClip(self: *AppContext, path: []const u8) void {
        self.clip_len = if (path.len <= self.clip_buffer.len) path.len else 0;
        @memcpy(self.clip_buffer[0..self.clip_len], path[0..self.clip_len]);
    }
};

fn getApp(ctx: *cli.BaseCommand.ParseContext) *AppContext {
    return @ptrCast(@alignCast(ctx.user_data.?));
}

fn parseRedactList(a: std.mem.Allocator, ctx: *cli.BaseCommand.ParseContext) ![]speech.decode.redact.RedactCategory {
    const lists = ctx.getOptionValues("redact");
    if (lists.len == 0 and (ctx.hasOption("group-redactions") or ctx.hasOption("redact-spoken-digits") or ctx.hasOption("redact-card-codes"))) {
        ctx.setDiagnostic("Choose categories with --redact when enabling additional redaction settings");
        return error.InvalidArgument;
    }
    for (lists) |list| if (std.mem.trim(u8, list, " ,;\r\n\t").len == 0) return error.InvalidRedactionCategory;
    const s = try std.mem.join(a, ",", lists);
    defer a.free(s);
    const cats = speech.decode.redact.RedactCategory.parseList(a, s) catch |err| {
        var buf: [160]u8 = undefined;
        ctx.setDiagnostic(speech.decode.redact.RedactCategory.diagnostic(s, &buf, err));
        return err;
    };
    errdefer a.free(cats);
    speech.decode.redact.validateModifiers(cats, ctx.hasOption("redact-spoken-digits"), ctx.hasOption("redact-card-codes")) catch |err| {
        ctx.setDiagnostic(if (ctx.hasOption("redact-card-codes") and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, cats, .card) == null) "--redact-card-codes requires --redact card" else "--redact-spoken-digits requires phone, ssn, ip, card or dob");
        return err;
    };
    if (ctx.hasOption("redact-partial-card") and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, cats, .card) == null) {
        ctx.setDiagnostic("--redact-partial-card requires --redact card");
        return error.InvalidArgument;
    }
    if (ctx.hasOption("redact-partial-ssn") and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, cats, .ssn) == null) {
        ctx.setDiagnostic("--redact-partial-ssn requires --redact ssn");
        return error.InvalidArgument;
    }
    if (ctx.hasOption("redact-birth-cues-only") and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, cats, .dob) == null) {
        ctx.setDiagnostic("--redact-birth-cues-only requires --redact dob");
        return error.InvalidArgument;
    }
    if (ctx.hasOption("redact-preserve-quantities") and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, cats, .phone) == null and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, cats, .ip) == null) {
        ctx.setDiagnostic("--redact-preserve-quantities requires --redact phone or ip");
        return error.InvalidArgument;
    }
    if (ctx.hasOption("redact-internal-mailboxes") and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, cats, .email) == null) {
        ctx.setDiagnostic("--redact-internal-mailboxes requires --redact email");
        return error.InvalidArgument;
    }
    return cats;
}

fn parseHotwordList(a: std.mem.Allocator, values: []const []const u8) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(a);
    for (values) |v| {
        var it = std.mem.splitAny(u8, v, ",;\n");
        while (it.next()) |tok| {
            const tr = std.mem.trim(u8, tok, " \t\r");
            if (tr.len == 0) return error.EmptyHotword;
            try out.append(a, tr);
        }
    }
    return out.toOwnedSlice(a);
}

fn inputLanguage(ctx: *cli.BaseCommand.ParseContext) ?[]const u8 {
    return std.mem.trim(u8, ctx.getOption("language") orelse return null, " \r\n\t");
}

fn audioInput(app: *const AppContext, path: []const u8) speech.audio.ingest.Source {
    const env = app.environ_map;
    const temp_dir = env.get("TMPDIR") orelse if (@import("builtin").os.tag == .windows) env.get("TEMP") orelse env.get("TMP") else null;
    if (std.mem.eql(u8, path, "-")) return .{ .pipe = .{ .file = std.Io.File.stdin(), .io = app.io, .temp_dir = temp_dir } };
    return .{ .file = .{ .io = app.io, .path = path, .temp_dir = temp_dir } };
}

fn audioDiagnostic(ctx: *cli.BaseCommand.ParseContext, err: anyerror) anyerror {
    switch (err) {
        error.UnsupportedWaveEncoding => ctx.setDiagnostic("Unsupported WAV encoding. Use PCM, IEEE float, A-law or mu-law."),
        error.UnsupportedCodecOrLayout => ctx.setDiagnostic("Unsupported audio codec, channel layout or MP4 header. Use stereo AAC-LC or PCM WAV. For Matroska FLAC, remux to native .flac."),
        error.StreamFormatChanged => ctx.setDiagnostic("The audio layout changes between links. Decode each link separately."),
        error.SeekRequired => ctx.setDiagnostic("The container requires a backward seek outside the buffered MP4 media."),
        error.TemporaryFileUnavailable => ctx.setDiagnostic("Cannot open private temporary storage for MP4 media preceding the index."),
        error.NoSpaceLeft, error.DiskQuota => ctx.setDiagnostic("Insufficient disk space for temporary MP4 media."),
        error.IndexTooLarge => ctx.setDiagnostic("An MP4 movie or fragment index exceeds 16 MiB."),
        error.PacketTooLarge => ctx.setDiagnostic("An encoded packet exceeds the container's per-packet limit."),
        else => {},
    }
    return err;
}

fn loadModelWithOptionalLora(
    app: *const AppContext,
    model_spec: []const u8,
    lora_path: ?[]const u8,
) !speech.WhisperModel {
    const a = app.allocator;
    var model = try speech.model.hub.loadModelSpec(a, app.io, model_spec, app.environ_map, app.stderr);
    errdefer model.deinit(a);
    if (lora_path) |lp| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(app.io, lp, a, .limited(256 * 1024 * 1024));
        defer a.free(bytes);
        const count = try speech.model.safetensors.loadLoraAdapter(a, &model, bytes);
        try app.stderr.print("Attached {d} adapter(s) from {s}\n", .{ count, lp });
    }
    return model;
}

/// Shared by transcribe, translate and stream so every entry point documents
/// and parses Philippine aliases identically.
fn languageOption() cli.Option {
    return cli.Option.init("language", "language", "Language code, name or BCP-47 tag (en, tl, fil-PH, ceb, en-PH), a candidate list such as tl,en, or omit for auto", .string).withShort('l').withRepeatable(true);
}

/// English-only decoders accept `auto` and any spelling of English, such as `en-PH`.
fn englishOnlyLanguage(lang: []const u8) bool {
    return std.ascii.eqlIgnoreCase(lang, "auto") or std.mem.eql(u8, speech.model.tokenizer.languageCode(lang) orelse "", "en");
}

fn inputPrompt(ctx: *cli.BaseCommand.ParseContext) ?[]const u8 {
    const p = std.mem.trim(u8, ctx.getOption("prompt") orelse return null, " \t\r\n");
    return if (p.len == 0) null else p;
}

fn recognitionOptions(ctx: *cli.BaseCommand.ParseContext) !speech.TranscribeOptions {
    if (ctx.hasOption("no-vad")) for ([_][]const u8{ "vad-min-silence-ms", "vad-speech-pad-ms", "vad-threshold", "silero-vad" }) |key| {
        if (ctx.hasOption(key)) {
            ctx.setDiagnostic("VAD settings require voice activity detection");
            return error.ConflictingOptions;
        }
    };
    if (ctx.hasOption("hotword-boost") and !ctx.hasOption("hotword")) {
        ctx.setDiagnostic("--hotword-boost requires --hotword");
        return error.InvalidArgument;
    }
    const threads = try unsigned(ctx, "threads", 4, 1, speech.tensor.thread_pool.MaxWorkers);
    const beam_size = try unsigned(ctx, "beam-size", 1, 1, 8);
    const best_of = try unsigned(ctx, "best-of", 1, 1, 32);
    const patience = try boundedFloat(ctx, "patience", 1, 1, if (beam_size == 1) 1 else 10);
    const temperature = try boundedFloat(ctx, "temperature", 0, 0, 2);
    const repetition_penalty = try boundedFloat(ctx, "repetition-penalty", 1, 1, 10);
    const hotword_boost = try boundedFloat(ctx, "hotword-boost", 2.5, 0, 100);
    var vad_opts = speech.audio.vad.VadOptions{};
    vad_opts.min_rms = try boundedFloat(ctx, "vad-threshold", vad_opts.min_rms, 0, 1);
    vad_opts.min_silence_ms = @intCast(try unsigned(ctx, "vad-min-silence-ms", vad_opts.min_silence_ms, 0, 60000));
    vad_opts.speech_pad_ms = @intCast(try unsigned(ctx, "vad-speech-pad-ms", vad_opts.speech_pad_ms, 0, 60000));
    const no_speech_th = try boundedFloat(ctx, "no-speech-threshold", 0.6, 0, 1);
    const comp_th = try boundedFloat(ctx, "compression-ratio-threshold", 2.4, std.math.floatMin(f32), std.math.floatMax(f32));
    const lp_th = try boundedFloat(ctx, "logprob-threshold", -1, -std.math.floatMax(f32), 0);
    try speech.decode.decoder.validateSchedule(beam_size, best_of, patience, temperature, true);
    return .{
        .language = inputLanguage(ctx),
        .prompt = inputPrompt(ctx),
        .hotword_boost = hotword_boost,
        .beam_size = beam_size,
        .recovery_beam = if (ctx.hasOption("beam-size")) 1 else 3,
        .best_of = best_of,
        .seed = std.fmt.parseInt(u64, ctx.getOption("seed") orelse "0", 10) catch {
            ctx.setDiagnostic("--seed must be an unsigned integer from 0 through 18446744073709551615");
            return error.InvalidArgument;
        },
        .patience = patience,
        .repetition_penalty = repetition_penalty,
        .temperature = temperature,
        .compression_ratio_threshold = comp_th,
        .logprob_threshold = lp_th,
        .no_speech_threshold = no_speech_th,
        .without_timestamps = ctx.hasOption("without-timestamps"),
        .use_vad = !ctx.hasOption("no-vad"),
        .vad = vad_opts,
        .preserve_faint = !ctx.hasOption("vad-threshold"),
        .dynamic_audio_ctx = !ctx.hasOption("no-dynamic-ctx"),
        .condition_on_previous_text = !ctx.hasOption("no-condition-on-prev"),
        .n_threads = @min(threads, speech.tensor.thread_pool.MaxWorkers),
    };
}

fn preprocessOptions(ctx: *cli.BaseCommand.ParseContext) !speech.audio.ingest.PreprocessOptions {
    const track: ?u64 = if (ctx.hasOption("track-id")) try unsigned(ctx, "track-id", 0, 1, std.math.maxInt(u32)) else null;
    return .{ .strict_wave = ctx.hasOption("strict-wave"), .track_id = track, .remove_dc = true, .highpass_80hz = ctx.hasOption("highpass"), .normalize_rms = ctx.hasOption("normalize") };
}

fn writeAtomic(io: std.Io, dest: []const u8, bytes: []const u8) !void {
    var tmp = try std.Io.Dir.cwd().createFileAtomic(io, dest, .{ .replace = true });
    defer tmp.deinit(io);
    try tmp.file.writeStreamingAll(io, bytes);
    try tmp.file.sync(io);
    try tmp.replace(io);
}

const FileId = speech.files.FileId;
const fileId = speech.files.fileId;

fn reservePath(app: *const AppContext, dest: []const u8, path: []const u8) !void {
    const x = try destinationKey(app, dest);
    defer app.allocator.free(x);
    const y = try destinationKey(app, path);
    defer app.allocator.free(y);
    if (std.mem.eql(u8, x, y)) return error.OutputAliasesInput;
}
fn hasSidecars(io: std.Io, path: []const u8) !bool {
    if (std.ascii.endsWithIgnoreCase(path, ".safetensors")) return true;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    defer f.close(io);
    const st = try f.stat(io);
    if (st.kind != .file) return false;
    var buf: [9]u8 = undefined;
    return try f.readPositionalAll(io, &buf, 0) == 9 and buf[8] == '{' and std.mem.readInt(u64, buf[0..8], .little) <= st.size - 8;
}

fn checkDestination(app: *const AppContext, dest: []const u8, inputs: []const []const u8) !void {
    const id = try fileId(app.io, dest) orelse return;
    for (inputs) |path| if (path.len != 0 and std.meta.eql(try fileId(app.io, path) orelse continue, id)) return error.OutputAliasesInput;
}

fn resolvedSpec(a: std.mem.Allocator, io: std.Io, spec: []const u8) ![]u8 {
    const st = std.Io.Dir.cwd().statFile(io, spec, .{}) catch |err| switch (err) {
        error.FileNotFound => return a.dupe(u8, spec),
        else => return err,
    };
    if (st.kind == .directory) return std.fs.path.join(a, &.{ spec, "model.safetensors" });
    return a.dupe(u8, spec);
}
fn isPreset(io: std.Io, spec: []const u8) !bool {
    if (speech.model.hub.findPreset(spec) == null) return false;
    std.Io.Dir.cwd().access(io, spec, .{}) catch |err| switch (err) {
        error.FileNotFound => return true,
        else => return err,
    };
    return false;
}
fn protectModel(app: *const AppContext, dest: []const u8, spec: []const u8) !void {
    const a = app.allocator;
    try checkDestination(app, dest, &.{spec});
    if (try isPreset(app.io, spec)) {
        const preset = speech.model.hub.findPreset(spec).?;
        const dir = try speech.model.hub.defaultCacheDir(a, app.environ_map);
        defer a.free(dir);
        const resolved = try std.fs.path.join(a, &.{ dir, preset.filename });
        defer a.free(resolved);
        try reservePath(app, dest, resolved);
        try checkDestination(app, dest, &.{resolved});
    }
    if (try hasSidecars(app.io, spec)) {
        for ([_][]const u8{ "config.json", "tokenizer.json", "vocab.json" }) |side| {
            const path = try std.fs.path.join(a, &.{ std.fs.path.dirname(spec) orelse ".", side });
            defer a.free(path);
            try checkDestination(app, dest, &.{path});
        }
    }
}
fn destinationKey(app: *const AppContext, path: []const u8) ![]u8 {
    const a = app.allocator;
    const parent = std.fs.path.dirname(path) orelse ".";
    // Canonicalize the longest existing prefix, including symlinked parents.
    var dir = parent;
    while (true) {
        const resolved = std.Io.Dir.cwd().realPathFileAlloc(app.io, dir, a) catch |err| switch (err) {
            error.FileNotFound => {
                if (std.mem.eql(u8, dir, ".")) return err;
                dir = std.fs.path.dirname(dir) orelse ".";
                continue;
            },
            else => return err,
        };
        defer a.free(resolved);
        const suffix = if (std.mem.eql(u8, dir, ".")) path else std.mem.trimStart(u8, path[dir.len..], std.fs.path.sep_str);
        const full = try std.fs.path.resolve(a, &.{ resolved, suffix });
        defer a.free(full);
        return speech.casefold.normalize(a, full, false);
    }
}
fn preflight(ctx: *cli.BaseCommand.ParseContext, fmt: speech.OutputFormat) !void {
    const app = getApp(ctx);
    const dir = ctx.getOption("output-dir");
    const file = ctx.getOption("output");
    if (file) |path| {
        if (std.mem.eql(u8, path, "-")) {
            ctx.setDiagnostic("Omit --output to write to stdout. Use ./- for a file named -.");
            return error.InvalidArgument;
        }
        try validateFileOutput(ctx, app, path, "output");
    }
    const n = ctx.getArgumentCount();
    if ((file != null and dir != null) or (ctx.hasOption("live") and (file != null or dir != null))) {
        ctx.setDiagnostic("Choose only one of --live, --output or --output-dir");
        return error.ConflictingOutputs;
    }
    const envelope = ctx.hasOption("jsonl-envelope");
    const combined = ctx.hasOption("combined");
    if ((envelope and fmt != .jsonl) or (combined and fmt != .txt) or ((envelope or combined) and (dir != null or ctx.hasOption("live")))) {
        ctx.setDiagnostic("Use --combined with txt or --jsonl-envelope with jsonl, on stdout or with --output");
        return error.ConflictingOutputs;
    }
    if (n > 1 and dir == null and fmt != .txt and !envelope) {
        ctx.setDiagnostic("Use --output-dir for multiple structured transcripts");
        return error.ConflictingOutputs;
    }
    if (ctx.hasOption("live") and fmt != .txt and fmt != .jsonl and fmt != .json and fmt != .verbose_json) {
        ctx.setDiagnostic("Use --live with txt for text, json or verbose_json for segment objects and a final done event, or jsonl for segments alone.");
        return error.UnsupportedLiveFormat;
    }
    if (file == null and dir == null) return;
    var arena = std.heap.ArenaAllocator.init(app.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var protected: std.AutoHashMapUnmanaged(FileId, void) = .empty;
    var reserved: std.ArrayList([]const u8) = .empty;
    var paths: std.ArrayList([]const u8) = .empty;
    defer for (reserved.items) |key| app.allocator.free(key);
    for (0..n) |i| try paths.append(a, ctx.getArgument(i).?);
    for ([_][]const u8{ "model", "lora", "draft-model", "silero-vad" }) |key| {
        const arg = ctx.getOption(key) orelse continue;
        if (std.mem.eql(u8, key, "lora") or std.mem.eql(u8, key, "silero-vad")) {
            try paths.append(a, arg);
            continue;
        }
        const path = try resolvedSpec(a, app.io, arg);
        try paths.append(a, path);
        if (try isPreset(app.io, path)) {
            const preset = speech.model.hub.findPreset(path).?;
            try paths.append(a, try std.fs.path.join(a, &.{ try speech.model.hub.defaultCacheDir(a, app.environ_map), preset.filename }));
            try reserved.append(a, try destinationKey(app, paths.items[paths.items.len - 1]));
        }
        if (try hasSidecars(app.io, path)) {
            for ([_][]const u8{ "vocab.json", "tokenizer.json", "config.json" }) |side| try paths.append(a, try std.fs.path.join(a, &.{ std.fs.path.dirname(path) orelse ".", side }));
        }
    }
    for (paths.items, 0..) |path, index| {
        if (if (index < n and std.mem.eql(u8, path, "-")) try speech.files.redirected(app.io) else try fileId(app.io, path)) |id| try protected.put(a, id, {});
    }
    const parent_key = if (dir != null and reserved.items.len > 0) try destinationKey(app, try std.fs.path.join(a, &.{ dir.?, "." })) else null;
    defer if (parent_key) |key| app.allocator.free(key);
    for (0..n) |i| {
        const dest = file orelse try std.fs.path.join(a, &.{ dir.?, try std.fmt.allocPrint(a, "{s}.{s}", .{ std.fs.path.stem(std.fs.path.basename(ctx.getArgument(i).?)), fmt.fileExtension() }) });
        if (reserved.items.len > 0) {
            const key = if (parent_key) |parent| try std.fs.path.join(a, &.{ parent, try speech.casefold.normalize(a, std.fs.path.basename(dest), false) }) else try destinationKey(app, dest);
            defer if (parent_key == null) app.allocator.free(key);
            for (reserved.items) |path| if (std.mem.eql(u8, path, key)) return error.OutputAliasesInput;
        }
        if (try fileId(app.io, dest)) |id| if (protected.contains(id)) {
            ctx.setDiagnostic("Output refers to an input file. Select a different destination.");
            return error.OutputAliasesInput;
        };
    }
}

fn structured(ctx: *cli.BaseCommand.ParseContext) bool {
    return ctx.wantsJson() or ctx.hasOption("jsonl-envelope");
}
fn event(writer: *std.Io.Writer, value: anytype) !void {
    try std.json.Stringify.value(value, .{}, writer);
    try writer.writeByte('\n');
}
fn jobStats(ctx: *cli.BaseCommand.ParseContext, active: usize, requested: usize, threads: usize) !void {
    if (!ctx.hasOption("stats")) return;
    const writer = getApp(ctx).stderr;
    const n = ctx.getArgumentCount();
    const reason: []const u8 = if (requested == active) "requested" else if (n <= 1) "single_input" else if (ctx.getOption("output-dir") == null) "serial_output" else if (active == 16) "job_limit" else if (active == n) "input_count" else "worker_budget";
    if (structured(ctx)) return event(writer, .{ .type = "jobs", .jobs = active, .requested = requested, .useful = @min(requested, n), .job_cap = @as(usize, 16), .threads_per_job = threads, .inputs = n, .limit = reason });
    try writer.print("[asr] jobs={d} requested={d} threads_per_job={d} limit={s}\n", .{ active, requested, threads, reason });
}

fn batchFailure(ctx: *cli.BaseCommand.ParseContext, index: usize, count: usize, path: []const u8, err: anyerror) void {
    const envelope = ctx.hasOption("jsonl-envelope");
    if (!envelope and !ctx.hasOption("combined")) return;
    const app = getApp(ctx);
    if (envelope) {
        const file = ctx.hasOption("output");
        const writer = if (file) app.stderr else app.stdout;
        event(writer, .{ .type = "error", .index = index, .input = path, .kind = @errorName(err) }) catch return;
        for (index + 1..count) |skipped| event(writer, .{ .type = "skipped", .index = skipped, .input = ctx.getArgument(skipped) orelse "" }) catch return;
        event(writer, .{ .type = "summary", .completed = if (file) 0 else index, .processed = index, .failed = @as(usize, 1), .skipped = count - index - 1, .first_skipped_index = if (index + 1 < count) index + 1 else @as(?usize, null), .rolled_back = file }) catch return;
        writer.flush() catch return;
        app.reported_failure = true;
    }
    diagnostic(ctx, "Input {d} of {d} ({s}) failed with {s}", .{ index + 1, count, path, @errorName(err) });
}
fn appendBatch(ctx: *cli.BaseCommand.ParseContext, buf: *std.ArrayList(u8), i: usize, n: usize, path: []const u8, bytes: []const u8) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    if (ctx.hasOption("jsonl-envelope")) {
        var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
        var count: usize = 0;
        while (true) {
            try buf.print(a, "{{\"index\":{d},\"input\":", .{i});
            try speech.formats.appendJsonStr(a, buf, path);
            const line = lines.next() orelse {
                try buf.print(a, ",\"type\":\"done\",\"segment_count\":{d}}}\n", .{count});
                break;
            };
            try buf.print(a, ",\"type\":\"segment\",\"segment\":{s}}}\n", .{line});
            count += 1;
        }
    } else {
        if (n > 1) try buf.print(a, "=== {s} ===\n", .{path});
        try buf.appendSlice(a, bytes);
    }
    if (ctx.getOption("output")) |file| {
        if (i + 1 < n) return;
        if (std.fs.path.dirname(file)) |dir| if (dir.len != 0) try std.Io.Dir.cwd().createDirPath(app.io, dir);
        try writeAtomic(app.io, file, buf.items);
    } else {
        try app.stdout.writeAll(buf.items);
        buf.clearRetainingCapacity();
    }
}

fn sameScalar(key: []const u8, l: []const u8, r: []const u8) bool {
    if (std.mem.eql(u8, l, r)) return true;
    if (std.mem.eql(u8, key, "language")) {
        if (std.ascii.eqlIgnoreCase(l, r)) return true;
        if (std.mem.indexOfAny(u8, l, "-_") != null or std.mem.indexOfAny(u8, r, "-_") != null) return false;
        const left = speech.model.tokenizer.resolveLanguage(l) orelse return false;
        const right = speech.model.tokenizer.resolveLanguage(r) orelse return false;
        return std.mem.eql(u8, left.name, right.name);
    }
    if (std.mem.eql(u8, key, "type")) return std.ascii.eqlIgnoreCase(l, r);
    for ([_][]const u8{ "threads", "jobs", "rate", "step-ms", "silence-commit-ms", "agreement-n", "port", "beam-size", "best-of", "iters", "top-k", "track-id", "seed", "speakers", "vad-min-silence-ms", "vad-speech-pad-ms", "epochs", "rank", "shuffle-seed", "http-threads", "max-line-width", "max-words-per-cue", "cache-mb", "mel-cache-mb", "min-active-frames" }) |name| if (std.mem.eql(u8, name, key)) return (std.fmt.parseInt(u64, l, 10) catch return false) == (std.fmt.parseInt(u64, r, 10) catch return false);
    for ([_][]const u8{ "silence-rms-threshold", "vad-threshold", "temperature", "no-speech-threshold", "logprob-threshold", "compression-ratio-threshold", "patience", "repetition-penalty", "hotword-boost", "lr", "alpha" }) |name| if (std.mem.eql(u8, name, key)) return (speech.decimal(l) catch return false) == (speech.decimal(r) catch return false);
    return false;
}
fn checkScalars(ctx: *cli.BaseCommand.ParseContext) !void {
    var it = ctx.option_values.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        if (std.mem.eql(u8, name, "hotword") or std.mem.eql(u8, name, "redact") or std.mem.eql(u8, name, "sound-tag") or std.mem.eql(u8, name, "format")) continue;
        const values = e.value_ptr.items;
        for (values) |v| if (!sameScalar(name, v, values[0])) {
            diagnostic(ctx, "Conflicting values for --{s}", .{name});
            return error.ConflictingOptions;
        };
    }
}
fn boundedFloat(ctx: *cli.BaseCommand.ParseContext, comptime key: []const u8, default: f32, min: f64, max: f64) !f32 {
    const raw = ctx.getOption(key) orelse return default;
    const wide = speech.decimal(raw) catch std.math.nan(f64);
    const value: f32 = @floatCast(wide);
    if (!std.math.isFinite(value) or wide < min or wide > max or (wide != 0 and value == 0)) {
        diagnostic(ctx, "--{s} must fit a float32 in {d}..{d}, received {s}", .{ key, min, max, raw });
        return error.InvalidArgument;
    }
    return value;
}

fn unsigned(ctx: *cli.BaseCommand.ParseContext, comptime key: []const u8, default: usize, min: usize, max: usize) !usize {
    const raw = ctx.getOption(key) orelse return default;
    const v = std.fmt.parseInt(usize, raw, 10) catch {
        ctx.setDiagnostic("Invalid integer for --" ++ key);
        return error.InvalidArgument;
    };
    if (v < min or v > max) {
        diagnostic(ctx, "--{s} must be in {d}..{d}, received {s}", .{ key, min, max, raw });
        return error.InvalidArgument;
    }
    return v;
}

fn hasStdin(ctx: *cli.BaseCommand.ParseContext) bool {
    for (0..ctx.getArgumentCount()) |i| if (std.mem.eql(u8, ctx.getArgument(i).?, "-")) return true;
    return false;
}

fn finishLive(writer: *std.Io.Writer, fmt: speech.OutputFormat, path: []const u8, tr: speech.Transcript) !void {
    if (fmt != .json and fmt != .verbose_json) return;
    try std.json.Stringify.value(.{ .type = "done", .input = path, .segment_count = tr.segment_count, .duration_ms = tr.duration_ms }, .{}, writer);
    try writer.writeByte('\n');
    try writer.flush();
}

fn liveCallback(writer: *std.Io.Writer, enabled: bool, format: speech.OutputFormat) ?speech.decode.Transcriber.SegmentCallback {
    if (enabled and format != .txt) return .{ .ctx = writer, .write = struct {
        fn emit(raw: *anyopaque, seg: *const speech.Segment) !void {
            const w: *std.Io.Writer = @ptrCast(@alignCast(raw));
            var copy = seg.*;
            const a = std.heap.smp_allocator;
            const bytes = try speech.formats.renderJsonl(a, .{ .text = &.{}, .language = &.{}, .language_prob = 0, .duration_ms = 0, .processing_ms = 0, .rtf = 0, .segments = (&copy)[0..1] });
            defer a.free(bytes);
            try w.writeAll(bytes);
            try w.flush();
        }
    }.emit };
    if (!enabled) return null;
    return .{ .ctx = writer, .write = struct {
        fn onSeg(raw: *anyopaque, seg: *const speech.Segment) !void {
            const w: *std.Io.Writer = @ptrCast(@alignCast(raw));
            if (seg.speaker) |id| try w.print("[SPEAKER_{d:0>2}] ", .{id});
            try w.print("[{d:.2}s -> {d:.2}s] {s}\n", .{
                @as(f64, @floatFromInt(seg.start_ms)) / 1000.0,
                @as(f64, @floatFromInt(seg.end_ms)) / 1000.0,
                seg.text,
            });
            try w.flush();
        }
    }.onSeg };
}

fn runTranscribeOrTranslate(ctx: *cli.BaseCommand.ParseContext, task: speech.decode.decoder.Task) !void {
    try checkScalars(ctx);
    const app = getApp(ctx);
    const a = app.allocator;

    const arg_count = ctx.getArgumentCount();
    if (arg_count == 0) {
        ctx.setDiagnostic("missing required <audio> file path");
        return error.MissingArgument;
    }

    const model_spec = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path or preset alias>");
        return error.MissingOption;
    };

    const model_path = try resolvedSpec(a, app.io, model_spec);
    defer a.free(model_path);
    const fmt_str = ctx.getOption("format") orelse if (ctx.wantsJson()) "verbose_json" else "txt";
    var out_fmt = speech.OutputFormat.fromName(fmt_str) orelse {
        ctx.setDiagnostic("unsupported --format (use txt, json, verbose_json, jsonl, md, html, srt, vtt, tsv, tsv_speakers, csv, lrc, or ass)");
        return error.InvalidFormat;
    };

    for (ctx.getOptionValues("format")) |item| {
        if ((speech.OutputFormat.fromName(item) orelse return error.InvalidFormat) != out_fmt) {
            ctx.setDiagnostic("Choose a single --format");
            return error.ConflictingOutputs;
        }
    }
    if (ctx.wantsJson() and out_fmt != .json and out_fmt != .verbose_json and out_fmt != .jsonl) {
        ctx.setDiagnostic("--json conflicts with the requested --format");
        return error.ConflictingOutputs;
    }
    const jobs = try unsigned(ctx, "jobs", 1, 1, std.math.maxInt(usize));
    if (arg_count > 1 and ctx.getOption("output") != null and !ctx.hasOption("combined") and !ctx.hasOption("jsonl-envelope")) {
        ctx.setDiagnostic("Multiple inputs require distinct destinations. Use --output-dir.");
        return error.ConflictingOutputs;
    }
    if (arg_count > 1) {
        var stems = std.StringHashMap(void).init(a);
        defer {
            var keys = stems.keyIterator();
            while (keys.next()) |key| a.free(key.*);
            stems.deinit();
        }
        var stdin_seen = false;
        for (0..arg_count) |i| {
            const path = ctx.getArgument(i) orelse return error.MissingArgument;
            if (std.mem.eql(u8, path, "-")) {
                if (jobs > 1 or stdin_seen) {
                    ctx.setDiagnostic("Use stdin once in a serial batch");
                    return error.InvalidStdinBatch;
                }
                stdin_seen = true;
            }
            if (ctx.getOption("output-dir") != null) {
                const key = try speech.casefold.normalize(a, std.fs.path.stem(std.fs.path.basename(path)), false);
                errdefer a.free(key);
                if (stems.contains(key)) {
                    ctx.setDiagnostic("Inputs with the same filename stem would overwrite one output");
                    return error.ConflictingOutputs;
                }
                try stems.put(key, {});
            }
        }
    }

    const width = try unsigned(ctx, "max-line-width", 42, 0, 4096);
    const max_line_width = if (width == 0 and out_fmt != .srt and out_fmt != .vtt and out_fmt != .html) @as(usize, 42) else width;
    const max_words_per_cue = try unsigned(ctx, "max-words-per-cue", 0, 0, 4096);

    if (out_fmt == .ass and (max_line_width != 42 or max_words_per_cue != 0)) {
        ctx.setDiagnostic("ASS uses karaoke timing. Use SRT, VTT or HTML for custom width or cue size.");
        return error.InvalidArgument;
    }
    if (out_fmt != .srt and out_fmt != .vtt and out_fmt != .html and (max_line_width != 42 or max_words_per_cue != 0)) {
        ctx.setDiagnostic("Custom width and cue limits require SRT, VTT or HTML.");
        return error.InvalidArgument;
    }
    const explicit_words = ctx.hasOption("word-timestamps");
    _ = try unsigned(ctx, "speakers", 0, 0, 1024);
    const explicit_speakers = ctx.hasOption("diarize") or ctx.hasOption("speakers");
    if (out_fmt == .json and (explicit_words or explicit_speakers)) out_fmt = .verbose_json;
    try preflight(ctx, out_fmt);
    if (ctx.hasOption("stats") and !structured(ctx)) {
        if (ctx.hasOption("prompt") and inputPrompt(ctx) == null) try app.stderr.writeAll("[asr] ignored blank prompt\n");
        if (ctx.hasOption("speakers") and (try unsigned(ctx, "speakers", 0, 0, 1024)) == 0) try app.stderr.writeAll("[asr] diarization enabled with automatic speaker count\n");
        if (inputLanguage(ctx)) |hint| if (std.mem.indexOfAny(u8, hint, "-_") != null) if (speech.model.tokenizer.resolveLanguage(hint)) |resolved| {
            try app.stderr.print("[asr] requested_language={s} effective_language={s} region_ignored=true\n", .{ hint, resolved.tag });
        };
    }
    if (ctx.hasOption("group-redactions") and out_fmt.discardsAnnotations(true, false)) try app.stderr.writeAll("Grouped markers are shown in segment text. This format omits individual timed masks. Use verbose_json for both.\n");
    // Auto-detect Moonshine `.safetensors` checkpoints and dispatch directly to the variable-length
    // Moonshine waveform engine (no 30s padding overhead!).
    if (std.ascii.endsWithIgnoreCase(model_path, ".safetensors")) {
        if (try maybeRunMoonshineTranscribe(app, ctx, model_path, out_fmt, arg_count, task)) return;
    }

    if (ctx.hasOption("live") and explicit_words and out_fmt == .txt) try app.stderr.writeAll("Live text omits word timings. Use live JSON for words.\n");
    if (!structured(ctx) and jobs > 1 and arg_count > 1 and ctx.getOption("output-dir") == null) try app.stderr.writeAll("Serial stdout selected. Use -j 2 with --output-dir for parallel output.\n");
    if (!ctx.hasOption("live") and out_fmt.discardsAnnotations(explicit_words, false)) try app.stderr.writeAll("Word timings are omitted by this format. Use verbose_json to retain them.\n");
    if (!ctx.hasOption("live") and out_fmt.discardsAnnotations(false, explicit_speakers)) try app.stderr.writeAll("Speaker labels are omitted by this format. Use verbose_json or tsv_speakers to retain them.\n");
    if (out_fmt == .tsv_speakers and !explicit_speakers) try app.stderr.writeAll("Speaker column will be empty. Use --diarize for speaker labels.\n");
    var model = try loadModelWithOptionalLora(app, model_path, ctx.getOption("lora"));
    defer model.deinit(a);

    var draft_opt: ?speech.WhisperModel = null;
    defer if (draft_opt) |*dm| dm.deinit(a);
    if (ctx.getOption("draft-model")) |dp| {
        draft_opt = try speech.model.hub.loadModelSpec(a, app.io, dp, app.environ_map, app.stderr);
    }

    var silero_opt: ?speech.audio.silero_vad.SileroVad = null;
    defer if (silero_opt) |*sv| sv.deinit(a);
    if (ctx.getOption("silero-vad")) |sp| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(app.io, sp, a, .limited(32 * 1024 * 1024));
        defer a.free(bytes);
        silero_opt = try speech.audio.silero_vad.SileroVad.loadFromSafetensors(a, bytes);
    }

    const hotwords = try parseHotwordList(a, ctx.getOptionValues("hotword"));
    defer a.free(hotwords);
    if (inputPrompt(ctx)) |p| {
        const tokens = model.tokenizer.encode(a, p) catch |err| {
            diagnostic(ctx, "--prompt could not be encoded ({s})", .{@errorName(err)});
            return err;
        };
        a.free(tokens);
    }
    for (hotwords, 0..) |phrase, i| {
        const tokens = model.tokenizer.encode(a, phrase) catch |err| {
            diagnostic(ctx, "--hotword phrase {d} could not be encoded ({s})", .{ i + 1, @errorName(err) });
            return err;
        };
        a.free(tokens);
    }
    const redact_cats = try parseRedactList(a, ctx);
    defer a.free(redact_cats);

    const num_speakers = try unsigned(ctx, "speakers", 0, 0, 1024);

    const out_dir = ctx.getOption("output-dir");
    const live_out = ctx.hasOption("live") and ctx.getOption("output") == null and out_dir == null;
    const seg_cb = liveCallback(app.stdout, live_out, out_fmt);

    var opts = try recognitionOptions(ctx);
    opts.task = task;
    opts.hotwords = hotwords;
    opts.word_timestamps = ctx.hasOption("word-timestamps") or out_fmt == .ass or max_words_per_cue > 0;
    opts.diarize = explicit_speakers;
    opts.diarize_opts = .{ .num_speakers = num_speakers };
    opts.redact = redact_cats;
    opts.group_redactions = ctx.hasOption("group-redactions");
    opts.spoken_digits = ctx.hasOption("redact-spoken-digits");
    opts.verification_codes = ctx.hasOption("redact-card-codes");
    opts.partial_card = ctx.hasOption("redact-partial-card");
    opts.partial_ssn = ctx.hasOption("redact-partial-ssn");
    opts.birth_cues_only = ctx.hasOption("redact-birth-cues-only");
    opts.preserve_quantities = ctx.hasOption("redact-preserve-quantities");
    opts.internal_mailboxes = ctx.hasOption("redact-internal-mailboxes");
    opts.silero_vad = if (silero_opt) |*sv| sv else null;
    opts.draft_model = if (draft_opt) |*dm| dm else null;
    opts.segment_cb = seg_cb;
    opts.callback_only = live_out;
    const threads = opts.n_threads;
    const pre_opts = try preprocessOptions(ctx);

    if ((ctx.hasOption("table-display-bounds") and out_fmt != .csv and out_fmt != .tsv and out_fmt != .tsv_speakers) or
        (ctx.hasOption("explicit-tsv-units") and out_fmt != .tsv and out_fmt != .tsv_speakers) or
        (ctx.hasOption("markdown-hours") and out_fmt != .md)) return error.InvalidArgument;
    const render_opts = speech.formats.RenderOptions{
        .table_display_bounds = ctx.hasOption("table-display-bounds"),
        .explicit_tsv_units = ctx.hasOption("explicit-tsv-units"),
        .markdown_hours = ctx.hasOption("markdown-hours"),
        .max_line_width = max_line_width,
        .max_words_per_cue = max_words_per_cue,
    };

    // Parallel multi-file batch mode (`--jobs N --output-dir <dir>`): shares ONE immutable mmap'd
    // model across worker threads with zero extra model RAM!
    if (arg_count > 1 and out_dir != null and !live_out and !hasStdin(ctx)) {
        const odir = out_dir.?;
        try std.Io.Dir.cwd().createDirPath(app.io, odir);
        const paths = try a.alloc([]const u8, arg_count);
        defer a.free(paths);
        for (0..arg_count) |ai| paths[ai] = ctx.getArgument(ai) orelse "";

        const n_workers = @min(threads, jobs, @min(arg_count, @as(usize, 16)));
        var worker_opts = opts;
        worker_opts.n_threads = @max(@as(usize, 1), threads / n_workers);
        worker_opts.segment_cb = null;

        const Failure = struct { stage: []const u8, err: anyerror };
        const failures = try a.alloc(?Failure, arg_count);
        defer a.free(failures);
        @memset(failures, null);
        const BatchCtx = struct {
            a: std.mem.Allocator,
            io: std.Io,
            model: *const speech.WhisperModel,
            paths: []const []const u8,
            odir: []const u8,
            out_fmt: speech.OutputFormat,
            opts: speech.TranscribeOptions,
            pre_opts: speech.audio.ingest.PreprocessOptions,
            render_opts: speech.formats.RenderOptions,
            next_idx: std.atomic.Value(usize) = .init(0),
            failures: []?Failure,
            stats: []?struct { duration: u32, processing: u32, rtf: f32, segments: usize },
        };
        var bctx = BatchCtx{
            .a = std.heap.smp_allocator,
            .io = app.io,
            .model = &model,
            .paths = paths,
            .failures = failures,
            .stats = try a.alloc(@typeInfo(@FieldType(BatchCtx, "stats")).pointer.child, arg_count),
            .odir = odir,
            .out_fmt = out_fmt,
            .opts = worker_opts,
            .pre_opts = pre_opts,
            .render_opts = render_opts,
        };
        defer a.free(bctx.stats);
        @memset(bctx.stats, null);
        const runWorker = struct {
            fn exec(bc: *BatchCtx) void {
                while (true) {
                    const idx = bc.next_idx.fetchAdd(1, .monotonic);
                    if (idx >= bc.paths.len) break;
                    const ap = bc.paths[idx];
                    const tr = speech.decode.Transcriber.transcribe(bc.a, bc.model, .{ .file = .{ .io = bc.io, .path = ap } }, bc.pre_opts, bc.opts) catch |err| {
                        bc.failures[idx] = .{ .stage = "transcribe", .err = err };
                        continue;
                    };
                    defer tr.deinit(bc.a);
                    bc.stats[idx] = .{ .duration = tr.duration_ms, .processing = tr.processing_ms, .rtf = tr.rtf, .segments = tr.segment_count };
                    const rendered = speech.formats.renderWithOptions(bc.a, tr, bc.out_fmt, bc.render_opts) catch |err| {
                        bc.failures[idx] = .{ .stage = "render", .err = err };
                        continue;
                    };
                    defer bc.a.free(rendered);
                    const base = std.fs.path.basename(ap);
                    const stem = std.fs.path.stem(base);
                    const fname = std.fmt.allocPrint(bc.a, "{s}.{s}", .{ stem, bc.out_fmt.fileExtension() }) catch |err| {
                        bc.failures[idx] = .{ .stage = "build filename", .err = err };
                        continue;
                    };
                    defer bc.a.free(fname);
                    const dest = std.fs.path.join(bc.a, &.{ bc.odir, fname }) catch |err| {
                        bc.failures[idx] = .{ .stage = "build output path", .err = err };
                        continue;
                    };
                    defer bc.a.free(dest);
                    writeAtomic(bc.io, dest, rendered) catch |err| {
                        bc.failures[idx] = .{ .stage = "write", .err = err };
                    };
                }
            }
        }.exec;

        var handles: [16]?std.Thread = @splat(null);
        for (0..n_workers - 1) |wi| {
            handles[wi] = std.Thread.spawn(.{}, runWorker, .{&bctx}) catch null;
        }
        if (ctx.hasOption("stats")) {
            var active: usize = 1;
            for (handles) |h| {
                if (h != null) active += 1;
            }
            jobStats(ctx, active, jobs, worker_opts.n_threads) catch {};
        }
        runWorker(&bctx);
        for (handles[0 .. n_workers - 1]) |h_opt| {
            if (h_opt) |th| th.join();
        }
        var failed: usize = 0;
        for (failures, paths, bctx.stats, 0..) |failure, path, stat, idx| {
            if (ctx.hasOption("stats")) if (stat) |v| {
                if (structured(ctx)) try event(app.stderr, .{ .type = "stats", .index = idx, .input = path, .timings = v }) else try app.stderr.print("[asr] {s} dur={d}ms proc={d}ms rtf={d:.3} segments={d}\n", .{ path, v.duration, v.processing, v.rtf, v.segments });
            };
            if (failure) |f| {
                failed += 1;
                if (structured(ctx)) try event(app.stderr, .{ .type = "error", .index = idx, .input = path, .stage = f.stage, .kind = @errorName(f.err) }) else try app.stderr.print("{s} ({s}) {s}\n", .{ path, f.stage, @errorName(f.err) });
            }
        }
        if (structured(ctx) and (failed != 0 or ctx.hasOption("stats"))) try event(app.stderr, .{ .type = "summary", .completed = arg_count - failed, .failed = failed });
        if (failed != 0) {
            app.reported_failure = structured(ctx);
            return error.BatchFailed;
        }
        return;
    }

    try jobStats(ctx, 1, try unsigned(ctx, "jobs", 1, 1, std.math.maxInt(usize)), threads);
    var batch_bytes: std.ArrayList(u8) = .empty;
    defer batch_bytes.deinit(a);
    for (0..arg_count) |ai| {
        const audio_path = ctx.getArgument(ai) orelse continue;
        var failure: anyerror = error.BatchItemFailed;
        errdefer batchFailure(ctx, ai, arg_count, audio_path, failure);
        if (arg_count > 1 and ctx.hasOption("live") and out_fmt == .txt) try app.stdout.print("=== {s} ===\n", .{audio_path});
        const input = audioInput(app, audio_path);

        var report = speech.audio.ingest.WaveReport{};
        var checked = pre_opts;
        checked.wave_report = &report;
        const transcript = speech.decode.Transcriber.transcribe(a, &model, input, checked, opts) catch |err| {
            failure = err;
            if (err == error.UnsupportedWaveEncoding and report.format_code != null) {
                diagnostic(ctx, "Unsupported WAV format code {d}. Use PCM, IEEE float, A-law or mu-law.", .{report.format_code.?});
                return err;
            }
            if (err == error.InvalidAudio) if (report.failure) |why| {
                diagnostic(ctx, "Invalid WAV input ({s})", .{why});
                return err;
            };
            return audioDiagnostic(ctx, err);
        };
        defer transcript.deinit(a);
        if (!structured(ctx) and ctx.hasOption("strict-wave") and report.format_code != null and (ctx.hasOption("stats") or report.trailing_payload == true)) {
            try app.stderr.print("WAV finite container={}, finite data={}, checked sample count={}, trailing payload={?}\n", .{ report.finite_container, report.finite_data, report.checked_sample_count, report.trailing_payload });
            try app.stderr.print("WAV sample metadata={s}, unclaimed fmt bytes={d}, trailing kind={s}\n", .{ @tagName(report.sample_metadata), report.unclaimed_format_bytes, @tagName(report.trailing_kind) });
        }
        if (transcript.speaker_stats) |stats| {
            if (stats.assigned < stats.requested) try app.stderr.print("Requested {d} speakers, assigned {d} from {d} voiced clusters and {d} usable windows. Unlabeled segments total {d} ms.\n", .{ stats.requested, stats.assigned, stats.clusters, stats.usable_windows, stats.unlabeled_segment_ms });
        }

        if (live_out) try finishLive(app.stdout, out_fmt, audio_path, transcript);
        if (!live_out) {
            const rendered = try speech.formats.renderWithOptions(a, transcript, out_fmt, render_opts);
            defer a.free(rendered);

            if (ctx.hasOption("combined") or ctx.hasOption("jsonl-envelope")) {
                try appendBatch(ctx, &batch_bytes, ai, arg_count, audio_path, rendered);
            } else if (out_dir) |odir| {
                try std.Io.Dir.cwd().createDirPath(app.io, odir);
                const base = std.fs.path.basename(audio_path);
                const stem = std.fs.path.stem(base);
                const fname = try std.fmt.allocPrint(a, "{s}.{s}", .{ stem, out_fmt.fileExtension() });
                defer a.free(fname);
                const dest = try std.fs.path.join(a, &.{ odir, fname });
                defer a.free(dest);
                try writeAtomic(app.io, dest, rendered);
            } else if (ctx.getOption("output")) |out_path| {
                if (std.fs.path.dirname(out_path)) |dir| {
                    if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(app.io, dir);
                }
                try writeAtomic(app.io, out_path, rendered);
            } else {
                if (arg_count > 1 and out_fmt == .txt) {
                    try app.stdout.print("=== {s} ===\n", .{audio_path});
                }
                try app.stdout.writeAll(rendered);
            }
        }

        if (ctx.hasOption("stats")) {
            if (structured(ctx)) try event(app.stderr, .{ .type = "stats", .input = audio_path, .index = ai, .language = transcript.language, .duration_ms = transcript.duration_ms, .processing_ms = transcript.processing_ms, .rtf = transcript.rtf, .timings = transcript.timings }) else try app.stderr.print(
                "[asr] {s} lang={s} ({d:.1}%) dur={d}ms proc={d}ms rtf={d:.3} (mel={d:.1}ms enc={d:.1}ms ckv={d:.1}ms dec={d:.1}ms draft={d:.1}ms retry={d:.1}ms other={d:.1}ms) segments={d}\n",
                .{
                    audio_path,
                    transcript.language,
                    transcript.language_prob * 100.0,
                    transcript.duration_ms,
                    transcript.processing_ms,
                    transcript.rtf,
                    transcript.timings.mel_ms,
                    transcript.timings.encode_ms,
                    transcript.timings.cross_kv_ms,
                    transcript.timings.decode_ms,
                    transcript.timings.draft_ms,
                    transcript.timings.retry_ms,
                    transcript.timings.other_ms,
                    transcript.segment_count,
                },
            );
        }
    }
}

fn maybeRunMoonshineTranscribe(
    app: *AppContext,
    ctx: *cli.BaseCommand.ParseContext,
    model_path: []const u8,
    out_fmt: speech.OutputFormat,
    arg_count: usize,
    task: speech.decode.decoder.Task,
) !bool {
    const a = app.allocator;
    var ms = (try speech.model.MoonshineModel.loadFromFile(a, app.io, model_path)) orelse return false;
    defer ms.deinit(a);
    try validateMoonshine(ctx, task);
    const cats = try parseRedactList(a, ctx);
    defer a.free(cats);
    var redactor = try speech.decode.redact.Redactor.init(a, cats);
    defer redactor.deinit();
    redactor.group_segments = ctx.hasOption("group-redactions");
    redactor.spoken_digits = ctx.hasOption("redact-spoken-digits");
    redactor.verification_codes = ctx.hasOption("redact-card-codes");
    redactor.partial_card = ctx.hasOption("redact-partial-card");
    redactor.partial_ssn = ctx.hasOption("redact-partial-ssn");
    redactor.birth_cues_only = ctx.hasOption("redact-birth-cues-only");
    redactor.preserve_quantities = ctx.hasOption("redact-preserve-quantities");
    redactor.internal_mailboxes = ctx.hasOption("redact-internal-mailboxes");

    const threads = try unsigned(ctx, "threads", 4, 1, speech.tensor.thread_pool.MaxWorkers);
    const width = try unsigned(ctx, "max-line-width", 42, 0, 4096);
    const max_line_width = if (width == 0 and out_fmt != .srt and out_fmt != .vtt and out_fmt != .html) @as(usize, 42) else width;
    const max_words_per_cue = try unsigned(ctx, "max-words-per-cue", 0, 0, 4096);
    const out_dir = ctx.getOption("output-dir");
    const live = ctx.hasOption("live") and ctx.getOption("output") == null and out_dir == null;
    const pre_opts = try preprocessOptions(ctx);
    if ((ctx.hasOption("table-display-bounds") and out_fmt != .csv and out_fmt != .tsv and out_fmt != .tsv_speakers) or
        (ctx.hasOption("explicit-tsv-units") and out_fmt != .tsv and out_fmt != .tsv_speakers) or
        (ctx.hasOption("markdown-hours") and out_fmt != .md)) return error.InvalidArgument;
    const render_opts = speech.formats.RenderOptions{
        .table_display_bounds = ctx.hasOption("table-display-bounds"),
        .explicit_tsv_units = ctx.hasOption("explicit-tsv-units"),
        .markdown_hours = ctx.hasOption("markdown-hours"),
        .max_line_width = max_line_width,
        .max_words_per_cue = max_words_per_cue,
    };

    try jobStats(ctx, 1, try unsigned(ctx, "jobs", 1, 1, std.math.maxInt(usize)), threads);
    var batch_bytes: std.ArrayList(u8) = .empty;
    defer batch_bytes.deinit(a);
    for (0..arg_count) |ai| {
        const audio_path = ctx.getArgument(ai) orelse continue;
        var failure: anyerror = error.BatchItemFailed;
        errdefer batchFailure(ctx, ai, arg_count, audio_path, failure);
        if (arg_count > 1 and ctx.hasOption("live") and out_fmt == .txt) try app.stdout.print("=== {s} ===\n", .{audio_path});
        const input = audioInput(app, audio_path);

        const t0 = std.Io.Clock.awake.now(app.io).nanoseconds;
        const recording = ms.transcribeSource(a, input, pre_opts, ms.cfg.bos, ms.cfg.eos, ms.cfg.max_positions, threads, .{
            .callback = liveCallback(app.stdout, live, out_fmt),
            .callback_only = live,
            .redactor = if (cats.len == 0) null else &redactor,
        }) catch |err| {
            failure = err;
            return audioDiagnostic(ctx, err);
        };
        const segments = recording.segments;
        defer {
            for (segments) |seg| seg.deinit(a);
            a.free(segments);
        }
        const text = try @TypeOf(ms).joinSegments(a, segments);
        defer a.free(text);
        const proc_ms: u32 = @intCast(@min(@as(i64, std.math.maxInt(u32)), @max(0, @divTrunc(std.Io.Clock.awake.now(app.io).nanoseconds - t0, 1_000_000))));
        const dur_ms = recording.duration_ms;
        const rtf: f32 = if (dur_ms > 0) @as(f32, @floatFromInt(proc_ms)) / @as(f32, @floatFromInt(dur_ms)) else 0.0;

        const known = recording.segment_count != 0;
        const transcript = speech.Transcript{
            .text = text,
            .language = @constCast(if (known) @as([]const u8, "en") else "und"),
            .language_prob = if (known) 1 else 0,
            .segment_count = recording.segment_count,
            .timings = .{ .wall_ms = @floatFromInt(proc_ms), .windows = recording.stats, .low_confidence_windows = recording.low_confidence_windows, .inference_ms = recording.inference_ms, .input_ms = @max(0, @as(f64, @floatFromInt(proc_ms)) - recording.inference_ms) },
            .duration_ms = dur_ms,
            .processing_ms = proc_ms,
            .rtf = rtf,
            .segments = segments,
        };

        if (live) try finishLive(app.stdout, out_fmt, audio_path, transcript);
        if (!live) {
            const rendered = try speech.formats.renderWithOptions(a, transcript, out_fmt, render_opts);
            defer a.free(rendered);

            if (ctx.hasOption("combined") or ctx.hasOption("jsonl-envelope")) {
                try appendBatch(ctx, &batch_bytes, ai, arg_count, audio_path, rendered);
            } else if (out_dir) |odir| {
                try std.Io.Dir.cwd().createDirPath(app.io, odir);
                const base = std.fs.path.basename(audio_path);
                const stem = std.fs.path.stem(base);
                const fname = try std.fmt.allocPrint(a, "{s}.{s}", .{ stem, out_fmt.fileExtension() });
                defer a.free(fname);
                const dest = try std.fs.path.join(a, &.{ odir, fname });
                defer a.free(dest);
                try writeAtomic(app.io, dest, rendered);
            } else if (ctx.getOption("output")) |out_path| {
                if (std.fs.path.dirname(out_path)) |dir| {
                    if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(app.io, dir);
                }
                try writeAtomic(app.io, out_path, rendered);
            } else {
                if (arg_count > 1 and out_fmt == .txt) {
                    try app.stdout.print("=== {s} ===\n", .{audio_path});
                }
                try app.stdout.writeAll(rendered);
            }
        }

        if (ctx.hasOption("stats")) {
            if (structured(ctx)) try event(app.stderr, .{ .type = "stats", .input = audio_path, .index = ai, .arch = "moonshine", .duration_ms = dur_ms, .processing_ms = proc_ms, .rtf = rtf }) else try app.stderr.print(
                "[asr] {s} arch=moonshine dur={d}ms proc={d}ms rtf={d:.3}\n",
                .{ audio_path, dur_ms, proc_ms, rtf },
            );
        }
    }
    return true;
}

fn batchAction(comptime action: fn (*cli.BaseCommand.ParseContext) anyerror!void) *const fn (*cli.BaseCommand.ParseContext) anyerror!u8 {
    return struct {
        fn run(ctx: *cli.BaseCommand.ParseContext) !u8 {
            const app = getApp(ctx);
            app.reported_failure = false;
            action(ctx) catch |err| {
                if (app.reported_failure) return 1;
                if (!ctx.hasOption("jsonl-envelope")) return err;
                try event(app.stderr, .{ .type = "error", .kind = @errorName(err), .message = ctx.diagnostic() });
                return 1;
            };
            return 0;
        }
    }.run;
}
fn actionTranscribe(ctx: *cli.BaseCommand.ParseContext) !void {
    return runTranscribeOrTranslate(ctx, .transcribe);
}

fn actionTranslate(ctx: *cli.BaseCommand.ParseContext) !void {
    return runTranscribeOrTranslate(ctx, .translate);
}

fn actionDetect(ctx: *cli.BaseCommand.ParseContext) !void {
    try checkScalars(ctx);
    const app = getApp(ctx);
    const a = app.allocator;
    const audio_path = ctx.getArgument(0) orelse {
        ctx.setDiagnostic("missing required <audio> file path");
        return error.MissingArgument;
    };
    const model_path = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path>");
        return error.MissingOption;
    };
    const threads = try unsigned(ctx, "threads", 4, 1, speech.tensor.thread_pool.MaxWorkers);

    var model = try speech.model.hub.loadModelSpec(a, app.io, model_path, app.environ_map, app.stderr);
    defer model.deinit(a);
    const input = audioInput(app, audio_path);
    var scan: speech.audio.ingest.DetectionScan = .{};
    const head = input.speechPrefix(a, .{ .strict_wave = ctx.hasOption("strict-wave"), .detection_scan = &scan }, null) catch |err| {
        const failure = audioDiagnostic(ctx, err);
        diagnostic(ctx, "Cannot detect language in {s} ({s}) {s}", .{ audio_path, @errorName(err), ctx.diagnostic() });
        return failure;
    };
    defer a.free(head);

    const probs = try speech.model.Engine.detectSpeech(a, &model, head, threads, null);
    defer a.free(probs);

    const top_k = @min(probs.len, 5);
    if (ctx.wantsJson()) {
        try app.stdout.print("{{\"scanned_ms\":{d},\"reason\":\"{s}\",\"languages\":[", .{ scan.scanned_ms, @tagName(scan.reason) });
        for (probs[0..top_k], 0..) |lp, i| {
            if (i > 0) try app.stdout.writeByte(',');
            try app.stdout.print("{{\"code\":\"{s}\",\"probability\":{d:.4}}}", .{ lp.code, lp.prob });
        }
        try app.stdout.writeAll("]}\n");
    } else {
        if (scan.reason != .speech) try app.stderr.print("[asr] language scan stopped after {d} ms ({s})\n", .{ scan.scanned_ms, @tagName(scan.reason) });
        for (probs[0..top_k]) |lp| {
            try app.stdout.print("{s}\t{d:.2}%\n", .{ lp.code, lp.prob * 100.0 });
        }
    }
}

fn actionStream(ctx: *cli.BaseCommand.ParseContext) !void {
    try checkScalars(ctx);
    const app = getApp(ctx);
    const a = app.allocator;
    const model_path = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path>");
        return error.MissingOption;
    };
    const sample_rate: u32 = @intCast(try unsigned(ctx, "rate", 16000, 1, std.math.maxInt(u32)));
    if (sample_rate < 8000 or sample_rate > 192000) try app.stderr.writeAll("Warning: unusual raw sample rate. Verify --rate in Hz (typically 8000 to 192000).\n");
    if (ctx.getOption("endpoint")) |v| if (!std.mem.eql(u8, v, "fixed") and !std.mem.eql(u8, v, "adaptive")) {
        ctx.setDiagnostic("--endpoint expects fixed or adaptive. Use --silence-commit-ms 0 to disable endpoints");
        return error.InvalidArgument;
    };
    const step_ms: u32 = @intCast(try unsigned(ctx, "step-ms", 1000, 1, 24000));
    const agreement_n = try unsigned(ctx, "agreement-n", 2, 2, 8);
    const silence_commit_ms: u32 = @intCast(try unsigned(ctx, "silence-commit-ms", 1200, 0, std.math.maxInt(u32)));
    if (silence_commit_ms == 0) try app.stderr.writeAll(if (ctx.wantsJson()) "{\"warning\":{\"kind\":\"EndpointsDisabled\",\"message\":\"Zero disables both fixed and adaptive silence endpoints.\"}}\n" else "Warning: zero disables both fixed and adaptive silence endpoints.\n");
    const threads = try unsigned(ctx, "threads", 4, 1, speech.tensor.thread_pool.MaxWorkers);
    const redact_cats = try parseRedactList(a, ctx);
    defer a.free(redact_cats);

    var model = try loadModelWithOptionalLora(app, model_path, ctx.getOption("lora"));
    defer model.deinit(a);

    try speech.decode.decoder.validateLanguage(&model, inputLanguage(ctx), .transcribe);
    const max_step = @as(u32, model.hparams.n_audio_ctx) * 20;
    if (step_ms > max_step) {
        diagnostic(ctx, "--step-ms {d} exceeds the model window of {d} ms", .{ step_ms, max_step });
        return error.InvalidArgument;
    }
    var session = speech.StreamSession.init(a, &model, .{
        .recovery_beam = 3,
        .step_ms = step_ms,
        .agreement_n = agreement_n,
        .silence_commit_ms = silence_commit_ms,
        .silence_rms_threshold = try boundedFloat(ctx, "silence-rms-threshold", 0.0001, 0, 1),
        // Read Filipino and Cebuano pause inside sentences, and an adaptive
        // endpoint there commits half a sentence. Only English-only
        // checkpoints default to adaptive.
        .adaptive_endpoint = if (ctx.getOption("endpoint")) |v| if (std.mem.eql(u8, v, "adaptive")) true else if (std.mem.eql(u8, v, "fixed")) false else return error.InvalidArgument else !ctx.hasOption("silence-commit-ms") and !model.tokenizer.special.is_multilingual,
        .changes_only = true,
        .lock_language = ctx.hasOption("lock-language"),
        .redact = redact_cats,
        .spoken_digits = ctx.hasOption("redact-spoken-digits"),
        .verification_codes = ctx.hasOption("redact-card-codes"),
        .partial_card = ctx.hasOption("redact-partial-card"),
        .partial_ssn = ctx.hasOption("redact-partial-ssn"),
        .birth_cues_only = ctx.hasOption("redact-birth-cues-only"),
        .preserve_quantities = ctx.hasOption("redact-preserve-quantities"),
        .internal_mailboxes = ctx.hasOption("redact-internal-mailboxes"),
        .decode = .{
            .language = inputLanguage(ctx),
            .without_timestamps = true,
            .temperature_fallback = false,
            .n_threads = threads,
        },
    });
    defer session.deinit();
    const Phase = enum { read, convert, decode, finish_pcm, flush, write };
    var phase: Phase = .read;
    var delivery = StreamDelivery{ .started = std.Io.Clock.awake.now(app.io).nanoseconds };
    errdefer if (phase != .read or delivery.position != 0 or session.total_samples_seen != 0) {
        diagnostic(ctx, "Stream stopped during {s} at sample {d} ({d} ms). Last successful output at {d} ms. Replay from {d} ms in a new session and reconcile overlap.", .{ @tagName(phase), session.total_samples_seen, @max(delivery.position, session.total_samples_seen / 16), delivery.position, delivery.replay });
    };

    // Stream raw s16le mono PCM chunks from stdin (or an optional file path argument)
    const from_pipe = std.mem.eql(u8, ctx.getArgument(0) orelse "-", "-");
    const stdin_file = if (!from_pipe)
        try std.Io.Dir.cwd().openFile(app.io, ctx.getArgument(0).?, .{})
    else
        std.Io.File.stdin();
    defer if (!from_pipe) stdin_file.close(app.io);

    var pcm: speech.audio.ingest.PcmStream = .{};
    defer pcm.deinit(a);
    var chunk: [8192]u8 = undefined;
    var held: usize = 0;
    var inspect = !ctx.hasOption("force-raw");
    while (true) {
        phase = .read;
        const received = stdin_file.readStreaming(app.io, &.{chunk[held..]}) catch |err| switch (err) {
            error.EndOfStream => @as(usize, 0),
            else => return err,
        };
        const n = held + received;
        if (n == 0) break;
        if (inspect) {
            if (received > 0 and n < 12) {
                held = n;
                continue;
            }
            if (n >= 12 and std.mem.eql(u8, chunk[8..12], "WAVE") and (std.mem.eql(u8, chunk[0..4], "RIFF") or std.mem.eql(u8, chunk[0..4], "RF64") or std.mem.eql(u8, chunk[0..4], "BW64"))) {
                ctx.setDiagnostic("stream expects raw s16le mono PCM. Use transcribe for WAV or --force-raw to bypass header detection.");
                return error.ExpectedRawPcm;
            }
            inspect = false;
            held = 0;
        }
        phase = .convert;
        const block = try pcm.pushBorrowed(a, chunk[0..n], sample_rate, 1);
        const Receiver = struct {
            app: *const AppContext,
            json: bool,
            phase: *Phase,
            delivery: *StreamDelivery,
            pub fn update(self: @This(), upd: speech.StreamUpdate) !void {
                if (upd.confirmed_text.len > 0 or (self.json and upd.tentative_changed)) {
                    self.phase.* = .write;
                    try writeStreamUpdate(self.app, upd, self.json, false, self.delivery);
                    self.phase.* = .decode;
                }
            }
        };
        phase = .decode;
        try session.pushPcmEvents(block, Receiver{ .phase = &phase, .delivery = &delivery, .app = app, .json = ctx.wantsJson() });
    }
    phase = .finish_pcm;
    const tail = try pcm.finish(a);
    defer a.free(tail);
    phase = .flush;
    const last = try session.flushWithPcm(tail);
    defer last.deinit(a);
    phase = .write;
    try writeStreamUpdate(app, last, ctx.wantsJson(), true, &delivery);
}

const StreamDelivery = struct { started: i128, first_wall: ?u64 = null, position: u64 = 0, replay: u64 = 0 };
fn writeStreamUpdate(app: *const AppContext, upd: speech.StreamUpdate, json: bool, final: bool, delivery: *StreamDelivery) !void {
    if (delivery.first_wall == null and upd.confirmed_text.len > 0) delivery.first_wall = @intCast(@divTrunc(std.Io.Clock.awake.now(app.io).nanoseconds - delivery.started, 1000000));
    const a = app.allocator;
    if (json) {
        var jb: std.ArrayList(u8) = .empty;
        defer jb.deinit(a);
        try jb.appendSlice(a, "{\"confirmed\":");
        try speech.formats.appendJsonStr(a, &jb, upd.confirmed_text);
        try jb.appendSlice(a, ",\"tentative\":");
        try speech.formats.appendJsonStr(a, &jb, upd.tentative_text);
        try jb.print(a, ",\"tentative_changed\":{},\"final\":{},\"cursor_ms\":{d},\"span_start_ms\":{d},\"reason\":\"{s}\",\"first_confirmation_ms\":", .{ upd.tentative_changed, final, upd.audio_cursor_ms, upd.span_start_ms, @tagName(upd.reason) });

        if (upd.first_confirmation_ms) |value| try jb.print(a, "{d}", .{value}) else try jb.appendSlice(a, "null");
        try jb.print(a, ",\"verified_boundary\":{},\"private_context\":{}", .{ upd.work.verified_boundary, upd.work.private_context });
        try jb.print(a, ",\"decoded_samples\":{d},\"encoder_frames\":{d},\"cache_hits\":{d},\"deferred_samples\":{d},\"eligible_fragments\":{d}", .{ upd.work.decoded_samples, upd.work.encoder_frames, upd.work.cache_hits, upd.work.deferred_samples, upd.work.eligible_fragments });
        try jb.print(a, ",\"replay_from_ms\":{d},\"first_confirmation_wall_ms\":", .{upd.replay_from_ms});
        if (delivery.first_wall) |ms| try jb.print(a, "{d}", .{ms}) else try jb.appendSlice(a, "null");
        try jb.appendSlice(a, "}\n");
        try app.stdout.writeAll(jb.items);
    } else {
        try app.stdout.writeAll(upd.confirmed_text);
        if (final) try app.stdout.writeByte('\n');
    }
    try app.stdout.flush();
    delivery.position = upd.audio_cursor_ms;
    delivery.replay = upd.replay_from_ms;
}

var shutdown_requested = std.atomic.Value(bool).init(false);
fn requestShutdown(_: std.posix.SIG) callconv(.c) void {
    shutdown_requested.store(true, .release);
}
fn actionServe(ctx: *cli.BaseCommand.ParseContext) !void {
    try checkScalars(ctx);
    const app = getApp(ctx);
    const a = app.allocator;
    const model_path = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path>");
        return error.MissingOption;
    };
    const host_str = ctx.getOption("host") orelse "127.0.0.1";
    const port: u16 = @intCast(try unsigned(ctx, "port", 8080, 0, 65535));
    const threads = try unsigned(ctx, "threads", 4, 1, speech.tensor.thread_pool.MaxWorkers);
    const http_threads = try unsigned(ctx, "http-threads", 2, 1, 256);

    const host_ip = server_mod.parseHostIpv4(host_str) catch {
        ctx.setDiagnostic("invalid --host IPv4 address");
        return error.InvalidArgument;
    };

    var model = try loadModelWithOptionalLora(app, model_path, ctx.getOption("lora"));
    defer model.deinit(a);

    var draft_opt: ?speech.WhisperModel = null;
    defer if (draft_opt) |*dm| dm.deinit(a);
    if (ctx.getOption("draft-model")) |dp| {
        draft_opt = try speech.model.hub.loadModelSpec(a, app.io, dp, app.environ_map, app.stderr);
    }

    var silero_opt: ?speech.audio.silero_vad.SileroVad = null;
    defer if (silero_opt) |*sv| sv.deinit(a);
    if (ctx.getOption("silero-vad")) |sp| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(app.io, sp, a, .limited(32 * 1024 * 1024));
        defer a.free(bytes);
        silero_opt = try speech.audio.silero_vad.SileroVad.loadFromSafetensors(a, bytes);
    }

    const model_name = ctx.getOption("model-name") orelse model.modelPresetName();
    var srv = try server_mod.ServerHandle.start(
        a,
        &model,
        if (draft_opt) |*dm| dm else null,
        if (silero_opt) |*sv| sv else null,
        .{
            .io = app.io,
            .host = host_ip,
            .port = port,
            .http_threads = http_threads,
            .inference_threads = threads,
            .model_name = model_name,
            .api_key = ctx.getOption("api-key"),
        },
    );
    defer srv.stop();

    try app.stderr.print(
        "zig-speech-recognition server listening on http://{d}.{d}.{d}.{d}:{d} (model={s})\n" ++
            "  POST /v1/audio/transcriptions  (multipart/form-data, supports stream=true live SSE)\n" ++
            "  POST /v1/audio/translations\n" ++
            "  POST /v1/audio/detect          (top-5 language probabilities)\n" ++
            "  GET  /v1/models\n" ++
            "  GET  /metrics                  (JSON or ?format=prometheus)\n" ++
            "  GET  /health\n",
        .{ host_ip[0], host_ip[1], host_ip[2], host_ip[3], srv.port(), model_name },
    );
    try app.stderr.flush();

    if (std.posix.Sigaction != void and @import("builtin").os.tag != .windows) {
        const act: std.posix.Sigaction = .{ .handler = .{ .handler = requestShutdown }, .mask = std.posix.sigemptyset(), .flags = 0 };
        var old_int: std.posix.Sigaction = undefined;
        var old_term: std.posix.Sigaction = undefined;
        std.posix.sigaction(.INT, &act, &old_int);
        defer std.posix.sigaction(.INT, &old_int, null);
        std.posix.sigaction(.TERM, &act, &old_term);
        defer std.posix.sigaction(.TERM, &old_term, null);
        while (!shutdown_requested.load(.acquire)) try app.io.sleep(.fromMilliseconds(100), .awake);
    } else while (true) try app.io.sleep(.fromMilliseconds(1000), .awake);
}

// Manifest paths default to the TSV directory. Use the explicit cwd option
// for older manifests whose entries are relative to a launch directory.
fn manifestPath(a: std.mem.Allocator, ctx: *cli.BaseCommand.ParseContext, manifest: []const u8, raw: []const u8) ![]const u8 {
    if (raw.len == 0) return error.InvalidManifestPath;
    if (std.fs.path.isAbsolute(raw) or ctx.hasOption("paths-from-cwd")) return raw;
    const dir = std.fs.path.dirname(manifest) orelse return raw;
    return std.fs.path.join(a, &.{ dir, raw });
}

fn diagnostic(ctx: *cli.BaseCommand.ParseContext, comptime fmt: []const u8, args: anytype) void {
    var buf: [4608]u8 = undefined;
    ctx.setDiagnostic(std.fmt.bufPrint(&buf, fmt, args) catch "Invalid path or option");
}

fn manifestBody(bytes: []const u8) []const u8 {
    return if (std.mem.startsWith(u8, bytes, "\xef\xbb\xbf")) bytes[3..] else bytes;
}

fn validateFileOutput(ctx: *cli.BaseCommand.ParseContext, app: *const AppContext, path: []const u8, option: []const u8) !void {
    const st = std.Io.Dir.cwd().statFile(app.io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    if (st.kind == .directory) {
        diagnostic(ctx, "--{s} requires a file path. {s} is a directory", .{ option, path });
        return error.IsDir;
    }
}

fn preflightCheckpoint(app: *AppContext, file: []const u8) !void {
    if (std.fs.path.dirname(file)) |dir| try std.Io.Dir.cwd().createDirPath(app.io, dir);
    var tmp = try std.Io.Dir.cwd().createFileAtomic(app.io, file, .{ .replace = true });
    defer tmp.deinit(app.io);
}

// Normalize label boundaries without removing joining characters inside words.
fn manifestText(a: std.mem.Allocator, raw: []const u8) ![]const u8 {
    var it = (try std.unicode.Utf8View.init(raw)).iterator();
    const dst = try a.alloc(u8, raw.len);
    var n: usize = 0;
    var visible: usize = 0;
    while (it.nextCodepointSlice()) |bytes| {
        const cp = try std.unicode.utf8Decode(bytes);
        if (speech.unicode.isWhitespace(cp)) {
            if (visible > 0 and n == visible) {
                dst[n] = ' ';
                n += 1;
            }
            continue;
        }
        const hidden = switch (cp) {
            0...31, 127...159, 0xad, 0x61c, 0x200b...0x200f, 0x202a...0x202e, 0x2060...0x206f, 0xfeff => true,
            else => false,
        };
        if (hidden and n == 0) continue;
        @memcpy(dst[n..][0..bytes.len], bytes);
        n += bytes.len;
        if (!hidden) visible = n;
    }
    return dst[0..visible];
}

fn actionTrain(ctx: *cli.BaseCommand.ParseContext) !void {
    try checkScalars(ctx);
    const app = getApp(ctx);
    const a = app.allocator;
    const model_path = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path>");
        return error.MissingOption;
    };
    const manifest_path = ctx.getOption("manifest") orelse {
        ctx.setDiagnostic("missing required --manifest <tsv> (lines: audio_path<TAB>transcript)");
        return error.MissingOption;
    };
    const out_path = ctx.getOption("output") orelse {
        ctx.setDiagnostic("missing required --output / -o <adapter.safetensors>");
        return error.MissingOption;
    };

    const epochs = try unsigned(ctx, "epochs", 5, 1, std.math.maxInt(usize));
    if (inputLanguage(ctx)) |lang| if (speech.model.tokenizer.languageCode(lang) == null) {
        ctx.setDiagnostic("Training requires a fixed language. Use --language en or supply a language in column three. Automatic detection is unavailable.");
        return error.UnsupportedLanguage;
    };
    if (ctx.hasOption("allow-validation-overlap") and !ctx.hasOption("validation")) {
        ctx.setDiagnostic("--allow-validation-overlap requires --validation");
        return error.InvalidArgument;
    }
    const seed: ?u64 = if (ctx.getOption("shuffle-seed")) |v| std.fmt.parseInt(u64, v, 10) catch {
        ctx.setDiagnostic("--shuffle-seed requires an unsigned 64-bit integer");
        return error.InvalidArgument;
    } else null;
    const mib = 1024 * 1024;
    const min_frames = try unsigned(ctx, "min-active-frames", 0, 0, std.math.maxInt(usize));
    const mel_budget = (try unsigned(ctx, "mel-cache-mb", 64, 0, std.math.maxInt(usize) / mib)) * mib;
    const encoder_budget = (try unsigned(ctx, "cache-mb", 128, 0, std.math.maxInt(usize) / mib)) * mib;
    const rank = unsigned(ctx, "rank", 8, 1, speech.tensor.Tensor.LoraAdapter.max_rank) catch {
        ctx.setDiagnostic("--rank must be between 1 and 64");
        return error.InvalidLoraRank;
    };
    const alpha = try boundedFloat(ctx, "alpha", 16, 0, std.math.floatMax(f32));
    const lr = try boundedFloat(ctx, "lr", 1e-3, 0, std.math.floatMax(f32));
    const threads = try unsigned(ctx, "threads", 2, 1, speech.tensor.thread_pool.MaxWorkers);

    if (!std.math.isFinite(lr) or lr <= 0) {
        ctx.setDiagnostic("--lr must be finite and greater than 0");
        return error.InvalidLearningRate;
    }
    if (!std.math.isFinite(alpha) or alpha <= 0) {
        ctx.setDiagnostic("--alpha must be finite and greater than 0");
        return error.InvalidLoraAlpha;
    }
    try validateFileOutput(ctx, app, out_path, "output");
    try protectModel(app, out_path, model_path);
    try checkDestination(app, out_path, &.{manifest_path});
    try speech.tensor.Tensor.LoraAdapter.validate(rank, alpha);
    var model = try speech.model.hub.loadModelSpec(a, app.io, model_path, app.environ_map, app.stderr);
    var model_live = true;
    defer if (model_live) model.deinit(a);
    var paths = std.heap.ArenaAllocator.init(a);
    defer paths.deinit();
    const Label = struct { line: usize, ref: []const u8, language: []const u8 };
    var identities: std.AutoHashMapUnmanaged(u64, Label) = .empty;
    var trimmed: std.AutoHashMapUnmanaged(u64, Label) = .empty;
    var held: std.AutoHashMapUnmanaged(u64, Label) = .empty;
    defer held.deinit(a);
    var near: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer near.deinit(a);
    var similar: usize = 0;
    var unique_overlap: usize = 0;
    var varying_frames = [_]usize{ 0, 0 };
    var analyzed_frames = [_]usize{ 0, 0 };
    var sparse = [_]usize{ 0, 0 };
    var uncached = [_]usize{ 0, 0 };
    var split_ids = [_]std.hash.Wyhash{ std.hash.Wyhash.init(0), std.hash.Wyhash.init(0) };
    var validation_repeats: usize = 0;
    var overlap_conflicts: usize = 0;
    var reuse = [_]usize{ 0, 0 };
    var validation_reads: usize = 0;
    var validation_encoder_hits: usize = 0;
    var features: std.AutoHashMapUnmanaged(u64, usize) = .empty;
    defer features.deinit(a);
    defer trimmed.deinit(a);
    var padded_count: usize = 0;
    var repeated_count: usize = 0;
    defer identities.deinit(a);
    var dataset = std.hash.Wyhash.init(0);
    if (!std.ascii.endsWithIgnoreCase(out_path, ".safetensors")) try app.stderr.writeAll("Warning: the adapter uses Safetensors regardless of the filename extension\n");

    const manifest_bytes = try std.Io.Dir.cwd().readFileAlloc(app.io, manifest_path, a, .limited(16 * 1024 * 1024));
    defer a.free(manifest_bytes);

    const checkpoint = ctx.getOption("checkpoint");
    const resume_path = ctx.getOption("resume");
    if (resume_path == null and ctx.hasOption("strict-resume")) return error.InvalidArgument;
    const validation = ctx.getOption("validation");
    var overlap_count: usize = 0;
    if (checkpoint) |file| {
        try validateFileOutput(ctx, app, file, "checkpoint");
        if (std.ascii.endsWithIgnoreCase(file, ".safetensors")) try app.stderr.writeAll("Checkpoint contains optimizer state. Use the adapter output for inference.\n");
        try protectModel(app, file, model_path);
        const ck = try destinationKey(app, file);
        defer a.free(ck);
        const output = try destinationKey(app, out_path);
        defer a.free(output);
        if (std.mem.eql(u8, ck, output)) {
            ctx.setDiagnostic("Choose separate paths for --checkpoint and --output");
            return error.ConflictingOutputs;
        }
        try checkDestination(app, file, &.{ out_path, model_path, manifest_path, validation orelse "" });
    }
    try checkDestination(app, out_path, &.{ resume_path orelse "", validation orelse "" });
    const resumed = if (resume_path) |file| try std.Io.Dir.cwd().readFileAlloc(app.io, file, a, .limited(256 * 1024 * 1024)) else null;
    defer if (resumed) |bytes| a.free(bytes);
    const validation_bytes = if (validation) |file| try std.Io.Dir.cwd().readFileAlloc(app.io, file, a, .limited(16 * 1024 * 1024)) else null;
    defer if (validation_bytes) |bytes| a.free(bytes);
    var training_count: usize = 0;
    if (checkpoint) |file| preflightCheckpoint(app, file) catch |err| {
        diagnostic(ctx, "Cannot create checkpoint {s} ({s})", .{ file, @errorName(err) });
        return err;
    };
    var remaining = mel_budget;
    var samples: std.ArrayList(speech.train.Trainer.TrainSample) = .empty;
    defer {
        for (samples.items) |sample| {
            a.free(sample.tokens);
        }
        var indices = features.valueIterator();
        while (indices.next()) |idx| a.free(samples.items[idx.*].mel);
        samples.deinit(a);
    }
    const sp = model.tokenizer.special;
    const frames = @as(usize, model.hparams.n_audio_ctx) * 2;
    const feature_bytes = frames * model.hparams.n_mels * @sizeOf(f32);
    for ([_]?[]const u8{ manifest_bytes, validation_bytes }, 0..) |manifest, pass| {
        const rows = manifest orelse continue;
        const before = samples.items.len;
        var lines = std.mem.splitScalar(u8, manifestBody(rows), '\n');
        var line_no: usize = 0;
        while (lines.next()) |raw| {
            line_no += 1;
            const line = std.mem.trim(u8, raw, " \r");
            if (line.len == 0 or line[0] == '#') continue;
            errdefer rowError(ctx, if (pass == 0) manifest_path else validation.?, line_no);
            var fields = std.mem.splitScalar(u8, line, '\t');
            const apath = try manifestPath(paths.allocator(), ctx, if (pass == 0) manifest_path else validation.?, std.mem.trim(u8, fields.next().?, " "));
            app.rememberClip(apath);
            const ref_txt = try manifestText(paths.allocator(), fields.next() orelse return error.MissingTranscript);
            const tag = std.mem.trim(u8, fields.next() orelse "", " ");
            const requested = if (tag.len > 0) tag else ctx.getOption("language") orelse "en";
            if (std.ascii.eqlIgnoreCase(requested, "auto")) {
                ctx.setDiagnostic("Use a fixed language such as en in column three or omit the column to use the default. Training cannot detect language automatically.");
                return error.UnsupportedLanguage;
            }
            const language = speech.model.tokenizer.languageCode(requested) orelse return error.UnsupportedLanguage;
            if (fields.next() != null or apath.len == 0 or ref_txt.len == 0) return error.InvalidTrainingRow;

            try checkDestination(app, out_path, &.{apath});
            if (checkpoint) |file| try checkDestination(app, file, &.{apath});
            const encoded = try model.tokenizer.encodeTrainingTarget(a, ref_txt);
            defer a.free(encoded);
            var toks: std.ArrayList(u32) = .empty;
            defer toks.deinit(a);
            try toks.append(a, sp.sot);
            if (sp.is_multilingual) {
                try toks.append(a, sp.languageToken(language) orelse return error.UnsupportedLanguage);
                try toks.append(a, sp.transcribe);
            } else if (!std.mem.eql(u8, language, "en")) return error.UnsupportedLanguage;
            try toks.append(a, sp.no_timestamps);
            const loss_start = toks.items.len - 1;
            try toks.appendSlice(a, encoded);
            if (toks.items.len > model.hparams.n_text_ctx) return error.TextTooLong;
            try toks.append(a, sp.eot);

            try samples.ensureUnusedCapacity(a, 1);
            var sample = speech.train.Trainer.TrainSample{ .source = .{ .io = app.io, .path = apath }, .n_mel_frames = frames, .tokens = try toks.toOwnedSlice(a), .loss_start_idx = loss_start };
            errdefer a.free(sample.tokens);
            const cost = feature_bytes;
            {
                var recording: speech.train.Trainer.Recording = undefined;
                const pcm = try speech.train.Trainer.readTrainingPcm(a, app.io, apath, frames, &recording);
                defer a.free(pcm);
                const id = speech.train.Trainer.recordingIdentity(pcm);
                sample.pcm_id = id;
                sample.active_frames = (pcm.len + speech.audio.mel.HOP_LENGTH - 1) / speech.audio.mel.HOP_LENGTH;
                const speech_id = recording.trimmed;
                if (recording.silent) {
                    ctx.setDiagnostic(if (pass == 0) "Training transcript has no corresponding speech in silent audio" else "Validation transcript has no corresponding speech in silent audio");
                    return if (pass == 0) error.SilentTraining else error.SilentValidation;
                }
                varying_frames[pass] += recording.varying_frames;
                analyzed_frames[pass] += sample.active_frames.?;
                if (recording.varying_frames < min_frames) {
                    diagnostic(ctx, "Found {d} active 10 ms frames, need at least {d}", .{ recording.varying_frames, min_frames });
                    return error.InsufficientActivity;
                }
                if (recording.sparse) {
                    sparse[pass] += 1;
                    try app.stderr.print("Warning: row {d} has very few signal changes. Check for isolated clicks.\n", .{line_no});
                }
                speech.train.Trainer.updateDatasetId(&split_ids[pass], id, sample.tokens);
                if (pass == 0) try near.put(a, recording.quiet_trimmed, {}) else if (!trimmed.contains(speech_id) and !identities.contains(id) and near.contains(recording.quiet_trimmed)) {
                    similar += 1;
                }
                const split = if (pass == 0) &trimmed else &held;
                const seen = try split.getOrPut(a, speech_id);
                if (seen.found_existing) {
                    const old = seen.value_ptr.*;
                    if (!std.mem.eql(u8, old.ref, ref_txt) or !std.mem.eql(u8, old.language, language)) {
                        diagnostic(ctx, "Contradictory {s} targets after trimming silence on rows {d} and {d}", .{ if (pass == 0) @as([]const u8, "training") else "validation", old.line, line_no });
                        return if (pass == 0) error.ConflictingTrainingTargets else error.ConflictingValidationTargets;
                    }
                    if (pass == 1) validation_repeats += 1 else repeated_count += 1;
                } else seen.value_ptr.* = .{ .line = line_no, .ref = ref_txt, .language = language };
                if (pass == 0) {
                    dataset.update(std.mem.asBytes(&id));
                    try identities.put(a, id, seen.value_ptr.*);
                } else {
                    if (trimmed.get(speech_id)) |old| if (!std.mem.eql(u8, old.ref, ref_txt) or !std.mem.eql(u8, old.language, language)) {
                        overlap_conflicts += 1;
                    };
                    const exact = identities.contains(id);
                    if (exact or trimmed.contains(speech_id)) {
                        overlap_count += 1;
                        if (!seen.found_existing) unique_overlap += 1;
                        if (!exact) padded_count += 1;
                        if (!ctx.hasOption("allow-validation-overlap")) {
                            ctx.setDiagnostic(if (exact) "Validation recording also appears in training. Use --allow-validation-overlap for an in-sample score." else "Suspected validation overlap after trimming boundary silence. Use --allow-validation-overlap for an in-sample score.");
                            return error.ValidationOverlap;
                        }
                    }
                }
                if (features.get(id)) |existing| {
                    const original = samples.items[existing];
                    sample.mel = original.mel;
                    sample.canonical_mel_digest = original.canonical_mel_digest;
                    sample.source = null;
                    reuse[pass] += 1;
                } else if (remaining >= cost) {
                    try features.ensureUnusedCapacity(a, 1);
                    sample.mel = (try model.logMel(a, pcm, frames, threads)).data;
                    sample.canonical_mel_digest = speech.train.Trainer.recordingIdentity(sample.mel);
                    sample.source = null;
                    features.putAssumeCapacity(id, samples.items.len);
                    remaining -= cost;
                } else uncached[pass] += 1;
            }
            samples.appendAssumeCapacity(sample);
        }
        if (samples.items.len == before) {
            diagnostic(ctx, "Empty {s} manifest {s}", .{ if (pass == 0) @as([]const u8, "training") else "validation", if (pass == 0) manifest_path else validation.? });
            return error.NoTrainingSteps;
        }
        if (pass == 0) training_count = samples.items.len;
    }

    const base_id = if (validation != null) speech.train.Trainer.baseIdentity(&model) else 0;
    const train_options = speech.train.Trainer.TrainOptions{
        .shuffle_seed = seed,
        .encoder_cache_bytes = encoder_budget,
        .dataset_id = dataset.final(),
        .checkpoint = if (checkpoint) |file| .{ .io = app.io, .path = file } else null,
        .resume_bytes = resumed,
        .strict_resume = ctx.hasOption("strict-resume"),
        .rank = rank,
        .alpha = alpha,
        .learning_rate = lr,
        .epochs = epochs,
        .spec_augment = !ctx.hasOption("no-spec-augment"),
        .dynamic_audio_ctx = !ctx.hasOption("no-dynamic-ctx"),
        .n_threads = threads,
    };
    const metrics = speech.train.Trainer.trainLora(a, &model, samples.items[0..training_count], train_options) catch |err| {
        const prefix = "CheckpointMismatch_";
        if (std.mem.startsWith(u8, @errorName(err), prefix)) diagnostic(ctx, "Checkpoint differs in {s}", .{@errorName(err)[prefix.len..]}) else if (err == error.IncompatibleCheckpoint) ctx.setDiagnostic("Checkpoint model, optimizer, training rows or features differ");
        return err;
    };

    const blob = try speech.train.Trainer.saveLoraSafetensors(a, &model, alpha);
    defer a.free(blob);
    const byte_count = blob.len;
    var validation_loss: ?f32 = null;
    var val_examples: ?f32 = null;
    var val_tokens: usize = 0;
    if (similar != 0) try app.stderr.print("Warning: {d} validation rows match training after trimming very quiet edges. Check split independence.\n", .{similar});
    if (validation != null) {
        model.deinit(a);
        model_live = false;
        for (samples.items[0..training_count]) |*samp| {
            a.free(samp.tokens);
            samp.tokens = &.{};
        }
        var saved = try loadModelWithOptionalLora(app, model_path, null);
        defer saved.deinit(a);
        if (speech.train.Trainer.baseIdentity(&saved) != base_id) return error.ChangedBaseModel;
        _ = try speech.model.safetensors.loadLoraAdapter(a, &saved, blob);
        const score = try speech.train.Trainer.trainLora(a, &saved, samples.items[training_count..], .{ .rank = rank, .alpha = alpha, .learning_rate = 0, .epochs = 1, .spec_augment = false, .n_threads = threads, .evaluate_only = true, .encoder_cache_bytes = encoder_budget });
        val_examples = score.avg_loss;
        val_tokens = score.supervised_tokens;
        validation_reads = samples.items.len - training_count + score.source_reads;
        validation_encoder_hits = score.encoder_cache_hits;
        validation_loss = score.token_loss;
    }
    if (std.fs.path.dirname(out_path)) |dir| if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(app.io, dir);
    try writeAtomic(app.io, out_path, blob);
    if (ctx.wantsJson()) {
        try std.json.Stringify.value(.{ .adapter = out_path, .rollback_bytes = metrics.rollback_bytes, .encoder_cache_capacity = metrics.encoder_cache_capacity, .encoder_plan_bytes = metrics.encoder_plan_bytes, .unverified_settings = metrics.unverified_settings, .resume_path = resume_path, .restored_format = if (resumed) |data| data[0..9] else null, .checkpoint = checkpoint, .checkpoint_published = checkpoint != null, .checkpoint_format = if (checkpoint != null) @as(?[]const u8, "ZSRTRAIN5") else null, .metadata_version = @as(u8, 1), .schedule = "warmup_cosine", .warmup_steps = (training_count * epochs) / 10, .training_active_frames = varying_frames[0], .training_frames = analyzed_frames[0], .validation_active_frames = varying_frames[1], .validation_frames = analyzed_frames[1], .min_active_frames = min_frames, .learning_rate = train_options.learning_rate, .weight_decay = train_options.weight_decay, .beta1 = train_options.beta1, .beta2 = train_options.beta2, .eps = train_options.eps, .grad_clip = train_options.grad_clip, .shuffle_seed = seed, .spec_augment = !ctx.hasOption("no-spec-augment"), .threads = threads, .training_id = try std.fmt.allocPrint(paths.allocator(), "{x:0>16}", .{split_ids[0].final()}), .validation_id = if (validation != null) try std.fmt.allocPrint(paths.allocator(), "{x:0>16}", .{split_ids[1].final()}) else null, .training_loss_source = if (metrics.processed_this_run == 0) @as([]const u8, "checkpoint") else "online", .training_sparse_rows = sparse[0], .validation_sparse_rows = sparse[1], .similar_validation_rows = similar, .unique_validation_overlaps = unique_overlap, .training_mel_denied_bytes = uncached[0] * feature_bytes, .validation_mel_denied_bytes = uncached[1] * feature_bytes, .training_mel_budget_misses = uncached[0], .validation_mel_budget_misses = uncached[1], .validation_supervised_tokens = val_tokens, .validation_example_loss = val_examples, .training_mel_reuse = reuse[0], .validation_mel_reuse = reuse[1], .validation_encoder_cache_hits = validation_encoder_hits, .validation_source_reads = validation_reads, .validation_repeats = validation_repeats, .validation_unique = held.count(), .validation_weighting = "per_token_including_repeats", .overlap_label_conflicts = overlap_conflicts, .format = "safetensors", .bytes = byte_count, .rank = rank, .alpha = alpha, .epochs = metrics.epoch, .resume_epoch = metrics.resume_epoch, .processed_this_run = metrics.processed_this_run, .samples_seen = metrics.samples_seen, .encoder_cache_hits = metrics.encoder_cache_hits, .encoder_cache_bytes = encoder_budget, .encoder_cache_used = metrics.encoder_cache_used, .mel_cache_bytes = mel_budget, .mel_cache_used = mel_budget - remaining, .training_source_reads = training_count + metrics.source_reads, .training_repeats = repeated_count, .suspected_validation_overlaps = padded_count, .validation_overlaps = overlap_count, .in_sample = overlap_count > 0, .samples = training_count, .validation_samples = samples.items.len - training_count, .validation_token_loss = validation_loss, .online_token_loss = metrics.token_loss, .online_example_loss = metrics.avg_loss, .supervised_tokens = metrics.supervised_tokens, .cumulative_tokens = metrics.cumulative_tokens, .tokens_this_run = metrics.tokens_this_run }, .{}, app.stdout);
        return app.stdout.writeByte('\n');
    }
    if (validation_repeats != 0 or overlap_conflicts != 0) try app.stdout.print("Validation includes {d} repeated rows in token weighting and {d} conflicting training labels\n", .{ validation_repeats, overlap_conflicts });
    if (overlap_count > 0) try app.stdout.print("In-sample validation ({d} overlapping recordings)\n", .{overlap_count});
    try app.stderr.print("Mel cache {d}/{d} bytes, encoder cache {d}/{d} bytes ({d} hits)\n", .{ mel_budget - remaining, mel_budget, metrics.encoder_cache_used, encoder_budget, metrics.encoder_cache_hits });
    if (validation_loss) |loss| try app.stdout.print("Saved adapter validation token_loss={d:.6}\n", .{loss});
    try app.stdout.print(
        "Trained LoRA adapter (format=safetensors, rank={d}, alpha={d:.1}, epochs={d}, samples={d}, online_example_loss={d:.4}, online_token_loss={d:.4}, supervised_tokens={d}) -> {s} ({d} bytes)\n",
        .{ rank, alpha, metrics.epoch, training_count, metrics.avg_loss, metrics.token_loss, metrics.supervised_tokens, out_path, byte_count },
    );
}

fn manifestAction(comptime action: fn (*cli.BaseCommand.ParseContext) anyerror!void) *const fn (*cli.BaseCommand.ParseContext) anyerror!u8 {
    return struct {
        fn run(ctx: *cli.BaseCommand.ParseContext) !u8 {
            const app = getApp(ctx);
            app.failed_row = null;
            app.clip_len = 0;
            action(ctx) catch |err| {
                const row = app.failed_row orelse return err;
                if (!ctx.wantsJson()) {
                    try app.stderr.print("{s}:{d}\n", .{ row.manifest, row.line });
                    return err;
                }
                try std.json.Stringify.value(.{ .@"error" = .{ .kind = @errorName(err), .message = if (ctx.diagnostic().len > 0) ctx.diagnostic() else switch (err) {
                    error.FileNotFound => @as([]const u8, "Audio file not found"),
                    error.UnsupportedLanguage => "Unsupported language",
                    error.InvalidTrainingRow => "Expected audio and transcript",
                    error.InvalidEvaluationRow => "Expected audio, reference and optional language",
                    else => @errorName(err),
                }, .clip = if (app.clip_len > 0) app.clip_buffer[0..app.clip_len] else null, .operation = if (action == actionEval) "evaluate" else "train", .manifest = row.manifest, .line = row.line } }, .{}, app.stderr);
                try app.stderr.writeByte('\n');
                return 1;
            };
            return 0;
        }
    }.run;
}

fn rowError(ctx: *cli.BaseCommand.ParseContext, path: []const u8, line: usize) void {
    // The manifest option belongs to the parse context, not a per-row arena.
    getApp(ctx).failed_row = .{ .manifest = path, .line = line };
}

fn validateMoonshine(ctx: *cli.BaseCommand.ParseContext, task: speech.decode.decoder.Task) !void {
    if (task != .transcribe) {
        ctx.setDiagnostic("Moonshine supports transcription only");
        return error.UnsupportedTask;
    }
    if (inputLanguage(ctx)) |lang| {
        if (!englishOnlyLanguage(lang)) {
            ctx.setDiagnostic("This Moonshine decoder supports English only");
            return error.UnsupportedLanguage;
        }
    }
    if (ctx.hasOption("word-timestamps") or ctx.hasOption("diarize") or ctx.hasOption("speakers") or (try unsigned(ctx, "max-words-per-cue", 0, 0, 4096)) > 0) {
        ctx.setDiagnostic("Moonshine supports segment timing only. Omit --word-timestamps, --max-words-per-cue, --diarize and --speakers.");
        return error.UnsupportedOption;
    }
    if (ctx.hasOption("prompt") or ctx.hasOption("hotword") or ctx.hasOption("draft-model") or ctx.hasOption("silero-vad") or ctx.hasOption("lora") or ctx.hasOption("patience") or ctx.hasOption("repetition-penalty") or
        (try std.fmt.parseInt(usize, ctx.getOption("beam-size") orelse "1", 10)) != 1 or
        (try std.fmt.parseInt(usize, ctx.getOption("best-of") orelse "1", 10)) != 1 or
        (try std.fmt.parseFloat(f32, ctx.getOption("temperature") orelse "0")) != 0)
    {
        ctx.setDiagnostic("Moonshine uses greedy decoding without Whisper prompts, adapters or search options");
        return error.UnsupportedOption;
    }
    if ((try unsigned(ctx, "jobs", 1, 1, std.math.maxInt(usize))) != 1) {
        ctx.setDiagnostic("Moonshine does not support parallel --jobs. Use --jobs 1 for serial transcription.");
        return error.UnsupportedOption;
    }
    for ([_][]const u8{ "no-vad", "vad-min-silence-ms", "vad-speech-pad-ms", "vad-threshold", "no-dynamic-ctx", "without-timestamps", "no-condition-on-prev", "no-fallback", "seed", "hotword-boost", "logprob-threshold", "compression-ratio-threshold", "no-speech-threshold" }) |key| if (ctx.hasOption(key)) {
        ctx.setDiagnostic("Moonshine does not support Whisper search, VAD or batch settings");
        return error.UnsupportedOption;
    };
}

fn validateEvaluation(ctx: *cli.BaseCommand.ParseContext, path: []const u8, data: []const u8) !void {
    var lines = std.mem.splitScalar(u8, manifestBody(data), '\n');
    var i: usize = 0;
    var valid = false;
    while (lines.next()) |line| {
        i += 1;
        const raw = std.mem.trim(u8, line, " \r");
        if (raw.len == 0 or raw[0] == '#') continue;
        errdefer rowError(ctx, path, i);
        var fields = std.mem.splitScalar(u8, raw, '\t');
        if (std.mem.trim(u8, fields.next().?, " ").len == 0) return error.InvalidEvaluationRow;
        _ = fields.next() orelse return error.MissingReferenceColumn;
        if (fields.next()) |tag| {
            const lang = std.mem.trim(u8, tag, " ");
            if (lang.len > 0 and !std.ascii.eqlIgnoreCase(lang, "und") and !speech.model.tokenizer.knownLanguages(lang)) return error.UnsupportedLanguage;
        }
        if (fields.next() != null) return error.InvalidEvaluationRow;
        valid = true;
    }
    if (!valid) {
        diagnostic(ctx, "Evaluation manifest {s} has no audio rows", .{path});
        return error.EmptyEvaluation;
    }
}

fn scoreMoon(app: *AppContext, ms: *speech.model.MoonshineModel.MoonshineModel, source: speech.audio.ingest.Source, pre: speech.audio.ingest.PreprocessOptions, threads: usize) !speech.Transcript {
    const a = app.allocator;
    const t0 = std.Io.Clock.awake.now(app.io).nanoseconds;
    const rec = try ms.transcribeSource(a, source, pre, ms.cfg.bos, ms.cfg.eos, ms.cfg.max_positions, threads, .{});
    errdefer {
        for (rec.segments) |seg| seg.deinit(a);
        a.free(rec.segments);
    }
    const text = try speech.model.MoonshineModel.MoonshineModel.joinSegments(a, rec.segments);
    errdefer a.free(text);
    const ms_elapsed: u32 = @intCast(@divTrunc(std.Io.Clock.awake.now(app.io).nanoseconds - t0, 1_000_000));
    return .{ .text = text, .language = try a.dupe(u8, if (rec.segment_count == 0) "und" else "en"), .language_prob = if (rec.segment_count == 0) 0 else 1, .segment_count = rec.segment_count, .segments = rec.segments, .duration_ms = rec.duration_ms, .processing_ms = ms_elapsed, .rtf = if (rec.duration_ms == 0) 0 else @as(f32, @floatFromInt(ms_elapsed)) / @as(f32, @floatFromInt(rec.duration_ms)), .timings = .{ .wall_ms = @floatFromInt(ms_elapsed), .windows = rec.stats, .low_confidence_windows = rec.low_confidence_windows, .inference_ms = rec.inference_ms } };
}

fn percent(buf: *[64]u8, value: f64, count: usize) []const u8 {
    if (count == 0) return "N/A";
    return std.fmt.bufPrint(buf, "{d:.2}%", .{value * 100}) catch "N/A";
}
fn actionEval(ctx: *cli.BaseCommand.ParseContext) !void {
    try checkScalars(ctx);
    const app = getApp(ctx);
    const a = app.allocator;

    if (ctx.hasOption("manifest")) {
        if (ctx.hasOption("ref") or ctx.hasOption("hyp")) {
            ctx.setDiagnostic("Choose either --manifest or --ref and --hyp");
            return error.InvalidArgument;
        }
    } else {
        for ([_][]const u8{ "model", "report", "lora", "strict-manifest", "paths-from-cwd", "strict-wave", "highpass", "normalize", "prompt", "hotword", "hotword-boost", "vad-min-silence-ms", "vad-speech-pad-ms", "vad-threshold", "track-id", "seed", "beam-size", "best-of", "patience", "temperature", "repetition-penalty", "no-speech-threshold", "compression-ratio-threshold", "logprob-threshold", "threads", "without-timestamps", "no-vad", "no-dynamic-ctx", "no-condition-on-prev" }) |key| if (ctx.hasOption(key)) {
            diagnostic(ctx, "--{s} requires --manifest", .{key});
            return error.InvalidArgument;
        };
    }
    var vocabulary = std.heap.ArenaAllocator.init(a);
    defer vocabulary.deinit();
    const names = ctx.getOptionValues("sound-tag");
    const tags = try vocabulary.allocator().alloc([]const u8, names.len);
    for (names, tags) |raw, *tag| {
        tag.* = try std.ascii.allocLowerString(vocabulary.allocator(), try manifestText(vocabulary.allocator(), raw));
        if (tag.len == 0 or std.mem.indexOfAny(u8, tag.*, "[]()<>,") != null) {
            ctx.setDiagnostic("Use one unbracketed name per --sound-tag. Repeat the option for more names.");
            return error.InvalidArgument;
        }
    }
    const profile = std.meta.stringToEnum(speech.eval.Profile, ctx.getOption("profile") orelse "standard") orelse {
        ctx.setDiagnostic("--profile expects standard, technical, spoken or spoken_dmy");
        return error.InvalidArgument;
    };
    var scoring = speech.eval.Options{ .profile = profile, .contextual = ctx.hasOption("contextual"), .join_initials = ctx.hasOption("join-initials"), .ignore_sound_tags = ctx.hasOption("ignore-sound-tags"), .language = inputLanguage(ctx), .accents = if (ctx.getOption("accents")) |v| std.meta.stringToEnum(@FieldType(speech.eval.Options, "accents"), v) orelse return error.InvalidArgument else .auto };
    if (tags.len != 0) {
        scoring.ignore_sound_tags = true;
        scoring.sound_tags = tags;
    }

    var wb: [64]u8 = undefined;
    var cb: [64]u8 = undefined;
    // Corpus benchmark mode: `--manifest <tsv> -m <model>` evaluates real WER/CER/RTF across files!
    if (ctx.getOption("manifest")) |manifest_path| {
        const spec = ctx.getOption("model") orelse {
            ctx.setDiagnostic("corpus eval requires --model / -m <path> alongside --manifest");
            return error.MissingOption;
        };
        const model_path = try resolvedSpec(a, app.io, spec);
        defer a.free(model_path);
        var options = try recognitionOptions(ctx);
        const hotwords = try parseHotwordList(a, ctx.getOptionValues("hotword"));
        defer a.free(hotwords);
        options.hotwords = hotwords;
        const pre = try preprocessOptions(ctx);
        const report_path = ctx.getOption("report");
        if (report_path) |path| try protectModel(app, path, model_path);
        if (report_path) |path| try checkDestination(app, path, &.{ manifest_path, model_path, ctx.getOption("lora") orelse "" });
        var report = if (report_path) |path| std.Io.Dir.cwd().createFileAtomic(app.io, path, .{ .replace = true }) catch |err| {
            diagnostic(ctx, "Cannot open evaluation report {s} ({s})", .{ path, @errorName(err) });
            return err;
        } else null;
        defer if (report) |*file| file.deinit(app.io);
        var buf: [16384]u8 = undefined;
        var writer = if (report) |file| file.file.writer(app.io, &buf) else null;
        const manifest_bytes = try std.Io.Dir.cwd().readFileAlloc(app.io, manifest_path, a, .limited(16 * 1024 * 1024));
        defer a.free(manifest_bytes);
        try validateEvaluation(ctx, manifest_path, manifest_bytes);
        var moon = if (std.ascii.endsWithIgnoreCase(model_path, ".safetensors")) try speech.model.MoonshineModel.loadFromFile(a, app.io, model_path) else null;
        defer if (moon) |*ms| ms.deinit(a);
        if (moon != null) try validateMoonshine(ctx, options.task);
        var model = if (moon == null) try loadModelWithOptionalLora(app, model_path, ctx.getOption("lora")) else null;
        defer if (model) |*m| m.deinit(a);

        var paths = std.heap.ArenaAllocator.init(a);
        defer paths.deinit();
        const LanguageTotals = struct {
            language: []const u8,
            primary_metric: []const u8,
            files: usize = 0,
            edits: usize = 0,
            reference_units: usize = 0,
            rate: ?f64 = null,
        };
        var languages: std.ArrayList(LanguageTotals) = .empty;
        defer languages.deinit(a);
        var total_sub: usize = 0;
        var total_ins: usize = 0;
        var total_del: usize = 0;
        var total_words: usize = 0;
        var total_edits: usize = 0;
        var silence: usize = 0;
        var false_speech: usize = 0;
        var line_no: usize = 0;
        var total_chars: usize = 0;
        var total_dur_ms: u64 = 0;
        var total_proc_ms: u64 = 0;
        var count: usize = 0;

        var refs = std.StringHashMap(struct { ref: []const u8, lang: []const u8 }).init(paths.allocator());
        var language_conflicts: usize = 0;
        var filtered: usize = 0;
        var duplicates: usize = 0;
        var conflicts: usize = 0;
        var lines = std.mem.splitScalar(u8, manifestBody(manifest_bytes), '\n');
        while (lines.next()) |raw_line| {
            line_no += 1;
            const line = std.mem.trim(u8, raw_line, " \r");
            if (line.len == 0 or line[0] == '#') continue;
            errdefer rowError(ctx, manifest_path, line_no);
            const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return error.MissingReferenceColumn;
            const apath = try manifestPath(paths.allocator(), ctx, manifest_path, std.mem.trim(u8, line[0..tab], " \t"));
            app.rememberClip(apath);
            var fields = std.mem.splitScalar(u8, line[tab + 1 ..], '\t');
            const ref_txt = try manifestText(paths.allocator(), fields.next().?);
            const tag = std.mem.trim(u8, fields.next() orelse "", " ");
            const reference_language: ?[]const u8 = if (tag.len != 0) tag else null;
            if (fields.next() != null) return error.InvalidEvaluationRow;
            const key = try std.Io.Dir.cwd().realPathFileAlloc(app.io, apath, paths.allocator());
            const entry = try refs.getOrPut(key);
            const conflicting = entry.found_existing and !std.mem.eql(u8, entry.value_ptr.ref, ref_txt);
            if (conflicting) conflicts += 1;
            if (report_path) |path| try checkDestination(app, path, &.{apath});
            const source = speech.audio.ingest.Source{ .file = .{ .io = app.io, .path = apath } };
            const tr = if (moon) |*ms| try scoreMoon(app, ms, source, pre, options.n_threads) else try speech.decode.Transcriber.transcribe(a, &model.?, source, pre, options);
            defer tr.deinit(a);
            var policy = scoring;
            if (reference_language) |lang| {
                policy.language = lang;
            } else if (policy.code() == null) policy.language = tr.language;
            const lang_code = policy.code() orelse "und";
            const incompatible = entry.found_existing and !std.mem.eql(u8, entry.value_ptr.lang, lang_code);
            if (incompatible) language_conflicts += 1;
            if (ctx.hasOption("strict-manifest") and (incompatible or conflicting)) {
                diagnostic(ctx, "Conflicting reference or language at manifest line {d}", .{line_no});
                return error.ManifestConflict;
            }
            if (entry.found_existing) duplicates += 1 else entry.value_ptr.* = .{ .ref = ref_txt, .lang = lang_code };
            const sc = try speech.eval.evaluateWithOptions(a, ref_txt, tr.text, policy);
            if (writer) |*w| {
                try std.json.Stringify.value(.{
                    .line = line_no,
                    .path = apath,
                    .reference = ref_txt,
                    .repeated_clip = entry.found_existing,
                    .conflicting_reference = conflicting,
                    .conflicting_language = incompatible,
                    .declared_silence = ref_txt.len == 0,
                    .normalized_empty = sc.ref_words == 0 and ref_txt.len != 0,
                    .hypothesis = tr.text,
                    .model = model_path,
                    .preset = if (model) |*m| m.modelPresetName() else "moonshine",
                    .quantization = if (model) |*m| @tagName(m.d_te.qtype) else null,
                    .lora = ctx.getOption("lora"),
                    .language = tr.language,
                    .strip_accents = policy.stripAccents(),
                    .profile = @tagName(policy.profile),
                    .contextual = policy.contextual,
                    .join_initials = policy.join_initials,
                    .ignore_sound_tags = policy.ignore_sound_tags,
                    .sound_tags = if (policy.ignore_sound_tags) policy.sound_tags else &.{},
                    .scoring_language = policy.code(),
                    .primary_metric = policy.primaryMetric(),
                    .word_tokenization = "whitespace",
                    .score = .{
                        .wer = if (sc.ref_words == 0) null else sc.wer,
                        .cer = if (sc.ref_chars == 0) null else sc.cer,
                        .ref_words = sc.ref_words,
                        .ref_chars = sc.ref_chars,
                        .char_edits = sc.char_edits,
                        .substitutions = sc.substitutions,
                        .insertions = sc.insertions,
                        .deletions = sc.deletions,
                        .exact_match = sc.exact_match,
                        .primary_zero_edits = sc.primary_zero_edits,
                        .false_speech = ref_txt.len == 0 and sc.insertions > 0,
                    },
                    .duration_ms = tr.duration_ms,
                    .processing_ms = tr.processing_ms,
                    .rtf = tr.rtf,
                    .timings = tr.timings,
                    .settings = .{
                        .language = options.language,
                        .prompt = options.prompt,
                        .hotwords = options.hotwords,
                        .hotword_boost = options.hotword_boost,
                        .threads = options.n_threads,
                        .beam_size = options.beam_size,
                        .best_of = options.best_of,
                        .seed = options.seed,
                        .temperature = options.temperature,
                        .patience = options.patience,
                        .repetition_penalty = options.repetition_penalty,
                        .temperature_fallback = options.temperature_fallback,
                        .max_tokens = options.max_tokens,
                        .no_speech_threshold = options.no_speech_threshold,
                        .compression_ratio_threshold = options.compression_ratio_threshold,
                        .logprob_threshold = options.logprob_threshold,
                        .without_timestamps = options.without_timestamps,
                        .use_vad = options.use_vad,
                        .vad = options.vad,
                        .preserve_faint = options.preserve_faint,
                        .dynamic_audio_ctx = options.dynamic_audio_ctx,
                        .condition_on_previous_text = options.condition_on_previous_text,
                        .preprocessing = pre,
                    },
                }, .{}, &w.interface);
                try w.interface.writeByte('\n');
            }
            const code = policy.code() orelse "und";
            const index = for (languages.items, 0..) |group, i| {
                if (std.mem.eql(u8, group.language, code)) break i;
            } else blk: {
                try languages.append(a, .{ .language = code, .primary_metric = policy.primaryMetric() });
                break :blk languages.items.len - 1;
            };
            const group = &languages.items[index];
            const chars = std.mem.eql(u8, group.primary_metric, "cer");
            group.files += 1;
            group.edits += if (chars) sc.char_edits else sc.substitutions + sc.insertions + sc.deletions;
            group.reference_units += if (chars) sc.ref_chars else sc.ref_words;
            if (group.reference_units > 0) group.rate = @as(f64, @floatFromInt(group.edits)) / @as(f64, @floatFromInt(group.reference_units));
            total_sub += sc.substitutions;
            total_ins += sc.insertions;
            total_del += sc.deletions;
            total_words += sc.ref_words;
            total_edits += sc.char_edits;
            if (sc.ref_words == 0 and ref_txt.len != 0) filtered += 1;
            if (ref_txt.len == 0) {
                silence += 1;
                if (sc.insertions != 0) false_speech += 1;
            }
            total_chars += sc.ref_chars;
            total_dur_ms += tr.duration_ms;
            total_proc_ms += tr.processing_ms;
            count += 1;

            if (!ctx.wantsJson()) {
                try app.stderr.print("  [{d}] {s}: WER={s} CER={s} I={d} RTF={d:.3}\n", .{ count, apath, percent(&wb, sc.wer, sc.ref_words), percent(&cb, sc.cer, sc.ref_chars), sc.insertions, tr.rtf });
            }
        }
        if (count == 0) return error.EmptyEvaluation;
        if (report) |*file| {
            try writer.?.interface.flush();
            try file.file.sync(app.io);
            try file.replace(app.io);
        }
        const agg_wer: f64 = if (total_words > 0)
            @as(f64, @floatFromInt(total_sub + total_ins + total_del)) / @as(f64, @floatFromInt(total_words))
        else if (total_ins > 0) 1.0 else 0.0;
        const agg_cer: f64 = if (total_chars > 0) @as(f64, @floatFromInt(total_edits)) / @as(f64, @floatFromInt(total_chars)) else if (total_edits > 0) 1.0 else 0.0;
        const agg_rtf: f64 = if (total_dur_ms > 0)
            @as(f64, @floatFromInt(total_proc_ms)) / @as(f64, @floatFromInt(total_dur_ms))
        else
            0.0;
        if (ctx.wantsJson()) {
            try std.json.Stringify.value(.{ .profile = @tagName(scoring.profile), .sound_tags = if (scoring.ignore_sound_tags) scoring.sound_tags else &.{}, .files = count, .repeated_clips = duplicates, .conflicting_references = conflicts, .conflicting_languages = language_conflicts, .normalized_empty_files = filtered, .silence_files = silence, .false_speech_files = false_speech, .wer = if (total_words > 0) agg_wer else null, .cer = if (total_chars > 0) agg_cer else null, .substitutions = total_sub, .insertions = total_ins, .deletions = total_del, .ref_words = total_words, .ref_chars = total_chars, .duration_ms = total_dur_ms, .processing_ms = total_proc_ms, .rtf = agg_rtf, .languages = languages.items }, .{}, app.stdout);
            try app.stdout.writeByte('\n');
        } else {
            if (duplicates != 0) try app.stderr.print("Warning, {d} repeated clips including {d} conflicting references\n", .{ duplicates, conflicts });
            for (languages.items) |group| try app.stdout.print("{s} {s} {d}/{d}\n", .{ group.language, group.primary_metric, group.edits, group.reference_units });
            try app.stdout.print(
                "Corpus ({d} files, {d} silent, {d} false positives) WER={s}  CER={s} (S={d} I={d} D={d} / N={d})  audio={d:.2}s  proc={d:.2}s  RTF={d:.3}\n",
                .{
                    count,                                          silence,                                         false_speech,
                    percent(&wb, agg_wer, total_words),             percent(&cb, agg_cer, total_chars),              total_sub,
                    total_ins,                                      total_del,                                       total_words,
                    @as(f64, @floatFromInt(total_dur_ms)) / 1000.0, @as(f64, @floatFromInt(total_proc_ms)) / 1000.0, agg_rtf,
                },
            );
        }
        return;
    }

    const ref_str = ctx.getOption("ref") orelse {
        ctx.setDiagnostic("missing required --ref <reference text> (or use --manifest <tsv> -m <model>)");
        return error.MissingOption;
    };
    const hyp_str = ctx.getOption("hyp") orelse {
        ctx.setDiagnostic("missing required --hyp <hypothesis text>");
        return error.MissingOption;
    };

    if (scoring.language) |lang| {
        if (std.ascii.eqlIgnoreCase(lang, "auto")) {
            ctx.setDiagnostic("Text evaluation needs a fixed --language. Omit it for English.");
            return error.UnsupportedLanguage;
        }
        if (std.mem.eql(u8, scoring.code() orelse "auto", "und") and !std.ascii.eqlIgnoreCase(lang, "und")) return error.UnsupportedLanguage;
    }
    const s = try speech.eval.evaluateWithOptions(a, ref_str, hyp_str, scoring);
    if (ctx.wantsJson()) {
        try std.json.Stringify.value(.{ .profile = @tagName(scoring.profile), .sound_tags = if (scoring.ignore_sound_tags) scoring.sound_tags else &.{}, .language = scoring.code() orelse "en", .primary_metric = scoring.primaryMetric(), .word_tokenization = "whitespace", .wer = if (s.ref_words > 0) s.wer else null, .cer = if (s.ref_chars > 0) s.cer else null, .false_speech = s.ref_words == 0 and s.insertions > 0, .ref_words = s.ref_words, .ref_chars = s.ref_chars, .char_edits = s.char_edits, .substitutions = s.substitutions, .insertions = s.insertions, .deletions = s.deletions, .primary_zero_edits = s.primary_zero_edits, .exact_match = s.exact_match }, .{}, app.stdout);
        try app.stdout.writeByte('\n');
    } else {
        try app.stdout.print(
            "WER: {s}  CER: {s}  (S={d} I={d} D={d} / N={d})\n",
            .{ percent(&wb, s.wer, s.ref_words), percent(&cb, s.cer, s.ref_chars), s.substitutions, s.insertions, s.deletions, s.ref_words },
        );
    }
}

fn actionModelsList(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const cache_dir = try speech.model.hub.defaultCacheDir(app.allocator, app.environ_map);
    defer app.allocator.free(cache_dir);
    if (ctx.wantsJson()) {
        try app.stdout.writeAll("{\"cache_dir\":");
        var jb: std.ArrayList(u8) = .empty;
        defer jb.deinit(app.allocator);
        try speech.formats.appendJsonStr(app.allocator, &jb, cache_dir);
        try app.stdout.writeAll(jb.items);
        try app.stdout.writeAll(",\"presets\":[");
        for (speech.model.hub.presets, 0..) |p, i| {
            if (i > 0) try app.stdout.writeByte(',');
            const sz = speech.model.hub.cachedPresetSize(app.allocator, app.io, cache_dir, p);
            try app.stdout.print(
                "{{\"alias\":\"{s}\",\"filename\":\"{s}\",\"approx_mb\":{d},\"cached\":{},\"cache_state\":\"{s}\",\"cached_bytes\":{d},\"url\":\"{s}\"}}",
                .{ p.alias, p.filename, p.approx_mb, (sz orelse 0) > 0, if (sz) |n| (if (n == 0) @as([]const u8, "empty") else "unverified") else "absent", sz orelse 0, p.url },
            );
        }
        try app.stdout.writeAll("]}\n");
    } else {
        for (speech.model.hub.presets) |p| {
            const sz = speech.model.hub.cachedPresetSize(app.allocator, app.io, cache_dir, p);
            const tag: []const u8 = if (sz) |n| (if (n == 0) "[empty]" else "[unverified]") else "[absent]";
            try app.stdout.print("{s:<22} {d:>5} MB  {s}  {s}\n", .{ p.alias, p.approx_mb, tag, p.description });
        }
    }
}

fn actionModelsClean(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    const cache_dir = try speech.model.hub.defaultCacheDir(a, app.environ_map);
    defer a.free(cache_dir);

    const dry = ctx.hasOption("dry-run");
    const only = if (ctx.getOption("preset")) |alias| speech.model.hub.findPreset(alias) orelse return error.UnknownPreset else null;
    var busy: usize = 0;
    var failed: usize = 0;
    var removed_files: usize = 0;
    var freed_bytes: u64 = 0;
    if (std.Io.Dir.cwd().openDir(app.io, cache_dir, .{ .iterate = true })) |dir_value| {
        var dir = dir_value;
        defer dir.close(app.io);
        var entries = dir.iterate();
        while (try entries.next(app.io)) |entry| {
            if (entry.kind != .file) continue;
            for (speech.model.hub.presets) |preset| {
                if (only) |filter| if (!std.mem.eql(u8, preset.filename, filter.filename)) continue;
                const base = preset.filename;
                if (!std.mem.startsWith(u8, entry.name, base)) continue;
                const suffix = entry.name[base.len..];
                if (suffix.len != 0) {
                    if (suffix.len != 38 or suffix[0] != '.' or !std.mem.endsWith(u8, suffix, ".part")) continue;
                    var valid = true;
                    for (suffix[1..33]) |c| if (!std.ascii.isHex(c)) {
                        valid = false;
                        break;
                    };
                    if (!valid) continue;
                }
                const name = try std.fmt.allocPrint(a, "{s}.lock", .{base});
                defer a.free(name);
                // Preview only counts candidates. It neither creates lock files nor
                // promises that a file will still be available on a subsequent run.
                const lock = if (dry) null else dir.createFile(app.io, name, .{ .truncate = false, .lock = .exclusive, .lock_nonblocking = true }) catch |err| {
                    if (err == error.WouldBlock) busy += 1 else failed += 1;
                    break;
                };
                defer if (lock) |file| file.close(app.io);
                const st = dir.statFile(app.io, entry.name, .{}) catch {
                    failed += 1;
                    break;
                };
                if (!dry) dir.deleteFile(app.io, entry.name) catch {
                    failed += 1;
                    break;
                };
                removed_files += 1;
                freed_bytes += st.size;
                break;
            }
        }
    } else |err| if (err != error.FileNotFound) return err;

    if (ctx.wantsJson()) {
        try std.json.Stringify.value(.{ .cache_dir = cache_dir, .dry_run = dry, .matched_files = removed_files, .matched_bytes = freed_bytes, .removed_files = if (dry) 0 else removed_files, .busy_files = busy, .failed_files = failed, .freed_bytes = if (dry) 0 else freed_bytes }, .{}, app.stdout);
        try app.stdout.writeByte('\n');
    } else {
        try app.stdout.print("{s} {d} cached model file(s) ({d:.1} MB) from {s} ({d} busy, {d} failed)\n", .{
            if (dry) "Would remove" else "Cleaned",                   removed_files,
            @as(f64, @floatFromInt(freed_bytes)) / (1024.0 * 1024.0), cache_dir,
            busy,                                                     failed,
        });
    }
    if (failed != 0) return error.CacheCleanupFailed;
}

fn inspectMoonshine(app: *const AppContext, ctx: *cli.BaseCommand.ParseContext, path: []const u8, digest: ?[]const u8, size: u64, ok: bool) !bool {
    if (!std.ascii.endsWithIgnoreCase(path, ".safetensors")) return false;
    var ms = (try speech.model.MoonshineModel.loadFromFile(app.allocator, app.io, path)) orelse return false;
    defer ms.deinit(app.allocator);
    if (ctx.wantsJson()) {
        try std.json.Stringify.value(.{ .path = path, .architecture = "moonshine", .format = "safetensors", .preset = "moonshine", .config = ms.cfg, .bytes = size, .sha256 = digest, .sha256_ok = ok }, .{}, app.stdout);
        try app.stdout.writeByte('\n');
    } else {
        const prefix: []const u8 = if (digest == null) "" else if (ok) "OK  " else "FAILED  ";
        try app.stdout.print("{s}Moonshine {s} ({d} dimensions, {d} vocabulary)\n", .{ prefix, path, ms.cfg.d_model, ms.cfg.vocab_size });
        if (digest) |sha| try app.stdout.print("SHA-256 {s}{s}\n", .{ sha, if (ok) "" else " (MISMATCH)" });
    }
    if (!ok) return error.ChecksumMismatch;
    return true;
}

fn actionModelsVerify(ctx: *cli.BaseCommand.ParseContext) !void {
    const expected_sha = ctx.getOption("sha256");
    if (expected_sha) |v| {
        if (v.len != 64 or std.mem.indexOfNone(u8, v, "0123456789abcdefABCDEF") != null) {
            ctx.setDiagnostic("Expected a 64-character hexadecimal SHA-256 digest");
            return error.InvalidDigest;
        }
    }
    const app = getApp(ctx);
    const a = app.allocator;
    const argument = ctx.getArgument(0) orelse {
        ctx.setDiagnostic("missing model file path");
        return error.MissingArgument;
    };
    const path = if ((try std.Io.Dir.cwd().statFile(app.io, argument, .{})).kind == .directory) try std.fs.path.join(a, &.{ argument, "model.safetensors" }) else try a.dupe(u8, argument);
    defer a.free(path);

    // 1. Stream file in 64 KiB chunks to compute exact SHA-256 with constant RAM
    const file = try std.Io.Dir.cwd().openFile(app.io, path, .{ .mode = .read_only });
    defer file.close(app.io);
    var rbuf: [64 * 1024]u8 = undefined;
    var reader = file.reader(app.io, &rbuf);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var file_bytes: u64 = 0;
    var chunk: [64 * 1024]u8 = undefined;
    while (true) {
        const n = try reader.interface.readSliceShort(&chunk);
        if (n == 0) break;
        hasher.update(chunk[0..n]);
        file_bytes += n;
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const sha_hex = std.fmt.bytesToHex(digest, .lower);

    const sha_ok = if (expected_sha) |exp| std.ascii.eqlIgnoreCase(exp, &sha_hex) else true;

    if (try inspectMoonshine(app, ctx, path, &sha_hex, file_bytes, sha_ok)) return;
    // 2. Verify structural integrity via zero-copy mmap load
    var model = try speech.model.hub.loadFromFile(a, app.io, path);
    defer model.deinit(a);
    const hp = model.hparams;

    if (ctx.wantsJson()) {
        try std.json.Stringify.value(.{ .path = path, .bytes = file_bytes, .sha256 = &sha_hex, .sha256_ok = sha_ok, .preset = model.modelPresetName(), .params = model.paramCount(), .n_vocab = hp.n_vocab, .n_mels = hp.n_mels, .n_audio_layer = hp.n_audio_layer, .n_text_layer = hp.n_text_layer }, .{}, app.stdout);
        try app.stdout.writeByte('\n');
    } else {
        try app.stdout.print(
            "{s}  {s}\n  preset:  {s} ({d} params, {d} enc / {d} dec layers, {d} mels)\n  bytes:   {d}\n  sha256:  {s}{s}\n",
            .{
                if (sha_ok) "OK" else "FAILED", path,
                model.modelPresetName(),        model.paramCount(),
                hp.n_audio_layer,               hp.n_text_layer,
                hp.n_mels,                      file_bytes,
                sha_hex,                        if (expected_sha != null) (if (sha_ok) " (MATCH)" else " (MISMATCH)") else "",
            },
        );
    }
    if (!sha_ok) return error.ChecksumMismatch;
}

fn actionModelsGet(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    const spec = ctx.getArgument(0) orelse {
        ctx.setDiagnostic("missing model preset name or URL (run `asr models list`)");
        return error.MissingArgument;
    };
    if (ctx.hasOption("cache") and (ctx.hasOption("output") or speech.model.hub.findPreset(spec) == null)) {
        ctx.setDiagnostic("--cache requires a preset and cannot be combined with --output");
        return error.InvalidArgument;
    }
    const cache = if (ctx.hasOption("cache")) try speech.model.hub.defaultCacheDir(a, app.environ_map) else null;
    defer if (cache) |dir| a.free(dir);
    const dest_dir = cache orelse ctx.getOption("output") orelse ".zsr-models";
    const dl = try speech.model.hub.downloadModelWithProgress(
        a,
        app.io,
        spec,
        dest_dir,
        if (ctx.wantsJson()) null else app.stderr,
    );
    defer a.free(dl.path);
    if (ctx.wantsJson()) {
        try std.json.Stringify.value(.{ .path = dl.path, .bytes = dl.bytes, .sha256 = &dl.sha256 }, .{}, app.stdout);
        try app.stdout.writeByte('\n');
    } else {
        try app.stdout.print("Downloaded {s} ({d} bytes, sha256={s})\n", .{ dl.path, dl.bytes, dl.sha256 });
        if (cache != null) try app.stdout.print("Offline usage  asr transcribe -m {s} recording.wav\n", .{spec});
    }
}

fn actionModelsInfo(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    const argument = ctx.getArgument(0) orelse {
        ctx.setDiagnostic("missing model file path");
        return error.MissingArgument;
    };
    const path = if ((try std.Io.Dir.cwd().statFile(app.io, argument, .{})).kind == .directory) try std.fs.path.join(a, &.{ argument, "model.safetensors" }) else try a.dupe(u8, argument);
    defer a.free(path);
    if (try inspectMoonshine(app, ctx, path, null, (try std.Io.Dir.cwd().statFile(app.io, path, .{})).size, true)) return;
    var model = try speech.model.hub.loadFromFile(a, app.io, path);
    defer model.deinit(a);
    const h = model.hparams;
    var stats = model.weightStats();
    const params = stats.base_params + stats.adapter_params;
    const wbytes = stats.base_bytes + stats.adapter_bytes;
    const file = try std.Io.Dir.cwd().openFile(app.io, path, .{});
    defer file.close(app.io);
    var prefix: [16]u8 = undefined;
    const n = try file.readPositionalAll(app.io, &prefix, 0);
    const magic = speech.model.hub.detectFormat(prefix[0..n], "");
    const format = if (magic != .unknown) @tagName(magic) else if (try hasSidecars(app.io, path)) "safetensors" else @tagName(speech.model.hub.detectFormat(prefix[0..n], path));
    if (ctx.wantsJson()) {
        try app.stdout.print("{{\"format\":\"{s}\",\"matrix_counts\":{{", .{format});
    } else try app.stdout.print("Format {s}\nMatrix storage", .{format});
    var it = stats.matrix_counts.iterator();
    var first = true;
    while (it.next()) |entry| {
        if (entry.value.* == 0) continue;
        if (ctx.wantsJson()) {
            if (!first) try app.stdout.writeByte(',');
            try app.stdout.print("\"{s}\":{d}", .{ @tagName(entry.key), entry.value.* });
        } else try app.stdout.print(" {s}={d}", .{ @tagName(entry.key), entry.value.* });
        first = false;
    }
    if (ctx.wantsJson()) try app.stdout.writeAll("},") else try app.stdout.writeByte('\n');
    if (ctx.wantsJson()) {
        try app.stdout.print(
            "\"preset\":\"{s}\",\"params\":{d},\"weight_bytes\":{d},\"adapter_params\":{d},\"adapter_bytes\":{d},\"n_vocab\":{d},\"n_mels\":{d},\"n_audio_ctx\":{d},\"n_audio_state\":{d},\"n_audio_head\":{d},\"n_audio_layer\":{d},\"n_text_ctx\":{d},\"n_text_state\":{d},\"n_text_head\":{d},\"n_text_layer\":{d},\"alignment_heads\":{d}}}\n",
            .{
                model.modelPresetName(),
                params,
                wbytes,
                stats.adapter_params,
                stats.adapter_bytes,
                h.n_vocab,
                h.n_mels,
                h.n_audio_ctx,
                h.n_audio_state,
                h.n_audio_head,
                h.n_audio_layer,
                h.n_text_ctx,
                h.n_text_state,
                h.n_text_head,
                h.n_text_layer,
                model.alignment_heads.len,
            },
        );
    } else {
        try app.stdout.print(
            "Model: {s} ({d:.2}M params, {d:.1} MB weights)\n  vocab={d} mels={d}\n  encoder: ctx={d} state={d} heads={d} layers={d}\n  decoder: ctx={d} state={d} heads={d} layers={d}\n  alignment heads: {d}\n",
            .{
                model.modelPresetName(),
                @as(f64, @floatFromInt(params)) / 1_000_000.0,
                @as(f64, @floatFromInt(wbytes)) / (1024.0 * 1024.0),
                h.n_vocab,
                h.n_mels,
                h.n_audio_ctx,
                h.n_audio_state,
                h.n_audio_head,
                h.n_audio_layer,
                h.n_text_ctx,
                h.n_text_state,
                h.n_text_head,
                h.n_text_layer,
                model.alignment_heads.len,
            },
        );
    }
}

fn actionModelsQuantize(ctx: *cli.BaseCommand.ParseContext) !void {
    try checkScalars(ctx);
    const app = getApp(ctx);
    const a = app.allocator;
    const in_path = ctx.getArgument(0) orelse {
        ctx.setDiagnostic("missing input model path");
        return error.MissingArgument;
    };
    const out_path = ctx.getArgument(1) orelse {
        ctx.setDiagnostic("missing output model path (.bin/.ggml or .gguf)");
        return error.MissingArgument;
    };
    if (!std.ascii.endsWithIgnoreCase(out_path, ".bin") and !std.ascii.endsWithIgnoreCase(out_path, ".ggml") and !std.ascii.endsWithIgnoreCase(out_path, ".gguf")) {
        ctx.setDiagnostic("Choose a .bin, .ggml or .gguf output container");
        return error.InvalidArgument;
    }
    try validateFileOutput(ctx, app, out_path, "output");
    try checkDestination(app, out_path, &.{in_path});
    const q_name = ctx.getOption("type") orelse "q8_0";
    const qtype: speech.tensor.quant.QuantType = if (std.ascii.eqlIgnoreCase(q_name, "f32"))
        .f32
    else if (std.ascii.eqlIgnoreCase(q_name, "f16"))
        .f16
    else if (std.ascii.eqlIgnoreCase(q_name, "bf16"))
        .bf16
    else if (std.ascii.eqlIgnoreCase(q_name, "q8_0"))
        .q8_0
    else if (std.ascii.eqlIgnoreCase(q_name, "q5_1"))
        .q5_1
    else if (std.ascii.eqlIgnoreCase(q_name, "q5_0"))
        .q5_0
    else if (std.ascii.eqlIgnoreCase(q_name, "q4_1"))
        .q4_1
    else if (std.ascii.eqlIgnoreCase(q_name, "q4_0"))
        .q4_0
    else {
        ctx.setDiagnostic("unsupported --type (use f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, or q4_0)");
        return error.InvalidArgument;
    };

    {
        var model = try speech.model.hub.loadFromFile(a, app.io, in_path);
        defer model.deinit(a);
        try speech.model.hub.saveModelToFile(a, app.io, out_path, &model, qtype);
    }
    var converted = try speech.model.hub.loadFromFile(a, app.io, out_path);
    defer converted.deinit(a);
    var counts = converted.weightStats().matrix_counts;
    var it = counts.iterator();
    var matrix_counts: std.json.Value = .{ .object = .empty };
    defer matrix_counts.object.deinit(a);
    while (it.next()) |e| if (e.value.* != 0) {
        try matrix_counts.object.put(a, @tagName(e.key), .{ .integer = @intCast(e.value.*) });
    };
    const fmt_label: []const u8 = if (out_path.len >= 5 and std.ascii.eqlIgnoreCase(out_path[out_path.len - 5 ..], ".gguf")) "GGUF v3" else "GGML";
    if (ctx.wantsJson()) {
        try std.json.Stringify.value(.{ .matrix_counts = matrix_counts, .input = in_path, .output = out_path, .format = fmt_label, .quantization = @tagName(qtype), .input_bytes = (try std.Io.Dir.cwd().statFile(app.io, in_path, .{})).size, .output_bytes = (try std.Io.Dir.cwd().statFile(app.io, out_path, .{})).size }, .{}, app.stdout);
        return app.stdout.writeByte('\n');
    }
    try app.stdout.print("Quantized {s} -> {s} ({s}, {s})\n", .{ in_path, out_path, fmt_label, q_name });
}

fn actionBench(ctx: *cli.BaseCommand.ParseContext) !void {
    try checkScalars(ctx);
    const app = getApp(ctx);
    const a = app.allocator;
    const model_spec = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path or preset alias>");
        return error.MissingOption;
    };
    const threads = try unsigned(ctx, "threads", 4, 1, speech.tensor.thread_pool.MaxWorkers);
    const iters = try unsigned(ctx, "iters", 3, 1, std.math.maxInt(usize));

    const beam_size = try unsigned(ctx, "beam-size", 1, 1, 8);
    const patience = try boundedFloat(ctx, "patience", 1, 1, if (beam_size == 1) 1 else 10);
    const load_t0 = std.Io.Clock.awake.now(app.io).nanoseconds;
    var model = try speech.model.hub.loadModelSpec(a, app.io, model_spec, app.environ_map, app.stderr);
    defer model.deinit(a);
    const load_ms = @as(f64, @floatFromInt(@max(0, std.Io.Clock.awake.now(app.io).nanoseconds - load_t0))) / 1e6;

    // Use provided audio file OR generate deterministic 5s 220Hz+440Hz synthetic speech-like signal
    var owned_pcm: ?[]f32 = null;
    defer if (owned_pcm) |p| a.free(p);
    const source: speech.audio.ingest.Source = if (ctx.getArgument(0)) |apath| .{ .file = .{ .io = app.io, .path = apath } } else blk: {
        const buf = try a.alloc(f32, 5 * 16_000);
        for (buf, 0..) |*s, i| {
            const t = @as(f32, @floatFromInt(i)) / 16000.0;
            s.* = 0.25 * @sin(2.0 * std.math.pi * 220.0 * t) + 0.12 * @sin(2.0 * std.math.pi * 440.0 * t);
        }
        owned_pcm = buf;
        break :blk .{ .mono = buf };
    };

    const opts = speech.TranscribeOptions{
        .recovery_beam = if (ctx.hasOption("beam-size")) 1 else 3,
        .beam_size = beam_size,
        .patience = patience,
        .dynamic_audio_ctx = !ctx.hasOption("no-dynamic-ctx"),
        .word_timestamps = ctx.hasOption("word-timestamps"),
        .use_vad = !ctx.hasOption("no-vad"),
        .n_threads = threads,
    };

    // Warmup run
    const warm = try speech.decode.Transcriber.transcribe(a, &model, source, .{ .remove_dc = owned_pcm == null }, opts);
    warm.deinit(a);

    var best_ms = std.math.inf(f64);
    const Pair = struct { duration_ms: u32, wall_ms: f64, compute_ms: f64 };
    const paired = try a.alloc(Pair, iters);
    defer a.free(paired);
    var expanded: f64 = 0;
    var searches: f64 = 0;
    var retries: f64 = 0;
    var causes = [_]f64{ 0, 0, 0, 0, 0, 0 };
    _ = speech.tensor.thread_pool.takeInterval();
    var sum_ms: f64 = 0;
    const Stages = speech.decode.Transcriber.StageTimings;
    var best_timings = Stages{};
    var mean_timings = Stages{};
    var dur_ms: u32 = 0;
    const walls = try a.alloc(f64, iters);
    defer a.free(walls);
    var total_wall: f64 = 0;
    for (walls, 0..) |*elapsed, iteration| {
        const start = std.Io.Clock.awake.now(app.io).nanoseconds;
        const tr = try speech.decode.Transcriber.transcribe(a, &model, source, .{ .remove_dc = owned_pcm == null }, opts);
        defer tr.deinit(a);
        elapsed.* = @as(f64, @floatFromInt(std.Io.Clock.awake.now(app.io).nanoseconds - start)) / 1e6;
        total_wall += elapsed.*;
        if (iteration != 0 and tr.duration_ms != dur_ms) return error.InputDurationChanged;
        const compute = tr.timings.inference_ms;
        paired[iteration] = .{ .duration_ms = tr.duration_ms, .wall_ms = elapsed.*, .compute_ms = compute };
        if (compute < best_ms) {
            best_ms = compute;
            best_timings = tr.timings;
        }
        sum_ms += compute;
        const divisor: f64 = @floatFromInt(iters);
        expanded += @as(f64, @floatFromInt(tr.timings.expanded_passes)) / divisor;
        searches += @as(f64, @floatFromInt(tr.timings.joint_searches)) / divisor;
        retries += @as(f64, @floatFromInt(tr.timings.quality_retries)) / divisor;
        inline for (.{ "early_boundary_retries", "implausible_text_retries", "loop_retries", "expanded_sampling_schedules", "low_confidence_windows", "detached_tail_expansions" }, 0..) |name, k| causes[k] += @as(f64, @floatFromInt(@field(tr.timings, name))) / divisor;
        inline for (comptime std.meta.fieldNames(Stages)) |field| {
            if (comptime std.mem.endsWith(u8, field, "_ms")) {
                @field(mean_timings, field) += @field(tr.timings, field) / @as(@TypeOf(@field(tr.timings, field)), @floatFromInt(iters));
            }
        }
        dur_ms = tr.duration_ms;
    }
    const wall_ratios = try a.alloc(?f64, iters);
    defer a.free(wall_ratios);
    for (walls, wall_ratios) |ms, *rt| rt.* = if (dur_ms == 0) null else ms / @as(f64, @floatFromInt(dur_ms));
    std.mem.sort(f64, walls, {}, std.sort.asc(f64));
    const mean_wall = total_wall / @as(f64, @floatFromInt(iters));
    const wall_rtf = if (dur_ms == 0) null else mean_wall / @as(f64, @floatFromInt(dur_ms));
    const mean_ms = sum_ms / @as(f64, @floatFromInt(iters));
    const best_rtf = if (dur_ms > 0) best_ms / @as(f64, @floatFromInt(dur_ms)) else 0.0;
    const xrt = if (best_rtf > 0) 1.0 / best_rtf else 0.0;

    if (ctx.wantsJson()) {
        try std.json.Stringify.value(.{ .model = model.modelPresetName(), .model_spec = model_spec, .quantization = @tagName(model.d_te.qtype), .input = ctx.getArgument(0) orelse "synthetic", .iterations = iters, .warmups = 1, .beam_size = beam_size, .patience = patience, .dynamic_audio_ctx = opts.dynamic_audio_ctx, .word_timestamps = opts.word_timestamps, .vad = opts.use_vad, .input_kind = if (owned_pcm != null) @as([]const u8, "synthetic") else "file", .samples = paired, .kernel_pool = speech.tensor.thread_pool.takeInterval(), .recovery_beam = opts.recovery_beam, .compute_rtf = if (dur_ms > 0) best_rtf else null, .wall_rtf_samples = wall_ratios, .wall_rtf = wall_rtf, .wall_realtime_x = if (wall_rtf) |rt| (if (rt > 0) 1 / rt else null) else null, .best_wall_ms = walls[0], .mean_wall_ms = mean_wall, .median_wall_ms = (walls[iters / 2] + walls[(iters - 1) / 2]) / 2, .cpu = @tagName(speech.cpu.detect()), .threads = threads, .load_ms = load_ms, .duration_ms = dur_ms, .best_ms = best_ms, .mean_ms = mean_ms, .rtf = if (dur_ms > 0) best_rtf else null, .realtime_x = if (best_rtf > 0) xrt else null, .timings = best_timings, .mean_timings = .{ .expanded_passes = expanded, .joint_searches = searches, .quality_retries = retries, .early_boundary_retries = causes[0], .implausible_text_retries = causes[1], .loop_retries = causes[2], .expanded_sampling_schedules = causes[3], .low_confidence_windows = causes[4], .detached_tail_expansions = causes[5], .wall_ms = mean_timings.wall_ms, .input_ms = mean_timings.input_ms, .inference_ms = mean_timings.inference_ms, .mel_ms = mean_timings.mel_ms, .encode_ms = mean_timings.encode_ms, .cross_kv_ms = mean_timings.cross_kv_ms, .decode_ms = mean_timings.decode_ms, .align_ms = mean_timings.align_ms, .vad_ms = mean_timings.vad_ms, .diarize_ms = mean_timings.diarize_ms, .draft_ms = mean_timings.draft_ms, .retry_ms = mean_timings.retry_ms, .other_ms = mean_timings.other_ms, .expanded_ms = mean_timings.expanded_ms, .expanded_encode_ms = mean_timings.expanded_encode_ms, .expanded_decode_ms = mean_timings.expanded_decode_ms } }, .{}, app.stdout);
        try app.stdout.writeByte('\n');
    } else {
        try app.stdout.print(
            "Benchmark ({s}, cpu={s}, threads={d}, mmap={}):\n" ++
                "  elapsed:  mean {d:.2} ms, median {d:.2} ms, mean wall RTF {?d:.4}\n" ++
                "  load:     {d:.2} ms\n" ++
                "  audio:    {d:.2} s\n" ++
                "  best:     {d} ms (RTF {d:.4}, {d:.1}x real-time)\n" ++
                "  mean:     {d:.1} ms ({d} runs)\n" ++
                "  best run: mel={d:.1}ms  encode={d:.1}ms  cross_kv={d:.1}ms  decode={d:.1}ms  align={d:.1}ms\n",
            .{
                model.modelPresetName(),
                @tagName(speech.cpu.detect()),
                threads,
                model.backing == .mmap,
                mean_wall,
                (walls[iters / 2] + walls[(iters - 1) / 2]) / 2,
                wall_rtf,
                load_ms,
                @as(f64, @floatFromInt(dur_ms)) / 1000.0,
                best_ms,
                best_rtf,
                xrt,
                mean_ms,
                iters,
                best_timings.mel_ms,
                best_timings.encode_ms,
                best_timings.cross_kv_ms,
                best_timings.decode_ms,
                best_timings.align_ms,
            },
        );
    }
}

fn actionVersion(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const variant = speech.cpu.detect();
    try app.stdout.print(
        "asr {d}.{d}.{d} (cpu={s}, accelerate={}, metal={})\n",
        .{
            speech.version.major,
            speech.version.minor,
            speech.version.patch,
            @tagName(variant),
            speech.use_accelerate,
            speech.use_metal,
        },
    );
}

fn addRecognitionOptions(cmd: *cli.BaseCommand) !void {
    _ = try cmd.addOption(languageOption());
    _ = try cmd.addOption(cli.Option.init("strict-wave", "strict-wave", "Reject inconsistent WAV and RF64 headers", .bool));
    _ = try cmd.addOption(cli.Option.init("highpass", "highpass", "Apply 80 Hz DC/wind rumble high-pass filter before ASR", .bool));
    _ = try cmd.addOption(cli.Option.init("normalize", "normalize", "Normalize quiet audio loudness to -20 dBFS RMS before ASR", .bool));
    _ = try cmd.addOption(cli.Option.init("prompt", "prompt", "Initial context prompt", .string).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("hotword", "hotword", "Domain hotwords to boost, comma-separated", .string).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("hotword-boost", "hotword-boost", "Logit boost applied to --hotword continuations (default 2.5)", .float).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("vad-threshold", "vad-threshold", "Fixed minimum RMS for energy VAD (0 to 1), disables faint speech recovery", .float).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("vad-min-silence-ms", "vad-min-silence-ms", " VAD silence duration to split speech turns in ms (default 400)", .int).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("vad-speech-pad-ms", "vad-speech-pad-ms", " VAD padding added around speech spans in ms (default 200)", .int).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("track-id", "track-id", "Select an MP4 or WebM audio track ID", .int).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("seed", "seed", "Reproducible sampling seed (unsigned 64-bit, default 0)", .string).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("beam-size", "beam-size", "Zero-temperature beam width (1 = greedy)", .int).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("best-of", "best-of", "Samples per positive-temperature pass including fallback (default 1)", .int).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("patience", "patience", "Beam search patience factor (default 1.0, e.g. 2.0 explores 2x finished beams)", .float).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("temperature", "temperature", "Initial decoding temperature (default 0.0)", .float).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("repetition-penalty", "repetition-penalty", " Repetition penalty for recent text tokens (default 1.0, e.g. 1.1)", .float).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("no-speech-threshold", "no-speech-threshold", " Silence probability cutoff (default 0.6)", .float).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("compression-ratio-threshold", "compression-ratio-threshold", " Loop compression ratio threshold (default 2.4)", .float).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("logprob-threshold", "logprob-threshold", " Avg logprob fallback cutoff (default -1.0)", .float).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("threads", "threads", "Inference worker threads (default 4)", .int).withShort('t').withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("without-timestamps", "without-timestamps", "Disable decoder timestamp tokens. Word alignment still supplies cue timing", .bool));
    _ = try cmd.addOption(cli.Option.init("no-vad", "no-vad", "Disable VAD pause-aware chunking", .bool));
    _ = try cmd.addOption(cli.Option.init("no-dynamic-ctx", "no-dynamic-ctx", "Encode the full 30 s window for every chunk (small and larger multilingual models otherwise trim it to the speech plus 2 s, never under 8 s; multilingual tiny, base and large-v3-turbo always use it; English-only models trim to at least 3 s)", .bool));
    _ = try cmd.addOption(cli.Option.init("no-condition-on-prev", "no-condition-on-prev", "Disable previous-chunk prompt conditioning", .bool));
}

fn addCommonTranscribeOptions(cmd: *cli.BaseCommand) !void {
    try addRecognitionOptions(cmd);
    _ = try cmd.addArgument(cli.Argument.init("audio", "Audio file(s) (WAV/FLAC/MP3/OGG/Opus/M4A/AAC/WebM/AIFF)", .string).withVariadic(true));
    _ = try cmd.addOption(cli.Option.init("model", "model", "Whisper model path (.bin, .gguf, .safetensors) or preset alias (auto-cached!)", .string).withShort('m').withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("lora", "lora", "Optional LoRA adapter .safetensors path", .string).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("draft-model", "draft-model", "Optional draft model for lossless speculative decoding", .string).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("silero-vad", "silero-vad", "Optional Silero VAD v5 .safetensors weights", .string).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("format", "format", "Output format: txt, json, verbose_json, jsonl, md, html, srt, vtt, tsv, tsv_speakers, csv, lrc, ass", .string).withShort('f').withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("table-display-bounds", "table-display-bounds", "Include display_end_ms and redaction_continuation in CSV or TSV", .bool));
    _ = try cmd.addOption(cli.Option.init("explicit-tsv-units", "explicit-tsv-units", "Use start_ms and end_ms in TSV headers", .bool));
    _ = try cmd.addOption(cli.Option.init("markdown-hours", "markdown-hours", "Print Markdown timestamps with hours", .bool));
    _ = try cmd.addOption(cli.Option.init("max-line-width", "max-line-width", "Display cells per line in SRT, VTT and HTML captions (0 = no wrap, default 42)", .int).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("max-words-per-cue", "max-words-per-cue", "Split SRT, VTT and HTML captions into word-timed cues of at most N words (implies --word-timestamps)", .int).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("output", "output", "Write output to file instead of stdout", .string).withShort('o').withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("combined", "combined", "Save the ordered text stream with filename separators using --output", .bool));
    _ = try cmd.addOption(cli.Option.init("jsonl-envelope", "jsonl-envelope", "JSONL normally emits segments only and silence emits nothing. Include input paths and a final count for every file", .bool));
    _ = try cmd.addOption(cli.Option.init("output-dir", "output-dir", "Write per-file outputs into this directory (ideal for batch multi-file runs)", .string).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("jobs", "jobs", "Parallel files with --output-dir (default 1, capped by --threads and 16)", .int).withShort('j').withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("group-redactions", "group-redactions", "Show one segment marker per redaction while preserving the timed word masks", .bool));
    _ = try cmd.addOption(cli.Option.init("redact-spoken-digits", "redact-spoken-digits", "Recognize cued English digit sequences in selected redactions", .bool));
    _ = try cmd.addOption(cli.Option.init("redact-partial-card", "redact-partial-card", "Mask explicitly cued final four card digits", .bool));
    _ = try cmd.addOption(cli.Option.init("redact-partial-ssn", "redact-partial-ssn", "Mask explicitly cued final four SSN digits", .bool));
    _ = try cmd.addOption(cli.Option.init("redact-birth-cues-only", "redact-birth-cues-only", "By default dob masks all dates. Restrict to birth cues and include attached ISO time", .bool));
    _ = try cmd.addOption(cli.Option.init("redact-preserve-quantities", "redact-preserve-quantities", "Keep cued quantities and order or invoice identifiers", .bool));
    _ = try cmd.addOption(cli.Option.init("redact-internal-mailboxes", "redact-internal-mailboxes", "Include explicitly cued internal mailboxes", .bool));
    _ = try cmd.addOption(cli.Option.init("redact-card-codes", "redact-card-codes", "Also mask CVV or CVC after a masked card", .bool));
    _ = try cmd.addOption(cli.Option.init("redact", "redact", "PII categories to redact: email,phone,ssn,card,ip,url,dob or all", .string).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("word-timestamps", "word-timestamps", "Enable cross-attention DTW word-level timestamps", .bool));
    _ = try cmd.addOption(cli.Option.init("diarize", "diarize", "Enable acoustic speaker diarization", .bool));
    _ = try cmd.addOption(cli.Option.init("speakers", "speakers", "Speaker count. Zero enables automatic diarization. Omit both speaker options to disable labels", .int).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("live", "live", "Emit segments immediately. Live JSON uses JSON Lines and ends with a done record", .bool));
    _ = try cmd.addOption(cli.Option.init("stats", "stats", "Print timing and RTF telemetry to stderr", .bool));
}

fn buildRootCommand(allocator: std.mem.Allocator) !*cli.BaseCommand {
    const root = try cli.BaseCommand.init(allocator, "asr", "Pure-Zig speech recognition engine (Whisper/Moonshine, streaming, DTW, diarization, LoRA, OpenAI SSE)");
    _ = root.enableJson();

    const transcribe = try cli.BaseCommand.init(allocator, "transcribe", "Transcribe an audio file in any format supported by zig-audio");
    try addCommonTranscribeOptions(transcribe);
    transcribe.action_with_code = batchAction(actionTranscribe);
    _ = try root.addCommand(transcribe);

    const translate = try cli.BaseCommand.init(allocator, "translate", "Translate speech from any language into English");
    try addCommonTranscribeOptions(translate);
    translate.action_with_code = batchAction(actionTranslate);
    _ = try root.addCommand(translate);

    const detect = try cli.BaseCommand.init(allocator, "detect", "Detect spoken language with top-5 probabilities");
    _ = try detect.addArgument(cli.Argument.init("audio", "Audio file path", .string));
    _ = try detect.addOption(cli.Option.init("model", "model", "Whisper model path", .string).withShort('m').withRepeatable(true));
    _ = try detect.addOption(cli.Option.init("threads", "threads", "Worker threads", .int).withShort('t').withRepeatable(true));
    _ = try detect.addOption(cli.Option.init("strict-wave", "strict-wave", "Reject inconsistent WAV and RF64 headers", .bool));
    detect.action = actionDetect;
    _ = try root.addCommand(detect);

    const stream = try cli.BaseCommand.init(allocator, "stream", "Real-time LocalAgreement-2 streaming from raw s16le PCM (stdin or file)");
    _ = try stream.addArgument(cli.Argument.init("pcm", "Optional raw s16le PCM file (defaults to stdin)", .string).withRequired(false));
    _ = try stream.addOption(cli.Option.init("model", "model", "Whisper model path", .string).withShort('m').withRepeatable(true));
    _ = try stream.addOption(cli.Option.init("lora", "lora", "Optional LoRA adapter path", .string).withRepeatable(true));
    _ = try stream.addOption(languageOption());
    _ = try stream.addOption(cli.Option.init("rate", "rate", "Input PCM sample rate (default 16000)", .int).withRepeatable(true));
    _ = try stream.addOption(cli.Option.init("step-ms", "step-ms", "Decode step interval in ms (1..24000, default 1000)", .int).withRepeatable(true));
    _ = try stream.addOption(cli.Option.init("agreement-n", "agreement-n", "LocalAgreement-N passes required to confirm words (2..8, default 2)", .int).withRepeatable(true));
    _ = try stream.addOption(cli.Option.init("endpoint", "endpoint", "adaptive or fixed (default adaptive on English-only models). Use --silence-commit-ms 0 to disable", .string).withRepeatable(true));
    _ = try stream.addOption(cli.Option.init("silence-rms-threshold", "silence-rms-threshold", "Silence RMS in 0..1 (default 0.0001)", .string).withRepeatable(true));
    _ = try stream.addOption(cli.Option.init("silence-commit-ms", "silence-commit-ms", " Trailing silence ms that auto-commits tentative words (default 1200, 0 disables)", .int).withRepeatable(true));
    _ = try stream.addOption(cli.Option.init("lock-language", "lock-language", "Keep the first confirmed stream language", .bool));
    _ = try stream.addOption(cli.Option.init("redact-spoken-digits", "redact-spoken-digits", "Recognize cued English digit sequences in selected redactions", .bool));
    _ = try stream.addOption(cli.Option.init("redact-partial-card", "redact-partial-card", "Mask explicitly cued final four card digits", .bool));
    _ = try stream.addOption(cli.Option.init("redact-partial-ssn", "redact-partial-ssn", "Mask explicitly cued final four SSN digits", .bool));
    _ = try stream.addOption(cli.Option.init("redact-birth-cues-only", "redact-birth-cues-only", "By default dob masks all dates. Restrict to birth cues and include attached ISO time", .bool));
    _ = try stream.addOption(cli.Option.init("redact-preserve-quantities", "redact-preserve-quantities", "Keep cued quantities and order or invoice identifiers", .bool));
    _ = try stream.addOption(cli.Option.init("redact-internal-mailboxes", "redact-internal-mailboxes", "Include explicitly cued internal mailboxes", .bool));
    _ = try stream.addOption(cli.Option.init("redact-card-codes", "redact-card-codes", "Also mask CVV or CVC after a masked card", .bool));
    _ = try stream.addOption(cli.Option.init("redact", "redact", "Live PII redaction categories (email,phone,ssn,card,ip,url,dob or all)", .string).withRepeatable(true));
    _ = try stream.addOption(cli.Option.init("threads", "threads", "Worker threads", .int).withShort('t').withRepeatable(true));
    _ = try stream.addOption(cli.Option.init("force-raw", "force-raw", "Treat even a WAV signature as raw PCM", .bool));
    stream.action = actionStream;
    _ = try root.addCommand(stream);

    const serve = try cli.BaseCommand.init(allocator, "serve", "Run OpenAI-compatible HTTP/1.1 + live SSE transcription server");
    _ = try serve.addOption(cli.Option.init("model", "model", "Whisper model path", .string).withShort('m').withRepeatable(true));
    _ = try serve.addOption(cli.Option.init("lora", "lora", "Optional LoRA adapter path", .string).withRepeatable(true));
    _ = try serve.addOption(cli.Option.init("draft-model", "draft-model", "Optional draft model for speculative decoding", .string).withRepeatable(true));
    _ = try serve.addOption(cli.Option.init("silero-vad", "silero-vad", "Optional Silero VAD v5 .safetensors weights", .string).withRepeatable(true));
    _ = try serve.addOption(cli.Option.init("host", "host", "Bind IPv4 address (default 127.0.0.1)", .string).withRepeatable(true));
    _ = try serve.addOption(cli.Option.init("port", "port", "Bind TCP port (default 8080)", .int).withShort('p').withRepeatable(true));
    _ = try serve.addOption(cli.Option.init("threads", "threads", "Inference worker threads (default 4)", .int).withShort('t').withRepeatable(true));
    _ = try serve.addOption(cli.Option.init("http-threads", "http-threads", "HTTP event-loop threads (default 2)", .int).withRepeatable(true));
    _ = try serve.addOption(cli.Option.init("model-name", "model-name", "Advertised model ID for /v1/models", .string).withRepeatable(true));
    _ = try serve.addOption(cli.Option.init("api-key", "api-key", "Optional Bearer API key for auth", .string).withRepeatable(true));
    serve.action = actionServe;
    _ = try root.addCommand(serve);

    const train_cmd = try cli.BaseCommand.init(allocator, "train", "Fine-tune a native LoRA adapter (.safetensors) on custom audio+transcripts");
    _ = try train_cmd.addOption(cli.Option.init("model", "model", "Base Whisper model path", .string).withShort('m').withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("language", "language", "Default training language (en, tl, fil, ceb), overridden by the optional third TSV column", .string).withShort('l').withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("manifest", "manifest", "TSV manifest (<audio_path>\\t<transcript>)", .string).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("output", "output", "Output LoRA .safetensors path", .string).withShort('o').withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("min-active-frames", "min-active-frames", "Require this many varying 10 ms frames per training or validation row (default 0)", .int).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("cache-mb", "cache-mb", "Encoder cache MiB with --no-spec-augment (default 128, 0 disables)", .int).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("mel-cache-mb", "mel-cache-mb", "Mel cache MiB for both splits (default 64, 0 disables)", .int).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("no-spec-augment", "no-spec-augment", "Disable random masks and allow caching frozen encoder outputs", .bool));
    _ = try train_cmd.addOption(cli.Option.init("no-dynamic-ctx", "no-dynamic-ctx", "Encode the full 30 s window for every clip (by default training trims it the same way inference does)", .bool));
    _ = try train_cmd.addOption(cli.Option.init("epochs", "epochs", "Training epochs (default 5)", .int).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("rank", "rank", "LoRA rank (default 8)", .int).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("alpha", "alpha", "LoRA alpha scaling (default 16.0)", .float).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("lr", "lr", "AdamW learning rate (default 1e-3)", .float).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("threads", "threads", "Worker threads (default 2)", .int).withShort('t').withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("shuffle-seed", "shuffle-seed", "Reproducible epoch permutations", .string).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("checkpoint", "checkpoint", "Atomic epoch checkpoint path", .string).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("strict-resume", "strict-resume", "Require a checkpoint with all configuration fields", .bool));
    _ = try train_cmd.addOption(cli.Option.init("resume", "resume", "Resume a checkpoint with the same planned epochs", .string).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("validation", "validation", "Held-out TSV scored after adapter reload", .string).withRepeatable(true));
    _ = try train_cmd.addOption(cli.Option.init("allow-validation-overlap", "allow-validation-overlap", " Allow in-sample validation", .bool));
    _ = try train_cmd.addOption(cli.Option.init("paths-from-cwd", "paths-from-cwd", "Resolve relative audio paths from the working directory", .bool));
    train_cmd.action_with_code = manifestAction(actionTrain);
    _ = try root.addCommand(train_cmd);

    const eval_cmd = try cli.BaseCommand.init(allocator, "eval", "Compute OpenAI-normalized WER/CER on text pairs or a full audio manifest corpus");
    _ = try eval_cmd.addOption(cli.Option.init("ref", "ref", "Reference transcript text", .string).withRepeatable(true));
    _ = try eval_cmd.addOption(cli.Option.init("hyp", "hyp", "Hypothesis transcript text", .string).withRepeatable(true));
    _ = try eval_cmd.addOption(cli.Option.init("manifest", "manifest", "TSV manifest (<audio_path>\\t<reference>) for corpus WER/RTF eval", .string));
    _ = try eval_cmd.addOption(cli.Option.init("model", "model", "Whisper model path (for --manifest corpus eval)", .string).withShort('m').withRepeatable(true));
    _ = try eval_cmd.addOption(cli.Option.init("lora", "lora", "Optional LoRA adapter path (for --manifest corpus eval)", .string).withRepeatable(true));
    try addRecognitionOptions(eval_cmd);
    _ = try eval_cmd.addOption(cli.Option.init("report", "report", "Write per-recording results and settings to JSONL", .string).withRepeatable(true));
    _ = try eval_cmd.addOption(cli.Option.init("profile", "profile", "Scoring conventions (standard, technical, spoken with MDY dates, spoken_dmy)", .string));
    _ = try eval_cmd.addOption(cli.Option.init("contextual", "contextual", "Score English titles, years, digit strings, units, symbols and fractions in context", .bool));
    _ = try eval_cmd.addOption(cli.Option.init("join-initials", "join-initials", "Join dotted capital initials before scoring", .bool));
    _ = try eval_cmd.addOption(cli.Option.init("strict-manifest", "strict-manifest", "Reject duplicate paths with conflicting text or language", .bool));
    _ = try eval_cmd.addOption(cli.Option.init("sound-tag", "sound-tag", "Use one unbracketed tag name. Repeat to replace the default vocabulary", .string).withRepeatable(true));
    _ = try eval_cmd.addOption(cli.Option.init("ignore-sound-tags", "ignore-sound-tags", "Ignore known bracketed acoustic tags", .bool));
    _ = try eval_cmd.addOption(cli.Option.init("accents", "accents", "Accent policy (auto, strip, preserve). Auto strips for English, Filipino and Cebuano", .string).withRepeatable(true));
    _ = try eval_cmd.addOption(cli.Option.init("paths-from-cwd", "paths-from-cwd", "Resolve relative audio paths from the working directory", .bool));
    eval_cmd.action_with_code = manifestAction(actionEval);
    _ = try root.addCommand(eval_cmd);

    const models_cmd = try cli.BaseCommand.init(allocator, "models", "List, download, inspect, or quantize Whisper models");
    const models_list = try cli.BaseCommand.init(allocator, "list", "List built-in official Whisper model presets");
    models_list.action = actionModelsList;
    _ = try models_cmd.addCommand(models_list);

    const models_get = try cli.BaseCommand.init(allocator, "get", "Download a Whisper model preset or URL with SHA-256 verification");
    _ = try models_get.addArgument(cli.Argument.init("model", "Preset alias (e.g. tiny.en-q8_0, large-v3-turbo-q8_0) or URL", .string));
    _ = try models_get.addOption(cli.Option.init("output", "output", "Destination directory (default .zsr-models)", .string).withShort('o'));
    _ = try models_get.addOption(cli.Option.init("cache", "cache", "Install or replace a preset in the offline cache", .bool));
    models_get.action = actionModelsGet;
    _ = try models_cmd.addCommand(models_get);

    const models_info = try cli.BaseCommand.init(allocator, "info", "Inspect hyperparameters and alignment heads of a model file");
    _ = try models_info.addArgument(cli.Argument.init("path", "Model file path", .string));
    models_info.action = actionModelsInfo;
    _ = try models_cmd.addCommand(models_info);

    const models_quant = try cli.BaseCommand.init(allocator, "quantize", "Convert/quantize a model to GGML or GGUF v3 (f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0)");
    _ = try models_quant.addArgument(cli.Argument.init("input", "Input model path", .string));
    _ = try models_quant.addArgument(cli.Argument.init("output", "Output model path (.bin/.ggml or .gguf)", .string));
    _ = try models_quant.addOption(cli.Option.init("type", "type", "Target quantization: f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0", .string).withRepeatable(true));
    models_quant.action = actionModelsQuantize;
    _ = try models_cmd.addCommand(models_quant);

    const models_clean = try cli.BaseCommand.init(allocator, "clean", "Remove cached Whisper model files and stray .part downloads from the cache directory");
    _ = try models_clean.addOption(cli.Option.init("dry-run", "dry-run", "Preview eligible files without removing them", .bool));
    _ = try models_clean.addOption(cli.Option.init("preset", "preset", "Limit cleanup to one preset alias", .string));
    models_clean.action = actionModelsClean;
    _ = try models_cmd.addCommand(models_clean);

    const models_verify = try cli.BaseCommand.init(allocator, "verify", "Verify SHA-256 checksum and structural tensor integrity of a model file");
    _ = try models_verify.addArgument(cli.Argument.init("path", "Model file path", .string));
    _ = try models_verify.addOption(cli.Option.init("sha256", "sha256", "Expected SHA-256 hex digest", .string));
    models_verify.action = actionModelsVerify;
    _ = try models_cmd.addCommand(models_verify);
    _ = try root.addCommand(models_cmd);

    const bench_cmd = try cli.BaseCommand.init(allocator, "bench", "Benchmark model load time, RTF, and per-stage inference timings (mel/encode/cross_kv/decode)");
    _ = try bench_cmd.addArgument(cli.Argument.init("audio", "Optional audio file (uses 5s synthetic signal if omitted)", .string).withRequired(false));
    _ = try bench_cmd.addOption(cli.Option.init("model", "model", "Whisper model path or preset alias", .string).withShort('m').withRepeatable(true));
    _ = try bench_cmd.addOption(cli.Option.init("threads", "threads", "Inference worker threads (default 4)", .int).withShort('t').withRepeatable(true));
    _ = try bench_cmd.addOption(cli.Option.init("iters", "iters", "Timed benchmark iterations after warmup (default 3)", .int).withRepeatable(true));
    _ = try bench_cmd.addOption(cli.Option.init("beam-size", "beam-size", "Beam search width (default 1 = greedy)", .int).withRepeatable(true));
    _ = try bench_cmd.addOption(cli.Option.init("patience", "patience", "Beam search patience factor (default 1.0)", .float).withRepeatable(true));
    _ = try bench_cmd.addOption(cli.Option.init("word-timestamps", "word-timestamps", "Include DTW word alignment pass", .bool));
    _ = try bench_cmd.addOption(cli.Option.init("no-vad", "no-vad", "Disable VAD chunking", .bool));
    _ = try bench_cmd.addOption(cli.Option.init("no-dynamic-ctx", "no-dynamic-ctx", "Benchmark full 30s Whisper window", .bool));
    bench_cmd.action = actionBench;
    _ = try root.addCommand(bench_cmd);

    const ver_cmd = try cli.BaseCommand.init(allocator, "version", "Show version and enabled SIMD/Accelerate/Metal capabilities");
    ver_cmd.action = actionVersion;
    _ = try root.addCommand(ver_cmd);

    return root;
}

fn printHelp(out: *std.Io.Writer, raw: []const u8) !void {
    var lines = std.mem.splitScalar(u8, raw, '\n');
    var scalar = false;
    while (lines.next()) |line| {
        if (line.len < 9 or !std.mem.eql(u8, line[6..8], "--")) {
            try out.print("{s}\n", .{line});
            continue;
        }
        var end: usize = 8;
        while (end < line.len and (std.ascii.isLower(line[end]) or std.ascii.isDigit(line[end]) or line[end] == '-')) end += 1;
        const name = line[8..end];
        if (std.mem.startsWith(u8, line[end..], " <")) {
            if (std.mem.indexOfScalarPos(u8, line, end, '>')) |gt| end = gt + 1;
        }
        const additive = std.mem.eql(u8, name, "redact") or std.mem.eql(u8, name, "hotword") or std.mem.eql(u8, name, "sound-tag");
        try out.writeAll(line[0..end]);
        var col = end;
        var it = std.mem.tokenizeScalar(u8, line[end..], ' ');
        while (it.next()) |word| {
            if (!additive and std.mem.eql(u8, word, "(repeatable)")) {
                scalar = true;
                continue;
            }
            if (@max(col + 1, 32) + word.len > 80) {
                try out.writeByte('\n');
                col = 0;
            }
            const spaces = @max(1, 32 -| col);
            try out.splatByteAll(' ', spaces);
            try out.writeAll(word);
            col += spaces + word.len;
        }
        try out.writeByte('\n');
    }
    if (scalar) try out.writeAll("Repeated single values must agree. Repeatable lists accumulate entries.\n");
}
pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const raw_args = try init.minimal.args.toSlice(init.arena.allocator());
    const args: []const []const u8 = if (raw_args.len > 1) raw_args[1..] else &.{};

    var out_buf: [8192]u8 = undefined;
    var err_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(init.io, &out_buf);
    var stderr_w = std.Io.File.stderr().writer(init.io, &err_buf);

    var app = AppContext{
        .allocator = gpa,
        .io = init.io,
        .environ_map = init.environ_map,
        .stdout = &stdout_w.interface,
        .stderr = &stderr_w.interface,
    };

    const root = try buildRootCommand(gpa);
    defer {
        root.deinit();
        gpa.destroy(root);
    }

    var ver_buf: [32]u8 = undefined;
    const ver_str = std.fmt.bufPrint(&ver_buf, "{d}.{d}.{d}", .{
        speech.version.major,
        speech.version.minor,
        speech.version.patch,
    }) catch "0.1.0";

    const help = for (args) |arg| {
        if (std.mem.eql(u8, arg, "--")) break false;
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) break true;
    } else false;
    var buffer = std.Io.Writer.Allocating.init(gpa);
    defer buffer.deinit();
    const status = cli.run(gpa, root, args, .{
        .stdout = if (help) &buffer.writer else &stdout_w.interface,
        .stderr = &stderr_w.interface,
        .version = ver_str,
        .user_data = &app,
    });
    if (help) {
        try printHelp(&stdout_w.interface, buffer.written());
        try stdout_w.interface.flush();
    }
    return status;
}

test "buildRootCommand constructs CLI tree cleanly" {
    const a = std.testing.allocator;
    const root = try buildRootCommand(a);
    defer {
        root.deinit();
        a.destroy(root);
    }
    try std.testing.expect(root.subcommands.items.len >= 9);
}

var cli_language_probe: ?[]const u8 = null;
fn probeRecognitionLanguage(ctx: *cli.BaseCommand.ParseContext) !void {
    const opts = try recognitionOptions(ctx);
    try speech.decode.decoder.validateLanguageFor(speech.model.tokenizer.SpecialTokens.fromVocabSize(51_866), opts.language, .transcribe);
    cli_language_probe = opts.language;
}
fn probeLanguageOption(ctx: *cli.BaseCommand.ParseContext) !void {
    const lang = ctx.getOption("language");
    try speech.decode.decoder.validateLanguageFor(speech.model.tokenizer.SpecialTokens.fromVocabSize(51_866), lang, .transcribe);
    cli_language_probe = lang;
}

test "CLI -l and --language accept Philippine aliases on transcribe, stream and train" {
    const a = std.testing.allocator;
    // The full command tree also links the HTTP server. Build the same
    // option sets here so this test stays independent of the server.
    const root = try cli.BaseCommand.init(a, "asr", "test");
    defer {
        root.deinit();
        a.destroy(root);
    }
    const transcribe = try cli.BaseCommand.init(a, "transcribe", "test");
    try addCommonTranscribeOptions(transcribe);
    transcribe.action = probeRecognitionLanguage;
    _ = try root.addCommand(transcribe);
    const stream = try cli.BaseCommand.init(a, "stream", "test");
    _ = try stream.addOption(languageOption());
    stream.action = probeLanguageOption;
    _ = try root.addCommand(stream);
    const train = try cli.BaseCommand.init(a, "train", "test");
    _ = try train.addOption(languageOption());
    train.action = probeLanguageOption;
    _ = try root.addCommand(train);
    var sink: [4096]u8 = undefined;
    var out: std.Io.Writer = .fixed(&sink);
    var err_sink: [4096]u8 = undefined;
    var err: std.Io.Writer = .fixed(&err_sink);
    for ([_][]const u8{ "fil", "filipino", "tl-PH", "fil-PH", "tagalog", "en-PH", "english", "ceb", "cebuano", "bisaya", "visayan", "ceb-PH", "taglish", "bislish", "tl,en" }) |lang| {
        for ([_][]const u8{ "transcribe", "stream", "train" }) |cmd| {
            // Training conditions each row on one language token.
            if (std.mem.eql(u8, cmd, "train") and std.mem.indexOfScalar(u8, lang, ',') != null) continue;
            for ([_][]const u8{ "-l", "--language" }) |flag| {
                cli_language_probe = null;
                out.end = 0;
                err.end = 0;
                const args: []const []const u8 = if (std.mem.eql(u8, cmd, "transcribe")) &.{ cmd, flag, lang, "clip.wav" } else &.{ cmd, flag, lang };
                const code = cli.run(a, root, args, .{ .stdout = &out, .stderr = &err });
                std.testing.expectEqual(@as(u8, 0), code) catch |e| {
                    std.debug.print("{s} {s} {s}: {s}\n", .{ cmd, flag, lang, err.buffered() });
                    return e;
                };
                try std.testing.expectEqualStrings(lang, cli_language_probe.?);
            }
        }
    }
    cli_language_probe = null;
    try std.testing.expectEqual(@as(u8, 1), cli.run(a, root, &.{ "transcribe", "-l", "cebu", "clip.wav" }, .{ .stdout = &out, .stderr = &err }));
    try std.testing.expect(cli_language_probe == null);
    for ([_][]const u8{ "en", "en-PH", "English", "eng", "auto" }) |lang| try std.testing.expect(englishOnlyLanguage(lang));
    for ([_][]const u8{ "fil", "ceb", "tl,en", "" }) |lang| try std.testing.expect(!englishOnlyLanguage(lang));
}
