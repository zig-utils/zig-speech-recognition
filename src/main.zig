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
};

fn getApp(ctx: *cli.BaseCommand.ParseContext) *AppContext {
    return @ptrCast(@alignCast(ctx.user_data.?));
}

fn parseRedactList(a: std.mem.Allocator, ctx: *cli.BaseCommand.ParseContext) ![]speech.decode.redact.RedactCategory {
    const s = ctx.getOption("redact") orelse return a.alloc(speech.decode.redact.RedactCategory, 0);
    return speech.decode.redact.RedactCategory.parseList(a, s) catch |err| {
        var buf: [160]u8 = undefined;
        ctx.setDiagnostic(speech.decode.redact.RedactCategory.diagnostic(s, &buf, err));
        return err;
    };
}

fn parseHotwordList(a: std.mem.Allocator, values: []const []const u8) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(a);
    for (values) |v| {
        var it = std.mem.tokenizeAny(u8, v, ",;\n");
        while (it.next()) |tok| {
            const tr = std.mem.trim(u8, tok, " \t\r");
            if (tr.len > 0) try out.append(a, tr);
        }
    }
    return out.toOwnedSlice(a);
}

fn audioInput(app: *const AppContext, path: []const u8) speech.audio.ingest.Source {
    const env = app.environ_map;
    const temp_dir = env.get("TMPDIR") orelse if (@import("builtin").os.tag == .windows) env.get("TEMP") orelse env.get("TMP") else null;
    if (std.mem.eql(u8, path, "-")) return .{ .pipe = .{ .file = std.Io.File.stdin(), .io = app.io, .temp_dir = temp_dir } };
    return .{ .file = .{ .io = app.io, .path = path, .temp_dir = temp_dir } };
}

fn audioDiagnostic(ctx: *cli.BaseCommand.ParseContext, err: anyerror) anyerror {
    switch (err) {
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
    return cli.Option.init("language", "language", "Language code, name or BCP-47 tag (en, tl, fil-PH, ceb, en-PH), a candidate list such as tl,en, or omit for auto", .string).withShort('l');
}

/// English-only decoders accept `auto` and any spelling of English, such as `en-PH`.
fn englishOnlyLanguage(lang: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(lang, "auto")) return true;
    const resolved = speech.model.tokenizer.resolveLanguage(lang) orelse return false;
    return std.mem.eql(u8, resolved.code, "en");
}

fn recognitionOptions(ctx: *cli.BaseCommand.ParseContext) !speech.TranscribeOptions {
    const threads: usize = if (ctx.getOption("threads")) |ts|
        std.fmt.parseInt(usize, ts, 10) catch return error.InvalidArgument
    else
        4;
    const beam_size: usize = if (ctx.getOption("beam-size")) |bs|
        std.fmt.parseInt(usize, bs, 10) catch return error.InvalidArgument
    else
        1;
    const best_of: usize = if (ctx.getOption("best-of")) |bo|
        std.fmt.parseInt(usize, bo, 10) catch return error.InvalidArgument
    else
        1;
    const patience: f32 = if (ctx.getOption("patience")) |pt|
        std.fmt.parseFloat(f32, pt) catch return error.InvalidArgument
    else
        1.0;
    const temperature: f32 = if (ctx.getOption("temperature")) |ts|
        std.fmt.parseFloat(f32, ts) catch return error.InvalidArgument
    else
        0.0;
    const repetition_penalty: f32 = if (ctx.getOption("repetition-penalty")) |rp|
        std.fmt.parseFloat(f32, rp) catch return error.InvalidArgument
    else
        1.0;
    const hotword_boost: f32 = if (ctx.getOption("hotword-boost")) |hb|
        std.fmt.parseFloat(f32, hb) catch return error.InvalidArgument
    else
        2.5;
    var vad_opts = speech.audio.vad.VadOptions{};
    if (ctx.getOption("vad-min-silence-ms")) |ms| {
        vad_opts.min_silence_ms = std.fmt.parseInt(u32, ms, 10) catch return error.InvalidArgument;
    }
    if (ctx.getOption("vad-speech-pad-ms")) |ms| {
        vad_opts.speech_pad_ms = std.fmt.parseInt(u32, ms, 10) catch return error.InvalidArgument;
    }
    const no_speech_th: f32 = if (ctx.getOption("no-speech-threshold")) |ns|
        std.fmt.parseFloat(f32, ns) catch return error.InvalidArgument
    else
        0.6;
    const comp_th: f32 = if (ctx.getOption("compression-ratio-threshold")) |ct|
        std.fmt.parseFloat(f32, ct) catch return error.InvalidArgument
    else
        2.4;
    const lp_th: f32 = if (ctx.getOption("logprob-threshold")) |lt|
        std.fmt.parseFloat(f32, lt) catch return error.InvalidArgument
    else
        -1.0;
    try speech.decode.decoder.validateSchedule(beam_size, best_of, patience, temperature, true);
    if (threads == 0) return error.InvalidArgument;
    for ([_]f32{ repetition_penalty, hotword_boost, no_speech_th, comp_th, lp_th }) |x| if (!std.math.isFinite(x)) return error.InvalidArgument;
    return .{
        .language = ctx.getOption("language"),
        .prompt = ctx.getOption("prompt"),
        .hotword_boost = hotword_boost,
        .beam_size = beam_size,
        .best_of = best_of,
        .seed = try std.fmt.parseInt(u64, ctx.getOption("seed") orelse "0", 10),
        .patience = patience,
        .repetition_penalty = repetition_penalty,
        .temperature = temperature,
        .compression_ratio_threshold = comp_th,
        .logprob_threshold = lp_th,
        .no_speech_threshold = no_speech_th,
        .without_timestamps = ctx.hasOption("without-timestamps"),
        .use_vad = !ctx.hasOption("no-vad"),
        .vad = vad_opts,
        .dynamic_audio_ctx = !ctx.hasOption("no-dynamic-ctx"),
        .condition_on_previous_text = !ctx.hasOption("no-condition-on-prev"),
        .n_threads = @min(threads, speech.tensor.thread_pool.MaxWorkers),
    };
}

fn preprocessOptions(ctx: *cli.BaseCommand.ParseContext) !speech.audio.ingest.PreprocessOptions {
    const track = if (ctx.getOption("track-id")) |v| try std.fmt.parseInt(u64, v, 10) else null;
    if (track == 0) return error.InvalidArgument;
    return .{ .track_id = track, .remove_dc = true, .highpass_80hz = ctx.hasOption("highpass"), .normalize_rms = ctx.hasOption("normalize") };
}

fn liveCallback(writer: *std.Io.Writer, enabled: bool) ?speech.decode.Transcriber.SegmentCallback {
    if (!enabled) return null;
    return .{ .ctx = writer, .write = struct {
        fn onSeg(raw: *anyopaque, seg: *const speech.Segment) !void {
            const w: *std.Io.Writer = @ptrCast(@alignCast(raw));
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
    const app = getApp(ctx);
    const a = app.allocator;

    const arg_count = ctx.getArgumentCount();
    if (arg_count == 0) {
        ctx.setDiagnostic("missing required <audio> file path");
        return error.MissingArgument;
    }

    const model_path = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path or preset alias>");
        return error.MissingOption;
    };

    const fmt_str = ctx.getOption("format") orelse if (ctx.wantsJson()) "verbose_json" else "txt";
    const out_fmt = speech.OutputFormat.fromName(fmt_str) orelse {
        ctx.setDiagnostic("unsupported --format (use txt, json, verbose_json, jsonl, md, html, srt, vtt, tsv, csv, lrc, or ass)");
        return error.InvalidFormat;
    };

    const jobs = if (ctx.getOption("jobs")) |value| try std.fmt.parseInt(usize, value, 10) else 1;
    if (jobs == 0) return error.InvalidJobCount;
    if (arg_count > 1 and ctx.getOption("output") != null) {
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
                const key = try std.ascii.allocLowerString(a, std.fs.path.stem(std.fs.path.basename(path)));
                errdefer a.free(key);
                if (stems.contains(key)) {
                    ctx.setDiagnostic("Inputs with the same filename stem would overwrite one output");
                    return error.ConflictingOutputs;
                }
                try stems.put(key, {});
            }
        }
    }

    // Auto-detect Moonshine `.safetensors` checkpoints and dispatch directly to the variable-length
    // Moonshine waveform engine (no 30s padding overhead!).
    if (std.mem.endsWith(u8, model_path, ".safetensors")) {
        if (try maybeRunMoonshineTranscribe(app, ctx, model_path, out_fmt, arg_count, task)) return;
    }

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
    const redact_cats = try parseRedactList(a, ctx);
    defer a.free(redact_cats);

    const num_speakers: usize = if (ctx.getOption("speakers")) |sp_s|
        std.fmt.parseInt(usize, sp_s, 10) catch 0
    else
        0;

    const out_dir = ctx.getOption("output-dir");
    const live_out = ctx.hasOption("live") and ctx.getOption("output") == null and out_dir == null;
    const seg_cb = liveCallback(app.stdout, live_out);

    const max_line_width: usize = if (ctx.getOption("max-line-width")) |mlw|
        std.fmt.parseInt(usize, mlw, 10) catch 42
    else
        42;
    const max_words_per_cue: usize = if (ctx.getOption("max-words-per-cue")) |mwc|
        std.fmt.parseInt(usize, mwc, 10) catch 0
    else
        0;

    var opts = try recognitionOptions(ctx);
    opts.task = task;
    opts.hotwords = hotwords;
    opts.word_timestamps = ctx.hasOption("word-timestamps") or out_fmt == .ass or max_words_per_cue > 0;
    opts.diarize = ctx.hasOption("diarize") or num_speakers > 0;
    opts.diarize_opts = .{ .num_speakers = num_speakers };
    opts.redact = redact_cats;
    opts.silero_vad = if (silero_opt) |*sv| sv else null;
    opts.draft_model = if (draft_opt) |*dm| dm else null;
    opts.segment_cb = seg_cb;
    opts.callback_only = live_out;
    const threads = opts.n_threads;
    const pre_opts = try preprocessOptions(ctx);

    const render_opts = speech.formats.RenderOptions{
        .max_line_width = max_line_width,
        .max_words_per_cue = max_words_per_cue,
    };

    // Parallel multi-file batch mode (`--jobs N --output-dir <dir>`): shares ONE immutable mmap'd
    // model across worker threads with zero extra model RAM!
    if (jobs > 1 and arg_count > 1 and out_dir != null and !live_out) {
        const odir = out_dir.?;
        try std.Io.Dir.cwd().createDirPath(app.io, odir);
        const paths = try a.alloc([]const u8, arg_count);
        defer a.free(paths);
        for (0..arg_count) |ai| paths[ai] = ctx.getArgument(ai) orelse "";

        const n_workers = @min(jobs, @min(arg_count, @as(usize, 16)));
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
        };
        var bctx = BatchCtx{
            .a = std.heap.smp_allocator,
            .io = app.io,
            .model = &model,
            .paths = paths,
            .failures = failures,
            .odir = odir,
            .out_fmt = out_fmt,
            .opts = worker_opts,
            .pre_opts = pre_opts,
            .render_opts = render_opts,
        };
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
                    std.Io.Dir.cwd().writeFile(bc.io, .{ .sub_path = dest, .data = rendered }) catch |err| {
                        bc.failures[idx] = .{ .stage = "write", .err = err };
                    };
                }
            }
        }.exec;

        var handles: [16]?std.Thread = @splat(null);
        for (0..n_workers - 1) |wi| {
            handles[wi] = std.Thread.spawn(.{}, runWorker, .{&bctx}) catch null;
        }
        runWorker(&bctx);
        for (handles[0 .. n_workers - 1]) |h_opt| {
            if (h_opt) |th| th.join();
        }
        var failed = false;
        for (failures, paths) |failure, path| {
            if (failure) |f| {
                failed = true;
                try app.stderr.print("{s} ({s}) {s}\n", .{ path, f.stage, @errorName(f.err) });
            }
        }
        if (failed) return error.BatchFailed;
        return;
    }

    for (0..arg_count) |ai| {
        const audio_path = ctx.getArgument(ai) orelse continue;
        const input = audioInput(app, audio_path);

        const transcript = speech.decode.Transcriber.transcribe(a, &model, input, pre_opts, opts) catch |err| return audioDiagnostic(ctx, err);
        defer transcript.deinit(a);

        if (!live_out) {
            const rendered = try speech.formats.renderWithOptions(a, transcript, out_fmt, render_opts);
            defer a.free(rendered);

            if (out_dir) |odir| {
                try std.Io.Dir.cwd().createDirPath(app.io, odir);
                const base = std.fs.path.basename(audio_path);
                const stem = std.fs.path.stem(base);
                const fname = try std.fmt.allocPrint(a, "{s}.{s}", .{ stem, out_fmt.fileExtension() });
                defer a.free(fname);
                const dest = try std.fs.path.join(a, &.{ odir, fname });
                defer a.free(dest);
                try std.Io.Dir.cwd().writeFile(app.io, .{ .sub_path = dest, .data = rendered });
            } else if (ctx.getOption("output")) |out_path| {
                if (std.fs.path.dirname(out_path)) |dir| {
                    if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(app.io, dir);
                }
                try std.Io.Dir.cwd().writeFile(app.io, .{ .sub_path = out_path, .data = rendered });
            } else {
                if (arg_count > 1 and out_fmt == .txt) {
                    try app.stdout.print("=== {s} ===\n", .{audio_path});
                }
                try app.stdout.writeAll(rendered);
            }
        }

        if (ctx.hasOption("stats")) {
            try app.stderr.print(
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
    if (task != .transcribe) {
        ctx.setDiagnostic("Moonshine supports transcription only");
        return error.UnsupportedTask;
    }
    if (ctx.getOption("language")) |lang| {
        if (!englishOnlyLanguage(lang)) {
            ctx.setDiagnostic("This Moonshine decoder supports English only");
            return error.UnsupportedLanguage;
        }
    }
    if (ctx.hasOption("word-timestamps") or ctx.hasOption("diarize") or ctx.hasOption("speakers") or ctx.hasOption("max-words-per-cue")) {
        ctx.setDiagnostic("Moonshine has segment timestamps only and cannot assign speaker labels");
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
    const cats = try parseRedactList(a, ctx);
    defer a.free(cats);
    var redactor = try speech.decode.redact.Redactor.init(a, cats);
    defer redactor.deinit();

    const threads = try std.fmt.parseInt(usize, ctx.getOption("threads") orelse "4", 10);
    if (threads == 0) return error.InvalidArgument;
    const max_line_width: usize = if (ctx.getOption("max-line-width")) |mlw| std.fmt.parseInt(usize, mlw, 10) catch 42 else 42;
    const max_words_per_cue: usize = if (ctx.getOption("max-words-per-cue")) |mwc| std.fmt.parseInt(usize, mwc, 10) catch 0 else 0;
    const out_dir = ctx.getOption("output-dir");
    const live = ctx.hasOption("live") and ctx.getOption("output") == null and out_dir == null;
    const pre_opts = try preprocessOptions(ctx);
    const render_opts = speech.formats.RenderOptions{
        .max_line_width = max_line_width,
        .max_words_per_cue = max_words_per_cue,
    };

    for (0..arg_count) |ai| {
        const audio_path = ctx.getArgument(ai) orelse continue;
        const input = audioInput(app, audio_path);

        const t0 = std.Io.Clock.awake.now(app.io).nanoseconds;
        const recording = ms.transcribeSource(a, input, pre_opts, ms.cfg.bos, ms.cfg.eos, ms.cfg.max_positions, threads, .{
            .callback = liveCallback(app.stdout, live),
            .callback_only = live,
            .redactor = if (cats.len == 0) null else &redactor,
        }) catch |err| return audioDiagnostic(ctx, err);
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

        var lang_buf = [_]u8{ 'e', 'n' };
        const transcript = speech.Transcript{
            .text = text,
            .language = &lang_buf,
            .language_prob = 1.0,
            .duration_ms = dur_ms,
            .processing_ms = proc_ms,
            .rtf = rtf,
            .segments = segments,
        };

        if (!live) {
            const rendered = try speech.formats.renderWithOptions(a, transcript, out_fmt, render_opts);
            defer a.free(rendered);

            if (out_dir) |odir| {
                try std.Io.Dir.cwd().createDirPath(app.io, odir);
                const base = std.fs.path.basename(audio_path);
                const stem = std.fs.path.stem(base);
                const fname = try std.fmt.allocPrint(a, "{s}.{s}", .{ stem, out_fmt.fileExtension() });
                defer a.free(fname);
                const dest = try std.fs.path.join(a, &.{ odir, fname });
                defer a.free(dest);
                try std.Io.Dir.cwd().writeFile(app.io, .{ .sub_path = dest, .data = rendered });
            } else if (ctx.getOption("output")) |out_path| {
                if (std.fs.path.dirname(out_path)) |dir| {
                    if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(app.io, dir);
                }
                try std.Io.Dir.cwd().writeFile(app.io, .{ .sub_path = out_path, .data = rendered });
            } else {
                if (arg_count > 1 and out_fmt == .txt) {
                    try app.stdout.print("=== {s} ===\n", .{audio_path});
                }
                try app.stdout.writeAll(rendered);
            }
        }

        if (ctx.hasOption("stats")) {
            try app.stderr.print(
                "[asr] {s} arch=moonshine dur={d}ms proc={d}ms rtf={d:.3}\n",
                .{ audio_path, dur_ms, proc_ms, rtf },
            );
        }
    }
    return true;
}

fn actionTranscribe(ctx: *cli.BaseCommand.ParseContext) !void {
    return runTranscribeOrTranslate(ctx, .transcribe);
}

fn actionTranslate(ctx: *cli.BaseCommand.ParseContext) !void {
    return runTranscribeOrTranslate(ctx, .translate);
}

fn actionDetect(ctx: *cli.BaseCommand.ParseContext) !void {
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
    const threads = try std.fmt.parseInt(usize, ctx.getOption("threads") orelse "4", 10);
    if (threads == 0) return error.InvalidArgument;

    var model = try speech.model.hub.loadModelSpec(a, app.io, model_path, app.environ_map, app.stderr);
    defer model.deinit(a);
    const input = audioInput(app, audio_path);
    const head = input.prefix(a, 30 * 16000) catch |err| return audioDiagnostic(ctx, err);
    defer a.free(head);

    const probs = try speech.model.Engine.detectLanguagePcm(a, &model, head, threads);
    defer a.free(probs);

    const top_k = @min(probs.len, 5);
    if (ctx.wantsJson()) {
        try app.stdout.writeAll("{\"languages\":[");
        for (probs[0..top_k], 0..) |lp, i| {
            if (i > 0) try app.stdout.writeByte(',');
            try app.stdout.print("{{\"code\":\"{s}\",\"probability\":{d:.4}}}", .{ lp.code, lp.prob });
        }
        try app.stdout.writeAll("]}\n");
    } else {
        for (probs[0..top_k]) |lp| {
            try app.stdout.print("{s}\t{d:.2}%\n", .{ lp.code, lp.prob * 100.0 });
        }
    }
}

fn actionStream(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    const model_path = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path>");
        return error.MissingOption;
    };
    const sample_rate: u32 = if (ctx.getOption("rate")) |rs| try std.fmt.parseInt(u32, rs, 10) else 16_000;
    if (sample_rate == 0) return error.InvalidAudioFormat;
    const step_ms: u32 = if (ctx.getOption("step-ms")) |ss| try std.fmt.parseInt(u32, ss, 10) else 1000;
    const agreement_n: usize = if (ctx.getOption("agreement-n")) |an| try std.fmt.parseInt(usize, an, 10) else 2;
    if (step_ms == 0 or step_ms > 24000 or agreement_n < 2 or agreement_n > 8) {
        ctx.setDiagnostic("expected --step-ms 1..24000 and --agreement-n 2..8");
        return error.InvalidArgument;
    }
    const silence_commit_ms: u32 = if (ctx.getOption("silence-commit-ms")) |sc| try std.fmt.parseInt(u32, sc, 10) else 1200;
    const threads = try std.fmt.parseInt(usize, ctx.getOption("threads") orelse "4", 10);
    if (threads == 0) return error.InvalidArgument;
    const redact_cats = try parseRedactList(a, ctx);
    defer a.free(redact_cats);

    var model = try loadModelWithOptionalLora(app, model_path, ctx.getOption("lora"));
    defer model.deinit(a);

    try speech.decode.decoder.validateLanguage(&model, ctx.getOption("language"), .transcribe);
    if (step_ms > @as(u32, model.hparams.n_audio_ctx) * 20) return error.InvalidArgument;
    var session = speech.StreamSession.init(a, &model, .{
        .step_ms = step_ms,
        .agreement_n = agreement_n,
        .silence_commit_ms = silence_commit_ms,
        .redact = redact_cats,
        .decode = .{
            .language = ctx.getOption("language"),
            .without_timestamps = true,
            .temperature_fallback = false,
            .n_threads = threads,
        },
    });
    defer session.deinit();

    // Stream raw s16le mono PCM chunks from stdin (or an optional file path argument)
    const stdin_file = if (ctx.getArgument(0)) |path|
        try std.Io.Dir.cwd().openFile(app.io, path, .{})
    else
        std.Io.File.stdin();
    defer if (ctx.getArgument(0) != null) stdin_file.close(app.io);

    var pcm: speech.audio.ingest.PcmStream = .{};
    defer pcm.deinit(a);
    var previous: std.ArrayList(u8) = .empty;
    defer previous.deinit(a);
    var previous_scalar: ?u21 = null;
    var chunk: [8192]u8 = undefined;
    while (true) {
        const n = stdin_file.readStreaming(app.io, &.{chunk[0..]}) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) break;
        const upd = try session.pushS16(&pcm, chunk[0..n], sample_rate, 1);
        defer upd.deinit(a);
        if (upd.confirmed_text.len == 0 and (!ctx.wantsJson() or std.mem.eql(u8, previous.items, upd.tentative_text))) continue;
        try writeStreamUpdate(app, &previous_scalar, upd, ctx.wantsJson(), false);
        previous.clearRetainingCapacity();
        try previous.appendSlice(a, upd.tentative_text);
    }
    const tail = try pcm.finish(a);
    defer a.free(tail);
    const last = try session.flushWithPcm(tail);
    defer last.deinit(a);
    try writeStreamUpdate(app, &previous_scalar, last, ctx.wantsJson(), true);
}

fn writeStreamUpdate(app: *const AppContext, previous_scalar: *?u21, upd: speech.StreamUpdate, json: bool, final: bool) !void {
    const a = app.allocator;
    if (json) {
        var jb: std.ArrayList(u8) = .empty;
        defer jb.deinit(a);
        try jb.appendSlice(a, "{\"confirmed\":");
        try speech.formats.appendJsonStr(a, &jb, upd.confirmed_text);
        try jb.appendSlice(a, ",\"tentative\":");
        try speech.formats.appendJsonStr(a, &jb, upd.tentative_text);
        try jb.print(a, ",\"final\":{},\"cursor_ms\":{d}}}\n", .{ final, upd.audio_cursor_ms });
        try app.stdout.writeAll(jb.items);
    } else {
        if (speech.unicode.joinAfter(previous_scalar.*, upd.confirmed_text)) try app.stdout.writeByte(' ');
        try app.stdout.writeAll(upd.confirmed_text);
        if (upd.confirmed_text.len > 0) previous_scalar.* = speech.unicode.lastScalar(upd.confirmed_text);
        if (final) try app.stdout.writeByte('\n');
    }
    try app.stdout.flush();
}

fn actionServe(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    const model_path = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path>");
        return error.MissingOption;
    };
    const host_str = ctx.getOption("host") orelse "127.0.0.1";
    const port: u16 = if (ctx.getOption("port")) |ps| std.fmt.parseInt(u16, ps, 10) catch 8080 else 8080;
    const threads = try std.fmt.parseInt(usize, ctx.getOption("threads") orelse "4", 10);
    if (threads == 0) return error.InvalidArgument;
    const http_threads: usize = if (ctx.getOption("http-threads")) |ts| std.fmt.parseInt(usize, ts, 10) catch 2 else 2;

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

    // Sleep until terminated by SIGINT/SIGTERM
    while (true) {
        try app.io.sleep(.fromMilliseconds(1000), .awake);
    }
}

fn actionTrain(ctx: *cli.BaseCommand.ParseContext) !void {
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

    const epochs: usize = if (ctx.getOption("epochs")) |e| try std.fmt.parseInt(usize, e, 10) else 5;
    const rank: usize = if (ctx.getOption("rank")) |r| try std.fmt.parseInt(usize, r, 10) else 8;
    const alpha: f32 = if (ctx.getOption("alpha")) |al| try std.fmt.parseFloat(f32, al) else 16.0;
    const lr: f32 = if (ctx.getOption("lr")) |l| try std.fmt.parseFloat(f32, l) else 1e-3;
    const threads: usize = if (ctx.getOption("threads")) |t| try std.fmt.parseInt(usize, t, 10) else 2;

    try speech.tensor.Tensor.LoraAdapter.validate(rank, alpha);
    var model = try speech.model.hub.loadModelSpec(a, app.io, model_path, app.environ_map, app.stderr);
    defer model.deinit(a);

    const manifest_bytes = try std.Io.Dir.cwd().readFileAlloc(app.io, manifest_path, a, .limited(16 * 1024 * 1024));
    defer a.free(manifest_bytes);

    var samples: std.ArrayList(speech.train.Trainer.TrainSample) = .empty;
    defer {
        for (samples.items) |sample| a.free(sample.tokens);
        samples.deinit(a);
    }
    const sp = model.tokenizer.special;
    const frames = @as(usize, model.hparams.n_audio_ctx) * 2;
    var lines = std.mem.splitScalar(u8, manifest_bytes, '\n');
    var line_no: usize = 0;
    while (lines.next()) |raw| {
        line_no += 1;
        const line = std.mem.trim(u8, raw, " \r");
        if (line.len == 0 or line[0] == '#') continue;
        errdefer app.stderr.print("Invalid training row at {s}:{d}\n", .{ manifest_path, line_no }) catch {};
        var fields = std.mem.splitScalar(u8, line, '\t');
        const apath = std.mem.trim(u8, fields.next().?, " ");
        const ref_txt = std.mem.trim(u8, fields.next() orelse return error.MissingTranscript, " ");
        const language = std.mem.trim(u8, fields.next() orelse ctx.getOption("language") orelse "en", " ");
        if (fields.next() != null or apath.len == 0 or ref_txt.len == 0) return error.InvalidTrainingRow;

        const encoded = try model.tokenizer.encode(a, ref_txt);
        defer a.free(encoded);
        var toks: std.ArrayList(u32) = .empty;
        defer toks.deinit(a);
        try toks.append(a, sp.sot);
        if (sp.is_multilingual) {
            try toks.append(a, sp.languageToken(language) orelse return error.UnsupportedLanguage);
            try toks.append(a, sp.transcribe);
        } else if (!englishOnlyLanguage(language) or std.ascii.eqlIgnoreCase(language, "auto")) return error.UnsupportedLanguage;
        try toks.append(a, sp.no_timestamps);
        const loss_start = toks.items.len - 1;
        try toks.appendSlice(a, encoded);
        if (toks.items.len > model.hparams.n_text_ctx) return error.TextTooLong;
        try toks.append(a, sp.eot);

        // Validate all rows before any optimizer step. Reload one clip per step.
        const mono = try speech.audio.ingest.loadMono16kFromFile(a, app.io, apath, .{});
        defer mono.deinit(a);
        if (mono.samples.len == 0 or mono.samples.len > frames * speech.audio.mel.HOP_LENGTH) return error.InvalidAudioLength;
        try samples.ensureUnusedCapacity(a, 1);
        samples.appendAssumeCapacity(.{ .source = .{ .io = app.io, .path = apath }, .n_mel_frames = frames, .tokens = try toks.toOwnedSlice(a), .loss_start_idx = loss_start });
    }

    if (samples.items.len == 0) {
        ctx.setDiagnostic("no valid <audio>\\t<transcript> rows found in manifest");
        return error.InvalidArgument;
    }

    const metrics = try speech.train.Trainer.trainLora(a, &model, samples.items, .{
        .rank = rank,
        .alpha = alpha,
        .learning_rate = lr,
        .epochs = epochs,
        .spec_augment = !ctx.hasOption("no-spec-augment"),
        .dynamic_audio_ctx = !ctx.hasOption("no-dynamic-ctx"),
        .n_threads = threads,
    });

    const blob = try speech.train.Trainer.saveLoraSafetensors(a, &model, alpha);
    defer a.free(blob);
    if (std.fs.path.dirname(out_path)) |dir| {
        if (dir.len > 0) try std.Io.Dir.cwd().createDirPath(app.io, dir);
    }
    try std.Io.Dir.cwd().writeFile(app.io, .{ .sub_path = out_path, .data = blob });

    try app.stdout.print(
        "Trained LoRA adapter (rank={d}, alpha={d:.1}, epochs={d}, samples={d}, example_loss={d:.4}, token_loss={d:.4}, supervised_tokens={d}) -> {s} ({d} bytes)\n",
        .{ rank, alpha, metrics.epoch, samples.items.len, metrics.avg_loss, metrics.token_loss, metrics.supervised_tokens, out_path, blob.len },
    );
}

fn actionEval(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;

    const scoring = speech.eval.Options{ .language = ctx.getOption("language"), .accents = if (ctx.getOption("accents")) |v| std.meta.stringToEnum(@FieldType(speech.eval.Options, "accents"), v) orelse return error.InvalidArgument else .auto };

    // Corpus benchmark mode: `--manifest <tsv> -m <model>` evaluates real WER/CER/RTF across files!
    if (ctx.getOption("manifest")) |manifest_path| {
        const model_path = ctx.getOption("model") orelse {
            ctx.setDiagnostic("corpus eval requires --model / -m <path> alongside --manifest");
            return error.MissingOption;
        };
        var options = try recognitionOptions(ctx);
        const hotwords = try parseHotwordList(a, ctx.getOptionValues("hotword"));
        defer a.free(hotwords);
        options.hotwords = hotwords;
        const pre = try preprocessOptions(ctx);
        var report = if (ctx.getOption("report")) |path| try std.Io.Dir.cwd().createFileAtomic(app.io, path, .{ .replace = true }) else null;
        defer if (report) |*file| file.deinit(app.io);
        var buf: [16384]u8 = undefined;
        var writer = if (report) |file| file.file.writer(app.io, &buf) else null;
        var model = try loadModelWithOptionalLora(app, model_path, ctx.getOption("lora"));
        defer model.deinit(a);

        const manifest_bytes = try std.Io.Dir.cwd().readFileAlloc(app.io, manifest_path, a, .limited(16 * 1024 * 1024));
        defer a.free(manifest_bytes);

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

        var lines = std.mem.splitScalar(u8, manifest_bytes, '\n');
        while (lines.next()) |raw_line| {
            line_no += 1;
            const line = std.mem.trim(u8, raw_line, " \r");
            if (line.len == 0 or line[0] == '#') continue;
            errdefer app.stderr.print("Invalid evaluation row at {s}:{d}\n", .{ manifest_path, line_no }) catch {};
            const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return error.MissingReferenceColumn;
            const apath = std.mem.trim(u8, line[0..tab], " \t");
            const ref_txt = std.mem.trim(u8, line[tab + 1 ..], " \t");
            if (apath.len == 0 or std.mem.indexOfScalar(u8, line[tab + 1 ..], '\t') != null) return error.InvalidEvaluationRow;

            const tr = try speech.decode.Transcriber.transcribe(a, &model, .{ .file = .{ .io = app.io, .path = apath } }, pre, options);
            defer tr.deinit(a);
            var policy = scoring;
            if (policy.language == null) policy.language = tr.language;
            const sc = try speech.eval.evaluateWithOptions(a, ref_txt, tr.text, policy);
            if (writer) |*w| {
                try std.json.Stringify.value(.{
                    .line = line_no,
                    .path = apath,
                    .reference = ref_txt,
                    .hypothesis = tr.text,
                    .model = model_path,
                    .preset = model.modelPresetName(),
                    .quantization = @tagName(model.d_te.qtype),
                    .lora = ctx.getOption("lora"),
                    .language = tr.language,
                    .strip_accents = policy.stripAccents(),
                    .score = sc,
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
                        .dynamic_audio_ctx = options.dynamic_audio_ctx,
                        .condition_on_previous_text = options.condition_on_previous_text,
                        .preprocessing = pre,
                    },
                }, .{}, &w.interface);
                try w.interface.writeByte('\n');
            }
            total_sub += sc.substitutions;
            total_ins += sc.insertions;
            total_del += sc.deletions;
            total_words += sc.ref_words;
            total_edits += sc.char_edits;
            if (ref_txt.len == 0) {
                silence += 1;
                if (std.mem.trim(u8, tr.text, " \t\r\n").len != 0) false_speech += 1;
            }
            total_chars += sc.ref_chars;
            total_dur_ms += tr.duration_ms;
            total_proc_ms += tr.processing_ms;
            count += 1;

            if (!ctx.wantsJson()) {
                try app.stderr.print("  [{d}] {s}: WER={d:.2}% CER={d:.2}% RTF={d:.3}\n", .{ count, apath, sc.wer * 100.0, sc.cer * 100.0, tr.rtf });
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
            try app.stdout.print(
                "{{\"files\":{d},\"silence_files\":{d},\"false_speech_files\":{d},\"wer\":{d:.6},\"cer\":{d:.6},\"substitutions\":{d},\"insertions\":{d},\"deletions\":{d},\"ref_words\":{d},\"duration_ms\":{d},\"processing_ms\":{d},\"rtf\":{d:.4}}}\n",
                .{ count, silence, false_speech, agg_wer, agg_cer, total_sub, total_ins, total_del, total_words, total_dur_ms, total_proc_ms, agg_rtf },
            );
        } else {
            try app.stdout.print(
                "Corpus ({d} files, {d} silent, {d} false positives) WER={d:.2}%  CER={d:.2}% (S={d} I={d} D={d} / N={d})  audio={d:.2}s  proc={d:.2}s  RTF={d:.3}\n",
                .{
                    count,                                          silence,                                         false_speech,
                    agg_wer * 100.0,                                agg_cer * 100.0,                                 total_sub,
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

    const s = try speech.eval.evaluateWithOptions(a, ref_str, hyp_str, scoring);
    if (ctx.wantsJson()) {
        try app.stdout.print(
            "{{\"wer\":{d:.6},\"cer\":{d:.6},\"substitutions\":{d},\"insertions\":{d},\"deletions\":{d},\"ref_words\":{d},\"exact_match\":{}}}\n",
            .{ s.wer, s.cer, s.substitutions, s.insertions, s.deletions, s.ref_words, s.exact_match },
        );
    } else {
        try app.stdout.print(
            "WER: {d:.2}%  CER: {d:.2}%  (S={d} I={d} D={d} / N={d})\n",
            .{ s.wer * 100.0, s.cer * 100.0, s.substitutions, s.insertions, s.deletions, s.ref_words },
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
                "{{\"alias\":\"{s}\",\"filename\":\"{s}\",\"approx_mb\":{d},\"cached\":{},\"cached_bytes\":{d},\"url\":\"{s}\"}}",
                .{ p.alias, p.filename, p.approx_mb, sz != null, sz orelse 0, p.url },
            );
        }
        try app.stdout.writeAll("]}\n");
    } else {
        for (speech.model.hub.presets) |p| {
            const sz = speech.model.hub.cachedPresetSize(app.allocator, app.io, cache_dir, p);
            const tag: []const u8 = if (sz != null) "[cached]" else "        ";
            try app.stdout.print("{s:<22} {d:>5} MB  {s}  {s}\n", .{ p.alias, p.approx_mb, tag, p.description });
        }
    }
}

fn actionModelsClean(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    const cache_dir = try speech.model.hub.defaultCacheDir(a, app.environ_map);
    defer a.free(cache_dir);

    var removed_files: usize = 0;
    var freed_bytes: u64 = 0;
    for (speech.model.hub.presets) |p| {
        const full = try std.fs.path.join(a, &.{ cache_dir, p.filename });
        defer a.free(full);
        if (speech.model.hub.cachedPresetSize(a, app.io, cache_dir, p)) |sz| {
            std.Io.Dir.cwd().deleteFile(app.io, full) catch continue;
            removed_files += 1;
            freed_bytes += sz;
        }
        const part = try std.fmt.allocPrint(a, "{s}.part", .{full});
        defer a.free(part);
        std.Io.Dir.cwd().deleteFile(app.io, part) catch {};
    }

    if (ctx.wantsJson()) {
        try app.stdout.print("{{\"cache_dir\":\"{s}\",\"removed_files\":{d},\"freed_bytes\":{d}}}\n", .{ cache_dir, removed_files, freed_bytes });
    } else {
        try app.stdout.print("Cleaned {d} cached model file(s) ({d:.1} MB freed) from {s}\n", .{
            removed_files,
            @as(f64, @floatFromInt(freed_bytes)) / (1024.0 * 1024.0),
            cache_dir,
        });
    }
}

fn actionModelsVerify(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    const path = ctx.getArgument(0) orelse {
        ctx.setDiagnostic("missing model file path");
        return error.MissingArgument;
    };
    const expected_sha = ctx.getOption("sha256");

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

    // 2. Verify structural integrity via zero-copy mmap load
    var model = try speech.model.hub.loadFromFile(a, app.io, path);
    defer model.deinit(a);
    const hp = model.hparams;

    if (ctx.wantsJson()) {
        try app.stdout.print(
            "{{\"path\":\"{s}\",\"bytes\":{d},\"sha256\":\"{s}\",\"sha256_ok\":{},\"preset\":\"{s}\",\"params\":{d},\"n_vocab\":{d},\"n_mels\":{d},\"n_audio_layer\":{d},\"n_text_layer\":{d}}}\n",
            .{ path, file_bytes, sha_hex, sha_ok, model.modelPresetName(), model.paramCount(), hp.n_vocab, hp.n_mels, hp.n_audio_layer, hp.n_text_layer },
        );
    } else {
        try app.stdout.print(
            "OK  {s}\n  preset:  {s} ({d} params, {d} enc / {d} dec layers, {d} mels)\n  bytes:   {d}\n  sha256:  {s}{s}\n",
            .{
                path,
                model.modelPresetName(),
                model.paramCount(),
                hp.n_audio_layer,
                hp.n_text_layer,
                hp.n_mels,
                file_bytes,
                sha_hex,
                if (expected_sha != null) (if (sha_ok) " (MATCH)" else " (MISMATCH)") else "",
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
    const dest_dir = ctx.getOption("output") orelse ".zsr-models";
    const dl = try speech.model.hub.downloadModelWithProgress(
        a,
        app.io,
        spec,
        dest_dir,
        if (ctx.wantsJson()) null else app.stderr,
    );
    defer a.free(dl.path);
    if (ctx.wantsJson()) {
        try app.stdout.print(
            "{{\"path\":\"{s}\",\"bytes\":{d},\"sha256\":\"{s}\"}}\n",
            .{ dl.path, dl.bytes, dl.sha256 },
        );
    } else {
        try app.stdout.print("Downloaded {s} ({d} bytes, sha256={s})\n", .{ dl.path, dl.bytes, dl.sha256 });
    }
}

fn actionModelsInfo(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    const path = ctx.getArgument(0) orelse {
        ctx.setDiagnostic("missing model file path");
        return error.MissingArgument;
    };
    var model = try speech.model.hub.loadFromFile(a, app.io, path);
    defer model.deinit(a);
    const h = model.hparams;
    const stats = model.weightStats();
    const params = stats.base_params + stats.adapter_params;
    const wbytes = stats.base_bytes + stats.adapter_bytes;
    if (ctx.wantsJson()) {
        try app.stdout.print(
            "{{\"preset\":\"{s}\",\"params\":{d},\"weight_bytes\":{d},\"adapter_params\":{d},\"adapter_bytes\":{d},\"n_vocab\":{d},\"n_mels\":{d},\"n_audio_ctx\":{d},\"n_audio_state\":{d},\"n_audio_head\":{d},\"n_audio_layer\":{d},\"n_text_ctx\":{d},\"n_text_state\":{d},\"n_text_head\":{d},\"n_text_layer\":{d},\"alignment_heads\":{d}}}\n",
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
            "Model: {s} ({d:.2}M params, {d:.1} MB resident)\n  vocab={d} mels={d}\n  encoder: ctx={d} state={d} heads={d} layers={d}\n  decoder: ctx={d} state={d} heads={d} layers={d}\n  alignment heads: {d}\n",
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

    var model = try speech.model.hub.loadFromFile(a, app.io, in_path);
    defer model.deinit(a);
    try speech.model.hub.saveModelToFile(a, app.io, out_path, &model, qtype);
    const fmt_label: []const u8 = if (out_path.len >= 5 and std.ascii.eqlIgnoreCase(out_path[out_path.len - 5 ..], ".gguf")) "GGUF v3" else "GGML";
    try app.stdout.print("Quantized {s} -> {s} ({s}, {s})\n", .{ in_path, out_path, fmt_label, q_name });
}

fn actionBench(ctx: *cli.BaseCommand.ParseContext) !void {
    const app = getApp(ctx);
    const a = app.allocator;
    const model_spec = ctx.getOption("model") orelse {
        ctx.setDiagnostic("missing required --model / -m <path or preset alias>");
        return error.MissingOption;
    };
    const threads = try std.fmt.parseInt(usize, ctx.getOption("threads") orelse "4", 10);
    if (threads == 0) return error.InvalidArgument;
    const iters: usize = if (ctx.getOption("iters")) |is| @max(@as(usize, 1), std.fmt.parseInt(usize, is, 10) catch 3) else 3;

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

    const beam_size: usize = if (ctx.getOption("beam-size")) |bs| std.fmt.parseInt(usize, bs, 10) catch return error.InvalidArgument else 1;
    const patience: f32 = if (ctx.getOption("patience")) |pt| std.fmt.parseFloat(f32, pt) catch return error.InvalidArgument else 1.0;

    const opts = speech.TranscribeOptions{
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

    var best_ms: u32 = std.math.maxInt(u32);
    var sum_ms: f64 = 0;
    var last_timings = speech.decode.Transcriber.StageTimings{};
    var dur_ms: u32 = 0;
    for (0..iters) |_| {
        const tr = try speech.decode.Transcriber.transcribe(a, &model, source, .{ .remove_dc = owned_pcm == null }, opts);
        defer tr.deinit(a);
        if (tr.processing_ms < best_ms) best_ms = tr.processing_ms;
        sum_ms += @floatFromInt(tr.processing_ms);
        last_timings = tr.timings;
        dur_ms = tr.duration_ms;
    }
    const mean_ms = sum_ms / @as(f64, @floatFromInt(iters));
    const best_rtf = if (dur_ms > 0) @as(f64, @floatFromInt(best_ms)) / @as(f64, @floatFromInt(dur_ms)) else 0.0;
    const xrt = if (best_rtf > 0) 1.0 / best_rtf else 0.0;

    if (ctx.wantsJson()) {
        try app.stdout.print(
            "{{\"model\":\"{s}\",\"cpu\":\"{s}\",\"threads\":{d},\"load_ms\":{d:.2},\"duration_ms\":{d},\"best_ms\":{d},\"mean_ms\":{d:.2},\"rtf\":{d:.4},\"realtime_x\":{d:.1},\"timings\":{{\"mel_ms\":{d:.2},\"encode_ms\":{d:.2},\"cross_kv_ms\":{d:.2},\"decode_ms\":{d:.2},\"align_ms\":{d:.2},\"vad_ms\":{d:.2},\"diarize_ms\":{d:.2},\"draft_ms\":{d:.2},\"retry_ms\":{d:.2},\"other_ms\":{d:.2}}}}}\n",
            .{
                model.modelPresetName(),
                @tagName(speech.cpu.detect()),
                threads,
                load_ms,
                dur_ms,
                best_ms,
                mean_ms,
                best_rtf,
                xrt,
                last_timings.mel_ms,
                last_timings.encode_ms,
                last_timings.cross_kv_ms,
                last_timings.decode_ms,
                last_timings.align_ms,
                last_timings.vad_ms,
                last_timings.diarize_ms,
                last_timings.draft_ms,
                last_timings.retry_ms,
                last_timings.other_ms,
            },
        );
    } else {
        try app.stdout.print(
            "Benchmark ({s}, cpu={s}, threads={d}, mmap={}):\n" ++
                "  load:     {d:.2} ms\n" ++
                "  audio:    {d:.2} s\n" ++
                "  best:     {d} ms (RTF {d:.4}, {d:.1}x real-time)\n" ++
                "  mean:     {d:.1} ms ({d} runs)\n" ++
                "  stages:   mel={d:.1}ms  encode={d:.1}ms  cross_kv={d:.1}ms  decode={d:.1}ms  align={d:.1}ms\n",
            .{
                model.modelPresetName(),
                @tagName(speech.cpu.detect()),
                threads,
                model.backing == .mmap,
                load_ms,
                @as(f64, @floatFromInt(dur_ms)) / 1000.0,
                best_ms,
                best_rtf,
                xrt,
                mean_ms,
                iters,
                last_timings.mel_ms,
                last_timings.encode_ms,
                last_timings.cross_kv_ms,
                last_timings.decode_ms,
                last_timings.align_ms,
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
    _ = try cmd.addOption(cli.Option.init("highpass", "highpass", "Apply 80 Hz DC/wind rumble high-pass filter before ASR", .bool));
    _ = try cmd.addOption(cli.Option.init("normalize", "normalize", "Normalize quiet audio loudness to -20 dBFS RMS before ASR", .bool));
    _ = try cmd.addOption(cli.Option.init("prompt", "prompt", "Initial context prompt", .string));
    _ = try cmd.addOption(cli.Option.init("hotword", "hotword", "Domain hotwords to boost (repeatable or comma-separated)", .string).withRepeatable(true));
    _ = try cmd.addOption(cli.Option.init("hotword-boost", "hotword-boost", "Logit boost applied to --hotword continuations (default 2.5)", .float));
    _ = try cmd.addOption(cli.Option.init("vad-min-silence-ms", "vad-min-silence-ms", "VAD silence duration to split speech turns in ms (default 400)", .int));
    _ = try cmd.addOption(cli.Option.init("vad-speech-pad-ms", "vad-speech-pad-ms", "VAD padding added around speech spans in ms (default 200)", .int));
    _ = try cmd.addOption(cli.Option.init("track-id", "track-id", "Select an MP4 or WebM audio track ID", .int));
    _ = try cmd.addOption(cli.Option.init("seed", "seed", "Reproducible sampling seed (default 0)", .int));
    _ = try cmd.addOption(cli.Option.init("beam-size", "beam-size", "Zero-temperature beam width (1 = greedy)", .int));
    _ = try cmd.addOption(cli.Option.init("best-of", "best-of", "Samples per positive-temperature pass including fallback (default 1)", .int));
    _ = try cmd.addOption(cli.Option.init("patience", "patience", "Beam search patience factor (default 1.0, e.g. 2.0 explores 2x finished beams)", .float));
    _ = try cmd.addOption(cli.Option.init("temperature", "temperature", "Initial decoding temperature (default 0.0)", .float));
    _ = try cmd.addOption(cli.Option.init("repetition-penalty", "repetition-penalty", "Repetition penalty for recent text tokens (default 1.0, e.g. 1.1)", .float));
    _ = try cmd.addOption(cli.Option.init("no-speech-threshold", "no-speech-threshold", "Silence probability cutoff (default 0.6)", .float));
    _ = try cmd.addOption(cli.Option.init("compression-ratio-threshold", "compression-ratio-threshold", "Loop compression ratio threshold (default 2.4)", .float));
    _ = try cmd.addOption(cli.Option.init("logprob-threshold", "logprob-threshold", "Avg logprob fallback cutoff (default -1.0)", .float));
    _ = try cmd.addOption(cli.Option.init("threads", "threads", "Inference worker threads (default 4)", .int).withShort('t'));
    _ = try cmd.addOption(cli.Option.init("without-timestamps", "without-timestamps", "Disable timestamp tokens for slightly faster plain text", .bool));
    _ = try cmd.addOption(cli.Option.init("no-vad", "no-vad", "Disable VAD pause-aware chunking", .bool));
    _ = try cmd.addOption(cli.Option.init("no-dynamic-ctx", "no-dynamic-ctx", "Encode the full 30 s window for every chunk (small and larger models otherwise trim it to the speech plus 2 s, never under 8 s; tiny, base and large-v3-turbo always use it)", .bool));
    _ = try cmd.addOption(cli.Option.init("no-condition-on-prev", "no-condition-on-prev", "Disable previous-chunk prompt conditioning", .bool));
}

fn addCommonTranscribeOptions(cmd: *cli.BaseCommand) !void {
    try addRecognitionOptions(cmd);
    _ = try cmd.addArgument(cli.Argument.init("audio", "Audio file(s) (WAV/FLAC/MP3/OGG/Opus/M4A/AAC/WebM/AIFF)", .string).withVariadic(true));
    _ = try cmd.addOption(cli.Option.init("model", "model", "Whisper model path (.bin, .gguf, .safetensors) or preset alias (auto-cached!)", .string).withShort('m'));
    _ = try cmd.addOption(cli.Option.init("lora", "lora", "Optional LoRA adapter .safetensors path", .string));
    _ = try cmd.addOption(cli.Option.init("draft-model", "draft-model", "Optional draft model for lossless speculative decoding", .string));
    _ = try cmd.addOption(cli.Option.init("silero-vad", "silero-vad", "Optional Silero VAD v5 .safetensors weights", .string));
    _ = try cmd.addOption(cli.Option.init("format", "format", "Output format: txt, json, verbose_json, jsonl, md, html, srt, vtt, tsv, csv, lrc, ass", .string).withShort('f'));
    _ = try cmd.addOption(cli.Option.init("max-line-width", "max-line-width", "Max characters per wrapped SRT/VTT caption line (0 = no wrap, default 42)", .int));
    _ = try cmd.addOption(cli.Option.init("max-words-per-cue", "max-words-per-cue", "Split SRT/VTT captions into word-timed cues of at most N words (implies --word-timestamps)", .int));
    _ = try cmd.addOption(cli.Option.init("output", "output", "Write output to file instead of stdout", .string).withShort('o'));
    _ = try cmd.addOption(cli.Option.init("output-dir", "output-dir", "Write per-file outputs into this directory (ideal for batch multi-file runs)", .string));
    _ = try cmd.addOption(cli.Option.init("jobs", "jobs", "Parallel file workers when using --output-dir on multiple files (default 1)", .int).withShort('j'));
    _ = try cmd.addOption(cli.Option.init("redact", "redact", "PII categories to redact: email,phone,ssn,card,ip,url,dob or all", .string));
    _ = try cmd.addOption(cli.Option.init("word-timestamps", "word-timestamps", "Enable cross-attention DTW word-level timestamps", .bool));
    _ = try cmd.addOption(cli.Option.init("diarize", "diarize", "Enable acoustic speaker diarization", .bool));
    _ = try cmd.addOption(cli.Option.init("speakers", "speakers", "Optional fixed speaker count for diarization (implies --diarize)", .int));
    _ = try cmd.addOption(cli.Option.init("live", "live", "Print each decoded segment immediately as it completes", .bool));
    _ = try cmd.addOption(cli.Option.init("stats", "stats", "Print timing and RTF telemetry to stderr", .bool));
}

fn buildRootCommand(allocator: std.mem.Allocator) !*cli.BaseCommand {
    const root = try cli.BaseCommand.init(allocator, "asr", "Pure-Zig speech recognition engine (Whisper/Moonshine, streaming, DTW, diarization, LoRA, OpenAI SSE)");
    _ = root.enableJson();

    const transcribe = try cli.BaseCommand.init(allocator, "transcribe", "Transcribe an audio file in any format supported by zig-audio");
    try addCommonTranscribeOptions(transcribe);
    transcribe.action = actionTranscribe;
    _ = try root.addCommand(transcribe);

    const translate = try cli.BaseCommand.init(allocator, "translate", "Translate speech from any language into English");
    try addCommonTranscribeOptions(translate);
    translate.action = actionTranslate;
    _ = try root.addCommand(translate);

    const detect = try cli.BaseCommand.init(allocator, "detect", "Detect spoken language with top-5 probabilities");
    _ = try detect.addArgument(cli.Argument.init("audio", "Audio file path", .string));
    _ = try detect.addOption(cli.Option.init("model", "model", "Whisper model path", .string).withShort('m'));
    _ = try detect.addOption(cli.Option.init("threads", "threads", "Worker threads", .int).withShort('t'));
    detect.action = actionDetect;
    _ = try root.addCommand(detect);

    const stream = try cli.BaseCommand.init(allocator, "stream", "Real-time LocalAgreement-2 streaming from raw s16le PCM (stdin or file)");
    _ = try stream.addArgument(cli.Argument.init("pcm", "Optional raw s16le PCM file (defaults to stdin)", .string).withRequired(false));
    _ = try stream.addOption(cli.Option.init("model", "model", "Whisper model path", .string).withShort('m'));
    _ = try stream.addOption(cli.Option.init("lora", "lora", "Optional LoRA adapter path", .string));
    _ = try stream.addOption(languageOption());
    _ = try stream.addOption(cli.Option.init("rate", "rate", "Input PCM sample rate (default 16000)", .int));
    _ = try stream.addOption(cli.Option.init("step-ms", "step-ms", "Decode step interval in ms (default 1000)", .int));
    _ = try stream.addOption(cli.Option.init("agreement-n", "agreement-n", "LocalAgreement-N passes required to confirm words (2..8, default 2)", .int));
    _ = try stream.addOption(cli.Option.init("silence-commit-ms", "silence-commit-ms", "Trailing silence ms that auto-commits tentative words (default 1200, 0 disables)", .int));
    _ = try stream.addOption(cli.Option.init("redact", "redact", "Live PII redaction categories (email,phone,ssn,card,ip,url,dob or all)", .string));
    _ = try stream.addOption(cli.Option.init("threads", "threads", "Worker threads", .int).withShort('t'));
    stream.action = actionStream;
    _ = try root.addCommand(stream);

    const serve = try cli.BaseCommand.init(allocator, "serve", "Run OpenAI-compatible HTTP/1.1 + live SSE transcription server");
    _ = try serve.addOption(cli.Option.init("model", "model", "Whisper model path", .string).withShort('m'));
    _ = try serve.addOption(cli.Option.init("lora", "lora", "Optional LoRA adapter path", .string));
    _ = try serve.addOption(cli.Option.init("draft-model", "draft-model", "Optional draft model for speculative decoding", .string));
    _ = try serve.addOption(cli.Option.init("silero-vad", "silero-vad", "Optional Silero VAD v5 .safetensors weights", .string));
    _ = try serve.addOption(cli.Option.init("host", "host", "Bind IPv4 address (default 127.0.0.1)", .string));
    _ = try serve.addOption(cli.Option.init("port", "port", "Bind TCP port (default 8080)", .int).withShort('p'));
    _ = try serve.addOption(cli.Option.init("threads", "threads", "Inference worker threads (default 4)", .int).withShort('t'));
    _ = try serve.addOption(cli.Option.init("http-threads", "http-threads", "HTTP event-loop threads (default 2)", .int));
    _ = try serve.addOption(cli.Option.init("model-name", "model-name", "Advertised model ID for /v1/models", .string));
    _ = try serve.addOption(cli.Option.init("api-key", "api-key", "Optional Bearer API key for auth", .string));
    serve.action = actionServe;
    _ = try root.addCommand(serve);

    const train_cmd = try cli.BaseCommand.init(allocator, "train", "Fine-tune a native LoRA adapter (.safetensors) on custom audio+transcripts");
    _ = try train_cmd.addOption(cli.Option.init("model", "model", "Base Whisper model path", .string).withShort('m'));
    _ = try train_cmd.addOption(cli.Option.init("language", "language", "Default training language (en, tl, fil, ceb), overridden by the optional third TSV column", .string).withShort('l'));
    _ = try train_cmd.addOption(cli.Option.init("manifest", "manifest", "TSV manifest (<audio_path>\\t<transcript>)", .string));
    _ = try train_cmd.addOption(cli.Option.init("output", "output", "Output LoRA .safetensors path", .string).withShort('o'));
    _ = try train_cmd.addOption(cli.Option.init("no-spec-augment", "no-spec-augment", "Disable random masks and cache frozen encoder outputs (128 MiB)", .bool));
    _ = try train_cmd.addOption(cli.Option.init("no-dynamic-ctx", "no-dynamic-ctx", "Encode the full 30 s window for every clip (by default training trims it the same way inference does)", .bool));
    _ = try train_cmd.addOption(cli.Option.init("epochs", "epochs", "Training epochs (default 5)", .int));
    _ = try train_cmd.addOption(cli.Option.init("rank", "rank", "LoRA rank (default 8)", .int));
    _ = try train_cmd.addOption(cli.Option.init("alpha", "alpha", "LoRA alpha scaling (default 16.0)", .float));
    _ = try train_cmd.addOption(cli.Option.init("lr", "lr", "AdamW learning rate (default 1e-3)", .float));
    _ = try train_cmd.addOption(cli.Option.init("threads", "threads", "Worker threads (default 2)", .int).withShort('t'));
    train_cmd.action = actionTrain;
    _ = try root.addCommand(train_cmd);

    const eval_cmd = try cli.BaseCommand.init(allocator, "eval", "Compute OpenAI-normalized WER/CER on text pairs or a full audio manifest corpus");
    _ = try eval_cmd.addOption(cli.Option.init("ref", "ref", "Reference transcript text", .string));
    _ = try eval_cmd.addOption(cli.Option.init("hyp", "hyp", "Hypothesis transcript text", .string));
    _ = try eval_cmd.addOption(cli.Option.init("manifest", "manifest", "TSV manifest (<audio_path>\\t<reference>) for corpus WER/RTF eval", .string));
    _ = try eval_cmd.addOption(cli.Option.init("model", "model", "Whisper model path (for --manifest corpus eval)", .string).withShort('m'));
    _ = try eval_cmd.addOption(cli.Option.init("lora", "lora", "Optional LoRA adapter path (for --manifest corpus eval)", .string));
    try addRecognitionOptions(eval_cmd);
    _ = try eval_cmd.addOption(cli.Option.init("report", "report", "Write per-recording results and settings to JSONL", .string));
    _ = try eval_cmd.addOption(cli.Option.init("accents", "accents", "Accent policy (auto, strip, preserve). Auto strips for English, Filipino and Cebuano", .string));
    eval_cmd.action = actionEval;
    _ = try root.addCommand(eval_cmd);

    const models_cmd = try cli.BaseCommand.init(allocator, "models", "List, download, inspect, or quantize Whisper models");
    const models_list = try cli.BaseCommand.init(allocator, "list", "List built-in official Whisper model presets");
    models_list.action = actionModelsList;
    _ = try models_cmd.addCommand(models_list);

    const models_get = try cli.BaseCommand.init(allocator, "get", "Download a Whisper model preset or URL with SHA-256 verification");
    _ = try models_get.addArgument(cli.Argument.init("model", "Preset alias (e.g. tiny.en-q8_0, large-v3-turbo-q8_0) or URL", .string));
    _ = try models_get.addOption(cli.Option.init("output", "output", "Destination directory (default .zsr-models)", .string).withShort('o'));
    models_get.action = actionModelsGet;
    _ = try models_cmd.addCommand(models_get);

    const models_info = try cli.BaseCommand.init(allocator, "info", "Inspect hyperparameters and alignment heads of a model file");
    _ = try models_info.addArgument(cli.Argument.init("path", "Model file path", .string));
    models_info.action = actionModelsInfo;
    _ = try models_cmd.addCommand(models_info);

    const models_quant = try cli.BaseCommand.init(allocator, "quantize", "Convert/quantize a model to GGML or GGUF v3 (f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0)");
    _ = try models_quant.addArgument(cli.Argument.init("input", "Input model path", .string));
    _ = try models_quant.addArgument(cli.Argument.init("output", "Output model path (.bin/.ggml or .gguf)", .string));
    _ = try models_quant.addOption(cli.Option.init("type", "type", "Target quantization: f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0", .string));
    models_quant.action = actionModelsQuantize;
    _ = try models_cmd.addCommand(models_quant);

    const models_clean = try cli.BaseCommand.init(allocator, "clean", "Remove cached Whisper model files and stray .part downloads from the cache directory");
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
    _ = try bench_cmd.addOption(cli.Option.init("model", "model", "Whisper model path or preset alias", .string).withShort('m'));
    _ = try bench_cmd.addOption(cli.Option.init("threads", "threads", "Inference worker threads (default 4)", .int).withShort('t'));
    _ = try bench_cmd.addOption(cli.Option.init("iters", "iters", "Timed benchmark iterations after warmup (default 3)", .int));
    _ = try bench_cmd.addOption(cli.Option.init("beam-size", "beam-size", "Beam search width (default 1 = greedy)", .int));
    _ = try bench_cmd.addOption(cli.Option.init("patience", "patience", "Beam search patience factor (default 1.0)", .float));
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

    return cli.run(gpa, root, args, .{
        .stdout = &stdout_w.interface,
        .stderr = &stderr_w.interface,
        .version = ver_str,
        .user_data = &app,
    });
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
