from pathlib import Path
p=Path('src/main.zig')
s=p.read_text().replace('maybeRunMoonshineTranscribe(app, ctx, model_path, out_fmt, arg_count)','maybeRunMoonshineTranscribe(app, ctx, model_path, out_fmt, arg_count, task)').replace('    arg_count: usize,\n) !bool {','    arg_count: usize,\n    task: speech.decode.decoder.Task,\n) !bool {')
s=s.replace('    defer ms.deinit(a);\n    const cats', '''    defer ms.deinit(a);
    if (task != .transcribe) {
        ctx.setDiagnostic("Moonshine supports transcription only");
        return error.UnsupportedTask;
    }
    if (ctx.getOption("language")) |lang| {
        if (!std.ascii.eqlIgnoreCase(lang,"en") and !std.ascii.eqlIgnoreCase(lang,"english") and !std.ascii.eqlIgnoreCase(lang,"auto")) {
            ctx.setDiagnostic("This Moonshine decoder supports English only");
            return error.UnsupportedLanguage;
        }
    }
    if (ctx.hasOption("word-timestamps") or ctx.hasOption("diarize") or ctx.hasOption("speakers") or ctx.hasOption("max-words-per-cue")) {
        ctx.setDiagnostic("Moonshine has segment timestamps only and cannot assign speaker labels");
        return error.UnsupportedOption;
    }
    if (ctx.hasOption("prompt") or ctx.hasOption("hotword") or ctx.hasOption("draft-model") or ctx.hasOption("silero-vad") or ctx.hasOption("lora") or ctx.hasOption("patience") or ctx.hasOption("repetition-penalty") or
        (try std.fmt.parseInt(usize,ctx.getOption("beam-size") orelse "1",10)) != 1 or
        (try std.fmt.parseInt(usize,ctx.getOption("best-of") orelse "1",10)) != 1 or
        (try std.fmt.parseFloat(f32,ctx.getOption("temperature") orelse "0")) != 0) {
        ctx.setDiagnostic("Moonshine uses greedy decoding without Whisper prompts, adapters or search options");
        return error.UnsupportedOption;
    }
    const cats''')
s=s.replace('    const threads: usize = if (ctx.getOption("threads")) |ts| std.fmt.parseInt(usize, ts, 10) catch 4 else 4;', '''    const threads = try std.fmt.parseInt(usize,ctx.getOption("threads") orelse "4",10);
    if (threads == 0) return error.InvalidArgument;''')
s=s.replace('    const step_ms: u32 = if (ctx.getOption("step-ms"))', '    if (sample_rate == 0) return error.InvalidAudioFormat;\n    const step_ms: u32 = if (ctx.getOption("step-ms"))')
s=s.replace('    var session = speech.StreamSession.init(a, &model, .{','''    try speech.decode.decoder.validateLanguage(&model,ctx.getOption("language"),.transcribe);
    if (step_ms > @as(u32,model.hparams.n_audio_ctx)*20) return error.InvalidArgument;
    var session = speech.StreamSession.init(a, &model, .{''')
p.write_text(s)
