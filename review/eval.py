p='src/main.zig'
s=open(p).read()
i=s.index('    const threads: usize',s.index('fn runTranscribeOrTranslate'))
j=s.index('    const num_speakers:',i)
fields=s[i:j]
s=s[:i]+s[j:]
i=s.index('    const opts = speech.TranscribeOptions{')
j=s.index('    const render_opts',i)
raw=s[i:j]
lines=raw.split('    const pre_opts')[0].splitlines()[1:-2]
extras=['task','hotwords','word_timestamps','diarize','diarize_opts','redact','silero_vad','draft_model','segment_cb']
params=[l for l in lines if l.strip().split(' =')[0][1:] not in extras]
extra=[l for l in lines if l.strip().split(' =')[0][1:] in extras]
s=s[:i]+'''    var opts=try recognitionOptions(ctx);
'''+''.join('    opts'+l.strip()[:-1]+';\n' for l in extra)+'''    const threads=opts.n_threads;
    const pre_opts=preprocessOptions(ctx);

'''+s[j:]
i=s.index('fn runTranscribeOrTranslate')
import re
fields=re.sub(r'catch (?:[0-9.-]+|vad_opts\.\w+)','catch return error.InvalidArgument',fields)
s=s[:i]+'''fn recognitionOptions(ctx:*cli.BaseCommand.ParseContext)!speech.TranscribeOptions{
'''+fields+'''    try speech.decode.decoder.validateSearch(beam_size,best_of,patience,temperature);
    if(threads==0)return error.InvalidArgument;
    for([_]f32{repetition_penalty,hotword_boost,no_speech_th,comp_th,lp_th})|x|if(!std.math.isFinite(x))return error.InvalidArgument;
    return .{
'''+ '\n'.join(params).replace('.n_threads = threads,','.n_threads = @min(threads,speech.tensor.thread_pool.MaxWorkers),')+'''
    };
}

fn preprocessOptions(ctx:*cli.BaseCommand.ParseContext)speech.audio.ingest.PreprocessOptions{
    return .{.remove_dc=true,.highpass_80hz=ctx.hasOption("highpass"),.normalize_rms=ctx.hasOption("normalize")};
}

'''+s[i:]
i=s.index('fn actionEval(')
j=s.index('    // Corpus benchmark',i)
s=s[:j]+'''    const scoring=speech.eval.Options{.language=ctx.getOption("language"),.accents=if(ctx.getOption("accents"))|v|std.meta.stringToEnum(@FieldType(speech.eval.Options,"accents"),v) orelse return error.InvalidArgument else .auto};

'''+s[j:]
i=s.index('        const threads:',i)
j=s.index('        var model',i)
s=s[:i]+'''        var options=try recognitionOptions(ctx);
        const hotwords=try parseHotwordList(a,ctx.getOptionValues("hotword"));
        defer a.free(hotwords);
        options.hotwords=hotwords;
        const pre=preprocessOptions(ctx);
        var report=if(ctx.getOption("report"))|path|try std.Io.Dir.cwd().createFileAtomic(app.io,path,.{.replace=true}) else null;
        defer if(report)|*file|file.deinit(app.io);
        var buf:[16384]u8=undefined;
        var writer=if(report)|file|file.file.writer(app.io,&buf) else null;
'''+s[j:]
i=s.index('            const mono =',i)
j=s.index('            total_sub +=',i)
s=s[:i]+'''            const mono=try speech.audio.ingest.loadMono16kFromFile(a,app.io,apath,pre);
            defer mono.deinit(a);
            const tr=try speech.decode.Transcriber.transcribePcm16k(a,&model,mono.samples,options);
            defer tr.deinit(a);
            var policy=scoring;
            if(policy.language==null)policy.language=tr.language;
            const sc=try speech.eval.evaluateWithOptions(a,ref_txt,tr.text,policy);
            if(writer)|*w|{
                try std.json.Stringify.value(.{
                    .line=line_no,.path=apath,.reference=ref_txt,.hypothesis=tr.text,
                    .model=model_path,.preset=model.modelPresetName(),.quantization=@tagName(model.d_te.qtype),.lora=ctx.getOption("lora"),
                    .language=tr.language,.strip_accents=policy.stripAccents(),.score=sc,
                    .duration_ms=tr.duration_ms,.processing_ms=tr.processing_ms,.rtf=tr.rtf,.timings=tr.timings,
                    .settings=.{.language=options.language,.prompt=options.prompt,.hotwords=options.hotwords,.hotword_boost=options.hotword_boost,
                    .threads=options.n_threads,.beam_size=options.beam_size,.best_of=options.best_of,.temperature=options.temperature,.patience=options.patience,
                    .repetition_penalty=options.repetition_penalty,.temperature_fallback=options.temperature_fallback,.max_tokens=options.max_tokens,
                    .no_speech_threshold=options.no_speech_threshold,.compression_ratio_threshold=options.compression_ratio_threshold,.logprob_threshold=options.logprob_threshold,
                    .without_timestamps=options.without_timestamps,.use_vad=options.use_vad,.vad=options.vad,.dynamic_audio_ctx=options.dynamic_audio_ctx,
                    .condition_on_previous_text=options.condition_on_previous_text,.preprocessing=pre},
                },.{},&w.interface);
                try w.interface.writeByte('\\n');
            }
'''+s[j:]
s=s.replace('        if (count == 0) return error.EmptyEvaluation;', '''        if (count == 0) return error.EmptyEvaluation;
        if(report)|*file|{
            try writer.?.interface.flush();
            try file.file.sync(app.io);
            try file.replace(app.io);
        }''').replace('const s = try speech.eval.evaluate(a, ref_str, hyp_str);','const s = try speech.eval.evaluateWithOptions(a, ref_str, hyp_str,scoring);')
i=s.index('fn addCommonTranscribeOptions')
j=s.index('fn buildRootCommand',i)
lines=s[i:j].splitlines()
names=re.findall(r'ctx\.(?:getOption|hasOption)\("([^"]+)"',s[s.index('fn recognitionOptions'):s.index('fn runTranscribeOrTranslate')])+['hotword']
shared=[l for l in lines if any('cli.Option.init("'+k+'",' in l for k in names)]
s=s[:i]+'''fn addRecognitionOptions(cmd:*cli.BaseCommand)!void{
'''+'\n'.join(shared)+'''
}

'''+lines[0]+'\n    try addRecognitionOptions(cmd);\n'+'\n'.join(l for l in lines[1:] if l not in shared)+'\n'+s[j:]
s=re.sub(r'    _ = try eval_cmd.addOption\(cli.Option.init\("(?:language|threads)",.*\n','',s)
s=s.replace('    eval_cmd.action =', '''    try addRecognitionOptions(eval_cmd);
    _=try eval_cmd.addOption(cli.Option.init("report","report","Write per-recording results and settings to JSONL",.string));
    _=try eval_cmd.addOption(cli.Option.init("accents","accents","Accent policy (auto, strip, preserve)",.string));
    eval_cmd.action =''')
open(p,'w').write(s)
