from pathlib import Path
p=Path("src/audio/ingest.zig")
s=p.read_text().replace('    mix: Mix = .dialogue,','    track_id:?u64=null,\n    mix: Mix = .dialogue,',2).replace('.mix = opts.mix','.track_id=opts.track_id,.mix = opts.mix').replace('.context = &dst, .writeFn = Sink.writeCompressed','.track_id=if(target)|t|t.track_id else opts.track_id,.context = &dst, .writeFn = Sink.writeCompressed')
s=s.replace('error.TemporaryStorageLimit, error.SeekRequired,','error.TrackNotFound,error.StreamFormatChanged,error.UnsupportedTimeline,error.TemporaryStorageLimit, error.SeekRequired,').replace('error.OutOfMemory => return error.OutOfMemory,\n        else => return dst.consumer_error','error.OutOfMemory,error.TrackNotFound,error.StreamFormatChanged,error.UnsupportedTimeline=>return err,\n        else => return dst.consumer_error')
p.write_text(s)
p=Path("src/capi.zig")
s=p.read_text().replace('        .remove_dc = true,','        .track_id=if(extension(c))|ex|if(ex.track_id!=0)ex.track_id else null else null,\n        .remove_dc = true,').replace('error.InvalidVadOptions,','error.TrackNotFound,error.InvalidVadOptions,')
p.write_text(s)
p=Path("src/main.zig")
s=p.read_text().replace('fn preprocessOptions(ctx: *cli.BaseCommand.ParseContext) speech.audio.ingest.PreprocessOptions {','''fn preprocessOptions(ctx: *cli.BaseCommand.ParseContext) !speech.audio.ingest.PreprocessOptions {
    const track=if(ctx.getOption("track-id"))|v|try std.fmt.parseInt(u64,v,10) else null;
    if(track==0)return error.InvalidArgument;''').replace('return .{ .remove_dc = true, .highpass_80hz = ctx.hasOption("highpass")','return .{ .track_id=track,.remove_dc = true, .highpass_80hz = ctx.hasOption("highpass")').replace('= preprocessOptions(ctx);','= try preprocessOptions(ctx);').replace('    _ = try cmd.addOption(cli.Option.init("seed",','    _ = try cmd.addOption(cli.Option.init("track-id","track-id","Select an MP4 or WebM audio track ID",.int));\n    _ = try cmd.addOption(cli.Option.init("seed",')
p.write_text(s)

