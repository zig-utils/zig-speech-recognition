//! Versioned C99 ABI (`zsr_*_v1`) with thread-local error messages, zero panics,
//! explicit memory ownership, offline transcription, language detection, LoRA loading,
//! and real-time LocalAgreement-2 streaming sessions for C, C++, Rust, Go, Swift, and Bun FFI.
const std = @import("std");
const speech = @import("speech");

pub const Status = enum(c_int) {
    ok = 0,
    invalid_argument = 1,
    io_error = 2,
    invalid_audio = 3,
    invalid_model = 4,
    out_of_memory = 5,
    unsupported = 6,
    cancelled = 7,
    recognition_failed = 8,
};

pub const TranscribeOptionsC = extern struct {
    size: u32,
    task: u8, // 0 = transcribe, 1 = translate
    beam_size: u8,
    use_vad: u8,
    dynamic_audio_ctx: u8,
    word_timestamps: u8,
    diarize: u8,
    temperature_fallback: u8,
    without_timestamps: u8 = 0,
    temperature: f32,
    threads: u32,
    language: ?[*:0]const u8 = null,
    prompt: ?[*:0]const u8 = null,
    hotwords: ?[*:0]const u8 = null,
    redact: ?[*:0]const u8 = null,
    draft_model: ?*const ModelHandle = null,
    speakers: u32 = 0,
    best_of: u32 = 1,
    repetition_penalty: f32 = 1.0,
    highpass: u8 = 0,
    normalize: u8 = 0,
    no_condition_on_prev: u8 = 0,
    _pad0: u8 = 0,
    patience: f32 = 0.0,
    hotword_boost: f32 = 0.0,
    vad_min_silence_ms: u32 = 0,
    vad_speech_pad_ms: u32 = 0,
};

comptime {
    if (@sizeOf(usize) == 8) {
        std.debug.assert(@sizeOf(TranscribeOptionsC) == 96);
    }
}

const ExtendedOptions = extern struct {
    base: TranscribeOptionsC,
    seed: u64,
    result_mode: u32,
    track_id: u32,
};
const QualityOptions = extern struct {
    base: PresentOptions,
    flags: u32,
    no_speech: f32,
    compression: f32,
    logprob: f32,
};
fn qualityOptions(c: *const TranscribeOptionsC) ?*const QualityOptions {
    return if (c.size >= @sizeOf(QualityOptions)) @ptrCast(c) else null;
}
const PresentOptions = extern struct { extended: ExtendedOptions, present: u32, reserved: u32 = 0 };
comptime {
    if (@sizeOf(usize) == 8) {
        const fields = .{ "size", "task", "beam_size", "use_vad", "dynamic_audio_ctx", "word_timestamps", "diarize", "temperature_fallback", "without_timestamps", "temperature", "threads", "language", "prompt", "hotwords", "redact", "draft_model", "speakers", "best_of", "repetition_penalty", "highpass", "normalize", "no_condition_on_prev", "patience", "hotword_boost", "vad_min_silence_ms", "vad_speech_pad_ms" };
        const offsets = [_]usize{ 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 24, 32, 40, 48, 56, 64, 68, 72, 76, 77, 78, 80, 84, 88, 92 };
        for (fields, offsets) |name, offset| std.debug.assert(@offsetOf(TranscribeOptionsC, name) == offset);
        std.debug.assert(@sizeOf(QualityOptions) == 136 and @offsetOf(QualityOptions, "flags") == 120);
        std.debug.assert(@sizeOf(PresentOptions) == 120 and @offsetOf(PresentOptions, "present") == 112);
        std.debug.assert(@offsetOf(ExtendedOptions, "seed") == 96 and @offsetOf(ExtendedOptions, "result_mode") == 104 and @offsetOf(ExtendedOptions, "track_id") == 108);
    }
}
/// ABI offsets are computed from the actual target layout. Clients query once.
export fn zsr_options_layout_v1(dst: ?[*]u32, capacity: usize) usize {
    const offsets = comptime blk: {
        var result: [38]u32 = undefined;
        var i = 0;
        for (.{ TranscribeOptionsC, ExtendedOptions, PresentOptions, QualityOptions }) |T| {
            for (std.meta.fieldNames(T)) |field| {
                if (std.mem.eql(u8, field, "base") or std.mem.eql(u8, field, "extended") or std.mem.eql(u8, field, "reserved") or field[0] == '_') continue;
                result[i] = @offsetOf(T, field);
                i += 1;
            }
        }
        for (.{ TranscribeOptionsC, ExtendedOptions, PresentOptions, QualityOptions }) |T| {
            result[i] = @sizeOf(T);
            i += 1;
        }
        std.debug.assert(i == result.len);
        break :blk result;
    };
    if (dst) |ptr| {
        if (capacity >= offsets.len) @memcpy(ptr[0..offsets.len], &offsets);
    }
    return offsets.len;
}
const Mode = enum(u32) { both, json, native };
fn extension(opts: ?*const TranscribeOptionsC) ?*const ExtendedOptions {
    const c = opts orelse return null;
    if (c.size < @sizeOf(ExtendedOptions)) return null;
    return @fieldParentPtr("base", c);
}
fn resultMode(opts: ?*const TranscribeOptionsC) Mode {
    return if (extension(opts)) |ex| @fromBackingInt(@intCast(ex.result_mode)) else .both;
}

pub const WordC = extern struct {
    text: [*]const u8,
    text_len: usize,
    start_ms: u32,
    end_ms: u32,
    probability: f32,
};

pub const SegmentC = extern struct {
    id: u32,
    start_ms: u32,
    end_ms: u32,
    speaker: i32, // -1 if unassigned, else >= 0
    avg_logprob: f32,
    no_speech_prob: f32,
    text: [*]const u8,
    text_len: usize,
    words: ?[*]const WordC,
    word_count: usize,
};

pub const ResultC = extern struct {
    text: [*]const u8,
    text_len: usize,
    language: [*]const u8,
    language_len: usize,
    json: [*]const u8,
    json_len: usize,
    language_prob: f32,
    duration_ms: u32,
    processing_ms: u32,
    rtf: f32,
    segments: ?[*]const SegmentC,
    segment_count: usize,
};

pub const StreamUpdateC = extern struct {
    confirmed_text: [*]const u8,
    confirmed_len: usize,
    tentative_text: [*]const u8,
    tentative_len: usize,
    audio_cursor_ms: u32,
};

pub const ModelHandle = struct {
    origin: ?speech.files.FileId = null,
    refs: std.atomic.Value(usize) = .init(1),
    model: speech.WhisperModel,
};

pub const StreamHandle = struct {
    owner: *ModelHandle,
    session: speech.StreamSession,
    pcm: speech.audio.ingest.PcmStream = .{},
    mask_flags: u32 = 0,
    generation: u32 = 0,
};

// Segment details absent from the v1 C layout must survive reconstruction
// for JSONL, native-only verbose JSON and display-oriented renderers.
const SegmentDetails = struct {
    compression_ratio: f32,
    candidate_margin: ?f32,
    display_end_ms: ?u32,
    warning_flags: u16,
    confidence_available: bool,
    redaction_continuation: bool,
};

const OwnedResult = struct {
    c_res: ResultC,
    delivered: usize,
    mode: Mode = .both,
    task: []const u8,
    timings: speech.decode.Transcriber.StageTimings,
    details: []SegmentDetails,
    approximate: []bool,
    text_z: [:0]u8,
    lang_z: [:0]u8,
    json_z: [:0]u8,
    segments: []SegmentC,
    seg_strs: [][:0]u8,
    seg_words: [][]WordC,
    word_strs: [][:0]u8,
};

const OwnedStreamUpdate = struct {
    c_upd: StreamUpdateC,
    update: speech.StreamUpdate,
};

threadlocal var last_err_buf: [256]u8 = @splat(0);

fn setLastError(msg: []const u8) void {
    const n = @min(msg.len, last_err_buf.len - 1);
    @memcpy(last_err_buf[0..n], msg[0..n]);
    last_err_buf[n] = 0;
}

fn clearLastError() void {
    last_err_buf[0] = 0;
}

fn capiAllocator() std.mem.Allocator {
    return std.heap.smp_allocator;
}

fn mapError(err: anyerror) Status {
    if (err != error.InvalidRedactionCategory or last_err_buf[0] == 0) setLastError(@errorName(err));
    return switch (err) {
        error.Cancelled, error.Canceled => .cancelled,
        error.RedactionLimitExceeded, error.LowQualityTranscript, error.IncompleteDecode, error.RepetitionLoop, error.TokenBudgetExceeded => .recognition_failed,
        error.UnsupportedWaveEncoding, error.UnsupportedWaveList, error.UnsupportedTimeline, error.SeekRequired, error.UnsupportedCodecOrLayout, error.UnsupportedChannelLayout => .unsupported,
        error.OutOfMemory => .out_of_memory,
        error.EndOfStream, error.InvalidAudio, error.StreamTooLong, error.AudioTooShort, error.InvalidAudioFormat, error.TruncatedPcmFrame, error.AudioTooLarge => .invalid_audio,
        error.InvalidAlignment, error.OverlappingTensors, error.MissingVocabulary, error.InvalidVocabulary, error.MissingLoraAlpha, error.InvalidLoraAlpha, error.InvalidLoraRank, error.NoMatchingAdapters, error.MissingAdapterPair, error.AdapterShapeMismatch, error.InvalidAdapterName, error.IncompleteAdapterSet, error.DuplicateAdapter, error.InvalidModel, error.InvalidGgml, error.InvalidGguf, error.InvalidSafetensors => .invalid_model,
        error.UnsupportedAdapterTarget, error.UnsupportedAdapterFormat, error.UnsupportedDtype, error.UnsupportedFormat, error.UnsupportedQuantType => .unsupported,
        error.StreamStarted, error.InvalidResultMode, error.InvalidOptionFlags, error.InvalidHotwordBoost, error.InvalidRepetitionPenalty, error.InvalidSearchSchedule, error.InvalidSpeakerCount, error.InvalidThreadCount, error.GreedyBeamConflict, error.EmptyHotword, error.MissingHotwords, error.MissingWordTimings, error.IndivisibleWordTiming, error.OutputAliasesInput, error.UnsupportedLanguage, error.UnsupportedTask, error.TrackNotFound, error.InvalidVadOptions, error.StreamFormatChanged, error.InvalidOptionsSize, error.InvalidUtf8, error.UnmappedByte, error.InvalidRedactionCategory, error.InvalidArgument => .invalid_argument,
        else => .io_error,
    };
}

fn dupeZ(a: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const buf = try a.allocSentinel(u8, s.len, 0);
    @memcpy(buf, s);
    return buf;
}

export fn zsr_effective_threads_v1() u32 {
    return if (speech.tensor.thread_pool.canSpawnThreads()) speech.tensor.thread_pool.MaxWorkers else 1;
}

export fn zsr_max_threads_v1() u32 {
    return speech.tensor.thread_pool.MaxWorkers;
}

export fn zsr_version_v1() u32 {
    const v = speech.version;
    return @intCast(v.major * 10_000 + v.minor * 100 + v.patch);
}

export fn zsr_last_error_v1() [*:0]const u8 {
    return @ptrCast(&last_err_buf);
}

export fn zsr_default_options_v1() TranscribeOptionsC {
    return .{
        .size = @sizeOf(TranscribeOptionsC),
        .task = 0,
        .beam_size = 1,
        .use_vad = 1,
        .dynamic_audio_ctx = 1,
        .word_timestamps = 0,
        .diarize = 0,
        .temperature_fallback = 1,
        .temperature = 0.0,
        .threads = 4,
    };
}

export fn zsr_model_load_file_v1(path: ?[*]const u8, path_len: usize, out_model: ?*?*ModelHandle) Status {
    if (out_model) |slot| slot.* = null;
    clearLastError();
    const out = out_model orelse return mapError(error.InvalidArgument);
    const p = path orelse return mapError(error.InvalidArgument);
    if (path_len == 0) return mapError(error.InvalidArgument);

    const a = capiAllocator();
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();

    const origin = speech.files.fileId(threaded.io(), p[0..path_len]) catch |err| return mapError(err);
    const m = speech.model.hub.loadFromFile(a, threaded.io(), p[0..path_len]) catch |err| return mapError(err);
    const h = a.create(ModelHandle) catch {
        var tmp = m;
        tmp.deinit(a);
        return mapError(error.OutOfMemory);
    };
    h.* = .{ .model = m, .origin = origin };
    out.* = h;
    return .ok;
}

export fn zsr_model_load_bytes_v1(
    data: ?[*]const u8,
    data_len: usize,
    hint: ?[*]const u8,
    hint_len: usize,
    out_model: ?*?*ModelHandle,
) Status {
    if (out_model) |slot| slot.* = null;
    return zsr_model_load_bytes_with_vocab_v1(data, data_len, hint, hint_len, null, 0, out_model);
}

export fn zsr_model_load_bytes_with_vocab_v1(
    data: ?[*]const u8,
    data_len: usize,
    hint: ?[*]const u8,
    hint_len: usize,
    vocab: ?[*]const u8,
    vocab_len: usize,
    out_model: ?*?*ModelHandle,
) Status {
    if (out_model) |slot| slot.* = null;
    clearLastError();
    const out = out_model orelse return mapError(error.InvalidArgument);
    const d = data orelse return mapError(error.InvalidArgument);
    if (data_len == 0) return mapError(error.InvalidArgument);
    const hint_slice = if (hint) |hp| hp[0..hint_len] else "";

    const a = capiAllocator();
    if ((vocab == null and vocab_len != 0) or (hint == null and hint_len != 0)) return mapError(error.InvalidArgument);
    const m = speech.model.hub.loadFromBytesWithVocab(a, d[0..data_len], hint_slice, if (vocab) |v| v[0..vocab_len] else null) catch |err| return mapError(err);
    const h = a.create(ModelHandle) catch {
        var tmp = m;
        tmp.deinit(a);
        return mapError(error.OutOfMemory);
    };
    h.* = .{ .model = m };
    out.* = h;
    return .ok;
}

export fn zsr_model_new_synthetic_v1(out_model: ?*?*ModelHandle) Status {
    if (out_model) |slot| slot.* = null;
    clearLastError();
    const out = out_model orelse return mapError(error.InvalidArgument);
    const a = capiAllocator();
    const m = speech.model.WhisperModel.initSyntheticTerminating(a, .{
        .n_vocab = 64,
        .n_audio_ctx = 64,
        .n_audio_state = 16,
        .n_audio_head = 2,
        .n_audio_layer = 1,
        .n_text_ctx = 32,
        .n_text_state = 16,
        .n_text_head = 2,
        .n_text_layer = 1,
        .n_mels = 80,
    }) catch |err| return mapError(err);
    const h = a.create(ModelHandle) catch {
        var tmp = m;
        tmp.deinit(a);
        return mapError(error.OutOfMemory);
    };
    h.* = .{ .model = m };
    out.* = h;
    return .ok;
}

export fn zsr_model_attach_lora_file_v1(model: ?*ModelHandle, path: ?[*]const u8, path_len: usize, out_attached: ?*u32) Status {
    if (out_attached) |slot| slot.* = 0;
    clearLastError();
    const h = model orelse return mapError(error.InvalidArgument);
    const p = path orelse return mapError(error.InvalidArgument);
    if (path_len == 0) return mapError(error.InvalidArgument);

    const a = capiAllocator();
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();

    const bytes = std.Io.Dir.cwd().readFileAlloc(threaded.io(), p[0..path_len], a, .limited(256 * 1024 * 1024)) catch |err| return mapError(err);
    defer a.free(bytes);

    const n = speech.model.safetensors.loadLoraAdapter(a, &h.model, bytes) catch |err| return mapError(err);
    if (out_attached) |ptr| ptr.* = @intCast(n);
    return .ok;
}

export fn zsr_model_info_v1(model: ?*const ModelHandle, out_json: ?*?[*]u8, out_len: ?*usize) Status {
    if (out_json) |slot| slot.* = null;
    if (out_len) |slot| slot.* = 0;
    clearLastError();
    const h = model orelse return mapError(error.InvalidArgument);
    const oj = out_json orelse return mapError(error.InvalidArgument);
    const ol = out_len orelse return mapError(error.InvalidArgument);

    const a = capiAllocator();
    const hp = h.model.hparams;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    buf.print(
        a,
        "{{\"preset\":\"{s}\",\"params\":{d},\"weight_bytes\":{d},\"n_vocab\":{d},\"n_mels\":{d},\"n_audio_ctx\":{d},\"n_audio_state\":{d},\"n_audio_head\":{d},\"n_audio_layer\":{d},\"n_text_ctx\":{d},\"n_text_state\":{d},\"n_text_head\":{d},\"n_text_layer\":{d},\"multilingual\":{},\"language_count\":{d}}}",
        .{
            h.model.modelPresetName(),
            h.model.paramCount(),
            h.model.weightBytes(),
            hp.n_vocab,
            hp.n_mels,
            hp.n_audio_ctx,
            hp.n_audio_state,
            hp.n_audio_head,
            hp.n_audio_layer,
            hp.n_text_ctx,
            hp.n_text_state,
            hp.n_text_head,
            hp.n_text_layer,
            h.model.tokenizer.special.is_multilingual,
            h.model.tokenizer.special.n_langs,
        },
    ) catch return mapError(error.OutOfMemory);
    const z = dupeZ(a, buf.items) catch return mapError(error.OutOfMemory);
    oj.* = z.ptr;
    ol.* = z.len;
    return .ok;
}

export fn zsr_model_save_v1(
    model: ?*const ModelHandle,
    path: ?[*]const u8,
    path_len: usize,
    qtype_name: ?[*]const u8,
    qtype_len: usize,
) Status {
    clearLastError();
    const h = model orelse return mapError(error.InvalidArgument);
    const p = path orelse return mapError(error.InvalidArgument);
    if (path_len == 0) return mapError(error.InvalidArgument);
    const q_str: []const u8 = if (qtype_name != null and qtype_len > 0) qtype_name.?[0..qtype_len] else "q8_0";
    const qtype: speech.tensor.quant.QuantType = if (std.ascii.eqlIgnoreCase(q_str, "f32"))
        .f32
    else if (std.ascii.eqlIgnoreCase(q_str, "f16"))
        .f16
    else if (std.ascii.eqlIgnoreCase(q_str, "bf16"))
        .bf16
    else if (std.ascii.eqlIgnoreCase(q_str, "q8_0"))
        .q8_0
    else if (std.ascii.eqlIgnoreCase(q_str, "q5_1"))
        .q5_1
    else if (std.ascii.eqlIgnoreCase(q_str, "q5_0"))
        .q5_0
    else if (std.ascii.eqlIgnoreCase(q_str, "q4_1"))
        .q4_1
    else if (std.ascii.eqlIgnoreCase(q_str, "q4_0"))
        .q4_0
    else {
        setLastError("Unsupported quantization type (expected f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, or q4_0)");
        return .unsupported;
    };

    const a = capiAllocator();
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    if (h.origin) |origin| if (speech.files.fileId(threaded.io(), p[0..path_len]) catch |err| return mapError(err)) |id| if (std.meta.eql(origin, id)) return mapError(error.OutputAliasesInput);
    speech.model.hub.saveModelToFile(a, threaded.io(), p[0..path_len], &h.model, qtype) catch |err| return mapError(err);
    return .ok;
}

export fn zsr_model_free_v1(model: ?*ModelHandle) void {
    const h = model orelse return;
    const a = capiAllocator();
    if (h.refs.fetchSub(1, .acq_rel) != 1) return;
    h.model.deinit(a);
    a.destroy(h);
}

fn parseCOpts(
    a: std.mem.Allocator,
    opts_ptr: ?*const TranscribeOptionsC,
    hotwords_out: *std.ArrayList([]const u8),
    redact_out: *std.ArrayList(speech.decode.redact.RedactCategory),
) !speech.TranscribeOptions {
    var out = speech.TranscribeOptions{};
    const c = opts_ptr orelse return out;
    if (extension(c)) |ex| {
        if (ex.result_mode > 2) return error.InvalidResultMode;
        out.seed = ex.seed;
    }
    const present: u32 = if (c.size >= @sizeOf(PresentOptions)) @as(*const PresentOptions, @ptrCast(c)).present else 0;
    if (present & ~@as(u32, 15) != 0) return error.InvalidOptionFlags;
    if (subnormal(c.temperature) or subnormal(c.hotword_boost)) return error.InvalidArgument;
    if (!std.math.isFinite(c.hotword_boost) or c.hotword_boost < 0 or c.hotword_boost > 100) return error.InvalidHotwordBoost;
    if (!std.math.isFinite(c.repetition_penalty) or (c.repetition_penalty != 0 and (c.repetition_penalty < 1 or c.repetition_penalty > 10))) return error.InvalidRepetitionPenalty;
    if (c.task > 1) return error.UnsupportedTask;
    if (present & 8 != 0 and c.beam_size > 1) return error.GreedyBeamConflict;
    out.task = if (c.task == 1) .translate else .transcribe;
    if (present & 8 != 0) out.recovery_beam = 1;
    out.beam_size = if (c.beam_size == 0) 1 else c.beam_size;
    out.best_of = if (c.best_of == 0) 1 else c.best_of;
    out.patience = if (c.patience == 0) 1 else c.patience;
    speech.decode.decoder.validateSchedule(out.beam_size, out.best_of, out.patience, c.temperature, c.temperature_fallback != 0) catch return error.InvalidSearchSchedule;
    out.hotword_boost = if (c.hotword_boost > 0.0 or present & 1 != 0) c.hotword_boost else 2.5;
    if (c.vad_min_silence_ms > 0 or present & 2 != 0) out.vad.min_silence_ms = c.vad_min_silence_ms;
    if (c.vad_speech_pad_ms > 0 or present & 4 != 0) out.vad.speech_pad_ms = c.vad_speech_pad_ms;
    out.use_vad = c.use_vad != 0;
    if (!out.use_vad and (present & 6 != 0 or c.vad_min_silence_ms != 0 or c.vad_speech_pad_ms != 0)) return error.InvalidVadOptions;
    out.dynamic_audio_ctx = c.dynamic_audio_ctx != 0;
    out.word_timestamps = c.word_timestamps != 0;
    out.without_timestamps = c.without_timestamps != 0;
    if (c.speakers > 1024) return error.InvalidSpeakerCount;
    if (c.threads > speech.tensor.thread_pool.MaxWorkers) return error.InvalidThreadCount;
    if (c.vad_min_silence_ms > 60000 or c.vad_speech_pad_ms > 60000) return error.InvalidVadOptions;
    out.diarize = (c.diarize != 0) or (c.speakers > 0);
    out.diarize_opts = .{ .num_speakers = c.speakers };
    out.temperature_fallback = c.temperature_fallback != 0;
    out.temperature = c.temperature;
    out.repetition_penalty = if (c.repetition_penalty > 0.0) c.repetition_penalty else 1.0;
    out.condition_on_previous_text = c.no_condition_on_prev == 0;
    out.n_threads = if (c.threads == 0) 4 else c.threads;
    if (c.language) |l| {
        const s = std.mem.span(l);
        if (std.mem.trim(u8, s, " \r\n\t").len == 0) return error.UnsupportedLanguage;
        out.language = std.mem.trim(u8, s, " \r\n\t");
    }
    if (c.prompt) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) out.prompt = s;
    }
    if (c.hotwords) |hw| {
        var it = std.mem.splitAny(u8, std.mem.span(hw), ",;\n");
        while (it.next()) |tok| {
            const tr = std.mem.trim(u8, tok, " \t\r");
            if (tr.len == 0) return error.EmptyHotword;
            try hotwords_out.append(a, tr);
        }
        out.hotwords = hotwords_out.items;
    }
    if (out.hotwords.len == 0 and (c.hotwords != null or c.hotword_boost != 0 or present & 1 != 0)) return error.MissingHotwords;
    if (c.redact) |rc| {
        const parsed = speech.decode.redact.RedactCategory.parseList(a, std.mem.span(rc)) catch |err| {
            var buf: [160]u8 = undefined;
            setLastError(speech.decode.redact.RedactCategory.diagnostic(std.mem.span(rc), &buf, err));
            return err;
        };
        defer a.free(parsed);
        try redact_out.appendSlice(a, parsed);
        out.redact = redact_out.items;
    }
    if (qualityOptions(c)) |q| {
        if (q.flags & ~@as(u32, 4095) != 0) return error.InvalidOptionFlags;
        try applyMasks(&out, q.flags);
        out.group_redactions = q.flags & 4 != 0;
        if (out.group_redactions and out.redact.len == 0) return error.InvalidArgument;

        if (q.flags & 16 != 0) out.no_speech_threshold = q.no_speech;
        if (q.flags & 32 != 0) out.compression_ratio_threshold = q.compression;
        if (q.flags & 64 != 0) out.logprob_threshold = q.logprob;
        if (subnormal(out.logprob_threshold) or subnormal(out.no_speech_threshold)) return error.InvalidArgument;
        if (!std.math.isFinite(out.compression_ratio_threshold) or !std.math.isFinite(out.logprob_threshold) or out.compression_ratio_threshold < std.math.floatMin(f32)) return error.InvalidArgument;
    }
    if (c.draft_model) |dm| out.draft_model = &dm.model;
    return out;
}

fn buildOwnedResult(a: std.mem.Allocator, tr: speech.Transcript) !*OwnedResult {
    return buildResult(a, tr, .both);
}

fn buildResult(a: std.mem.Allocator, full: speech.Transcript, mode: Mode) !*OwnedResult {
    const json_z = if (mode == .native) try dupeZ(a, "") else try speech.formats.renderVerboseJsonZ(a, full);
    errdefer a.free(json_z);
    var tr = full;
    if (mode == .json) {
        tr.text = &.{};
        tr.language = &.{};
        tr.segments = &.{};
    }
    const owned = try a.create(OwnedResult);
    errdefer a.destroy(owned);

    const text_z = try dupeZ(a, tr.text);
    errdefer a.free(text_z);
    const lang_z = try dupeZ(a, tr.language);
    errdefer a.free(lang_z);
    const segments = try a.alloc(SegmentC, tr.segments.len);
    errdefer a.free(segments);
    const seg_strs = try a.alloc([:0]u8, tr.segments.len);
    errdefer a.free(seg_strs);
    const seg_words = try a.alloc([]WordC, tr.segments.len);
    errdefer a.free(seg_words);

    var total_words: usize = 0;
    for (tr.segments) |s| total_words += s.words.len;
    const details = try a.alloc(SegmentDetails, tr.segments.len);
    errdefer a.free(details);
    const approximate = try a.alloc(bool, total_words);
    errdefer a.free(approximate);
    const word_strs = try a.alloc([:0]u8, total_words);
    errdefer a.free(word_strs);

    var wi_global: usize = 0;
    var started: usize = 0;
    errdefer {
        for (word_strs[0..wi_global]) |str| a.free(str);
        for (seg_words[0..started]) |words| a.free(words);
        for (seg_strs[0..started]) |str| a.free(str);
    }
    for (tr.segments, 0..) |s, si| {
        details[si] = .{
            .compression_ratio = s.compression_ratio,
            .candidate_margin = s.candidate_margin,
            .display_end_ms = s.display_end_ms,
            .warning_flags = s.warning_flags,
            .confidence_available = s.confidence_available,
            .redaction_continuation = s.redaction_continuation,
        };
        seg_strs[si] = try dupeZ(a, s.text);
        seg_words[si] = &.{};
        started += 1;
        if (s.words.len > 0) {
            const w_arr = try a.alloc(WordC, s.words.len);
            seg_words[si] = w_arr;
            for (s.words, 0..) |w, wi| {
                approximate[wi_global] = w.approximate;
                word_strs[wi_global] = try dupeZ(a, w.text);
                w_arr[wi] = .{
                    .text = word_strs[wi_global].ptr,
                    .text_len = word_strs[wi_global].len,
                    .start_ms = w.start_ms,
                    .end_ms = w.end_ms,
                    .probability = w.probability,
                };
                wi_global += 1;
            }
        }

        segments[si] = .{
            .id = s.id,
            .start_ms = s.start_ms,
            .end_ms = s.end_ms,
            .speaker = if (s.speaker) |sp| @intCast(sp) else -1,
            .avg_logprob = s.avg_logprob,
            .no_speech_prob = s.no_speech_prob,
            .text = seg_strs[si].ptr,
            .text_len = seg_strs[si].len,
            .words = if (seg_words[si].len > 0) seg_words[si].ptr else null,
            .word_count = seg_words[si].len,
        };
    }

    owned.* = .{
        .mode = mode,
        .task = tr.task,
        .timings = tr.timings,
        .details = details,
        .approximate = approximate,
        .delivered = @max(full.segment_count, full.segments.len),
        .c_res = .{
            .text = text_z.ptr,
            .text_len = text_z.len,
            .language = lang_z.ptr,
            .language_len = lang_z.len,
            .json = json_z.ptr,
            .json_len = json_z.len,
            .language_prob = tr.language_prob,
            .duration_ms = tr.duration_ms,
            .processing_ms = tr.processing_ms,
            .rtf = tr.rtf,
            .segments = if (segments.len > 0) segments.ptr else null,
            .segment_count = segments.len,
        },
        .text_z = text_z,
        .lang_z = lang_z,
        .json_z = json_z,
        .segments = segments,
        .seg_strs = seg_strs,
        .seg_words = seg_words,
        .word_strs = word_strs,
    };
    return owned;
}

fn parsePreprocessOpts(opts_ptr: ?*const TranscribeOptionsC) speech.audio.ingest.PreprocessOptions {
    const c = opts_ptr orelse return .{};
    return .{
        .strict_wave = if (qualityOptions(c)) |q| q.flags & 8 != 0 else false,
        .track_id = if (extension(c)) |ex| if (ex.track_id != 0) ex.track_id else null else null,
        .remove_dc = true,
        .highpass_80hz = c.highpass != 0,
        .normalize_rms = c.normalize != 0,
    };
}

export fn zsr_validate_options_v1(model: ?*const ModelHandle, opts: ?*const TranscribeOptionsC) Status {
    clearLastError();
    if (opts) |options| if (options.size < @sizeOf(TranscribeOptionsC)) return mapError(error.InvalidOptionsSize);
    const h = model orelse return mapError(error.InvalidArgument);
    const a = capiAllocator();
    var hw: std.ArrayList([]const u8) = .empty;
    defer hw.deinit(a);
    var rc: std.ArrayList(speech.decode.redact.RedactCategory) = .empty;
    defer rc.deinit(a);
    const parsed = parseCOpts(a, opts, &hw, &rc) catch |err| return mapError(err);
    var session = speech.decode.Transcriber.Session.init(a, &h.model, parsed) catch |err| return mapError(err);
    session.deinit();
    return .ok;
}

export fn zsr_transcribe_pcm_f32_v1(
    model: ?*const ModelHandle,
    samples: ?[*]const f32,
    sample_count: usize,
    sample_rate: u32,
    channels: u8,
    opts: ?*const TranscribeOptionsC,
    out_result: ?*?*ResultC,
) Status {
    if (out_result) |slot| slot.* = null;
    clearLastError();
    if (opts) |options| {
        if (options.size < @sizeOf(TranscribeOptionsC)) return mapError(error.InvalidOptionsSize);
    }
    const h = model orelse return mapError(error.InvalidArgument);
    const s = samples orelse return mapError(error.InvalidArgument);
    const out = out_result orelse return mapError(error.InvalidArgument);
    if (sample_count == 0 or sample_rate == 0 or channels == 0) return mapError(error.InvalidArgument);

    const a = capiAllocator();
    var hw: std.ArrayList([]const u8) = .empty;
    defer hw.deinit(a);
    var rc: std.ArrayList(speech.decode.redact.RedactCategory) = .empty;
    defer rc.deinit(a);
    const t_opts = parseCOpts(a, opts, &hw, &rc) catch |err| return mapError(err);

    const tr = speech.decode.Transcriber.transcribe(a, &h.model, .{ .f32_pcm = .{ .samples = s[0..sample_count], .rate = sample_rate, .channels = channels } }, parsePreprocessOpts(opts), t_opts) catch |err| return mapError(err);
    defer tr.deinit(a);

    const owned = buildResult(a, tr, resultMode(opts)) catch |err| return mapError(err);
    out.* = &owned.c_res;
    return .ok;
}

export fn zsr_transcribe_pcm_s16le_v1(
    model: ?*const ModelHandle,
    samples: ?[*]const i16,
    sample_count: usize,
    sample_rate: u32,
    channels: u8,
    opts: ?*const TranscribeOptionsC,
    out_result: ?*?*ResultC,
) Status {
    if (out_result) |slot| slot.* = null;
    clearLastError();
    if (opts) |options| {
        if (options.size < @sizeOf(TranscribeOptionsC)) return mapError(error.InvalidOptionsSize);
    }
    const h = model orelse return mapError(error.InvalidArgument);
    const s = samples orelse return mapError(error.InvalidArgument);
    const out = out_result orelse return mapError(error.InvalidArgument);
    if (sample_count == 0 or sample_rate == 0 or channels == 0) return mapError(error.InvalidArgument);

    const a = capiAllocator();
    const bytes = std.mem.sliceAsBytes(s[0..sample_count]);
    var hw: std.ArrayList([]const u8) = .empty;
    defer hw.deinit(a);
    var rc: std.ArrayList(speech.decode.redact.RedactCategory) = .empty;
    defer rc.deinit(a);
    const t_opts = parseCOpts(a, opts, &hw, &rc) catch |err| return mapError(err);

    const tr = speech.decode.Transcriber.transcribe(a, &h.model, .{ .s16le = .{ .bytes = bytes, .rate = sample_rate, .channels = channels } }, parsePreprocessOpts(opts), t_opts) catch |err| return mapError(err);
    defer tr.deinit(a);

    const owned = buildResult(a, tr, resultMode(opts)) catch |err| return mapError(err);
    out.* = &owned.c_res;
    return .ok;
}

export fn zsr_result_format_v1(
    result: ?*const ResultC,
    format: ?[*]const u8,
    format_len: usize,
    max_line_width: u32,
    max_words_per_cue: u32,
    out_text: ?*?[*]u8,
    out_len: ?*usize,
) Status {
    if (out_text) |slot| slot.* = null;
    if (out_len) |slot| slot.* = 0;
    clearLastError();
    const r = result orelse return mapError(error.InvalidArgument);
    const fp = format orelse return mapError(error.InvalidArgument);
    const ot = out_text orelse return mapError(error.InvalidArgument);
    const ol = out_len orelse return mapError(error.InvalidArgument);
    if (format_len == 0 or (max_line_width > 4096 and max_line_width != std.math.maxInt(u32)) or max_words_per_cue > 4096) return mapError(error.InvalidArgument);

    const out_fmt = speech.OutputFormat.fromName(fp[0..format_len]) orelse return mapError(error.UnsupportedFormat);
    const a = capiAllocator();
    const owned: *const OwnedResult = @fieldParentPtr("c_res", r);
    if (out_fmt != .srt and out_fmt != .vtt and out_fmt != .html and (max_words_per_cue != 0 or (max_line_width != 0 and max_line_width != 42))) return mapError(error.InvalidArgument);
    if (owned.mode == .json and out_fmt != .verbose_json) return mapError(error.UnsupportedFormat);
    if (out_fmt == .txt) {
        const z = a.allocSentinel(u8, owned.text_z.len + 1, 0) catch return mapError(error.OutOfMemory);
        @memcpy(z[0..owned.text_z.len], owned.text_z);
        z[owned.text_z.len] = '\n';
        ot.* = z.ptr;
        ol.* = z.len;
        return .ok;
    }
    if (out_fmt == .verbose_json and owned.mode != .native) {
        const z = dupeZ(a, owned.json_z) catch |err| return mapError(err);
        ot.* = z.ptr;
        ol.* = z.len;
        return .ok;
    }

    const segs = a.alloc(speech.Segment, owned.segments.len) catch return mapError(error.OutOfMemory);
    defer a.free(segs);

    var total_words: usize = 0;
    for (owned.seg_words) |sw| total_words += sw.len;
    const words_flat = a.alloc(speech.decode.align_mod.WordTiming, total_words) catch return mapError(error.OutOfMemory);
    defer a.free(words_flat);

    var w_off: usize = 0;
    for (owned.segments, 0..) |cs, si| {
        const w_len = owned.seg_words[si].len;
        for (owned.seg_words[si], 0..) |cw, wi| {
            words_flat[w_off + wi] = .{
                .text = @constCast(cw.text[0..cw.text_len]),
                .start_ms = cw.start_ms,
                .end_ms = cw.end_ms,
                .probability = cw.probability,
                .approximate = owned.approximate[w_off + wi],
            };
        }
        segs[si] = .{
            .id = cs.id,
            .start_ms = cs.start_ms,
            .end_ms = cs.end_ms,
            .text = owned.seg_strs[si],
            .speaker = if (cs.speaker >= 0) @intCast(cs.speaker) else null,
            .confidence_available = owned.details[si].confidence_available,
            .compression_ratio = owned.details[si].compression_ratio,
            .candidate_margin = owned.details[si].candidate_margin,
            .warning_flags = owned.details[si].warning_flags,
            .display_end_ms = owned.details[si].display_end_ms,
            .redaction_continuation = owned.details[si].redaction_continuation,
            .avg_logprob = cs.avg_logprob,
            .no_speech_prob = cs.no_speech_prob,
            .words = words_flat[w_off .. w_off + w_len],
        };
        w_off += w_len;
    }

    const tr_view = speech.Transcript{
        .segment_count = owned.delivered,
        .task = owned.task,
        .timings = owned.timings,
        .text = owned.text_z,
        .language = owned.lang_z,
        .language_prob = r.language_prob,
        .duration_ms = r.duration_ms,
        .processing_ms = r.processing_ms,
        .rtf = r.rtf,
        .segments = segs,
    };

    const rendered = speech.formats.renderWithOptions(a, tr_view, out_fmt, .{
        .max_line_width = if (max_line_width == std.math.maxInt(u32)) 0 else if (max_line_width == 0) 42 else max_line_width,
        .strict_cues = true,
        .max_words_per_cue = max_words_per_cue,
    }) catch |err| return mapError(err);
    defer a.free(rendered);

    const z = dupeZ(a, rendered) catch return mapError(error.OutOfMemory);
    ot.* = z.ptr;
    ol.* = z.len;
    return .ok;
}

const ReadFn = *const fn (?*anyopaque, [*]u8, u32) callconv(.c) u32;
const EmitFn = *const fn (?*anyopaque, [*]const u8, usize) callconv(.c) bool;
const InputCallbacks = struct {
    reader: std.Io.Reader,
    context: ?*anyopaque,
    pull: ReadFn,
    emit: ?EmitFn,
    aborted: bool = false,
    cancelled: bool = false,

    fn stream(r: *std.Io.Reader, w: *std.Io.Writer, limit: std.Io.Limit) std.Io.Reader.StreamError!usize {
        const self: *InputCallbacks = @fieldParentPtr("reader", r);
        const buf = try w.writableSliceGreedy(1);
        const capacity: u32 = @intCast(limit.minInt(@min(buf.len, 32768)));
        if (capacity == 0) return 0;
        const n = self.pull(self.context, buf.ptr, capacity);
        if (n == std.math.maxInt(u32)) {
            self.cancelled = true;
            return error.ReadFailed;
        }
        if (n > capacity) {
            self.aborted = true;
            return error.ReadFailed;
        }
        if (n == 0) return error.EndOfStream;
        w.advance(n);
        return n;
    }

    fn publish(raw: *anyopaque, seg: *const speech.Segment) !void {
        const self: *InputCallbacks = @ptrCast(@alignCast(raw));
        var copy = seg.*;
        const line = try speech.formats.renderJsonl(capiAllocator(), .{ .text = &.{}, .language = &.{}, .language_prob = 0, .duration_ms = 0, .processing_ms = 0, .rtf = 0, .segments = (&copy)[0..1] });
        defer capiAllocator().free(line);
        if (!self.emit.?(self.context, line.ptr, line.len)) return error.Cancelled;
    }
};

export fn zsr_transcribe_reader_v1(model: ?*ModelHandle, ctx: ?*anyopaque, pull: ?ReadFn, emit: ?EmitFn, opts: ?*const TranscribeOptionsC, out_result: ?*?*ResultC) Status {
    if (out_result) |slot| slot.* = null;
    clearLastError();
    const h = model orelse return mapError(error.InvalidArgument);
    const out = out_result orelse return mapError(error.InvalidArgument);
    if (opts) |c| if (c.size < @sizeOf(TranscribeOptionsC)) return mapError(error.InvalidOptionsSize);
    const a = capiAllocator();
    var buf: [32768]u8 = undefined;
    var input = InputCallbacks{ .reader = .{ .buffer = &buf, .seek = 0, .end = 0, .vtable = &.{ .stream = InputCallbacks.stream } }, .context = ctx, .pull = pull orelse return mapError(error.InvalidArgument), .emit = emit };
    var hw: std.ArrayList([]const u8) = .empty;
    defer hw.deinit(a);
    var rc: std.ArrayList(speech.decode.redact.RedactCategory) = .empty;
    defer rc.deinit(a);
    var options = parseCOpts(a, opts, &hw, &rc) catch |err| return mapError(err);
    if (emit != null) {
        options.segment_cb = .{ .ctx = &input, .write = InputCallbacks.publish };
        options.callback_only = true;
    }
    // User callbacks may release their model references during the call.
    _ = h.refs.fetchAdd(1, .monotonic);
    defer zsr_model_free_v1(h);
    const draft = if (opts) |c| c.draft_model else null;
    if (draft) |d| _ = @constCast(d).refs.fetchAdd(1, .monotonic);
    defer if (draft) |d| zsr_model_free_v1(@constCast(d));
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const tr = speech.decode.Transcriber.transcribe(a, &h.model, .{ .reader = .{ .input = &input.reader, .io = threaded.io() } }, parsePreprocessOpts(opts), options) catch |err| return mapError(if (input.cancelled) error.Cancelled else if (input.aborted) error.ReadFailed else err);
    defer tr.deinit(a);
    const owned = buildResult(a, tr, resultMode(opts)) catch |err| return mapError(err);
    out.* = &owned.c_res;
    return .ok;
}

export fn zsr_transcribe_bytes_v1(
    model: ?*const ModelHandle,
    data: ?[*]const u8,
    data_len: usize,
    opts: ?*const TranscribeOptionsC,
    out_result: ?*?*ResultC,
) Status {
    if (out_result) |slot| slot.* = null;
    clearLastError();
    if (opts) |options| {
        if (options.size < @sizeOf(TranscribeOptionsC)) return mapError(error.InvalidOptionsSize);
    }
    const h = model orelse return mapError(error.InvalidArgument);
    const d = data orelse return mapError(error.InvalidArgument);
    const out = out_result orelse return mapError(error.InvalidArgument);
    if (data_len == 0) return mapError(error.InvalidArgument);

    const a = capiAllocator();
    var hw: std.ArrayList([]const u8) = .empty;
    defer hw.deinit(a);
    var rc: std.ArrayList(speech.decode.redact.RedactCategory) = .empty;
    defer rc.deinit(a);
    const t_opts = parseCOpts(a, opts, &hw, &rc) catch |err| return mapError(err);

    const tr = speech.decode.Transcriber.transcribe(a, &h.model, .{ .bytes = d[0..data_len] }, parsePreprocessOpts(opts), t_opts) catch |err| return mapError(err);
    defer tr.deinit(a);

    const owned = buildResult(a, tr, resultMode(opts)) catch |err| return mapError(err);
    out.* = &owned.c_res;
    return .ok;
}

export fn zsr_transcribe_file_v1(
    model: ?*const ModelHandle,
    path: ?[*]const u8,
    path_len: usize,
    opts: ?*const TranscribeOptionsC,
    out_result: ?*?*ResultC,
) Status {
    if (out_result) |slot| slot.* = null;
    clearLastError();
    if (opts) |options| {
        if (options.size < @sizeOf(TranscribeOptionsC)) return mapError(error.InvalidOptionsSize);
    }
    const h = model orelse return mapError(error.InvalidArgument);
    const p = path orelse return mapError(error.InvalidArgument);
    const out = out_result orelse return mapError(error.InvalidArgument);
    if (path_len == 0) return mapError(error.InvalidArgument);

    const a = capiAllocator();
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();

    var hw: std.ArrayList([]const u8) = .empty;
    defer hw.deinit(a);
    var rc: std.ArrayList(speech.decode.redact.RedactCategory) = .empty;
    defer rc.deinit(a);
    const t_opts = parseCOpts(a, opts, &hw, &rc) catch |err| return mapError(err);

    const tr = speech.decode.Transcriber.transcribe(a, &h.model, .{ .file = .{ .io = threaded.io(), .path = p[0..path_len] } }, parsePreprocessOpts(opts), t_opts) catch |err| return mapError(err);
    defer tr.deinit(a);

    const owned = buildResult(a, tr, resultMode(opts)) catch |err| return mapError(err);
    out.* = &owned.c_res;
    return .ok;
}

export fn zsr_detect_language_bytes_v1(
    model: ?*const ModelHandle,
    data: ?[*]const u8,
    data_len: usize,
    out_lang: ?*?[*]u8,
    out_lang_len: ?*usize,
    out_prob: ?*f32,
) Status {
    return zsr_detect_language_ex_v1(model, data, data_len, 0, 4, false, false, out_lang, out_lang_len, out_prob);
}

export fn zsr_detect_language_ex_v1(model: ?*const ModelHandle, data: ?[*]const u8, data_len: usize, track: u32, threads: u32, highpass: bool, normalize: bool, out_lang: ?*?[*]u8, out_lang_len: ?*usize, out_prob: ?*f32) Status {
    return zsr_detect_language_scan_v1(model, data, data_len, track, threads, highpass, normalize, out_lang, out_lang_len, out_prob, null, null);
}

export fn zsr_detect_language_scan_v1(model: ?*const ModelHandle, data: ?[*]const u8, data_len: usize, track: u32, threads: u32, highpass: bool, normalize: bool, out_lang: ?*?[*]u8, out_lang_len: ?*usize, out_prob: ?*f32, scanned_ms: ?*u64, reason: ?*u32) Status {
    if (scanned_ms) |v| v.* = 0;
    if (reason) |v| v.* = 0;
    if (out_lang) |slot| slot.* = null;
    if (out_lang_len) |slot| slot.* = 0;
    if (out_prob) |slot| slot.* = 0;
    clearLastError();
    const h = model orelse return mapError(error.InvalidArgument);
    const d = data orelse return mapError(error.InvalidArgument);
    const ol = out_lang orelse return mapError(error.InvalidArgument);
    const oll = out_lang_len orelse return mapError(error.InvalidArgument);
    if (data_len == 0) return mapError(error.InvalidArgument);

    const a = capiAllocator();
    const source = speech.audio.ingest.Source{ .bytes = d[0..data_len] };
    if (threads == 0 or threads > speech.tensor.thread_pool.MaxWorkers) return mapError(error.InvalidArgument);
    var scan: speech.audio.ingest.DetectionScan = .{};
    const head = source.speechPrefix(a, .{ .detection_scan = &scan, .track_id = if (track == 0) null else track, .highpass_80hz = highpass, .normalize_rms = normalize }, null) catch |err| return mapError(err);
    defer a.free(head);

    const probs = speech.model.Engine.detectSpeech(a, &h.model, head, threads, null) catch |err| return mapError(err);
    defer a.free(probs);
    const best_code = if (probs.len > 0) probs[0].code else "en";
    const best_prob: f32 = if (probs.len > 0) probs[0].prob else 1.0;

    const z = dupeZ(a, best_code) catch return mapError(error.OutOfMemory);
    ol.* = z.ptr;
    oll.* = z.len;
    if (out_prob) |p| p.* = best_prob;
    if (scanned_ms) |v| v.* = scan.scanned_ms;
    if (reason) |v| v.* = switch (scan.reason) {
        .speech => 1,
        .silence => 2,
        .scan_limit => 3,
    };
    return .ok;
}

export fn zsr_result_delivered_count_v1(result: ?*const ResultC) usize {
    const owned: *const OwnedResult = @fieldParentPtr("c_res", result orelse return 0);
    return owned.delivered;
}

export fn zsr_word_approximate_v1(result: ?*const ResultC, index: usize) bool {
    const owned: *const OwnedResult = @fieldParentPtr("c_res", result orelse return true);
    return index >= owned.approximate.len or owned.approximate[index];
}

export fn zsr_result_free_v1(result: ?*ResultC) void {
    const r = result orelse return;
    const owned: *OwnedResult = @fieldParentPtr("c_res", r);
    freeOwnedResult(capiAllocator(), owned);
}

fn freeOwnedResult(a: std.mem.Allocator, owned: *OwnedResult) void {
    a.free(owned.details);
    a.free(owned.approximate);
    a.free(owned.text_z);
    a.free(owned.lang_z);
    a.free(owned.json_z);
    for (owned.seg_strs) |s| a.free(s);
    a.free(owned.seg_strs);
    for (owned.seg_words) |w| if (w.len > 0) a.free(w);
    a.free(owned.seg_words);
    for (owned.word_strs) |ws| a.free(ws);
    a.free(owned.word_strs);
    a.free(owned.segments);
    a.destroy(owned);
}

export fn zsr_stream_new_v1(model: ?*const ModelHandle, step_ms: u32, out_stream: ?*?*StreamHandle) Status {
    if (out_stream) |slot| slot.* = null;
    const status = zsr_stream_new_ex_v1(model, step_ms, 2, 1200, 4, null, out_stream);
    if (status != .ok) return status;
    return zsr_stream_adaptive_endpoint_v1(out_stream.?.*, true);
}

export fn zsr_stream_new_ex_v1(
    model: ?*const ModelHandle,
    step_ms: u32,
    agreement_n: u32,
    silence_commit_ms: u32,
    threads: u32,
    language: ?[*:0]const u8,
    out_stream: ?*?*StreamHandle,
) Status {
    if (out_stream) |slot| slot.* = null;
    clearLastError();
    const h = model orelse return mapError(error.InvalidArgument);
    const out = out_stream orelse return mapError(error.InvalidArgument);
    const a = capiAllocator();
    const trimmed = if (language) |l| std.mem.trim(u8, std.mem.span(l), " \r\t\n") else null;
    if (trimmed != null and trimmed.?.len == 0) return mapError(error.UnsupportedLanguage);
    speech.decode.decoder.validateLanguage(&h.model, trimmed, .transcribe) catch |err| return mapError(err);
    if (threads > speech.tensor.thread_pool.MaxWorkers or agreement_n == 1 or agreement_n > 8 or step_ms > @min(@as(u32, h.model.hparams.n_audio_ctx) * 20, 24000)) return mapError(error.InvalidArgument);
    const sh = a.create(StreamHandle) catch return mapError(error.OutOfMemory);
    const lang_opt: ?[]const u8 = if (trimmed) |s| blk: {
        break :blk if (s.len > 0) a.dupe(u8, s) catch {
            a.destroy(sh);
            return mapError(error.OutOfMemory);
        } else null;
    } else null;
    _ = @constCast(h).refs.fetchAdd(1, .monotonic);
    sh.* = .{
        .owner = @constCast(h),
        .session = speech.StreamSession.init(a, &h.model, .{
            .recovery_beam = 3,
            .step_ms = if (step_ms == 0) 1000 else step_ms,
            .agreement_n = if (agreement_n == 0) 2 else agreement_n,
            .silence_commit_ms = silence_commit_ms,
            .adaptive_endpoint = false,
            .decode = .{
                .language = lang_opt,
                .without_timestamps = true,
                .temperature_fallback = false,
                .n_threads = if (threads == 0) 4 else threads,
            },
        }),
    };
    out.* = sh;
    return .ok;
}

fn wrapStreamUpdate(owned: *OwnedStreamUpdate, upd: speech.StreamUpdate) void {
    owned.* = .{ .update = upd, .c_upd = .{
        .confirmed_text = upd.confirmed_text.ptr,
        .confirmed_len = upd.confirmed_text.len,
        .tentative_text = upd.tentative_text.ptr,
        .tentative_len = upd.tentative_text.len,
        .audio_cursor_ms = @intCast(@min(upd.audio_cursor_ms, std.math.maxInt(u32))),
    } };
}

export fn zsr_stream_update_time_ms_v1(update: ?*const StreamUpdateC) u64 {
    const owned: *const OwnedStreamUpdate = @fieldParentPtr("c_upd", update orelse return 0);
    return owned.update.audio_cursor_ms;
}

fn subnormal(x: f32) bool {
    const bits = @as(u32, @bitCast(x)) & 0x7fff_ffff;
    return bits != 0 and bits < 0x0080_0000;
}
const MaskFlag = struct {
    const spoken: u32 = 1;
    const codes: u32 = 2;
    const ssn: u32 = 128;
    const birth: u32 = 256;
    const mailbox: u32 = 512;
    const card: u32 = 1024;
    const quantities: u32 = 2048;
    const stream = spoken | codes | ssn | birth | mailbox | card | quantities;
};
fn applyMasks(opts: anytype, flags: u32) !void {
    const Category = speech.decode.redact.RedactCategory;
    try speech.decode.redact.validateModifiers(opts.redact, flags & MaskFlag.spoken != 0, flags & MaskFlag.codes != 0);
    for ([_]Category{ .ssn, .dob, .email, .card }, [_]u32{ MaskFlag.ssn, MaskFlag.birth, MaskFlag.mailbox, MaskFlag.card }) |cat, bit| {
        if (flags & bit != 0 and std.mem.indexOfScalar(Category, opts.redact, cat) == null) return error.InvalidArgument;
    }
    if (flags & MaskFlag.quantities != 0 and std.mem.indexOfScalar(Category, opts.redact, .phone) == null and std.mem.indexOfScalar(Category, opts.redact, .ip) == null) return error.InvalidArgument;
    opts.spoken_digits = flags & MaskFlag.spoken != 0;
    opts.verification_codes = flags & MaskFlag.codes != 0;
    opts.partial_ssn = flags & MaskFlag.ssn != 0;
    opts.birth_cues_only = flags & MaskFlag.birth != 0;
    opts.internal_mailboxes = flags & MaskFlag.mailbox != 0;
    opts.partial_card = flags & MaskFlag.card != 0;
    opts.preserve_quantities = flags & MaskFlag.quantities != 0;
}
export fn zsr_stream_update_reason_v1(update: ?*const StreamUpdateC) u32 {
    const owned: *const OwnedStreamUpdate = @fieldParentPtr("c_upd", update orelse return 0);
    return @backingInt(owned.update.reason);
}
export fn zsr_stream_update_start_ms_v1(update: ?*const StreamUpdateC) u64 {
    const owned: *const OwnedStreamUpdate = @fieldParentPtr("c_upd", update orelse return 0);
    return owned.update.span_start_ms;
}
export fn zsr_stream_pending_v1(stream: ?*const StreamHandle) bool {
    const sh = stream orelse return false;
    const s = &sh.session;
    return sh.pcm.pending.items.len != 0 or s.private_tail.items.len != 0 or s.prev_hypothesis.len > s.confirmed_prefix_len or s.needs_final or s.pcm_buf.items.len > s.context_samples or (sh.pcm.filter != null and sh.pcm.rate != 16000);
}
export fn zsr_stream_frame_remaining_v1(stream: ?*const StreamHandle) u32 {
    const sh = stream orelse return 0;
    if (sh.pcm.pending.items.len == 0) return 0;
    return sh.pcm.channels - @as(u32, @intCast(sh.pcm.pending.items.len / 2));
}
export fn zsr_stream_silence_ms_v1(stream: ?*const StreamHandle) u32 {
    const sh = stream orelse return 0;
    const v = sh.session.opts.silence_commit_ms;
    return if (v == 0) 0 else @max(v, 125);
}
// Caller supplies the capacity in bytes. Future revisions can append fields.
const StreamDiagnostics = extern struct {
    size: u32,
    generation: u32,
    requested_ms: u32,
    effective_ms: u32,
    mask_flags: u32,
    remaining_frame_samples: u32,
    pending: u32,
    stage: u32,
    source_frames: u32,
    recognizer_samples: u32,
};
export fn zsr_stream_diagnostics_v1(stream: ?*const StreamHandle, out: ?*StreamDiagnostics) Status {
    clearLastError();
    const sh = stream orelse return mapError(error.InvalidArgument);
    const d = out orelse return mapError(error.InvalidArgument);
    if (d.size < @sizeOf(StreamDiagnostics)) return mapError(error.InvalidArgument);
    const s = &sh.session;
    const pending = zsr_stream_pending_v1(sh);
    const remaining = zsr_stream_frame_remaining_v1(sh);
    const buffered = s.pcm_buf.items.len -| s.context_samples;
    d.* = .{
        .size = @sizeOf(StreamDiagnostics),
        .generation = sh.generation,
        .requested_ms = sh.session.opts.silence_commit_ms,
        .effective_ms = zsr_stream_silence_ms_v1(sh),
        .mask_flags = sh.mask_flags,
        .remaining_frame_samples = remaining,
        .pending = @intFromBool(pending),
        .source_frames = @intCast(sh.pcm.frames.items.len),
        .recognizer_samples = @intCast(buffered),
        .stage = if (!pending) 0 else if (remaining != 0) 1 else if (s.private_tail.items.len != 0) 4 else if (buffered == 0 and sh.pcm.rate != 16000 and sh.pcm.filter != null) 2 else 3,
    };
    return .ok;
}
export fn zsr_stream_update_changed_v1(update: ?*const StreamUpdateC) bool {
    const owned: *const OwnedStreamUpdate = @fieldParentPtr("c_upd", update orelse return false);
    return owned.update.tentative_changed;
}

export fn zsr_stream_adaptive_endpoint_v1(stream: ?*StreamHandle, enabled: bool) Status {
    clearLastError();
    const sh = stream orelse return mapError(error.InvalidArgument);
    if (sh.session.total_samples_seen != 0 or sh.pcm.rate != 0) return mapError(error.StreamStarted);
    sh.session.opts.adaptive_endpoint = enabled;
    return .ok;
}

export fn zsr_stream_lock_language_v1(stream: ?*StreamHandle, enabled: bool) Status {
    clearLastError();
    const sh = stream orelse return mapError(error.InvalidArgument);
    if (sh.session.total_samples_seen != 0 or sh.pcm.rate != 0) return mapError(error.StreamStarted);
    sh.session.opts.lock_language = enabled;
    return .ok;
}

export fn zsr_stream_configure_v1(stream: ?*StreamHandle, redact: ?[*:0]const u8, changes_only: bool, threshold: f32) Status {
    clearLastError();
    const sh = stream orelse return mapError(error.InvalidArgument);
    if (sh.session.total_samples_seen != 0 or sh.pcm.rate != 0) return mapError(error.StreamStarted);
    if (subnormal(threshold) or !(threshold >= 0 and threshold <= 1)) return mapError(error.InvalidArgument);
    const a = capiAllocator();
    const categories = speech.decode.redact.RedactCategory.parseList(a, if (redact) |z| std.mem.span(z) else "") catch |err| return mapError(err);
    if (sh.session.redactor) |*r| r.deinit();
    sh.session.redactor = null;
    a.free(sh.session.opts.redact);
    sh.session.opts.redact = categories;
    applyMasks(&sh.session.opts, 0) catch unreachable;
    sh.mask_flags = 0;
    sh.session.opts.changes_only = changes_only;
    sh.session.opts.silence_rms_threshold = threshold;
    return .ok;
}

export fn zsr_stream_redaction_flags_v1(stream: ?*StreamHandle, flags: u32) Status {
    clearLastError();
    const sh = stream orelse return mapError(error.InvalidArgument);
    if (sh.session.total_samples_seen != 0 or sh.pcm.rate != 0) return mapError(error.StreamStarted);
    if (flags & ~MaskFlag.stream != 0) return mapError(error.InvalidArgument);
    applyMasks(&sh.session.opts, flags) catch |err| return mapError(err);
    sh.mask_flags = flags;
    return .ok;
}
export fn zsr_stream_reset_v1(stream: ?*StreamHandle) void {
    const sh = stream orelse return;
    sh.pcm.deinit(capiAllocator());
    sh.session.reset();
    sh.generation +%= 1;
}

export fn zsr_stream_push_pcm_f32_v1(
    stream: ?*StreamHandle,
    samples_16k: ?[*]const f32,
    sample_count: usize,
    out_update: ?*?*StreamUpdateC,
) Status {
    if (out_update) |slot| slot.* = null;
    clearLastError();
    const sh = stream orelse return mapError(error.InvalidArgument);
    const s = samples_16k orelse return mapError(error.InvalidArgument);
    const out = out_update orelse return mapError(error.InvalidArgument);
    const a = capiAllocator();
    const owned = a.create(OwnedStreamUpdate) catch return mapError(error.OutOfMemory);
    var delivered = false;
    defer if (!delivered) a.destroy(owned);
    if (sample_count != 0 and sh.pcm.rate != 0 and (sh.pcm.rate != 16000 or sh.pcm.channels != 1 or sh.pcm.pending.items.len != 0)) return mapError(error.StreamFormatChanged);
    const upd = sh.session.pushPcm(s[0..sample_count]) catch |err| return mapError(err);
    if (sample_count != 0) {
        sh.pcm.rate = 16000;
        sh.pcm.channels = 1;
    }
    wrapStreamUpdate(owned, upd);
    delivered = true;
    out.* = &owned.c_upd;
    return .ok;
}

export fn zsr_stream_push_pcm_s16le_v1(
    stream: ?*StreamHandle,
    samples: ?[*]const i16,
    sample_count: usize,
    sample_rate: u32,
    channels: u8,
    out_update: ?*?*StreamUpdateC,
) Status {
    if (out_update) |slot| slot.* = null;
    clearLastError();
    const sh = stream orelse return mapError(error.InvalidArgument);
    const s = samples orelse return mapError(error.InvalidArgument);
    const out = out_update orelse return mapError(error.InvalidArgument);
    if (sample_rate == 0 or channels == 0) return mapError(error.InvalidArgument);

    const a = capiAllocator();
    const owned = a.create(OwnedStreamUpdate) catch return mapError(error.OutOfMemory);
    var delivered = false;
    defer if (!delivered) a.destroy(owned);
    const raw_bytes = std.mem.sliceAsBytes(s[0..sample_count]);
    const upd = (if (sample_count == 0) sh.session.pushPcm(&.{}) else sh.session.pushS16(&sh.pcm, raw_bytes, sample_rate, channels)) catch |err| return mapError(err);
    wrapStreamUpdate(owned, upd);
    delivered = true;
    out.* = &owned.c_upd;
    return .ok;
}

export fn zsr_stream_flush_v1(stream: ?*StreamHandle, out_update: ?*?*StreamUpdateC) Status {
    if (out_update) |slot| slot.* = null;
    clearLastError();
    const sh = stream orelse return mapError(error.InvalidArgument);
    const out = out_update orelse return mapError(error.InvalidArgument);
    const a = capiAllocator();
    const owned = a.create(OwnedStreamUpdate) catch return mapError(error.OutOfMemory);
    var delivered = false;
    defer if (!delivered) a.destroy(owned);
    const tail = sh.pcm.finish(a) catch |err| return mapError(err);
    defer a.free(tail);
    const upd = sh.session.flushWithPcm(tail) catch |err| return mapError(err);
    sh.generation +%= 1;
    wrapStreamUpdate(owned, upd);
    delivered = true;
    out.* = &owned.c_upd;
    return .ok;
}

export fn zsr_stream_update_free_v1(update: ?*StreamUpdateC) void {
    const u = update orelse return;
    const a = capiAllocator();
    const owned: *OwnedStreamUpdate = @fieldParentPtr("c_upd", u);
    owned.update.deinit(a);
    a.destroy(owned);
}

export fn zsr_stream_free_v1(stream: ?*StreamHandle) void {
    const sh = stream orelse return;
    const a = capiAllocator();
    if (sh.session.opts.decode.language) |lang| a.free(lang);
    sh.pcm.deinit(a);
    a.free(sh.session.opts.redact);
    sh.session.deinit();
    zsr_model_free_v1(sh.owner);
    a.destroy(sh);
}

export fn zsr_string_free_v1(ptr: ?[*]u8, len: usize) void {
    const p = ptr orelse return;
    capiAllocator().free(p[0 .. len + 1]);
}

test "C ABI version, synthetic model, transcribe PCM, and stream lifecycle" {
    try std.testing.expect(zsr_version_v1() >= 100);

    var model: ?*ModelHandle = null;
    try std.testing.expectEqual(Status.ok, zsr_model_new_synthetic_v1(&model));
    defer zsr_model_free_v1(model);

    var info_ptr: ?[*]u8 = undefined;
    var info_len: usize = 0;
    try std.testing.expectEqual(Status.ok, zsr_model_info_v1(model, &info_ptr, &info_len));
    defer zsr_string_free_v1(info_ptr, info_len);
    try std.testing.expect(std.mem.indexOf(u8, info_ptr.?[0..info_len], "\"n_mels\":80") != null);

    var pcm: [4000]f32 = undefined;
    for (&pcm, 0..) |*v, i| v.* = 0.2 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);

    var opts = zsr_default_options_v1();
    opts.use_vad = 0;
    opts.threads = 1;
    var res: ?*ResultC = null;
    opts.size = 4;
    try std.testing.expectEqual(Status.invalid_argument, zsr_transcribe_pcm_f32_v1(model, &pcm, pcm.len, 16000, 1, &opts, &res));
    try std.testing.expectEqualStrings("InvalidOptionsSize", std.mem.span(zsr_last_error_v1()));
    opts.size = @sizeOf(TranscribeOptionsC);
    try std.testing.expectEqual(Status.ok, zsr_transcribe_pcm_f32_v1(model, &pcm, pcm.len, 16000, 1, &opts, &res));
    defer zsr_result_free_v1(res);
    try std.testing.expect(res != null);
    try std.testing.expect(res.?.json_len > 10);

    // Format exporter (vtt) & raw s16le PCM transcription
    var vtt_ptr: ?[*]u8 = null;
    var vtt_len: usize = 0;
    try std.testing.expectEqual(Status.ok, zsr_result_format_v1(res, "vtt", 3, 42, 0, &vtt_ptr, &vtt_len));
    defer zsr_string_free_v1(vtt_ptr, vtt_len);
    try std.testing.expect(std.mem.startsWith(u8, vtt_ptr.?[0..vtt_len], "WEBVTT"));

    var pcm_s16: [4000]i16 = undefined;
    for (&pcm_s16, pcm) |*dst, s| dst.* = @intFromFloat(s * 32767.0);
    var res_s16: ?*ResultC = null;
    try std.testing.expectEqual(Status.ok, zsr_transcribe_pcm_s16le_v1(model, &pcm_s16, pcm_s16.len, 16000, 1, &opts, &res_s16));
    defer zsr_result_free_v1(res_s16);
    try std.testing.expect(res_s16 != null);

    var stream: ?*StreamHandle = null;
    try std.testing.expectEqual(Status.ok, zsr_stream_new_v1(model, 500, &stream));
    defer zsr_stream_free_v1(stream);
    var upd: ?*StreamUpdateC = null;
    try std.testing.expectEqual(Status.ok, zsr_stream_push_pcm_f32_v1(stream, &pcm, pcm.len, &upd));
    defer zsr_stream_update_free_v1(upd);
    try std.testing.expect(upd != null);

    var rejected: ?*StreamUpdateC = null;
    try std.testing.expectEqual(Status.invalid_argument, zsr_stream_push_pcm_s16le_v1(stream, &pcm_s16, pcm_s16.len, 48000, 2, &rejected));
    const bad = [_]f32{std.math.nan(f32)};
    try std.testing.expectEqual(Status.invalid_audio, zsr_stream_push_pcm_f32_v1(stream, &bad, 1, &rejected));
    var upd_s16: ?*StreamUpdateC = null;
    try std.testing.expectEqual(Status.ok, zsr_stream_push_pcm_s16le_v1(stream, &pcm_s16, pcm_s16.len, 16000, 1, &upd_s16));
    defer zsr_stream_update_free_v1(upd_s16);
    try std.testing.expect(upd_s16 != null);
    try std.testing.expectEqual(@as(u32, 500), upd_s16.?.audio_cursor_ms);

    // Unsupported quant type check on zsr_model_save_v1
    try std.testing.expectEqual(Status.unsupported, zsr_model_save_v1(model, "out.gguf", 8, "bad_q", 5));
}

test "partial nested C results release every initialized word and segment" {
    const Check = struct {
        fn run(a: std.mem.Allocator) !void {
            var words = [_]speech.decode.align_mod.WordTiming{.{ .text = @constCast("one"), .start_ms = 0, .end_ms = 10, .probability = 1 }};
            const seg = speech.Segment{ .id = 0, .text = @constCast("one"), .start_ms = 0, .end_ms = 10, .words = &words };
            var segs = [_]speech.Segment{ seg, seg };
            const owned = try buildOwnedResult(a, .{ .text = @constCast("one one"), .language = @constCast("en"), .language_prob = 1, .duration_ms = 20, .processing_ms = 1, .rtf = 0.05, .segments = &segs });
            freeOwnedResult(a, owned);
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Check.run, .{});
}

test "C ABI accepts Philippine language aliases for transcription and streaming" {
    const a = capiAllocator();
    const h = try a.create(ModelHandle);
    h.* = .{ .model = try speech.model.WhisperModel.initSyntheticTerminating(a, .{
        .n_vocab = 51_866,
        .n_audio_ctx = 64,
        .n_audio_state = 16,
        .n_audio_head = 2,
        .n_audio_layer = 1,
        .n_text_ctx = 128,
        .n_text_state = 16,
        .n_text_head = 2,
        .n_text_layer = 1,
        .n_mels = 80,
    }) };
    defer zsr_model_free_v1(h);

    var pcm: [8000]f32 = undefined;
    for (&pcm, 0..) |*v, i| v.* = 0.2 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    var opts = zsr_default_options_v1();
    opts.use_vad = 0;
    opts.threads = 1;
    const cases = [_]struct { spec: [:0]const u8, tag: []const u8 }{
        .{ .spec = "fil-PH", .tag = "tl" },
        .{ .spec = "tagalog", .tag = "tl" },
        .{ .spec = "ceb", .tag = "ceb" },
        .{ .spec = "bisaya", .tag = "ceb" },
        .{ .spec = "en-PH", .tag = "en" },
    };
    for (cases) |case| {
        opts.language = case.spec.ptr;
        var res: ?*ResultC = null;
        try std.testing.expectEqual(Status.ok, zsr_transcribe_pcm_f32_v1(h, &pcm, pcm.len, 16000, 1, &opts, &res));
        defer zsr_result_free_v1(res);
        const r = res.?;
        const reported = r.language[0..r.language_len];
        // A silent result reports `und`. Otherwise the alias reports its tag, never Malay or Spanish.
        if (r.text_len != 0) try std.testing.expectEqualStrings(case.tag, reported) else try std.testing.expectEqualStrings("und", reported);
    }
    opts.language = "tl,en";
    var listed: ?*ResultC = null;
    try std.testing.expectEqual(Status.ok, zsr_transcribe_pcm_f32_v1(h, &pcm, pcm.len, 16000, 1, &opts, &listed));
    const lr = listed.?;
    const listed_lang = lr.language[0..lr.language_len];
    try std.testing.expect(std.mem.eql(u8, listed_lang, "tl") or std.mem.eql(u8, listed_lang, "en") or std.mem.eql(u8, listed_lang, "und"));
    zsr_result_free_v1(listed);

    opts.language = "xx-PH";
    var rejected: ?*ResultC = null;
    try std.testing.expectEqual(Status.invalid_argument, zsr_transcribe_pcm_f32_v1(h, &pcm, pcm.len, 16000, 1, &opts, &rejected));
    try std.testing.expectEqualStrings("UnsupportedLanguage", std.mem.span(zsr_last_error_v1()));

    for ([_][:0]const u8{ "ceb-PH", "filipino", "taglish", "tl,en" }) |spec| {
        var stream: ?*StreamHandle = null;
        try std.testing.expectEqual(Status.ok, zsr_stream_new_ex_v1(h, 500, 2, 0, 1, spec.ptr, &stream));
        zsr_stream_free_v1(stream);
    }
    var bad_stream: ?*StreamHandle = null;
    try std.testing.expectEqual(Status.invalid_argument, zsr_stream_new_ex_v1(h, 500, 2, 0, 1, "cebu", &bad_stream));
}

test "extended explicit zeros and high-bit seeds preserve legacy layout" {
    const a = std.testing.allocator;
    var hw: std.ArrayList([]const u8) = .empty;
    defer hw.deinit(a);
    var rc: std.ArrayList(speech.decode.redact.RedactCategory) = .empty;
    defer rc.deinit(a);
    var opts = PresentOptions{ .extended = .{ .base = zsr_default_options_v1(), .seed = 0x8000000000000001, .result_mode = 0, .track_id = 27 }, .present = 7 };
    const base = &opts.extended.base;
    base.size = @sizeOf(PresentOptions);
    base.hotwords = "speech";
    base.hotword_boost = 0;
    base.vad_min_silence_ms = 0;
    base.vad_speech_pad_ms = 0;
    const parsed = try parseCOpts(a, base, &hw, &rc);
    try std.testing.expectEqual(0, parsed.hotword_boost);
    try std.testing.expectEqual(0, parsed.vad.min_silence_ms);
    try std.testing.expectEqual(0, parsed.vad.speech_pad_ms);
    try std.testing.expectEqual(opts.extended.seed, parsed.seed);
    try std.testing.expectEqual(27, parsePreprocessOpts(base).track_id.?);
    base.size = @sizeOf(ExtendedOptions);
    try std.testing.expectEqual(2.5, (try parseCOpts(a, base, &hw, &rc)).hotword_boost);
}

test "native and combined exports retain every segment warning and display boundary" {
    const a = std.testing.allocator;
    var segs = [_]speech.Segment{
        .{ .id = 0, .start_ms = 0, .end_ms = 500, .text = @constCast("first"), .warning_flags = 130, .candidate_margin = 0.125, .compression_ratio = 1.375, .display_end_ms = 1000 },
        .{ .id = 1, .start_ms = 500, .end_ms = 1000, .text = @constCast(""), .redaction_continuation = true, .confidence_available = false },
    };
    const tr = speech.Transcript{ .text = @constCast("first"), .language = @constCast("en"), .language_prob = 1, .duration_ms = 1000, .processing_ms = 0, .rtf = 0, .segment_count = 2, .segments = &segs };
    for ([_]Mode{ .native, .both, .json }) |storage| {
        const result = try buildResult(capiAllocator(), tr, storage);
        defer zsr_result_free_v1(&result.c_res);
        for ([_]speech.OutputFormat{ .verbose_json, .jsonl }) |fmt| {
            if (storage == .json and fmt == .jsonl) continue;
            const name = @tagName(fmt);
            const expected = try speech.formats.renderWithOptions(a, tr, fmt, .{});
            defer a.free(expected);
            var string: ?[*]u8 = null;
            var len: usize = 0;
            try std.testing.expectEqual(Status.ok, zsr_result_format_v1(&result.c_res, name.ptr, name.len, 0, 0, &string, &len));
            defer zsr_string_free_v1(string, len);
            try std.testing.expectEqualStrings(expected, string.?[0..len]);
        }
    }
}

test "edited segment confidence is unavailable in stored and reconstructed exports" {
    var segs = [_]speech.Segment{.{ .id = 0, .start_ms = 0, .end_ms = 500, .text = @constCast("edited"), .confidence_available = false }};
    const tr = speech.Transcript{ .text = @constCast("edited"), .language = @constCast("en"), .language_prob = 1, .duration_ms = 500, .processing_ms = 0, .rtf = 0, .segments = &segs };
    for ([_]Mode{ .native, .json, .both }) |storage| {
        const result = try buildResult(capiAllocator(), tr, storage);
        defer zsr_result_free_v1(&result.c_res);
        for ([_][]const u8{ "jsonl", "verbose_json" }) |fmt| {
            if (storage == .json and fmt.len == 5) continue;
            var string: ?[*]u8 = null;
            var len: usize = 0;
            try std.testing.expectEqual(Status.ok, zsr_result_format_v1(&result.c_res, fmt.ptr, fmt.len, 0, 0, &string, &len));
            defer zsr_string_free_v1(string, len);
            try std.testing.expect(std.mem.indexOf(u8, string.?[0..len], "\"confidence_logprob\":null") != null);
        }
    }
}
