//! OpenAI-Compatible Audio API HTTP/1.1 + Live SSE Server powered by `zig-http` and `zig-mime`!
//!
//! Endpoints:
//! - `GET  /health`                   -> `{"status":"ok","model":"...","version":"..."}`
//! - `GET  /v1/models`                -> OpenAI model list
//! - `POST /v1/audio/transcriptions`  -> Multipart audio upload (`file`, `model`, `language`, `prompt`,
//!                                       `response_format`, `temperature`, `timestamp_granularities[]`,
//!                                       `stream=true` for live chunked SSE, `diarize`, `redact`, `hotwords`)
//! - `POST /v1/audio/translations`    -> Same as transcriptions with `task = .translate` (to English)
//!
//! Heavy inference runs off the HTTP event-loop thread via `zig-http`'s `ctx.later()`, keeping
//! the server responsive under concurrent load and streaming SSE chunks directly as segments finish.
const std = @import("std");
const http = @import("http");
const mime = @import("mime");
const speech = @import("speech");

pub const ServerOptions = struct {
    host: [4]u8 = .{ 127, 0, 0, 1 },
    port: u16 = 8080,
    http_threads: usize = 2,
    inference_threads: usize = 4,
    model_name: []const u8 = "whisper",
    max_body_bytes: usize = 128 * 1024 * 1024,
    max_buffered_bytes: usize = 256 * 1024 * 1024,
    max_duration_ms: u32 = 4 * 3600 * 1000,
    io: ?std.Io = null,
    api_key: ?[]const u8 = null,
};

pub const AppState = struct {
    allocator: std.mem.Allocator,
    model: *const speech.WhisperModel,
    draft_model: ?*const speech.WhisperModel = null,
    silero_vad: ?*const speech.audio.silero_vad.SileroVad = null,
    opts: ServerOptions,
    queue: JobQueue = .{},
    streams_delivered: std.atomic.Value(u64) = .init(0),
    streams_failed: std.atomic.Value(u64) = .init(0),
    started_ns: u64 = 0,
    requests_total: std.atomic.Value(u64) = .init(0),
    in_flight: std.atomic.Value(u64) = .init(0),
    transcriptions_ok: std.atomic.Value(u64) = .init(0),
    audio_ms_total: std.atomic.Value(u64) = .init(0),
    processing_ms_total: std.atomic.Value(u64) = .init(0),
};

const JobQueue = struct {
    mutex: http.io.Mutex = .{},
    ready: http.io.Condition = .{},
    pending: [6]*InferenceJob = undefined,
    len: usize = 0,
    closing: bool = false,
    workers: [3]std.Thread = undefined,
    started: usize = 0,
    active: [3]?*LiveStream = @splat(null),
    monitor: ?std.Thread = null,
    fn watch(self: *JobQueue) void {
        while (true) {
            self.mutex.lock();
            const stop_now = self.closing;
            for (self.active) |slot| if (slot) |stream| {
                if (stop_now or stream.later.cancelled()) stream.cancelled.store(true, .release);
            };
            self.mutex.unlock();
            if (stop_now) return;
            http.io.sleepMs(25);
        }
    }
    fn register(self: *JobQueue, stream: *LiveStream) usize {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.closing) stream.cancelled.store(true, .release);
        for (&self.active, 0..) |*slot, i| if (slot.* == null) {
            slot.* = stream;
            return i;
        };
        unreachable;
    }
    fn unregister(self: *JobQueue, slot: usize) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        self.active[slot] = null;
    }

    fn start(self: *JobQueue) !void {
        self.monitor = try std.Thread.spawn(.{}, watch, .{self});
        for (&self.workers) |*thread| {
            thread.* = try std.Thread.spawn(.{}, work, .{self});
            self.started += 1;
        }
    }

    fn submit(self: *JobQueue, job: *InferenceJob) bool {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.closing or self.len == self.pending.len) return false;
        self.pending[self.len] = job;
        self.len += 1;
        self.ready.broadcast();
        return true;
    }

    fn take(self: *JobQueue) ?*InferenceJob {
        self.mutex.lock();
        defer self.mutex.unlock();
        while (self.len == 0 and !self.closing) self.ready.wait(&self.mutex);
        if (self.len == 0) return null;
        const job = self.pending[0];
        self.len -= 1;
        std.mem.copyForwards(*InferenceJob, self.pending[0..self.len], self.pending[1..][0..self.len]);
        return job;
    }

    fn work(self: *JobQueue) void {
        while (self.take()) |job| runInferenceJob(job);
    }

    fn stop(self: *JobQueue) void {
        self.mutex.lock();
        self.closing = true;
        self.ready.broadcast();
        self.mutex.unlock();
        if (self.monitor) |monitor| monitor.join();
        for (self.workers[0..self.started]) |thread| thread.join();
    }
};

fn monotonicNs() u64 {
    const inst = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
    return @intCast(@max(0, inst.nanoseconds));
}

pub const ServerHandle = struct {
    http_server: *http.Server,
    state: *AppState,

    pub fn start(
        allocator: std.mem.Allocator,
        model: *const speech.WhisperModel,
        draft_model: ?*const speech.WhisperModel,
        silero_vad: ?*const speech.audio.silero_vad.SileroVad,
        opts: ServerOptions,
    ) !ServerHandle {
        const state = try allocator.create(AppState);
        errdefer allocator.destroy(state);
        state.* = .{
            .allocator = allocator,
            .model = model,
            .draft_model = draft_model,
            .silero_vad = silero_vad,
            .opts = opts,
            .started_ns = monotonicNs(),
        };

        // zig-http workers keep a pointer to their Server for the whole run.
        const srv = try allocator.create(http.Server);
        errdefer allocator.destroy(srv);
        srv.* = http.Server.init(allocator, .{
            .address = .{ .ip = opts.host, .port = opts.port },
            .threads = opts.http_threads,
            .max_body_bytes = opts.max_body_bytes,
            .max_buffered_bytes = opts.max_buffered_bytes,
            .stream_body = struct {
                fn select(method: http.Method, target: []const u8, content_type: []const u8) bool {
                    const path = target[0 .. std.mem.indexOfScalar(u8, target, '?') orelse target.len];
                    return method == .POST and (std.mem.eql(u8, path, "/v1/audio/transcriptions") or std.mem.eql(u8, path, "/v1/audio/translations")) and !containsIgnoreCase(content_type, "multipart/form-data");
                }
            }.select,
            .request_timeout_ms = 600_000,
        }, .{
            .context = state,
            .handle = handleRequest,
        });
        errdefer state.queue.stop();
        try state.queue.start();
        try srv.start();
        return .{ .http_server = srv, .state = state };
    }

    pub fn port(self: *const ServerHandle) u16 {
        return self.http_server.port;
    }

    pub fn stop(self: *ServerHandle) void {
        self.http_server.stop();
        self.state.queue.stop();
        self.state.allocator.destroy(self.http_server);
        self.state.allocator.destroy(self.state);
    }
};

fn writeJsonError(res: *http.Response, status: u16, msg: []const u8) void {
    res.status = status;
    res.content_type = "application/json; charset=utf-8";
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(res.gpa);
    buf.appendSlice(res.gpa, "{\"error\":{\"message\":") catch return;
    speech.formats.appendJsonStr(res.gpa, &buf, msg) catch return;
    buf.appendSlice(res.gpa, ",\"type\":\"invalid_request_error\"}}\n") catch return;
    res.writeBody(buf.items) catch {};
}

fn checkAuth(state: *const AppState, req: *const http.Request) bool {
    const key = state.opts.api_key orelse return true;
    if (key.len == 0) return true;
    const auth = req.header("authorization") orelse return false;
    const prefix = "Bearer ";
    if (!std.mem.startsWith(u8, auth, prefix)) return false;
    return std.mem.eql(u8, auth[prefix.len..], key);
}

fn addHeaderFmt(res: *http.Response, comptime fmt: []const u8, args: anytype) void {
    const line = std.fmt.allocPrint(res.gpa, fmt, args) catch return;
    res.addHeader(line) catch {};
}

fn handleRequest(context: *anyopaque, ctx: *http.Ctx, req: *const http.Request, res: *http.Response) void {
    const state: *AppState = @ptrCast(@alignCast(context));
    const req_id = state.requests_total.fetchAdd(1, .monotonic) + 1;

    // Monotonic request ID allocated in response arena (`res.allow_origin` already emits CORS "*")
    addHeaderFmt(res, "X-Request-Id: zsr-{d}", .{req_id});
    if (req.method == .OPTIONS) {
        res.status = 204;
        res.addHeader("Access-Control-Allow-Methods: GET, POST, OPTIONS") catch {};
        res.addHeader("Access-Control-Allow-Headers: Authorization, Content-Type") catch {};
        return;
    }

    if (req.method == .GET and std.mem.eql(u8, req.path, "/metrics")) {
        const reqs = state.requests_total.load(.monotonic);
        const inflight = state.in_flight.load(.monotonic);
        const ok_cnt = state.transcriptions_ok.load(.monotonic);
        const delivered = state.streams_delivered.load(.monotonic);
        const failed = state.streams_failed.load(.monotonic);
        const audio_ms = state.audio_ms_total.load(.monotonic);
        const proc_ms = state.processing_ms_total.load(.monotonic);
        const mean_rtf: f64 = if (audio_ms > 0) @as(f64, @floatFromInt(proc_ms)) / @as(f64, @floatFromInt(audio_ms)) else 0.0;

        var want_prom = if (req.header("accept")) |acc| std.mem.indexOf(u8, acc, "text/plain") != null else false;
        for (req.query) |qp| {
            if (std.ascii.eqlIgnoreCase(qp.key, "format") and
                (std.ascii.eqlIgnoreCase(qp.value, "prometheus") or std.ascii.eqlIgnoreCase(qp.value, "prom") or std.ascii.eqlIgnoreCase(qp.value, "text")))
            {
                want_prom = true;
                break;
            }
        }

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(res.gpa);
        res.status = 200;
        if (want_prom) {
            res.content_type = "text/plain; version=0.0.4; charset=utf-8";
            out.print(
                res.gpa,
                "# TYPE zsr_requests_total counter\nzsr_requests_total {d}\n" ++
                    "# TYPE zsr_in_flight_requests gauge\nzsr_in_flight_requests {d}\n" ++
                    "# TYPE zsr_transcriptions_ok_total counter\nzsr_transcriptions_ok_total {d}\n" ++
                    "# TYPE zsr_audio_ms_total counter\nzsr_audio_ms_total {d}\n" ++
                    "# TYPE zsr_processing_ms_total counter\nzsr_processing_ms_total {d}\n" ++
                    "zsr_streams_delivered_total {d}\nzsr_streams_failed_total {d}\n" ++
                    "# TYPE zsr_mean_rtf gauge\nzsr_mean_rtf {d:.6}\n",
                .{ reqs, inflight, ok_cnt, audio_ms, proc_ms, delivered, failed, mean_rtf },
            ) catch return;
        } else {
            res.content_type = "application/json; charset=utf-8";
            out.print(
                res.gpa,
                "{{\"requests_total\":{d},\"in_flight\":{d},\"transcriptions_ok\":{d},\"audio_ms_total\":{d},\"processing_ms_total\":{d},\"streams_delivered\":{d},\"streams_failed\":{d},\"mean_rtf\":{d:.4}}}\n",
                .{ reqs, inflight, ok_cnt, audio_ms, proc_ms, delivered, failed, mean_rtf },
            ) catch return;
        }
        res.writeBody(out.items) catch {};
        return;
    }

    if (req.method == .GET and std.mem.eql(u8, req.path, "/health")) {
        res.status = 200;
        res.content_type = "application/json; charset=utf-8";
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(res.gpa);
        out.appendSlice(res.gpa, "{\"status\":\"ok\",\"engine\":\"zig-speech-recognition\",\"version\":") catch return;
        var vbuf: [32]u8 = undefined;
        const vstr = std.fmt.bufPrint(&vbuf, "{d}.{d}.{d}", .{
            speech.version.major,
            speech.version.minor,
            speech.version.patch,
        }) catch "0.1.0";
        speech.formats.appendJsonStr(res.gpa, &out, vstr) catch return;
        out.appendSlice(res.gpa, ",\"model\":") catch return;
        speech.formats.appendJsonStr(res.gpa, &out, state.opts.model_name) catch return;
        const uptime_ms: u64 = if (state.started_ns > 0) (monotonicNs() -| state.started_ns) / std.time.ns_per_ms else 0;
        out.print(
            res.gpa,
            ",\"preset\":\"{s}\",\"params\":{d},\"uptime_ms\":{d},\"requests_total\":{d},\"in_flight\":{d}}}\n",
            .{
                state.model.modelPresetName(),
                state.model.paramCount(),
                uptime_ms,
                state.requests_total.load(.monotonic),
                state.in_flight.load(.monotonic),
            },
        ) catch return;
        res.writeBody(out.items) catch {};
        return;
    }

    if (!checkAuth(state, req)) {
        writeJsonError(res, 401, "Unauthorized: invalid or missing Bearer token");
        return;
    }

    if (req.method == .GET and std.mem.eql(u8, req.path, "/v1/models")) {
        res.status = 200;
        res.content_type = "application/json; charset=utf-8";
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(res.gpa);
        const hp = state.model.hparams;
        out.appendSlice(res.gpa, "{\"object\":\"list\",\"data\":[{\"id\":") catch return;
        speech.formats.appendJsonStr(res.gpa, &out, state.opts.model_name) catch return;
        out.print(
            res.gpa,
            ",\"object\":\"model\",\"owned_by\":\"zig-speech-recognition\",\"preset\":\"{s}\",\"params\":{d},\"n_mels\":{d},\"multilingual\":{},\"languages\":{d}}}]}}\n",
            .{
                state.model.modelPresetName(),
                state.model.paramCount(),
                hp.n_mels,
                state.model.tokenizer.special.is_multilingual,
                if (state.model.tokenizer.special.is_multilingual) state.model.tokenizer.special.n_langs else 1,
            },
        ) catch return;
        res.writeBody(out.items) catch {};
        return;
    }

    if (req.method == .GET and std.mem.startsWith(u8, req.path, "/v1/models/")) {
        const requested = req.path["/v1/models/".len..];
        res.status = 200;
        res.content_type = "application/json; charset=utf-8";
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(res.gpa);
        const hp = state.model.hparams;
        out.appendSlice(res.gpa, "{\"id\":") catch return;
        speech.formats.appendJsonStr(res.gpa, &out, if (requested.len > 0) requested else state.opts.model_name) catch return;
        out.print(
            res.gpa,
            ",\"object\":\"model\",\"owned_by\":\"zig-speech-recognition\",\"preset\":\"{s}\",\"params\":{d},\"n_mels\":{d},\"multilingual\":{},\"languages\":{d}}}\n",
            .{
                state.model.modelPresetName(),
                state.model.paramCount(),
                hp.n_mels,
                state.model.tokenizer.special.is_multilingual,
                if (state.model.tokenizer.special.is_multilingual) state.model.tokenizer.special.n_langs else 1,
            },
        ) catch return;
        res.writeBody(out.items) catch {};
        return;
    }

    const is_transcribe = req.method == .POST and std.mem.eql(u8, req.path, "/v1/audio/transcriptions");
    const is_translate = req.method == .POST and std.mem.eql(u8, req.path, "/v1/audio/translations");
    const is_detect = req.method == .POST and std.mem.eql(u8, req.path, "/v1/audio/detect");
    if (!is_transcribe and !is_translate and !is_detect) {
        writeJsonError(res, 404, "Not found");
        return;
    }

    const content_type = req.header("content-type") orelse {
        writeJsonError(res, 400, "Missing Content-Type header (expected multipart/form-data or audio/*)");
        return;
    };

    const kind: JobKind = if (is_detect) .detect else if (is_translate) .translate else .transcribe;
    const raw_q = extractRawAudioQuery(req.query) catch {
        writeJsonError(res, 400, "Invalid audio query option");
        return;
    };

    // Admit bounded requests before any audio expansion.
    // and SSE (`stream=true`) can flush chunks live over the socket!
    if (ctx.later()) |later| {
        const job = state.allocator.create(InferenceJob) catch {
            writeJsonError(&later.res, 500, "Out of memory");
            later.finish();
            return;
        };
        const ct_copy = later.allocator().dupe(u8, content_type) catch {
            state.allocator.destroy(job);
            writeJsonError(&later.res, 500, "Out of memory");
            later.finish();
            return;
        };
        const q_copy = RawAudioQuery{
            .response_format = if (raw_q.response_format) |rf| later.allocator().dupe(u8, rf) catch {
                state.allocator.destroy(job);
                writeJsonError(&later.res, 500, "Out of memory");
                later.finish();
                return;
            } else null,
            .language = if (raw_q.language) |l| later.allocator().dupe(u8, l) catch {
                state.allocator.destroy(job);
                writeJsonError(&later.res, 500, "Out of memory");
                later.finish();
                return;
            } else null,
            .redact = if (raw_q.redact) |rc| later.allocator().dupe(u8, rc) catch {
                state.allocator.destroy(job);
                writeJsonError(&later.res, 500, "Out of memory");
                later.finish();
                return;
            } else null,
            .stream = raw_q.stream,
            .delta_only = raw_q.delta_only,
            .sample_rate = raw_q.sample_rate,
            .channels = raw_q.channels,
            .diarize = raw_q.diarize,
            .word_timestamps = raw_q.word_timestamps,
            .max_line_width = raw_q.max_line_width,
            .max_words_per_cue = raw_q.max_words_per_cue,
        };
        job.* = .{
            .state = state,
            .later = later,
            .content_type = ct_copy,
            .body = req.body,
            .kind = kind,
            .query = q_copy,
            .req_id = req_id,
            .queued_ns = monotonicNs(),
        };
        if (!state.queue.submit(job)) {
            state.allocator.destroy(job);
            writeJsonError(&later.res, 503, "Inference queue is full");
            later.finish();
        }
        return;
    }
    writeJsonError(res, 503, "Inference worker unavailable");
}

const JobKind = enum { transcribe, translate, detect };

const RawAudioQuery = struct {
    response_format: ?[]const u8 = null,
    stream: bool = false,
    delta_only: bool = false,
    language: ?[]const u8 = null,
    redact: ?[]const u8 = null,
    sample_rate: u32 = 16_000,
    channels: u8 = 1,
    diarize: bool = false,
    word_timestamps: bool = false,
    max_line_width: usize = 42,
    max_words_per_cue: usize = 0,
};

fn boolean(s: []const u8) !bool {
    if (std.ascii.eqlIgnoreCase(s, "true") or std.mem.eql(u8, s, "1")) return true;
    if (std.ascii.eqlIgnoreCase(s, "false") or std.mem.eql(u8, s, "0")) return false;
    return error.InvalidBoolean;
}

fn bounded(comptime T: type, s: []const u8, min: T, max: T) !T {
    const value = if (T == f32) try std.fmt.parseFloat(T, s) else try std.fmt.parseInt(T, s, 10);
    if (T == f32 and !std.math.isFinite(value)) return error.InvalidNumber;
    if (value < min or value > max) return error.OutOfRange;
    return value;
}

fn extractRawAudioQuery(query: anytype) !RawAudioQuery {
    var out = RawAudioQuery{};
    for (query) |qp| {
        if (std.ascii.eqlIgnoreCase(qp.key, "response_format") or std.ascii.eqlIgnoreCase(qp.key, "format")) {
            out.response_format = qp.value;
        } else if (std.ascii.eqlIgnoreCase(qp.key, "stream")) {
            out.stream = try boolean(qp.value);
        } else if (std.ascii.eqlIgnoreCase(qp.key, "delta_only")) {
            out.delta_only = try boolean(qp.value);
        } else if (std.ascii.eqlIgnoreCase(qp.key, "language")) {
            out.language = qp.value;
        } else if (std.ascii.eqlIgnoreCase(qp.key, "redact")) {
            out.redact = qp.value;
        } else if (std.ascii.eqlIgnoreCase(qp.key, "rate") or std.ascii.eqlIgnoreCase(qp.key, "sample_rate")) {
            out.sample_rate = try bounded(u32, qp.value, 8000, 384000);
        } else if (std.ascii.eqlIgnoreCase(qp.key, "channels")) {
            out.channels = try bounded(u8, qp.value, 1, 32);
        } else if (std.ascii.eqlIgnoreCase(qp.key, "max_line_width")) {
            out.max_line_width = try bounded(usize, qp.value, 1, 4096);
        } else if (std.ascii.eqlIgnoreCase(qp.key, "max_words_per_cue")) {
            out.max_words_per_cue = try bounded(usize, qp.value, 0, 4096);
        } else if (std.ascii.eqlIgnoreCase(qp.key, "diarize")) {
            out.diarize = try boolean(qp.value);
        } else if (std.ascii.eqlIgnoreCase(qp.key, "word_timestamps")) {
            out.word_timestamps = try boolean(qp.value);
        }
    }
    return out;
}

const InferenceJob = struct {
    state: *AppState,
    later: *http.server.Later,
    content_type: []const u8,
    body: []const u8,
    kind: JobKind,
    query: RawAudioQuery,
    req_id: u64,
    queued_ns: u64,
};

/// One bounded writer per inference job. Sending synchronously applies
/// socket backpressure without holding any model or dispatch lock.
const LiveStream = struct {
    a: std.mem.Allocator,
    later: *http.server.Later,
    cancelled: std.atomic.Value(bool) = .init(false),
    last_scalar: ?u21 = null,
    compact: bool = false,
    complete_ok: bool = false,
    wait_ns: u64 = 0,
    started: bool = false,
    poller: ?http.io.Poller = null,

    fn emit(raw: *anyopaque, seg: *const speech.Segment) !void {
        const self: *LiveStream = @ptrCast(@alignCast(raw));
        if (self.cancelled.load(.acquire)) return error.Cancelled;
        var event: std.ArrayList(u8) = .empty;
        defer event.deinit(self.a);
        try event.appendSlice(self.a, "{\"type\":\"transcript.text.delta\",\"delta\":");
        const text = try std.mem.concat(self.a, u8, &.{ if (speech.unicode.joinAfter(self.last_scalar, seg.text)) " " else "", seg.text });
        defer self.a.free(text);
        try speech.formats.appendJsonStr(self.a, &event, text);
        try event.print(self.a, ",\"start\":{d:.3},\"end\":{d:.3}}}", .{ @as(f64, @floatFromInt(seg.start_ms)) / 1000, @as(f64, @floatFromInt(seg.end_ms)) / 1000 });
        try self.send("transcript.text.delta", event.items, deadlineNs());
        self.last_scalar = speech.unicode.lastScalar(seg.text);
    }

    fn deadlineNs() u64 {
        return monotonicNs() +| 5 * std.time.ns_per_s;
    }

    fn waitMs(now: u64, deadline: u64) !u32 {
        if (now >= deadline) return error.SlowConsumer;
        // Bound cancellation latency even when the peer never reads again.
        return @intCast(@min(25, 1 + (deadline - now - 1) / std.time.ns_per_ms));
    }

    fn write(self: *LiveStream, bytes: []const u8, deadline: u64) !void {
        // After a partial write the wire may be inside a chunk. Appending
        // another SSE error event would corrupt the HTTP framing.
        errdefer self.cancelled.store(true, .release);
        var off: usize = 0;
        while (off < bytes.len) {
            if (self.cancelled.load(.acquire)) return error.Cancelled;
            const timeout = try waitMs(monotonicNs(), deadline);
            const n = self.later.conn.stream.write(bytes[off..]) catch |err| switch (err) {
                error.WouldBlock => {
                    if (self.poller == null) self.poller = try http.io.Poller.init();
                    const poller = &self.poller.?;
                    var events: [1]http.io.Event = undefined;
                    try poller.arm(self.later.conn.stream.fd, 1, .write);
                    const ready = try poller.wait(&events, timeout);
                    if (ready.len != 0 and !ready[0].writable and ready[0].hangup) return error.Disconnected;
                    continue;
                },
                else => return err,
            };
            if (n == 0) return error.Disconnected;
            off += n;
        }
    }

    // JSON is compact and contains no unescaped newlines. Frame it directly
    // to enforce a write deadline and avoid retaining events in Later's arena.
    fn send(self: *LiveStream, kind: []const u8, data: []const u8, deadline: u64) !void {
        var frame: std.ArrayList(u8) = .empty;
        defer frame.deinit(self.a);
        const len = "event: \ndata: \n\n".len + kind.len + data.len;
        try frame.ensureTotalCapacity(self.a, len + 32);
        try frame.print(self.a, "{x}\r\nevent: {s}\ndata: {s}\n\n\r\n", .{ len, kind, data });
        try self.write(frame.items, deadline);
    }

    const Completion = struct {
        stream: *LiveStream,
        deadline: u64,
        first: bool = true,
        fn chunk(raw: *anyopaque, bytes: []const u8) !void {
            const self: *Completion = @ptrCast(@alignCast(raw));
            const prefix = if (self.first) "event: transcript.text.done\ndata: {\"type\":\"transcript.text.done\"," else "";
            const body = if (self.first) bytes[1..] else bytes;
            self.first = false;
            var buf: [128]u8 = undefined;
            const header = try std.fmt.bufPrint(&buf, "{x}\r\n{s}", .{ prefix.len + body.len, prefix });
            try self.stream.write(header, self.deadline);
            try self.stream.write(body, self.deadline);
            try self.stream.write("\r\n", self.deadline);
        }
    };

    fn complete(self: *LiveStream, tr: speech.Transcript) !void {
        const deadline = deadlineNs();
        if (self.compact) {
            var buf: [256]u8 = undefined;
            const json = try std.fmt.bufPrint(&buf, "{{\"type\":\"transcript.text.done\",\"duration_ms\":{d},\"segment_count\":{d}}}", .{ tr.duration_ms, tr.segment_count });
            try self.send("transcript.text.done", json, deadline);
        } else {
            var completion = Completion{ .stream = self, .deadline = deadline };
            try speech.formats.streamVerboseJson(self.a, tr, .{ .ctx = &completion, .write = Completion.chunk });
            try self.write("2\r\n\n\n\r\n", deadline);
        }
        try self.write("0\r\n\r\n", deadline);
        self.complete_ok = true;
    }

    fn close(self: *LiveStream, state: *AppState) void {
        defer if (self.poller) |*poller| poller.deinit();
        if (self.complete_ok) {
            _ = state.streams_delivered.fetchAdd(1, .monotonic);
        } else {
            _ = state.streams_failed.fetchAdd(1, .monotonic);
            if (!self.cancelled.load(.acquire)) {
                const deadline = deadlineNs();
                self.send("transcript.text.error", "{\"type\":\"transcript.text.error\",\"error\":\"Transcription interrupted\"}", deadline) catch return;
                self.write("0\r\n\r\n", deadline) catch {};
            }
        }
    }
};

fn runInferenceJob(job: *InferenceJob) void {
    const state = job.state;
    const later = job.later;
    const ct = job.content_type;
    const body = job.body;
    const kind = job.kind;
    const q = job.query;
    const req_id = job.req_id;
    const wait_ns = monotonicNs() -| job.queued_ns;
    state.allocator.destroy(job);

    _ = state.in_flight.fetchAdd(1, .monotonic);
    defer _ = state.in_flight.fetchSub(1, .monotonic);

    addHeaderFmt(&later.res, "X-Request-Id: zsr-{d}", .{req_id});

    if (kind == .detect) {
        executeDetect(state, ct, body, &later.res);
        later.finish();
        return;
    }
    var live = LiveStream{ .a = state.allocator, .later = later, .wait_ns = wait_ns };
    const slot = state.queue.register(&live);
    const streamed = executeTranscription(state, ct, body, q, if (kind == .translate) .translate else .transcribe, &later.res, &live);
    if (streamed) live.close(state);
    state.queue.unregister(slot);
    later.finish();
}

// Only model execution needs the shared inference pool. Request parsing,
// audio conversion, serialization and socket writes run outside this lock.
const InferenceInput = struct {
    state: *AppState,
    session: *speech.decode.Transcriber.Session,
    live: ?*LiveStream,

    fn write(raw: *anyopaque, block: []const f32) !void {
        const input: *InferenceInput = @ptrCast(@alignCast(raw));
        if (input.session.windows.position() + block.len > @as(usize, input.state.opts.max_duration_ms) * 16) return error.AudioTooLong;
        if (input.live) |live| {
            if (!live.started) {
                try live.later.beginSse(200, "*");
                live.started = true;
            }
        }
        try input.session.push(block);
    }
};

fn infer(state: *AppState, source: speech.audio.ingest.Source, pre: speech.audio.ingest.PreprocessOptions, opts: speech.TranscribeOptions, live: ?*LiveStream) !speech.Transcript {
    var session = try speech.decode.Transcriber.Session.init(state.allocator, state.model, opts);
    defer session.deinit();
    var input = InferenceInput{ .state = state, .session = &session, .live = live };
    try source.conditioned(state.allocator, pre, .{ .ctx = &input, .write = InferenceInput.write, .cancelled = opts.cancelled });
    return session.finish();
}

fn inferenceError(res: *http.Response, err: anyerror) void {
    const code: u16 = switch (err) {
        error.InvalidAudio, error.InvalidAudioFormat, error.TruncatedPcmFrame, error.InvalidVadOptions, error.StreamTooLong => 400,
        error.AudioTooLong, error.TemporaryStorageLimit, error.UploadTooLarge => 413,
        error.ReadFailed, error.EndOfStream => 400,
        error.WriterUnavailable => 503,
        else => 500,
    };
    var buf: [128]u8 = undefined;
    const msg = std.fmt.bufPrint(&buf, "Transcription failed: {s}", .{@errorName(err)}) catch "Transcription failed";
    writeJsonError(res, code, msg);
}

fn executeDetect(state: *AppState, content_type: []const u8, body: []const u8, res: *http.Response) void {
    const a = state.allocator;
    var form = mime.multipart.parseFormData(a, content_type, body, .{
        .max_field_bytes = state.opts.max_body_bytes,
        .max_total_bytes = state.opts.max_body_bytes,
    }) catch {
        writeJsonError(res, 400, "Invalid multipart/form-data");
        return;
    };
    defer form.deinit(a);

    const file_field = form.get("file") orelse {
        writeJsonError(res, 400, "Missing required multipart field 'file'");
        return;
    };
    const source = speech.audio.ingest.Source{ .bytes = file_field.data };
    const head = source.prefix(a, 30 * 16000) catch {
        writeJsonError(res, 400, "Failed to decode audio file");
        return;
    };
    defer a.free(head);

    const detected = blk: {
        break :blk speech.model.Engine.detectLanguagePcm(a, state.model, head, state.opts.inference_threads);
    };
    const probs = detected catch {
        writeJsonError(res, 500, "Language detection failed");
        return;
    };
    defer a.free(probs);

    const top_k = @min(probs.len, 5);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    out.appendSlice(a, "{\"languages\":[") catch return;
    for (probs[0..top_k], 0..) |lp, i| {
        if (i > 0) out.append(a, ',') catch return;
        out.print(a, "{{\"code\":\"{s}\",\"probability\":{d:.4}}}", .{ lp.code, lp.prob }) catch return;
    }
    out.appendSlice(a, "]}\n") catch return;
    res.status = 200;
    res.content_type = "application/json; charset=utf-8";
    res.writeBody(out.items) catch {};
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Returns `true` if the response was streamed as SSE directly via `later`.
fn executeTranscription(
    state: *AppState,
    content_type: []const u8,
    body: []const u8,
    raw_q: RawAudioQuery,
    task: speech.decode.decoder.Task,
    res: *http.Response,
    live: *LiveStream,
) bool {
    const a = state.allocator;

    // Direct raw audio / PCM upload path (`audio/pcm`, `audio/l16`, `audio/*`, `application/octet-stream`)
    // eliminates multipart framing overhead for WebRTC/telephony/edge gateways!
    const is_multipart = containsIgnoreCase(content_type, "multipart/form-data");
    if (!is_multipart) {
        const fmt_name = raw_q.response_format orelse "json";
        const out_fmt = speech.OutputFormat.fromName(fmt_name) orelse {
            writeJsonError(res, 400, "Unsupported response_format");
            return false;
        };
        const is_raw_pcm = containsIgnoreCase(content_type, "audio/pcm") or
            containsIgnoreCase(content_type, "audio/l16");
        if (is_raw_pcm and body.len % (2 * @as(usize, raw_q.channels)) != 0) {
            writeJsonError(res, 400, "Truncated PCM frame");
            return false;
        }
        live.compact = raw_q.delta_only;
        const source: speech.audio.ingest.Source = if (live.later.upload != null) .{ .reader = .{
            .input = live.later.bodyReader() catch {
                writeJsonError(res, 500, "Unable to open upload");
                return false;
            },
            .io = state.opts.io orelse std.Io.Threaded.global_single_threaded.io(),
            .storage_limit = state.opts.max_body_bytes,
            .raw = if (is_raw_pcm) .{ .rate = raw_q.sample_rate, .channels = raw_q.channels } else null,
        } } else if (is_raw_pcm) .{ .s16le = .{ .bytes = body, .rate = raw_q.sample_rate, .channels = raw_q.channels } } else .{ .bytes = body };

        const raw_redact = if (raw_q.redact) |rc|
            speech.decode.redact.RedactCategory.parseList(a, rc) catch |err| {
                var diagnostic: [160]u8 = undefined;
                writeJsonError(res, if (err == error.OutOfMemory) 500 else 400, speech.decode.redact.RedactCategory.diagnostic(rc, &diagnostic, err));
                return false;
            }
        else
            a.alloc(speech.decode.redact.RedactCategory, 0) catch unreachable;
        defer a.free(raw_redact);

        speech.decode.decoder.validateLanguage(state.model, raw_q.language, task) catch |err| {
            writeJsonError(res, 400, @errorName(err));
            return false;
        };
        var transcript = infer(state, source, .{}, .{
            .task = task,
            .language = raw_q.language,
            .word_timestamps = raw_q.word_timestamps or out_fmt == .ass or raw_q.max_words_per_cue > 0,
            .diarize = raw_q.diarize,
            .redact = raw_redact,
            .silero_vad = state.silero_vad,
            .draft_model = state.draft_model,
            .n_threads = state.opts.inference_threads,
            .cancelled = &live.cancelled,
            .segment_cb = if (raw_q.stream) .{ .ctx = live, .write = LiveStream.emit } else null,
            .callback_only = raw_q.stream and live.compact,
        }, if (raw_q.stream) live else null) catch |err| {
            if (live.started) return true;
            inferenceError(res, if (live.later.upload != null and live.later.upload.?.too_large) error.UploadTooLarge else err);
            return false;
        };
        defer transcript.deinit(a);
        transcript.timings.queue_ms = @as(f64, @floatFromInt(live.wait_ns)) / 1e6;

        _ = state.transcriptions_ok.fetchAdd(1, .monotonic);
        _ = state.audio_ms_total.fetchAdd(transcript.duration_ms, .monotonic);
        _ = state.processing_ms_total.fetchAdd(transcript.processing_ms, .monotonic);

        if (raw_q.stream) {
            live.complete(transcript) catch live.cancelled.store(true, .release);
            return true;
        }
        const rendered = speech.formats.renderWithOptions(a, transcript, out_fmt, .{
            .max_line_width = raw_q.max_line_width,
            .max_words_per_cue = raw_q.max_words_per_cue,
        }) catch {
            writeJsonError(res, 500, "Failed to serialize transcript");
            return false;
        };
        defer a.free(rendered);

        addHeaderFmt(res, "X-Audio-Duration-Ms: {d}", .{transcript.duration_ms});
        addHeaderFmt(res, "X-Processing-Ms: {d}", .{transcript.processing_ms});
        addHeaderFmt(res, "X-RTF: {d:.4}", .{transcript.rtf});
        addHeaderFmt(res, "X-Model-Preset: {s}", .{state.model.modelPresetName()});
        addHeaderFmt(res, "X-Detected-Language: {s}", .{transcript.language});

        res.status = 200;
        res.content_type = out_fmt.contentType();
        res.writeBody(rendered) catch {};
        return false;
    }

    var form = mime.multipart.parseFormData(a, content_type, body, .{
        .max_field_bytes = state.opts.max_body_bytes,
        .max_total_bytes = state.opts.max_body_bytes,
    }) catch |err| {
        var msg_buf: [128]u8 = undefined;
        const msg = std.fmt.bufPrint(&msg_buf, "Invalid multipart/form-data: {s}", .{@errorName(err)}) catch "Invalid multipart/form-data";
        writeJsonError(res, 400, msg);
        return false;
    };
    defer form.deinit(a);

    const file_field = form.get("file") orelse {
        writeJsonError(res, 400, "Missing required multipart field 'file'");
        return false;
    };

    const fmt_name = form.getText("response_format") orelse "json";
    const out_fmt = speech.OutputFormat.fromName(fmt_name) orelse {
        writeJsonError(res, 400, "Unsupported response_format (expected json, verbose_json, jsonl, md, html, text, srt, vtt, tsv, csv, lrc, or ass)");
        return false;
    };

    live.compact = if (form.getText("delta_only")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid delta_only");
        return false;
    } else raw_q.delta_only;
    const want_stream = if (form.getText("stream")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid stream");
        return false;
    } else false;
    const want_diarize = if (form.getText("diarize")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid diarize");
        return false;
    } else false;
    const want_highpass = if (form.getText("highpass")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid highpass");
        return false;
    } else false;
    const want_normalize = if (form.getText("normalize")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid normalize");
        return false;
    } else false;
    const cond_prev = if (form.getText("condition_on_previous_text")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid condition_on_previous_text");
        return false;
    } else true;
    const dyn_ctx = if (form.getText("dynamic_audio_ctx")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid dynamic_audio_ctx");
        return false;
    } else true;
    const without_ts = if (form.getText("without_timestamps")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid without_timestamps");
        return false;
    } else false;
    const disable_vad = if (form.getText("no_vad")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid no_vad");
        return false;
    } else false;
    const vad_filter = if (form.getText("vad_filter")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid vad_filter");
        return false;
    } else true;
    const no_vad = disable_vad or !vad_filter;
    var vad_opts = speech.audio.vad.VadOptions{};
    const temperature: f32 = if (form.getText("temperature")) |v| bounded(f32, v, 0, 2) catch {
        writeJsonError(res, 400, "Invalid temperature");
        return false;
    } else 0;
    const repetition_penalty: f32 = if (form.getText("repetition_penalty")) |v| bounded(f32, v, 0, 10) catch {
        writeJsonError(res, 400, "Invalid repetition_penalty");
        return false;
    } else 1;
    const hotword_boost: f32 = if (form.getText("hotword_boost")) |v| bounded(f32, v, 0, 100) catch {
        writeJsonError(res, 400, "Invalid hotword_boost");
        return false;
    } else 2.5;
    const num_speakers: usize = if (form.getText("speakers")) |v| bounded(usize, v, 0, 1024) catch {
        writeJsonError(res, 400, "Invalid speakers");
        return false;
    } else 0;
    const beam_size: usize = if (form.getText("beam_size")) |v| bounded(usize, v, 1, 8) catch {
        writeJsonError(res, 400, "Invalid beam_size");
        return false;
    } else 1;
    const best_of: usize = if (form.getText("best_of")) |v| bounded(usize, v, 1, 32) catch {
        writeJsonError(res, 400, "Invalid best_of");
        return false;
    } else 1;
    const patience: f32 = if (form.getText("patience")) |v| bounded(f32, v, 1, 10) catch {
        writeJsonError(res, 400, "Invalid patience");
        return false;
    } else 1;
    speech.decode.decoder.validateSchedule(beam_size, best_of, patience, temperature, true) catch {
        writeJsonError(res, 400, "Inactive search setting for this temperature");
        return false;
    };
    const max_line_width: usize = if (form.getText("max_line_width")) |v| bounded(usize, v, 1, 4096) catch {
        writeJsonError(res, 400, "Invalid max_line_width");
        return false;
    } else 42;
    const max_words_per_cue: usize = if (form.getText("max_words_per_cue")) |v| bounded(usize, v, 0, 4096) catch {
        writeJsonError(res, 400, "Invalid max_words_per_cue");
        return false;
    } else 0;
    if (form.getText("vad_min_silence_ms")) |v| vad_opts.min_silence_ms = bounded(u32, v, 0, 60000) catch {
        writeJsonError(res, 400, "Invalid vad_min_silence_ms");
        return false;
    };
    if (form.getText("vad_speech_pad_ms")) |v| vad_opts.speech_pad_ms = bounded(u32, v, 0, 60000) catch {
        writeJsonError(res, 400, "Invalid vad_speech_pad_ms");
        return false;
    };
    var want_words = (out_fmt == .ass);
    if (form.getAll(a, "timestamp_granularities[]")) |grans| {
        defer a.free(grans);
        for (grans) |g| {
            if (std.ascii.eqlIgnoreCase(g, "word")) want_words = true else if (!std.ascii.eqlIgnoreCase(g, "segment")) {
                writeJsonError(res, 400, "Invalid timestamp granularity");
                return false;
            }
        }
    } else |_| {}

    var hotwords: std.ArrayList([]const u8) = .empty;
    defer hotwords.deinit(a);
    if (form.getText("hotwords")) |hw| {
        var it = std.mem.tokenizeAny(u8, hw, ",;\n");
        while (it.next()) |w| {
            const trimmed = std.mem.trim(u8, w, " \t\r");
            if (trimmed.len > 0) hotwords.append(a, trimmed) catch {
                writeJsonError(res, 500, "Out of memory");
                return false;
            };
        }
    }

    const redact_cats = if (form.getText("redact")) |rc|
        speech.decode.redact.RedactCategory.parseList(a, rc) catch |err| {
            var diagnostic: [160]u8 = undefined;
            writeJsonError(res, if (err == error.OutOfMemory) 500 else 400, speech.decode.redact.RedactCategory.diagnostic(rc, &diagnostic, err));
            return false;
        }
    else
        a.alloc(speech.decode.redact.RedactCategory, 0) catch unreachable;
    defer a.free(redact_cats);

    if (max_words_per_cue > 0) want_words = true;
    const pre = speech.audio.ingest.PreprocessOptions{ .remove_dc = true, .highpass_80hz = want_highpass, .normalize_rms = want_normalize };

    speech.decode.decoder.validateLanguage(state.model, form.getText("language"), task) catch |err| {
        writeJsonError(res, 400, @errorName(err));
        return false;
    };
    const t_opts = speech.TranscribeOptions{
        .task = task,
        .language = form.getText("language"),
        .prompt = form.getText("prompt"),
        .hotwords = hotwords.items,
        .hotword_boost = hotword_boost,
        .beam_size = beam_size,
        .best_of = best_of,
        .patience = patience,
        .repetition_penalty = repetition_penalty,
        .temperature = temperature,
        .without_timestamps = without_ts,
        .use_vad = !no_vad,
        .vad = vad_opts,
        .dynamic_audio_ctx = dyn_ctx,
        .condition_on_previous_text = cond_prev,
        .word_timestamps = want_words,
        .diarize = want_diarize or num_speakers > 0,
        .diarize_opts = .{ .num_speakers = num_speakers },
        .redact = redact_cats,
        .silero_vad = state.silero_vad,
        .draft_model = state.draft_model,
        .segment_cb = if (want_stream) .{ .ctx = live, .write = LiveStream.emit } else null,
        .cancelled = &live.cancelled,
        .callback_only = want_stream and live.compact,
        .n_threads = state.opts.inference_threads,
    };

    var transcript = infer(state, .{ .bytes = file_field.data }, pre, t_opts, if (want_stream) live else null) catch |err| {
        if (live.started) return true;
        inferenceError(res, err);
        return false;
    };
    defer transcript.deinit(a);
    transcript.timings.queue_ms = @as(f64, @floatFromInt(live.wait_ns)) / 1e6;

    _ = state.transcriptions_ok.fetchAdd(1, .monotonic);
    _ = state.audio_ms_total.fetchAdd(transcript.duration_ms, .monotonic);
    _ = state.processing_ms_total.fetchAdd(transcript.processing_ms, .monotonic);

    if (want_stream) {
        live.complete(transcript) catch live.cancelled.store(true, .release);
        return true;
    }

    const rendered = speech.formats.renderWithOptions(a, transcript, out_fmt, .{
        .max_line_width = max_line_width,
        .max_words_per_cue = max_words_per_cue,
    }) catch {
        writeJsonError(res, 500, "Failed to serialize transcript");
        return false;
    };
    defer a.free(rendered);

    addHeaderFmt(res, "X-Audio-Duration-Ms: {d}", .{transcript.duration_ms});
    addHeaderFmt(res, "X-Processing-Ms: {d}", .{transcript.processing_ms});
    addHeaderFmt(res, "X-RTF: {d:.4}", .{transcript.rtf});
    addHeaderFmt(res, "X-Model-Preset: {s}", .{state.model.modelPresetName()});
    addHeaderFmt(res, "X-Detected-Language: {s}", .{transcript.language});

    res.status = 200;
    res.content_type = out_fmt.contentType();
    res.writeBody(rendered) catch {};
    return false;
}

/// Parse an IPv4 host string like `"127.0.0.1"` or `"0.0.0.0"` (or `"localhost"`).
pub fn parseHostIpv4(host: []const u8) ![4]u8 {
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return .{ 127, 0, 0, 1 };
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, host, '.');
    for (0..4) |i| {
        const part = it.next() orelse return error.InvalidHost;
        out[i] = std.fmt.parseInt(u8, part, 10) catch return error.InvalidHost;
    }
    if (it.next() != null) return error.InvalidHost;
    return out;
}

test "parseHostIpv4 parses localhost and dotted-quad IPv4" {
    try std.testing.expectEqual([4]u8{ 127, 0, 0, 1 }, try parseHostIpv4("localhost"));
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, try parseHostIpv4("0.0.0.0"));
    try std.testing.expectError(error.InvalidHost, parseHostIpv4("not-an-ip"));
}

test "reject malformed and nonfinite HTTP options" {
    try std.testing.expectError(error.InvalidBoolean, boolean("yes"));
    try std.testing.expectError(error.InvalidNumber, bounded(f32, "nan", 0, 2));
    try std.testing.expectError(error.OutOfRange, bounded(usize, "33", 1, 32));
}

test "SSE writes share one event deadline and bound cancellation latency" {
    const end = 5 * std.time.ns_per_s;
    try std.testing.expectEqual(25, try LiveStream.waitMs(1, end));
    try std.testing.expectEqual(2, try LiveStream.waitMs(end - std.time.ns_per_ms - 1, end));
    try std.testing.expectEqual(1, try LiveStream.waitMs(end - 1, end));
    try std.testing.expectError(error.SlowConsumer, LiveStream.waitMs(end, end));
}

test "a stalled SSE reader cancels delivery without appending another frame" {
    const listener = try http.io.Listener.listen(.loopback_any_port, .{});
    defer listener.close();
    const peer = try http.io.Stream.connect(.loopback(try listener.port()));
    defer peer.close();
    const stream = try listener.accept();
    defer stream.close();
    try stream.setNonblocking();

    var later: http.server.Later = undefined;
    var conn: @TypeOf(later.conn.*) = .{ .stream = stream, .last_active_ns = monotonicNs() };
    later.conn = &conn;
    var live = LiveStream{ .a = std.testing.allocator, .later = &later };
    defer if (live.poller) |*poller| poller.deinit();
    // Leave the peer open and unread. All chunks belong to one event.
    const until = monotonicNs() + 100 * std.time.ns_per_ms;
    const block: [32768]u8 = @splat('x');
    while (true) {
        live.write(&block, until) catch |err| {
            try std.testing.expectEqual(error.SlowConsumer, err);
            break;
        };
    }
    try std.testing.expect(live.cancelled.load(.acquire));
    try std.testing.expectError(error.Cancelled, live.write("next", LiveStream.deadlineNs()));
}

test "HTTP language fields accept Philippine aliases in multipart and raw queries" {
    const a = std.testing.allocator;
    const v3 = speech.model.tokenizer.SpecialTokens.fromVocabSize(51_866);
    const accepted = [_][]const u8{ "fil", "fil-PH", "tl-PH", "tagalog", "filipino", "ceb", "ceb-PH", "cebuano", "bisaya", "visayan", "en-PH", "english", "taglish", "bislish", "tl,en", "ceb,en", "auto" };
    for (accepted) |lang| {
        const body = try std.fmt.allocPrint(a, "--zsr\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{s}\r\n--zsr\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--zsr--\r\n", .{lang});
        defer a.free(body);
        var form = try mime.multipart.parseFormData(a, "multipart/form-data; boundary=zsr", body, .{});
        defer form.deinit(a);
        try std.testing.expectEqualStrings(lang, form.getText("language").?);
        try speech.decode.decoder.validateLanguageFor(v3, form.getText("language"), .transcribe);

        const Pair = struct { key: []const u8, value: []const u8 };
        const q = try extractRawAudioQuery(@as([]const Pair, &.{ .{ .key = "language", .value = lang }, .{ .key = "stream", .value = "true" } }));
        try std.testing.expectEqualStrings(lang, q.language.?);
        try speech.decode.decoder.validateLanguageFor(v3, q.language, .transcribe);
    }
    for ([_][]const u8{ "xx", "fil-", "tl,", "cebu" }) |bad| {
        try std.testing.expectError(error.UnsupportedLanguage, speech.decode.decoder.validateLanguageFor(v3, bad, .transcribe));
    }
}
