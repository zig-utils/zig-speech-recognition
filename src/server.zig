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
    responses_buffered: std.atomic.Value(u64) = .init(0),
    detections_buffered: std.atomic.Value(u64) = .init(0),
    detections_sent: std.atomic.Value(u64) = .init(0),
    detection_rejected: std.atomic.Value(u64) = .init(0),
    detection_errors: std.atomic.Value(u64) = .init(0),
    detections_failed: std.atomic.Value(u64) = .init(0),
    completion_errors: std.atomic.Value(u64) = .init(0),
    responses_sent: std.atomic.Value(u64) = .init(0),
    responses_failed: std.atomic.Value(u64) = .init(0),
    responses_interrupted: std.atomic.Value(u64) = .init(0),
    streams_delivered: std.atomic.Value(u64) = .init(0),
    streams_failed: std.atomic.Value(u64) = .init(0),
    started_ns: u64 = 0,
    inference_requests: [3]std.atomic.Value(u64) = @splat(.init(0)),
    requests_total: std.atomic.Value(u64) = .init(0),
    in_flight: std.atomic.Value(u64) = .init(0),
    transcriptions_ok: std.atomic.Value(u64) = .init(0),
    audio_ms_total: std.atomic.Value(u64) = .init(0),
    processing_ms_total: std.atomic.Value(u64) = .init(0),
};

const JobQueue = struct {
    const slots = 3;
    const queue_capacity: usize = slots * 2;
    const worker_count = queue_capacity + slots;
    const upload_reserve = 1;
    const queue_edges = [_]u64{ 1, 10, 100, 250, 500, 1000, 2000, 5000, std.math.maxInt(u64) };
    const Rejection = enum { closing, upload_limit, queue_full };
    comptime {
        std.debug.assert(worker_count > queue_capacity and worker_count > upload_reserve);
    }
    mutex: http.io.Mutex = .{},
    ready: http.io.Condition = .{},
    pending: [queue_capacity]*InferenceJob = undefined,
    len: usize = 0,
    closing: bool = false,
    workers: [worker_count]std.Thread = undefined,
    started: usize = 0,
    active: [worker_count]?*LiveStream = @splat(null),
    monitor: ?std.Thread = null,
    // Never hold a model permit while awaiting a packet. FIFO tickets
    // let small ready jobs run between blocks of long uploads.
    waiting: [worker_count]*LiveStream = undefined,
    wait_count: usize = 0,
    peak: std.atomic.Value(usize) = .init(0),
    running: usize = 0,
    incomplete_uploads: usize = 0,
    rejected: u64 = 0,
    waits: [queue_edges.len]u64 = @splat(0),
    wait_total_ns: u64 = 0,
    cancelled_waits: u64 = 0,
    compute_wakeups: u64 = 0,
    shutdown_waits: u64 = 0,
    deadline_waits: u64 = 0,
    cancelled_wait_ns: u64 = 0,
    compute_waits: [queue_edges.len]u64 = @splat(0),
    compute_ns: u64 = 0,

    // Called under mutex. At most one waiter uses each condition.
    fn wakeHead(self: *JobQueue) void {
        if (self.running < slots and self.wait_count > 0) self.waiting[0].compute_ready.broadcast();
    }
    fn acquire(self: *JobQueue, live: *LiveStream) !void {
        const start_ns = monotonicNs();
        self.mutex.lock();
        defer self.mutex.unlock();
        self.waiting[self.wait_count] = live;
        self.wait_count += 1;
        while (!live.cancelled.load(.acquire) and !self.closing and (self.running >= slots or self.waiting[0] != live)) {
            live.compute_ready.wait(&self.mutex);
            self.compute_wakeups +|= 1;
        }
        const index = std.mem.indexOfScalar(*LiveStream, self.waiting[0..self.wait_count], live).?;
        self.wait_count -= 1;
        std.mem.copyForwards(*LiveStream, self.waiting[index..self.wait_count], self.waiting[index + 1 ..][0 .. self.wait_count - index]);
        defer self.wakeHead();
        if (self.closing or live.cancelled.load(.acquire)) {
            if (self.closing) self.shutdown_waits +|= 1 else if (live.deadline_elapsed) self.deadline_waits +|= 1 else {
                self.cancelled_waits +|= 1;
                self.cancelled_wait_ns +|= monotonicNs() -| start_ns;
            }
            return error.Cancelled;
        }
        live.holds_slot = true;
        self.running += 1;
        _ = self.peak.fetchMax(self.running, .monotonic);
        const elapsed = monotonicNs() -| start_ns;
        live.wait_ns +|= elapsed;
        self.compute_ns +|= elapsed;
        for (queue_edges, 0..) |bound, i| if (elapsed <= bound *| std.time.ns_per_ms) {
            self.compute_waits[i] += 1;
        };
    }
    fn release(self: *JobQueue, live: *LiveStream) void {
        if (!live.holds_slot) return;
        live.holds_slot = false;
        self.mutex.lock();
        defer self.mutex.unlock();
        self.running -= 1;
        self.wakeHead();
    }
    fn watch(self: *JobQueue) void {
        while (true) {
            self.mutex.lock();
            const stop_now = self.closing;

            var delay: u64 = 25;
            for (self.active) |slot| if (slot) |stream| {
                if (stream.cancelled.load(.acquire)) continue;
                const remaining = stream.later.deadline.remainingNs();
                if (stop_now or remaining == 0 or (stream.later.stopping != null and stream.later.stopping.?.load(.acquire))) {
                    if (!stream.cancelled.swap(true, .acq_rel)) {
                        stream.deadline_elapsed = remaining == 0;
                        stream.compute_ready.broadcast();
                    }
                } else delay = @min(delay, pollDelay(remaining));
            };

            self.mutex.unlock();
            if (stop_now) return;
            http.io.sleepMs(delay);
        }
    }
    fn pollDelay(ns: u64) u64 {
        return @max(1, @min(25, ns / std.time.ns_per_ms));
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

    fn submit(self: *JobQueue, job: *InferenceJob) ?Rejection {
        self.mutex.lock();
        defer self.mutex.unlock();
        // Always reserve one worker for buffered requests. Permit two more
        // active uploads only while their peers are delivering audio.
        var moving: usize = 0;
        const now = monotonicNs();
        for (self.active) |slot| if (slot) |stream| {
            const recent = stream.last_input.load(.acquire);
            if (stream.partial and recent != 0 and !stream.cancelled.load(.acquire) and now -| recent < std.time.ns_per_s) moving += 1;
        };
        const limit = queue_capacity + @min(moving, worker_count - queue_capacity - upload_reserve);
        if (self.closing or self.len == self.pending.len or (job.partial and self.incomplete_uploads >= limit)) {
            self.rejected += 1;
            return if (self.closing) .closing else if (self.len == self.pending.len) .queue_full else .upload_limit;
        }
        if (job.partial) self.incomplete_uploads += 1;
        self.pending[self.len] = job;
        self.len += 1;
        self.ready.broadcast();
        return null;
    }

    // Drain queued jobs once during shutdown. Registration observes closing
    // and cancels computation. The worker still owns the terminal callback.
    fn take(self: *JobQueue) ?*InferenceJob {
        self.mutex.lock();
        defer self.mutex.unlock();
        while (self.len == 0 and !self.closing) self.ready.wait(&self.mutex);
        if (self.len == 0) return null;
        const job = self.pending[0];
        const elapsed = monotonicNs() -| job.queued_ns;
        self.wait_total_ns +|= elapsed;
        for (queue_edges, 0..) |bound, i| if (elapsed <= bound *| std.time.ns_per_ms) {
            self.waits[i] += 1;
        };
        self.len -= 1;
        std.mem.copyForwards(*InferenceJob, self.pending[0..self.len], self.pending[1..][0..self.len]);
        return job;
    }

    fn work(self: *JobQueue) void {
        while (self.take()) |job| {
            const partial = job.partial;
            runInferenceJob(job);
            if (partial) {
                self.mutex.lock();
                self.incomplete_uploads -= 1;
                self.mutex.unlock();
            }
        }
    }

    fn stop(self: *JobQueue) void {
        self.mutex.lock();
        self.closing = true;
        for (self.waiting[0..self.wait_count]) |live| live.compute_ready.broadcast();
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
                    return method == .POST and (std.mem.eql(u8, path, "/v1/audio/transcriptions") or std.mem.eql(u8, path, "/v1/audio/translations") or std.mem.eql(u8, path, "/v1/audio/detect")) and !std.ascii.eqlIgnoreCase(mediaType(content_type), "multipart/form-data");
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
    const category: []const u8 = switch (status) {
        429, 503 => "capacity_error",
        500...502, 504...599 => "server_error",
        else => "invalid_request_error",
    };
    buf.appendSlice(res.gpa, ",\"type\":") catch return;
    speech.formats.appendJsonStr(res.gpa, &buf, category) catch return;
    buf.appendSlice(res.gpa, "}}\n") catch return;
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

fn expose(res: *http.Response) void {
    res.addHeader("Access-Control-Expose-Headers: X-Request-Id, X-Annotation-Warning, X-Speaker-Warning, X-Audio-Duration-Ms, X-Detected-Language, X-Processing-Ms, X-RTF, X-Scan-Ms, X-Scan-Reason") catch {};
}

fn qualityWeight(s: []const u8) ?f32 {
    if (s.len == 0 or s.len > 5 or (s[0] != '0' and s[0] != '1')) return null;
    if (s.len == 1) return if (s[0] == '1') 1 else 0;
    if (s[1] != '.') return null;
    for (s[2..]) |d| if (!std.ascii.isDigit(d) or (s[0] == '1' and d != '0')) return null;
    return std.fmt.parseFloat(f32, s) catch null;
}

const HeaderParts = struct {
    input: ?[]const u8,
    delimiter: u8,
    malformed: bool = false,
    fn next(self: *HeaderParts) ?[]const u8 {
        const input = self.input orelse return null;
        var quoted = false;
        var escaped = false;
        for (input, 0..) |c, i| {
            if (escaped) {
                escaped = false;
                continue;
            }
            if (quoted and c == '\\') {
                escaped = true;
                continue;
            }
            if (c == '"') quoted = !quoted;
            if (!quoted and c == self.delimiter) {
                self.input = input[i + 1 ..];
                return input[0..i];
            }
        }
        self.input = null;
        self.malformed = quoted;
        return if (quoted) null else input;
    }
};
fn metricsType(accept: []const u8) ?bool {
    var q = [_]f32{ 0, 0 };
    var specificity = [_]i8{ -1, -1 };
    var types = HeaderParts{ .input = accept, .delimiter = ',' };
    ranges: while (types.next()) |part| {
        var params = HeaderParts{ .input = part, .delimiter = ';' };
        const mime_type = std.mem.trim(u8, params.next().?, " \t");
        var weight: f32 = 1;
        var quality = false;
        var charset = false;
        var version: ?[]const u8 = null;
        while (params.next()) |param| {
            const eq = std.mem.indexOfScalar(u8, param, '=') orelse continue :ranges;
            const key = std.mem.trim(u8, param[0..eq], " \t");
            const raw = std.mem.trim(u8, param[eq + 1 ..], " \t");
            const value = if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"') raw[1 .. raw.len - 1] else raw;
            if (std.mem.indexOfScalar(u8, value, '"') != null) continue :ranges;
            if (std.ascii.eqlIgnoreCase(key, "q")) {
                if (quality) continue :ranges;
                quality = true;
                weight = qualityWeight(value) orelse continue :ranges;
            } else if (std.ascii.eqlIgnoreCase(key, "version")) {
                if (version != null) continue :ranges;
                version = value;
            } else if (std.ascii.eqlIgnoreCase(key, "charset")) {
                if (charset) continue :ranges;
                charset = true;
                if (!std.ascii.eqlIgnoreCase(value, "utf-8")) continue :ranges;
            } else continue :ranges;
        }
        if (!(weight >= 0 and weight <= 1)) weight = 0;
        for ([_][]const u8{ "application/json", "text/plain" }, 0..) |ty, i| {
            if (version) |v| if (i != 1 or !std.mem.eql(u8, v, "0.0.4")) continue;
            const base_score: i8 = if (std.ascii.eqlIgnoreCase(mime_type, ty)) 2 else if (std.ascii.eqlIgnoreCase(mime_type, if (i == 0) "application/*" else "text/*")) 1 else if (std.mem.eql(u8, mime_type, "*/*")) 0 else continue;
            const score = base_score * 3 + @as(i8, @intFromBool(charset)) + @as(i8, @intFromBool(version != null));
            if (score > specificity[i] or (score == specificity[i] and weight > q[i])) {
                specificity[i] = score;
                q[i] = weight;
            }
        }
    }
    if (q[0] + q[1] == 0) return null;
    return q[1] > q[0] or (q[1] == q[0] and specificity[1] > specificity[0]);
}

fn tryPromTypes(out: *std.ArrayList(u8), a: std.mem.Allocator) !void {
    try out.appendSlice(a, "# HELP zsr_audio_ms_total audio ms total.\n# TYPE zsr_audio_ms_total counter\n");
    try out.appendSlice(a, "# HELP zsr_cancelled_compute_waits_total Compute waits ended by cancellation.\n# TYPE zsr_cancelled_compute_waits_total counter\n");
    try out.appendSlice(a, "# HELP zsr_cancelled_compute_wait_ms_total Time in cancelled compute waits in milliseconds.\n# TYPE zsr_cancelled_compute_wait_ms_total counter\n");
    try out.appendSlice(a, "# HELP zsr_completion_errors_total completion errors total.\n# TYPE zsr_completion_errors_total counter\n");
    try out.appendSlice(a, "# HELP zsr_compute_slots compute slots.\n# TYPE zsr_compute_slots gauge\n");
    try out.appendSlice(a, "# HELP zsr_compute_wait_ms compute wait ms.\n# TYPE zsr_compute_wait_ms histogram\n");
    try out.appendSlice(a, "# HELP zsr_detect_requests_total detect requests total.\n# TYPE zsr_detect_requests_total counter\n");
    try out.appendSlice(a, "# HELP zsr_detection_errors_total detection errors total.\n# TYPE zsr_detection_errors_total counter\n");
    try out.appendSlice(a, "# HELP zsr_detection_rejected_total detection rejected total.\n# TYPE zsr_detection_rejected_total counter\n");
    try out.appendSlice(a, "# HELP zsr_detections_buffered_total detections buffered total.\n# TYPE zsr_detections_buffered_total counter\n");
    try out.appendSlice(a, "# HELP zsr_detections_failed_total detections failed total.\n# TYPE zsr_detections_failed_total counter\n");
    try out.appendSlice(a, "# HELP zsr_detections_sent_total detections sent total.\n# TYPE zsr_detections_sent_total counter\n");
    try out.appendSlice(a, "# HELP zsr_in_flight_requests in flight requests.\n# TYPE zsr_in_flight_requests gauge\n");
    try out.appendSlice(a, "# HELP zsr_inference_waiters inference waiters.\n# TYPE zsr_inference_waiters gauge\n");
    try out.appendSlice(a, "# HELP zsr_kernel_broadcasts_total kernel broadcasts total.\n# TYPE zsr_kernel_broadcasts_total counter\n");
    try out.appendSlice(a, "# HELP zsr_kernel_capacity kernel capacity.\n# TYPE zsr_kernel_capacity gauge\n");
    try out.appendSlice(a, "# HELP zsr_kernel_directed_handoffs_total kernel directed handoffs total.\n# TYPE zsr_kernel_directed_handoffs_total counter\n");
    try out.appendSlice(a, "# HELP zsr_kernel_peak_waiters kernel peak waiters.\n# TYPE zsr_kernel_peak_waiters gauge\n");
    try out.appendSlice(a, "# HELP zsr_kernel_reduced_dispatches_total kernel reduced dispatches total.\n# TYPE zsr_kernel_reduced_dispatches_total counter\n");
    try out.appendSlice(a, "# HELP zsr_kernel_spawn_failures_total kernel spawn failures total.\n# TYPE zsr_kernel_spawn_failures_total counter\n");
    try out.appendSlice(a, "# HELP zsr_kernel_ticket_wait_ns_total kernel ticket wait ns total.\n# TYPE zsr_kernel_ticket_wait_ns_total counter\n");
    try out.appendSlice(a, "# HELP zsr_kernel_ticket_wakeups_total kernel ticket wakeups total.\n# TYPE zsr_kernel_ticket_wakeups_total counter\n");
    try out.appendSlice(a, "# HELP zsr_mean_rtf mean rtf.\n# TYPE zsr_mean_rtf gauge\n");
    try out.appendSlice(a, "# HELP zsr_mean_rtf_valid mean rtf valid.\n# TYPE zsr_mean_rtf_valid gauge\n");
    try out.appendSlice(a, "# HELP zsr_peak_compute peak compute.\n# TYPE zsr_peak_compute gauge\n");
    try out.appendSlice(a, "# HELP zsr_peak_kernel_workers peak kernel workers.\n# TYPE zsr_peak_kernel_workers gauge\n");
    try out.appendSlice(a, "# HELP zsr_processing_ms_total processing ms total.\n# TYPE zsr_processing_ms_total counter\n");
    try out.appendSlice(a, "# HELP zsr_queue_capacity queue capacity.\n# TYPE zsr_queue_capacity gauge\n");
    try out.appendSlice(a, "# HELP zsr_queue_depth queue depth.\n# TYPE zsr_queue_depth gauge\n");
    try out.appendSlice(a, "# HELP zsr_queue_wait_ms queue wait ms.\n# TYPE zsr_queue_wait_ms histogram\n");
    try out.appendSlice(a, "# HELP zsr_rejected_total rejected total.\n# TYPE zsr_rejected_total counter\n");
    try out.appendSlice(a, "# HELP zsr_requests_total requests total.\n# TYPE zsr_requests_total counter\n");
    try out.appendSlice(a, "# HELP zsr_responses_buffered_total responses buffered total.\n# TYPE zsr_responses_buffered_total counter\n");
    try out.appendSlice(a, "# HELP zsr_responses_failed_total responses failed total.\n# TYPE zsr_responses_failed_total counter\n");
    try out.appendSlice(a, "# HELP zsr_responses_interrupted_total responses interrupted total.\n# TYPE zsr_responses_interrupted_total counter\n");
    try out.appendSlice(a, "# HELP zsr_responses_sent_total responses sent total.\n# TYPE zsr_responses_sent_total counter\n");
    try out.appendSlice(a, "# HELP zsr_streams_delivered_total streams delivered total.\n# TYPE zsr_streams_delivered_total counter\n");
    try out.appendSlice(a, "# HELP zsr_streams_failed_total streams failed total.\n# TYPE zsr_streams_failed_total counter\n");
    try out.appendSlice(a, "# HELP zsr_transcribe_requests_total transcribe requests total.\n# TYPE zsr_transcribe_requests_total counter\n");
    try out.appendSlice(a, "# HELP zsr_transcriptions_ok_total transcriptions ok total.\n# TYPE zsr_transcriptions_ok_total counter\n");
    try out.appendSlice(a, "# HELP zsr_translate_requests_total translate requests total.\n# TYPE zsr_translate_requests_total counter\n");
}
fn handleRequest(context: *anyopaque, ctx: *http.Ctx, req: *const http.Request, res: *http.Response) void {
    const state: *AppState = @ptrCast(@alignCast(context));
    const req_id = state.requests_total.fetchAdd(1, .monotonic) + 1;

    // Monotonic request ID allocated in response arena (`res.allow_origin` already emits CORS "*")
    addHeaderFmt(res, "X-Request-Id: zsr-{d}", .{req_id});
    expose(res);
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

        res.addHeader("Vary: Accept") catch {};
        const rejected_detect = state.detection_rejected.load(.monotonic);
        const errors_detect = state.detection_errors.load(.monotonic);
        const workers = speech.tensor.thread_pool.peakWorkers();
        const pool = speech.tensor.thread_pool.snapshot();
        var explicit: ?bool = null;
        for (req.query) |qp| {
            if (!std.ascii.eqlIgnoreCase(qp.key, "format")) return writeJsonError(res, 400, "Unknown metrics parameter. Use format");
            const prom = listed(qp.value, "prom prometheus text");
            if (!prom and !std.ascii.eqlIgnoreCase(qp.value, "json")) return writeJsonError(res, 400, "Expected metrics format json or prom");
            if (explicit != null and explicit.? != prom) return writeJsonError(res, 400, "Conflicting metrics formats");
            explicit = prom;
        }
        const want_prom = explicit orelse metricsType(req.header("accept") orelse "*/*") orelse return writeJsonError(res, 406, "Expected application/json or text/plain");

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(res.gpa);
        res.status = 200;
        state.queue.mutex.lock();
        const pending = state.queue.len;
        const waiters = state.queue.wait_count;
        const sum_ms = @as(f64, @floatFromInt(state.queue.wait_total_ns)) / 1e6;
        const rejected = state.queue.rejected;
        const waits = state.queue.waits;
        const wakeups = state.queue.compute_wakeups;
        const shutdown = state.queue.shutdown_waits;
        const deadlines = state.queue.deadline_waits;
        const cancelled_waits = state.queue.cancelled_waits;
        const cancelled_wait_ms = @as(f64, @floatFromInt(state.queue.cancelled_wait_ns)) / 1e6;
        const compute = state.queue.compute_waits;
        const compute_ms = @as(f64, @floatFromInt(state.queue.compute_ns)) / 1e6;
        const peak = state.queue.peak.load(.monotonic);
        const responses_buffered = state.responses_buffered.load(.monotonic);
        const detections_buffered = state.detections_buffered.load(.monotonic);
        const detections_sent = state.detections_sent.load(.monotonic);
        const detections_failed = state.detections_failed.load(.monotonic);
        const completion_errors = state.completion_errors.load(.monotonic);
        const sent = state.responses_sent.load(.monotonic);
        const unsent = state.responses_failed.load(.monotonic);
        const interrupted = state.responses_interrupted.load(.monotonic);
        state.queue.mutex.unlock();
        const count_t = state.inference_requests[0].load(.monotonic);
        const count_l = state.inference_requests[1].load(.monotonic);
        const count_d = state.inference_requests[2].load(.monotonic);
        if (want_prom) {
            tryPromTypes(&out, res.gpa) catch return;
            out.print(res.gpa, "zsr_queue_capacity {d}\nzsr_mean_rtf_valid {d}\nzsr_transcribe_requests_total {d}\nzsr_translate_requests_total {d}\nzsr_detect_requests_total {d}\n", .{ JobQueue.queue_capacity, @intFromBool(audio_ms > 0), count_t, count_l, count_d }) catch return;
            out.print(res.gpa, "zsr_detection_rejected_total {d}\nzsr_detection_errors_total {d}\nzsr_peak_kernel_workers {d}\n", .{ rejected_detect, errors_detect, workers }) catch return;
            out.print(res.gpa, "zsr_kernel_peak_waiters {d}\nzsr_kernel_directed_handoffs_total {d}\nzsr_kernel_capacity {d}\nzsr_kernel_reduced_dispatches_total {d}\nzsr_kernel_spawn_failures_total {d}\nzsr_kernel_ticket_wait_ns_total {d}\nzsr_kernel_ticket_wakeups_total {d}\nzsr_kernel_broadcasts_total {d}\n", .{ pool.peak_waiters, pool.directed_handoffs, pool.capacity, pool.reduced_dispatches, pool.spawn_failures, pool.ticket_wait_ns, pool.ticket_wakeups, pool.handoff_broadcasts }) catch return;
            out.print(res.gpa, "zsr_compute_slots {d}\nzsr_peak_compute {d}\nzsr_responses_buffered_total {d}\nzsr_detections_buffered_total {d}\nzsr_detections_sent_total {d}\nzsr_detections_failed_total {d}\nzsr_completion_errors_total {d}\n", .{ JobQueue.slots, peak, responses_buffered, detections_buffered, detections_sent, detections_failed, completion_errors }) catch return;
            out.print(res.gpa, "zsr_responses_sent_total {d}\nzsr_responses_failed_total {d}\nzsr_responses_interrupted_total {d}\n", .{ sent, unsent, interrupted }) catch return;
            out.print(res.gpa, "# TYPE zsr_compute_wakeups_total counter\nzsr_compute_wakeups_total {d}\n# TYPE zsr_shutdown_compute_waits_total counter\nzsr_shutdown_compute_waits_total {d}\n# TYPE zsr_deadline_compute_waits_total counter\nzsr_deadline_compute_waits_total {d}\n", .{ wakeups, shutdown, deadlines }) catch return;
            out.print(res.gpa, "zsr_cancelled_compute_waits_total {d}\nzsr_cancelled_compute_wait_ms_total {d:.3}\n", .{ cancelled_waits, cancelled_wait_ms }) catch return;
            for ([_][]const u8{ "1", "10", "100", "250", "500", "1000", "2000", "5000", "+Inf" }, compute) |le, count| {
                out.print(res.gpa, "zsr_compute_wait_ms_bucket{{le=\"{s}\"}} {d}\n", .{ le, count }) catch return;
            }
            out.print(res.gpa, "zsr_compute_wait_ms_sum {d:.3}\nzsr_compute_wait_ms_count {d}\n", .{ compute_ms, compute[compute.len - 1] }) catch return;
            out.print(res.gpa, "zsr_queue_depth {d}\nzsr_rejected_total {d}\n", .{ pending, rejected }) catch return;
            for ([_][]const u8{ "1", "10", "100", "250", "500", "1000", "2000", "5000", "+Inf" }, waits) |le, count| out.print(res.gpa, "zsr_queue_wait_ms_bucket{{le=\"{s}\"}} {d}\n", .{ le, count }) catch return;
            out.print(res.gpa, "zsr_queue_wait_ms_sum {d:.3}\nzsr_queue_wait_ms_count {d}\nzsr_inference_waiters {d}\n", .{ sum_ms, waits[waits.len - 1], waiters }) catch return;
            res.content_type = "text/plain; version=0.0.4; charset=utf-8";
            out.print(
                res.gpa,
                "zsr_requests_total {d}\n" ++
                    "zsr_in_flight_requests {d}\n" ++
                    "zsr_transcriptions_ok_total {d}\n" ++
                    "zsr_audio_ms_total {d}\n" ++
                    "zsr_processing_ms_total {d}\n" ++
                    "zsr_streams_delivered_total {d}\nzsr_streams_failed_total {d}\n" ++
                    "zsr_mean_rtf {d:.6}\n",
                .{ reqs, inflight, ok_cnt, audio_ms, proc_ms, delivered, failed, mean_rtf },
            ) catch return;
        } else {
            res.content_type = "application/json; charset=utf-8";
            out.print(res.gpa, "{{\"queue_capacity\":{d},\"mean_rtf_valid\":{},\"transcribe_requests_total\":{d},\"translate_requests_total\":{d},\"detect_requests_total\":{d},\"kernel_peak_waiters\":{d},\"kernel_directed_handoffs\":{d},\"kernel_capacity\":{d},\"kernel_reduced_dispatches\":{d},\"kernel_spawn_failures\":{d},\"kernel_ticket_wait_ns\":{d},\"kernel_ticket_wakeups\":{d},\"kernel_broadcasts\":{d},", .{ JobQueue.queue_capacity, audio_ms > 0, count_t, count_l, count_d, pool.peak_waiters, pool.directed_handoffs, pool.capacity, pool.reduced_dispatches, pool.spawn_failures, pool.ticket_wait_ns, pool.ticket_wakeups, pool.handoff_broadcasts }) catch return;
            out.print(res.gpa, "\"detection_rejected\":{d},\"detection_errors\":{d},\"peak_kernel_workers\":{d},", .{ rejected_detect, errors_detect, workers }) catch return;
            out.print(res.gpa, "\"compute_wakeups\":{d},\"shutdown_compute_waits\":{d},\"deadline_compute_waits\":{d},", .{ wakeups, shutdown, deadlines }) catch return;
            out.print(res.gpa, "\"compute_slots\":{d},\"peak_compute\":{d},\"responses_buffered\":{d},\"detections_buffered\":{d},\"detections_sent\":{d},\"detections_failed\":{d},\"completion_errors\":{d},\"responses_sent\":{d},\"responses_failed\":{d},\"responses_interrupted\":{d},\"cancelled_compute_waits\":{d},\"cancelled_compute_wait_ms\":{d:.3},\"compute_wait_ms_sum\":{d:.3},\"compute_wait_ms_le\":{{\"1\":{d},\"10\":{d},\"100\":{d},\"250\":{d},\"500\":{d},\"1000\":{d},\"2000\":{d},\"5000\":{d},\"+Inf\":{d}}},", .{ JobQueue.slots, peak, responses_buffered, detections_buffered, detections_sent, detections_failed, completion_errors, sent, unsent, interrupted, cancelled_waits, cancelled_wait_ms, compute_ms, compute[0], compute[1], compute[2], compute[3], compute[4], compute[5], compute[6], compute[7], compute[8] }) catch return;
            out.print(res.gpa, "\"queue_depth\":{d},\"inference_waiters\":{d},\"queue_wait_ms_sum\":{d:.3},\"rejected_total\":{d},\"queue_wait_ms_le\":{{\"1\":{d},\"10\":{d},\"100\":{d},\"250\":{d},\"500\":{d},\"1000\":{d},\"2000\":{d},\"5000\":{d},\"+Inf\":{d}}},", .{ pending, waiters, sum_ms, rejected, waits[0], waits[1], waits[2], waits[3], waits[4], waits[5], waits[6], waits[7], waits[8] }) catch return;
            out.print(res.gpa, "\"requests_total\":{d},\"in_flight\":{d},\"transcriptions_ok\":{d},\"audio_ms_total\":{d},\"processing_ms_total\":{d},\"streams_delivered\":{d},\"streams_failed\":{d},\"mean_rtf\":{d:.4}}}\n", .{ reqs, inflight, ok_cnt, audio_ms, proc_ms, delivered, failed, mean_rtf }) catch return;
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
        const encoded = res.gpa.dupe(u8, req.path["/v1/models/".len..]) catch return writeJsonError(res, 500, "Out of memory");
        defer res.gpa.free(encoded);
        const requested = std.Uri.percentDecodeInPlace(encoded);
        if (!std.mem.eql(u8, requested, state.opts.model_name)) return writeJsonError(res, 404, "Unknown model");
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
    // Admit bounded requests before any audio expansion.
    // and SSE (`stream=true`) can flush chunks live over the socket!
    _ = state.inference_requests[@backingInt(kind)].fetchAdd(1, .monotonic);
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
        const q_copy = copyQuery(later.allocator(), req.query) catch {
            state.allocator.destroy(job);
            writeJsonError(&later.res, 500, "Out of memory");
            later.finish();
            return;
        };
        job.* = .{
            .state = state,
            .later = later,
            .content_type = ct_copy,
            .body = req.body,
            .kind = kind,
            .query = q_copy,
            .req_id = req_id,
            .partial = if (later.upload) |u| u.chunked or u.prefix.len < u.length else false,
            .queued_ns = monotonicNs(),
        };
        if (state.queue.submit(job)) |reason| {
            state.allocator.destroy(job);
            later.res.addHeader("Retry-After: 1") catch {};
            writeJsonError(&later.res, 503, switch (reason) {
                .queue_full => "Inference queue is full",
                .closing => "Server shutting down",
                .upload_limit => "Streaming upload capacity reached",
            });
            later.finish();
        }
        return;
    }
    writeJsonError(res, 503, "Inference worker unavailable");
}

const JobKind = enum { transcribe, translate, detect };

const Param = struct { key: []const u8, value: []const u8 };
fn copyQuery(a: std.mem.Allocator, query: anytype) ![]Param {
    const params = try a.alloc(Param, query.len);
    for (query, params) |q, *dst| dst.* = .{ .key = try a.dupe(u8, q.key), .value = try a.dupe(u8, q.value) };
    return params;
}
fn mediaType(ct: []const u8) []const u8 {
    return std.mem.trim(u8, ct[0 .. std.mem.indexOfScalar(u8, ct, ';') orelse ct.len], " \t");
}
fn listed(key: []const u8, names: []const u8) bool {
    var it = std.mem.tokenizeScalar(u8, names, ' ');
    while (it.next()) |name| if (std.ascii.eqlIgnoreCase(key, name)) return true;
    return false;
}
const Options = struct {
    query_start: usize = std.math.maxInt(usize),
    media_start: usize = std.math.maxInt(usize),
    diagnostic: ?*[]const u8 = null,
    fields: std.ArrayList(mime.multipart.Field) = .empty,
    redactions: std.ArrayList(u8) = .empty,
    fn origin(self: *const Options, index: usize) []const u8 {
        return if (index >= self.media_start) "media" else if (index >= self.query_start) "query" else "multipart";
    }
    fn add(self: *Options, a: std.mem.Allocator, key: []const u8, input: []const u8) !void {
        const raw = if (std.ascii.eqlIgnoreCase(key, "language")) std.mem.trim(u8, input, " \t\r\n") else input;
        const value = if (std.ascii.eqlIgnoreCase(key, "language"))
            (if (std.ascii.eqlIgnoreCase(raw, "auto")) "auto" else if (speech.model.tokenizer.resolveLanguage(raw)) |lang| lang.name else raw)
        else if (std.ascii.eqlIgnoreCase(key, "format") or std.ascii.eqlIgnoreCase(key, "response_format"))
            (if (speech.OutputFormat.fromName(raw)) |fmt| @tagName(fmt) else raw)
        else
            raw;
        const name = if (std.ascii.eqlIgnoreCase(key, "format")) "response_format" else if (std.ascii.eqlIgnoreCase(key, "rate")) "sample_rate" else key;
        if (std.ascii.eqlIgnoreCase(name, "redact") or std.ascii.eqlIgnoreCase(name, "redact[]")) {
            if (std.mem.trim(u8, value, " \t\r\n,;").len == 0) return error.EmptyRedaction;
            if (self.redactions.items.len > 0) try self.redactions.append(a, ',');
            return self.redactions.appendSlice(a, value);
        }
        const booleans = "redact_partial_ssn redact_partial_card redact_birth_cues_only redact_internal_mailboxes redact_preserve_quantities redact_spoken_digits redact_card_codes group_redactions strict_wave delta_only stream diarize highpass normalize condition_on_previous_text dynamic_audio_ctx without_timestamps no_vad vad_filter word_timestamps";
        const integers = "sample_rate channels track_id seed speakers beam_size best_of max_line_width max_words_per_cue vad_min_silence_ms vad_speech_pad_ms";
        const numeric = "vad_threshold no_speech_threshold logprob_threshold compression_ratio_threshold temperature repetition_penalty hotword_boost patience";
        const other = "model language prompt response_format timestamp_granularities[] hotwords";
        if (listed(name, integers) and (value.len == 0 or std.mem.indexOfNone(u8, value, "0123456789") != null)) return error.InvalidNumber;
        if (!listed(name, booleans) and !listed(name, integers) and !listed(name, numeric) and !listed(name, other)) return error.UnsupportedOption;
        if (!std.ascii.eqlIgnoreCase(name, "timestamp_granularities[]")) {
            for (self.fields.items, 0..) |prev, index| if (std.ascii.eqlIgnoreCase(prev.name, name)) {
                if (std.mem.eql(u8, prev.data, value)) return;
                if (listed(name, booleans) and try boolean(prev.data) == try boolean(value)) return;
                if (listed(name, integers) and try std.fmt.parseInt(u64, prev.data, 10) == try std.fmt.parseInt(u64, value, 10)) return;
                if (listed(name, numeric) and try speech.decimal(prev.data) == try speech.decimal(value)) return;
                if (self.diagnostic) |diag| diag.* = try std.fmt.allocPrint(a, "{s}[{s}-{s}]", .{ name, self.origin(index), self.origin(self.fields.items.len) });
                return error.ConflictingOptions;
            };
        }
        try self.fields.append(a, .{ .name = try std.ascii.allocLowerString(a, name), .data = @constCast(value) });
    }
    fn parse(a: std.mem.Allocator, ct: []const u8, pcm: bool, parts: []const mime.multipart.Field, query: []const Param, key_out: *[]const u8) !Options {
        var opts = Options{ .diagnostic = key_out };

        for (parts) |part| if (!std.ascii.eqlIgnoreCase(part.name, "file")) {
            key_out.* = part.name;
            try opts.add(a, part.name, part.data);
        };
        opts.query_start = opts.fields.items.len;
        for (query) |q| {
            key_out.* = q.key;
            try opts.add(a, q.key, q.value);
        }
        key_out.* = "Content-Type";
        if (pcm) {
            opts.media_start = opts.fields.items.len;
            var args = HeaderParts{ .input = ct, .delimiter = ';' };
            _ = args.next();
            while (args.next()) |arg| {
                const eq = std.mem.indexOfScalar(u8, arg, '=') orelse return error.InvalidMediaParameter;
                const key = std.mem.trim(u8, arg[0..eq], " \t");
                key_out.* = key;
                const val = std.mem.trim(u8, arg[eq + 1 ..], " \t");
                const v = if (val.len >= 2 and val[0] == '"' and val[val.len - 1] == '"') val[1 .. val.len - 1] else val;
                if (listed(key, "rate channels sample_rate")) try opts.add(a, key, v) else if (std.ascii.eqlIgnoreCase(key, "format")) {
                    if (!std.ascii.eqlIgnoreCase(v, if (std.ascii.eqlIgnoreCase(mediaType(ct), "audio/l16")) "s16be" else "s16le")) return error.InvalidMediaParameter;
                } else if (std.ascii.eqlIgnoreCase(key, "bit_depth")) {
                    if (!std.mem.eql(u8, v, "16")) return error.InvalidMediaParameter;
                } else return error.InvalidMediaParameter;
            }
            if (args.malformed) return error.InvalidMediaParameter;
        }
        opts.diagnostic = null;
        return opts;
    }
};
test "option origins never echo conflicting values and quoted media uses balanced tokens" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var key: []const u8 = "";
    const query = [_]Param{.{ .key = "rate", .value = "16000" }};
    _ = try Options.parse(a, "audio/pcm; rate=\"16000\"", true, &.{}, &query, &key);
    try std.testing.expectError(error.ConflictingOptions, Options.parse(a, "audio/pcm; sample_rate=8000", true, &.{}, &query, &key));
    try std.testing.expectEqualStrings("sample_rate[query-media]", key);
    try std.testing.expectError(error.InvalidMediaParameter, Options.parse(a, "audio/pcm;rate=\"16000", true, &.{}, &.{}, &key));
    try std.testing.expectError(error.InvalidNumber, Options.parse(a, "audio/pcm;rate=\"16;000\"", true, &.{}, &.{}, &key));
    try std.testing.expectError(error.ConflictingOptions, Options.parse(a, "", false, &.{.{ .name = @constCast("prompt"), .data = @constCast("private") }}, &.{.{ .key = "prompt", .value = "another" }}, &key));
    try std.testing.expectEqualStrings("prompt[multipart-query]", key);
}
fn boolean(s: []const u8) !bool {
    if (std.ascii.eqlIgnoreCase(s, "true") or std.mem.eql(u8, s, "1")) return true;
    if (std.ascii.eqlIgnoreCase(s, "false") or std.mem.eql(u8, s, "0")) return false;
    return error.InvalidBoolean;
}

fn bounded(comptime T: type, s: []const u8, min: T, max: T) !T {
    if (T == f32) {
        const wide = try speech.decimal(s);
        const narrowed: f32 = @floatCast(wide);
        if (!std.math.isFinite(wide)) return error.InvalidNumber;
        if (wide < min or wide > max or (wide != 0 and @abs(narrowed) < std.math.floatMin(f32))) return error.OutOfRange;
        return narrowed;
    }
    if (s.len == 0 or std.mem.indexOfNone(u8, s, "0123456789") != null) return error.InvalidNumber;
    const value = try std.fmt.parseInt(T, s, 10);
    if (value < min or value > max) return error.OutOfRange;
    return value;
}

const InferenceJob = struct {
    state: *AppState,
    later: *http.server.Later,
    content_type: []const u8,
    body: []const u8,
    kind: JobKind,
    query: []const Param,
    req_id: u64 = 0,
    partial: bool,
    queued_ns: u64,
};

/// One bounded writer per inference job. Sending synchronously applies
/// socket backpressure without holding any model or dispatch lock.
const LiveStream = struct {
    compute_ready: http.io.Condition = .{},
    deadline_elapsed: bool = false,
    a: std.mem.Allocator,
    later: *http.server.Later,
    queue: *JobQueue,
    cancelled: std.atomic.Value(bool) = .init(false),
    last_scalar: ?u21 = null,
    req_id: u64 = 0,
    failure: []const u8 = "Interrupted",
    compact: bool = false,
    partial_completion: bool = false,
    complete_ok: bool = false,
    wait_ns: u64 = 0,
    holds_slot: bool = false,
    partial: bool = false,
    last_input: std.atomic.Value(u64) = .init(0),
    reacquire_ns: u64 = 0,
    dispatch_ns: u64 = 0,
    header_ns: u64 = 0,
    started: bool = false,
    poller: ?http.io.Poller = null,

    fn begin(self: *LiveStream) !void {
        if (self.started) return;
        var head: std.ArrayList(u8) = .empty;
        defer head.deinit(self.a);
        try head.appendSlice(self.a, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n");
        try finishHeaders(self.a, &head, &self.later.res);
        const header = head.items;
        self.later.streamed = true;
        self.started = true;
        const start = monotonicNs();
        try self.write(header, deadlineNs());
        self.header_ns = monotonicNs() -| start;
    }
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
        if (self.compact and (seg.speaker != null or seg.words.len != 0 or seg.redaction_continuation or seg.display_end_ms != null)) {
            event.items.len -= 1;
            try event.appendSlice(self.a, ",\"segment\":");
            try speech.formats.appendSegmentJson(self.a, &event, seg.*);
            event.items[event.items.len - 1] = '}';
        }
        // Session callbacks run synchronously inside push/finish. Yield the
        // compute slot while the receiver applies backpressure.
        self.queue.release(self);
        try self.send("transcript.text.delta", event.items, deadlineNs());
        const before = self.wait_ns;
        try self.queue.acquire(self);
        self.reacquire_ns +|= self.wait_ns -| before;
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
            const json = try std.json.Stringify.valueAlloc(self.a, .{ .type = "transcript.text.done", .language = tr.language, .duration_ms = tr.duration_ms, .segment_count = tr.segment_count, .segment_time_unit = "seconds", .speaker_stats = tr.speaker_stats }, .{});
            defer self.a.free(json);
            try self.send("transcript.text.done", json, deadline);
        } else {
            var completion = Completion{ .stream = self, .deadline = deadline };
            // A partially emitted event cannot safely be followed by another one.
            errdefer if (!completion.first) {
                self.partial_completion = true;
            };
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
            if (!self.partial_completion and !self.cancelled.load(.acquire)) {
                const deadline = deadlineNs();
                var buffer: [256]u8 = undefined;
                const terminal = std.fmt.bufPrint(&buffer, "{{\"type\":\"transcript.text.error\",\"error\":\"{s}\"}}", .{self.failure}) catch return;
                self.send("transcript.text.error", terminal, deadline) catch return;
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
    const partial = job.partial;
    const wait_ns = monotonicNs() -| job.queued_ns;
    state.allocator.destroy(job);

    _ = state.in_flight.fetchAdd(1, .monotonic);
    defer _ = state.in_flight.fetchSub(1, .monotonic);

    addHeaderFmt(&later.res, "X-Request-Id: zsr-{d}", .{req_id});

    var live = LiveStream{ .partial = partial, .a = state.allocator, .queue = &state.queue, .later = later, .wait_ns = wait_ns, .dispatch_ns = wait_ns, .req_id = req_id };
    const slot = state.queue.register(&live);
    expose(&later.res);
    const streamed = executeTranscription(state, ct, body, q, kind, &later.res, &live);
    if (kind == .detect and later.res.status >= 400) {
        const counter = if (later.res.status >= 500) &state.detection_errors else &state.detection_rejected;
        _ = counter.fetchAdd(1, .monotonic);
    }
    if (streamed) live.close(state);
    state.queue.unregister(slot);
    later.finish();
}

// Only model execution needs the shared inference pool. Request parsing,
// audio conversion, serialization and socket writes run outside this lock.
const InferenceInput = struct {
    state: *AppState,
    session: *speech.decode.Transcriber.Session,
    live: *LiveStream,
    streaming: bool,

    fn write(raw: *anyopaque, block: []const f32) !void {
        const input: *InferenceInput = @ptrCast(@alignCast(raw));
        // Count recently progressing readers only while control is back in
        // the input layer. Exclude queued, decoding and cancelled requests.
        input.live.last_input.store(0, .release);
        if (input.session.windows.position() + block.len > @as(usize, input.state.opts.max_duration_ms) * 16) return error.AudioTooLong;
        if (input.streaming and block.len != 0) try input.live.begin();
        try input.state.queue.acquire(input.live);
        defer input.state.queue.release(input.live);
        try input.session.push(block);
        if (block.len != 0) input.live.last_input.store(monotonicNs(), .release);
    }
};

fn infer(state: *AppState, source: speech.audio.ingest.Source, pre: speech.audio.ingest.PreprocessOptions, opts: speech.TranscribeOptions, live: *LiveStream) !speech.Transcript {
    var session = try speech.decode.Transcriber.Session.init(state.allocator, state.model, opts);
    defer session.deinit();
    var input = InferenceInput{ .state = state, .session = &session, .live = live, .streaming = opts.segment_cb != null };
    defer live.last_input.store(0, .release);
    try source.conditioned(state.allocator, pre, .{ .ctx = &input, .write = InferenceInput.write, .cancelled = opts.cancelled });
    live.last_input.store(0, .release);
    try finishUpload(source, live);
    try state.queue.acquire(live);
    defer state.queue.release(live);
    return session.finish();
}

fn inferenceError(res: *http.Response, kind: JobKind, err: anyerror) void {
    const code: u16 = switch (err) {
        error.InvalidAudio, error.InvalidAudioFormat, error.TruncatedPcmFrame, error.InvalidVadOptions, error.StreamTooLong => 400,
        error.AudioTooLong, error.TemporaryStorageLimit, error.UploadTooLarge => 413,
        error.ReadFailed, error.EndOfStream, error.TrackNotFound, error.InvalidChannel, error.AudioTooShort, error.TruncatedUpload => 400,
        error.UnsupportedWaveEncoding, error.UnsupportedWaveList, error.UnsupportedCodecOrLayout, error.StreamFormatChanged, error.UnsupportedTimeline, error.UnsupportedChannelLayout, error.SeekRequired, error.PacketTooLarge, error.IndexTooLarge => 415,
        error.UnmappedByte, error.RedactionLimitExceeded, error.RepetitionLoop, error.TokenBudgetExceeded, error.LowQualityTranscript, error.IncompleteDecode => 422,
        error.Cancelled => 408,
        error.WriterUnavailable => 503,
        else => 500,
    };
    var buf: [128]u8 = undefined;
    const msg = std.fmt.bufPrint(&buf, "{s} failed: {s}", .{ switch (kind) {
        .detect => "Detection",
        .transcribe => "Transcription",
        .translate => "Translation",
    }, @errorName(err) }) catch "Transcription failed";
    writeJsonError(res, code, msg);
}

fn uploadError(live: *LiveStream, err: anyerror) anyerror {
    if (live.later.upload) |u| if (u.too_large) return error.UploadTooLarge;
    if (live.cancelled.load(.acquire) or live.later.deadline.expired()) return error.Cancelled;
    return err;
}
fn finishUpload(source: speech.audio.ingest.Source, live: *LiveStream) !void {
    if (source == .reader) _ = source.reader.input.discardRemaining() catch |err| return uploadError(live, err);
}
fn executeDetect(state: *AppState, source: speech.audio.ingest.Source, pre: speech.audio.ingest.PreprocessOptions, live: *LiveStream, res: *http.Response) void {
    const a = state.allocator;
    var scan: speech.audio.ingest.DetectionScan = .{};
    var options = pre;
    options.detection_scan = &scan;
    const head = source.speechPrefix(a, options, &live.cancelled) catch |err| return inferenceError(res, .detect, uploadError(live, err));
    defer a.free(head);
    addHeaderFmt(res, "X-Scan-Ms: {d}", .{scan.scanned_ms});
    addHeaderFmt(res, "X-Scan-Reason: {s}", .{@tagName(scan.reason)});
    finishUpload(source, live) catch |err| return inferenceError(res, .detect, err);
    const probs = blk: {
        state.queue.acquire(live) catch |err| return inferenceError(res, .detect, err);
        defer state.queue.release(live);
        break :blk speech.model.Engine.detectSpeech(a, state.model, head, state.opts.inference_threads, &live.cancelled) catch |err| return inferenceError(res, .detect, err);
    };
    defer a.free(probs);

    const top_k = @min(probs.len, 5);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    out.appendSlice(a, "{\"languages\":[") catch return writeJsonError(res, 500, "Detection serialization failed");
    for (probs[0..top_k], 0..) |lp, i| {
        if (i > 0) out.append(a, ',') catch return writeJsonError(res, 500, "Detection serialization failed");
        out.print(a, "{{\"code\":\"{s}\",\"probability\":{d:.4}}}", .{ lp.code, lp.prob }) catch return writeJsonError(res, 500, "Detection serialization failed");
    }
    out.appendSlice(a, "]}\n") catch return writeJsonError(res, 500, "Detection serialization failed");
    res.status = 200;
    res.content_type = "application/json; charset=utf-8";
    if (live.later.keep_alive) {
        res.writeBody(out.items) catch return writeJsonError(res, 500, "Response unavailable");
        _ = state.detections_buffered.fetchAdd(1, .monotonic);
    } else {
        deliver(live, res, out.items) catch {
            _ = state.detections_failed.fetchAdd(1, .monotonic);
            if (!live.later.streamed) writeJsonError(res, 500, "Response unavailable");
            return;
        };
        _ = state.detections_sent.fetchAdd(1, .monotonic);
    }
}

fn finishHeaders(a: std.mem.Allocator, head: *std.ArrayList(u8), res: *http.Response) !void {
    if (res.allow_origin) |origin| try head.print(a, "Access-Control-Allow-Origin: {s}\r\n", .{origin});
    for (res.extra_headers.items) |line| try head.print(a, "{s}\r\n", .{line});
    try head.appendSlice(a, "\r\n");
}

fn deliver(live: *LiveStream, res: *http.Response, body: []const u8) !void {
    var head: std.ArrayList(u8) = .empty;
    defer head.deinit(live.a);
    try head.print(live.a, "HTTP/1.1 200 OK\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n", .{ res.content_type, body.len });
    try finishHeaders(live.a, &head, res);
    live.later.streamed = true;
    defer if (live.poller) |*poller| poller.deinit();
    const deadline = LiveStream.deadlineNs();
    try live.write(head.items, deadline);
    try live.write(body, deadline);
}
fn optionError(res: *http.Response, kind: JobKind, key: []const u8, msg: []const u8) bool {
    var buf: [200]u8 = undefined;
    var safe: [80]u8 = undefined;
    const name = safe[0..@min(safe.len, key.len)];
    for (name, key[0..name.len]) |*dst, c| dst.* = if (std.ascii.isAlphanumeric(c) or std.mem.indexOfScalar(u8, "_.-[]", c) != null) c else '?';
    return invalid(res, std.fmt.bufPrint(&buf, "{s} on {s} option {s}", .{ msg, @tagName(kind), name }) catch msg);
}

fn invalid(res: *http.Response, message: []const u8) bool {
    writeJsonError(res, 400, message);
    return false;
}
fn executeTranscription(state: *AppState, content_type: []const u8, body: []const u8, query: []const Param, kind: JobKind, res: *http.Response, live: *LiveStream) bool {
    const a = state.allocator;
    const task: speech.decode.decoder.Task = if (kind == .translate) .translate else .transcribe;
    const base = mediaType(content_type);
    const multipart = std.ascii.eqlIgnoreCase(base, "multipart/form-data");
    const direct_pcm = std.ascii.eqlIgnoreCase(base, "audio/l16") or std.ascii.eqlIgnoreCase(base, "audio/pcm");
    const allowed = [_][]const u8{ "application/octet-stream", "audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave", "audio/flac", "audio/x-flac", "audio/mpeg", "audio/mp3", "audio/ogg", "application/ogg", "audio/opus", "audio/aac", "audio/mp4", "audio/m4a", "audio/x-m4a", "audio/aiff", "audio/x-aiff", "audio/webm", "video/webm", "video/mp4", "audio/x-matroska" };
    if (!multipart and !direct_pcm) {
        for (allowed) |ty| {
            if (std.ascii.eqlIgnoreCase(base, ty)) break;
        } else {
            writeJsonError(res, 415, "Unsupported media type");
            return false;
        }
    }
    var parts = if (multipart) mime.multipart.parseFormData(a, content_type, body, .{ .max_field_bytes = state.opts.max_body_bytes, .max_total_bytes = state.opts.max_body_bytes }) catch return invalid(res, "Invalid multipart/form-data") else mime.multipart.FormData{ .fields = &.{} };
    defer parts.deinit(a);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var upload: ?mime.multipart.Field = null;
    for (parts.fields) |part| {
        if (std.ascii.eqlIgnoreCase(part.name, "file")) {
            if (upload != null) return invalid(res, "Expected exactly one file");
            upload = part;
        } else if (part.filename != null) return invalid(res, "Unexpected file field");
    }
    if (multipart and upload == null) return invalid(res, "Missing file");
    const ct = if (upload) |file| file.content_type orelse "application/octet-stream" else content_type;
    const big = std.ascii.eqlIgnoreCase(mediaType(ct), "audio/l16");
    const pcm = big or std.ascii.eqlIgnoreCase(mediaType(ct), "audio/pcm");
    var bad_key: []const u8 = "";
    const opts = Options.parse(arena.allocator(), ct, pcm, parts.fields, query, &bad_key) catch |err| {
        if (err == error.OutOfMemory) {
            writeJsonError(res, 500, "Out of memory");
            return false;
        }
        if (err == error.InvalidMediaParameter) return optionError(res, kind, bad_key, "Expected rate or sample_rate, channels, bit_depth=16 and format=s16le (s16be for audio/L16)");
        return optionError(res, kind, bad_key, @errorName(err));
    };
    const form = mime.multipart.FormData{ .fields = opts.fields.items };
    if (kind == .detect) {
        if (opts.redactions.items.len != 0) return invalid(res, "Redaction is not available for detection");
        for (opts.fields.items) |field| if (!listed(field.name, "model sample_rate channels track_id highpass normalize strict_wave") and !(std.mem.eql(u8, field.name, "response_format") and std.mem.eql(u8, field.data, "json"))) return optionError(res, kind, field.name, "Unsupported detection option");
    }
    if (form.getText("model")) |name| if (!std.mem.eql(u8, name, state.opts.model_name)) return invalid(res, "Unknown model");
    const rate = if (form.getText("sample_rate")) |v| bounded(u32, v, 8000, 384000) catch return invalid(res, "Invalid sample_rate") else 16000;
    const channels = if (form.getText("channels")) |v| bounded(u8, v, 1, 32) catch return invalid(res, "Invalid channels") else 1;
    if (!pcm and (form.get("sample_rate") != null or form.get("channels") != null)) return invalid(res, "PCM options require PCM audio");
    if (pcm and form.get("track_id") != null) return optionError(res, kind, "track_id", "PCM has no tracks");
    const strict_wave = if (form.getText("strict_wave")) |v| boolean(v) catch return invalid(res, "Invalid strict_wave") else false;
    if (pcm and strict_wave) return invalid(res, "strict_wave requires a container");
    const track = if (form.getText("track_id")) |v| bounded(u64, v, 1, std.math.maxInt(u64)) catch return invalid(res, "Invalid track_id") else null;
    const seed = if (form.getText("seed")) |v| bounded(u64, v, 0, std.math.maxInt(u64)) catch return invalid(res, "Invalid seed") else 0;
    var fixed = std.Io.Reader.fixed(if (upload) |f| f.data else &.{});
    const source: speech.audio.ingest.Source = if (multipart and !pcm) .{ .bytes = upload.?.data } else .{ .reader = .{
        .input = if (multipart) &fixed else live.later.bodyReader() catch return invalid(res, "Missing upload"),
        .io = state.opts.io orelse std.Io.Threaded.global_single_threaded.io(),
        .storage_limit = state.opts.max_body_bytes,
        .raw = if (pcm) .{ .rate = rate, .channels = channels, .big_endian = big } else null,
    } };
    const fmt_name = form.getText("response_format") orelse "json";
    var out_fmt = speech.OutputFormat.fromName(fmt_name) orelse {
        writeJsonError(res, 400, "Unsupported response_format (expected json, verbose_json, jsonl, md, html, txt, text, srt, vtt, tsv, tsv_speakers, csv, lrc, or ass)");
        return false;
    };

    live.compact = if (form.getText("delta_only")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid delta_only");
        return false;
    } else false;
    const want_stream = if (form.getText("stream")) |v| boolean(v) catch {
        writeJsonError(res, 400, "Invalid stream");
        return false;
    } else false;
    if (live.compact and !want_stream) return invalid(res, "delta_only requires stream");
    if (want_stream and (kind == .detect or (out_fmt != .json and out_fmt != .verbose_json))) return invalid(res, "Streaming requires JSON transcription or translation");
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
    if (form.get("no_vad") != null and form.get("vad_filter") != null and disable_vad == vad_filter) return invalid(res, "Conflicting VAD options");
    const no_vad = disable_vad or !vad_filter;
    if (no_vad and (form.get("vad_min_silence_ms") != null or form.get("vad_speech_pad_ms") != null or form.get("vad_threshold") != null)) return invalid(res, "VAD settings require VAD");
    var vad_opts = speech.audio.vad.VadOptions{};
    if (form.getText("vad_threshold")) |v| vad_opts.min_rms = bounded(f32, v, 0, 1) catch return invalid(res, "vad_threshold requires a minimum RMS between 0 and 1");
    const temperature: f32 = if (form.getText("temperature")) |v| bounded(f32, v, 0, 2) catch {
        writeJsonError(res, 400, "Invalid temperature");
        return false;
    } else 0;
    const repetition_penalty: f32 = if (form.getText("repetition_penalty")) |v| bounded(f32, v, 1, 10) catch {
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
    const patience: f32 = if (form.getText("patience")) |v| bounded(f32, v, 1, if (beam_size == 1) 1 else 10) catch {
        writeJsonError(res, 400, "Invalid patience");
        return false;
    } else 1;
    speech.decode.decoder.validateSchedule(beam_size, best_of, patience, temperature, true) catch {
        writeJsonError(res, 400, "Inactive search setting for this temperature");
        return false;
    };
    const width: usize = if (form.getText("max_line_width")) |v| bounded(usize, v, 0, 4096) catch {
        writeJsonError(res, 400, "Invalid max_line_width");
        return false;
    } else 42;
    const max_line_width = if (width == 0 and out_fmt != .srt and out_fmt != .vtt and out_fmt != .html) @as(usize, 42) else width;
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
    var want_words = if (form.getText("word_timestamps")) |v| boolean(v) catch return invalid(res, "Invalid word_timestamps") else false;
    if (out_fmt == .ass and (max_line_width != 42 or max_words_per_cue != 0)) {
        writeJsonError(res, 400, "ASS does not support custom width or cue size");
        return false;
    }
    if (out_fmt != .srt and out_fmt != .vtt and out_fmt != .html and (max_line_width != 42 or max_words_per_cue != 0)) return invalid(res, "Custom width and cue limits require SRT, VTT or HTML");
    const words_disabled = form.get("word_timestamps") != null and !want_words;
    var segments_requested = false;
    if (out_fmt == .ass) want_words = true;
    if (form.getAll(a, "timestamp_granularities[]")) |grans| {
        defer a.free(grans);
        for (grans) |g| {
            if (std.ascii.eqlIgnoreCase(g, "word")) want_words = true else if (std.ascii.eqlIgnoreCase(g, "segment")) segments_requested = true else {
                writeJsonError(res, 400, "Invalid timestamp granularity");
                return false;
            }
        }
    } else |_| return invalid(res, "Cannot read timestamp options");

    var hotwords: std.ArrayList([]const u8) = .empty;
    defer hotwords.deinit(a);
    if (form.getText("hotwords")) |hw| {
        var it = std.mem.splitAny(u8, hw, ",;\n");
        while (it.next()) |w| {
            const trimmed = std.mem.trim(u8, w, " \t\r");
            if (trimmed.len == 0) return invalid(res, "Empty hotwords component");
            hotwords.append(a, trimmed) catch {
                writeJsonError(res, 500, "Out of memory");
                return false;
            };
        }
    }

    const redact_cats = if (opts.redactions.items.len > 0)
        speech.decode.redact.RedactCategory.parseList(a, opts.redactions.items) catch |err| {
            var diagnostic: [160]u8 = undefined;
            writeJsonError(res, if (err == error.OutOfMemory) 500 else 400, speech.decode.redact.RedactCategory.diagnostic(opts.redactions.items, &diagnostic, err));
            return false;
        }
    else
        a.alloc(speech.decode.redact.RedactCategory, 0) catch unreachable;
    defer a.free(redact_cats);
    const spoken = if (form.getText("redact_spoken_digits")) |v| boolean(v) catch return invalid(res, "Invalid redact_spoken_digits") else false;
    const codes = if (form.getText("redact_card_codes")) |v| boolean(v) catch return invalid(res, "Invalid redact_card_codes") else false;
    const partial_ssn = if (form.getText("redact_partial_ssn")) |raw| boolean(raw) catch return invalid(res, "Invalid redact_partial_ssn") else false;
    if (partial_ssn and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, redact_cats, .ssn) == null) return invalid(res, "Missing category for redact_partial_ssn");
    const partial_card = if (form.getText("redact_partial_card")) |raw| boolean(raw) catch return invalid(res, "Invalid redact_partial_card") else false;
    if (partial_card and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, redact_cats, .card) == null) return invalid(res, "Missing category for redact_partial_card");
    const birth_cues_only = if (form.getText("redact_birth_cues_only")) |raw| boolean(raw) catch return invalid(res, "Invalid redact_birth_cues_only") else false;
    if (birth_cues_only and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, redact_cats, .dob) == null) return invalid(res, "Missing category for redact_birth_cues_only");
    const internal_mailboxes = if (form.getText("redact_internal_mailboxes")) |raw| boolean(raw) catch return invalid(res, "Invalid redact_internal_mailboxes") else false;
    if (internal_mailboxes and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, redact_cats, .email) == null) return invalid(res, "Missing category for redact_internal_mailboxes");
    const preserve_quantities = if (form.getText("redact_preserve_quantities")) |raw| boolean(raw) catch return invalid(res, "Invalid redact_preserve_quantities") else false;
    if (preserve_quantities and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, redact_cats, .phone) == null and std.mem.indexOfScalar(speech.decode.redact.RedactCategory, redact_cats, .ip) == null) return invalid(res, "Missing category for redact_preserve_quantities");
    const group = if (form.getText("group_redactions")) |v| boolean(v) catch return invalid(res, "Invalid group_redactions") else false;
    if (group and redact_cats.len == 0) return invalid(res, "group_redactions requires redact");
    speech.decode.redact.validateModifiers(redact_cats, spoken, codes) catch return invalid(res, "Select a matching numeric or card category");

    if (max_words_per_cue > 0) want_words = true;
    if (words_disabled and want_words) return invalid(res, "Conflicting word timing settings");
    if (hotwords.items.len == 0 and (form.get("hotwords") != null or form.get("hotword_boost") != null)) return invalid(res, "Expected at least one hotword");
    if (form.get("speakers") != null and form.get("diarize") != null and !want_diarize) return invalid(res, "Conflicting speaker settings");
    const speakers_requested = want_diarize or form.get("speakers") != null;
    if (out_fmt != .json) {
        const words_lost = out_fmt.discardsAnnotations(want_words, false);
        const segments_lost = segments_requested and out_fmt == .txt;
        const speakers_lost = out_fmt.discardsAnnotations(false, speakers_requested);
        if (words_lost or segments_lost or speakers_lost) addHeaderFmt(res, "X-Annotation-Warning: output omits requested annotations{s}{s}{s}", .{
            if (words_lost) @as([]const u8, " word_timestamps") else "",
            if (segments_lost) @as([]const u8, " segment_timestamps") else "",
            if (speakers_lost) @as([]const u8, " speakers") else "",
        });
    }
    if (out_fmt == .tsv_speakers and !speakers_requested) addHeaderFmt(res, "X-Speaker-Warning: enable diarize for labels", .{});
    if (out_fmt == .json and (want_words or speakers_requested or form.get("timestamp_granularities[]") != null)) out_fmt = .verbose_json;
    const pre = speech.audio.ingest.PreprocessOptions{ .strict_wave = strict_wave, .track_id = track, .remove_dc = true, .highpass_80hz = want_highpass, .normalize_rms = want_normalize };

    if (kind == .detect) {
        executeDetect(state, source, pre, live, res);
        return false;
    }
    speech.decode.decoder.validateLanguage(state.model, form.getText("language"), task) catch |err| {
        writeJsonError(res, 400, @errorName(err));
        return false;
    };
    const t_opts = speech.TranscribeOptions{
        .task = task,
        .seed = seed,
        .language = form.getText("language"),
        .prompt = form.getText("prompt"),
        .hotwords = hotwords.items,
        .hotword_boost = hotword_boost,
        .beam_size = beam_size,
        .recovery_beam = if (form.get("beam_size") != null) 1 else 3,
        .best_of = best_of,
        .patience = patience,
        .repetition_penalty = repetition_penalty,
        .temperature = temperature,
        .no_speech_threshold = if (form.getText("no_speech_threshold")) |v| bounded(f32, v, 0, 1) catch return invalid(res, "Invalid no_speech_threshold") else 0.6,
        .logprob_threshold = if (form.getText("logprob_threshold")) |v| bounded(f32, v, -std.math.floatMax(f32), 0) catch return invalid(res, "Invalid logprob_threshold") else -1,
        .compression_ratio_threshold = if (form.getText("compression_ratio_threshold")) |v| bounded(f32, v, std.math.floatMin(f32), std.math.floatMax(f32)) catch return invalid(res, "Invalid compression_ratio_threshold") else 2.4,
        .without_timestamps = without_ts,
        .use_vad = !no_vad,
        .vad = vad_opts,
        .preserve_faint = form.get("vad_threshold") == null,
        .dynamic_audio_ctx = dyn_ctx,
        .condition_on_previous_text = cond_prev,
        .word_timestamps = want_words,
        .diarize = speakers_requested,
        .diarize_opts = .{ .num_speakers = num_speakers },
        .redact = redact_cats,
        .spoken_digits = spoken,
        .verification_codes = codes,
        .partial_ssn = partial_ssn,
        .partial_card = partial_card,
        .birth_cues_only = birth_cues_only,
        .internal_mailboxes = internal_mailboxes,
        .preserve_quantities = preserve_quantities,
        .group_redactions = group,
        .silero_vad = state.silero_vad,
        .draft_model = state.draft_model,
        .segment_cb = if (want_stream) .{ .ctx = live, .write = LiveStream.emit } else null,
        .cancelled = &live.cancelled,
        .callback_only = want_stream and live.compact,
        .n_threads = state.opts.inference_threads,
    };

    var transcript = infer(state, source, pre, t_opts, live) catch |err| {
        const failure = uploadError(live, err);
        live.failure = @errorName(failure);
        if (live.started) return true;
        inferenceError(res, kind, failure);
        return false;
    };
    defer transcript.deinit(a);
    // The session clock starts after dispatch. Waiting to enter compute
    // occurs outside push(), except for callback reacquisition inside emit().
    const timings = &transcript.timings;
    timings.dispatch_ms = @as(f64, @floatFromInt(live.dispatch_ns)) / 1e6;
    timings.reacquire_ms = @as(f64, @floatFromInt(live.reacquire_ns)) / 1e6;
    timings.queue_ms = @as(f64, @floatFromInt(live.wait_ns)) / 1e6;
    const header_ms = @as(f64, @floatFromInt(live.header_ns)) / 1e6;
    timings.wall_ms += timings.dispatch_ms;
    timings.publish_ms = @max(0, timings.publish_ms - timings.reacquire_ms) + header_ms;
    timings.input_ms = @max(0, timings.input_ms - header_ms - (timings.queue_ms - timings.dispatch_ms - timings.reacquire_ms));

    _ = state.transcriptions_ok.fetchAdd(1, .monotonic);
    _ = state.audio_ms_total.fetchAdd(transcript.duration_ms, .monotonic);
    _ = state.processing_ms_total.fetchAdd(transcript.processing_ms, .monotonic);

    if (want_stream) {
        live.begin() catch return true;
        live.complete(transcript) catch {
            if (!live.cancelled.load(.acquire)) {
                _ = state.completion_errors.fetchAdd(1, .monotonic);
                live.failure = "CompletionEncodingFailed";
            }
        };
        return true;
    }

    const rendered = speech.formats.renderWithOptions(a, transcript, out_fmt, .{
        .max_line_width = max_line_width,
        .max_words_per_cue = max_words_per_cue,
    }) catch {
        _ = state.responses_failed.fetchAdd(1, .monotonic);
        writeJsonError(res, 500, "Failed to serialize transcript");
        return false;
    };
    defer a.free(rendered);

    if (transcript.speaker_stats) |stats| {
        if (stats.assigned < stats.requested) addHeaderFmt(res, "X-Speaker-Warning: assigned {d} of {d} requested speakers from {d} voiced windows", .{ stats.assigned, stats.requested, stats.usable_windows });
    }
    addHeaderFmt(res, "X-Audio-Duration-Ms: {d}", .{transcript.duration_ms});
    addHeaderFmt(res, "X-Processing-Ms: {d}", .{transcript.processing_ms});
    addHeaderFmt(res, "X-RTF: {d:.4}", .{transcript.rtf});
    addHeaderFmt(res, "X-Model-Preset: {s}", .{state.model.modelPresetName()});
    addHeaderFmt(res, "X-Detected-Language: {s}", .{transcript.language});

    res.status = 200;
    res.content_type = out_fmt.contentType();
    // Buffered uploads can return the connection to the HTTP worker.
    // Keep these separate from confirmed writes. Later has no delivery callback.
    if (live.later.keep_alive) {
        res.writeBody(rendered) catch {
            _ = state.responses_failed.fetchAdd(1, .monotonic);
            writeJsonError(res, 500, "Response unavailable");
            return false;
        };
        _ = state.responses_buffered.fetchAdd(1, .monotonic);
        return false;
    }
    deliver(live, res, rendered) catch {
        if (live.later.streamed) {
            _ = state.responses_interrupted.fetchAdd(1, .monotonic);
        } else {
            _ = state.responses_failed.fetchAdd(1, .monotonic);
            writeJsonError(res, 500, "Response unavailable");
        }
        return false;
    };
    _ = state.responses_sent.fetchAdd(1, .monotonic);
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
    var queue = JobQueue{};
    var live = LiveStream{ .a = std.testing.allocator, .queue = &queue, .later = &later };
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
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v3 = speech.model.tokenizer.SpecialTokens.fromVocabSize(51_866);
    var key: []const u8 = "";
    const Helper = struct {
        fn language(opts: *const Options) ?[]const u8 {
            for (opts.fields.items) |field| if (std.mem.eql(u8, field.name, "language")) return field.data;
            return null;
        }
    };
    // Spellings of one language share a name. Cebuano and the code-switched
    // hints keep theirs, because the decoder steers each differently.
    const accepted = [_][2][]const u8{
        .{ "fil", "tl" },          .{ "fil-PH", "tl" },       .{ "tl-PH", "tl" },    .{ "tagalog", "tl" },
        .{ "filipino", "tl" },     .{ "ceb", "ceb" },         .{ "ceb-PH", "ceb" },  .{ "cebuano", "ceb" },
        .{ "bisaya", "ceb" },      .{ "visayan", "ceb" },     .{ "en-PH", "en" },    .{ "english", "en" },
        .{ "taglish", "taglish" }, .{ "bislish", "bislish" }, .{ "tl,en", "tl,en" }, .{ "ceb,en", "ceb,en" },
        .{ "AUTO", "auto" },
    };
    for (accepted) |case| {
        const body = try std.fmt.allocPrint(a, "--zsr\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{s}\r\n--zsr\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--zsr--\r\n", .{case[0]});
        const form = try mime.multipart.parseFormData(a, "multipart/form-data; boundary=zsr", body, .{});
        const multipart = try Options.parse(a, "", false, form.fields, &.{}, &key);
        const query = [_]Param{ .{ .key = "language", .value = case[0] }, .{ .key = "stream", .value = "true" } };
        const raw = try Options.parse(a, "audio/pcm", true, &.{}, &query, &key);
        for ([_]*const Options{ &multipart, &raw }) |opts| {
            try std.testing.expectEqualStrings(case[1], Helper.language(opts).?);
            try speech.decode.decoder.validateLanguageFor(v3, Helper.language(opts), .transcribe);
        }
    }
    // Equivalent spellings may repeat, but Cebuano never collapses into Tagalog.
    _ = try Options.parse(a, "", false, &.{}, &.{ .{ .key = "language", .value = "bisaya" }, .{ .key = "language", .value = "ceb-PH" } }, &key);
    try std.testing.expectError(error.ConflictingOptions, Options.parse(a, "", false, &.{}, &.{ .{ .key = "language", .value = "ceb" }, .{ .key = "language", .value = "tl" } }, &key));
    for ([_][]const u8{ "xx", "fil-", "tl,", "cebu" }) |bad| {
        const opts = try Options.parse(a, "", false, &.{}, &.{.{ .key = "language", .value = bad }}, &key);
        try std.testing.expectError(error.UnsupportedLanguage, speech.decode.decoder.validateLanguageFor(v3, Helper.language(&opts), .transcribe));
    }
}

test "queue accounts for cancellations separately and drains once on close" {
    var q = JobQueue{};
    var live = LiveStream{ .a = std.testing.allocator, .queue = &q, .later = undefined };
    live.cancelled.store(true, .release);
    try std.testing.expectError(error.Cancelled, q.acquire(&live));
    live.deadline_elapsed = true;
    try std.testing.expectError(error.Cancelled, q.acquire(&live));
    q.closing = true;
    try std.testing.expectError(error.Cancelled, q.acquire(&live));
    q.closing = false;
    try std.testing.expectEqual(1, q.shutdown_waits);
    try std.testing.expectEqual(1, q.deadline_waits);
    try std.testing.expectEqual(1, q.cancelled_waits);
    try std.testing.expectEqual(0, q.compute_waits[q.compute_waits.len - 1]);
    try std.testing.expectEqual(0, q.wait_count);
    // A monotonic test clock with sub-millisecond deadlines isolates
    // rounding from scheduler and mutex delays.
    for ([_]u64{ 1, 2500000, 24999999, 25000001, 77777888 }) |deadline| {
        var now: u64 = 0;
        while (now < deadline) now += JobQueue.pollDelay(deadline - now) * std.time.ns_per_ms;
        try std.testing.expect(now - deadline < std.time.ns_per_ms);
    }
    try std.testing.expectEqual(1, JobQueue.pollDelay(100));
    try std.testing.expectEqual(7, JobQueue.pollDelay(7 * std.time.ns_per_ms));
    try std.testing.expectEqual(25, JobQueue.pollDelay(std.math.maxInt(u64)));
    var job: InferenceJob = undefined;
    job.queued_ns = monotonicNs();
    job.partial = false;
    try std.testing.expect(q.submit(&job) == null);
    q.stop();
    try std.testing.expect(q.take() == &job);
    try std.testing.expect(q.take() == null);
    try std.testing.expect(q.submit(&job) == .closing);
}

test "compute queue wakes one eligible stream and accounts for each blocked exit once" {
    const Helper = struct {
        fn enter(s: *LiveStream) void {
            s.queue.acquire(s) catch return;
        }
        fn awaitCount(q: *JobQueue, count: usize) !void {
            for (0..2000) |_| {
                q.mutex.lock();
                const waiting = q.wait_count;
                q.mutex.unlock();
                if (waiting == count) return;
                http.io.sleepMs(1);
            }
            return error.WaitTimeout;
        }
    };
    var q = JobQueue{ .running = JobQueue.slots };
    var streams: [4]LiveStream = undefined;
    var threads: [4]std.Thread = undefined;
    var started: usize = 0;
    defer {
        q.stop();
        for (threads[0..started]) |thread| thread.join();
    }
    for (&streams, 0..) |*s, i| {
        s.* = .{ .a = std.testing.allocator, .queue = &q, .later = undefined };
        threads[i] = try std.Thread.spawn(.{}, Helper.enter, .{s});
        started += 1;
        try Helper.awaitCount(&q, started);
    }
    q.mutex.lock();
    streams[1].cancelled.store(true, .release);
    streams[1].compute_ready.broadcast();
    streams[2].deadline_elapsed = true;
    streams[2].cancelled.store(true, .release);
    streams[2].compute_ready.broadcast();
    q.mutex.unlock();
    try Helper.awaitCount(&q, 2);
    var released = LiveStream{ .a = std.testing.allocator, .queue = &q, .later = undefined, .holds_slot = true };
    q.release(&released);
    try Helper.awaitCount(&q, 1);
    q.stop();
    try Helper.awaitCount(&q, 0);
    try std.testing.expect(streams[0].holds_slot);
    try std.testing.expectEqual(1, q.compute_waits[q.compute_waits.len - 1]);
    try std.testing.expectEqual(1, q.cancelled_waits);
    try std.testing.expectEqual(1, q.deadline_waits);
    try std.testing.expectEqual(1, q.shutdown_waits);
    try std.testing.expectEqual(4, q.compute_wakeups);
}
