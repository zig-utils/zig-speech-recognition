from pathlib import Path

p=Path('src/decode/stream.zig')
s=p.read_text().replace('confirmed_text: []u8,','confirmed_text: [:0]u8,').replace('tentative_text: []u8,','tentative_text: [:0]u8,').replace('        allocator.free(self.confirmed_text);','        if(self.confirmed_text.len!=0) allocator.free(self.confirmed_text);').replace('        allocator.free(self.tentative_text);','        if(self.tentative_text.len!=0) allocator.free(self.tentative_text);')
s=s.replace('''        const pending = try a.dupe(u8, tentative);
        errdefer a.free(pending);
        const output = if (self.opts.redact.len == 0) try committed.toOwnedSlice(a) else blk: {''','''        const empty:[:0]u8=@constCast("");
        const pending=if(tentative.len==0) empty else try a.dupeSentinel(u8,tentative,0);
        errdefer if(pending.len!=0) a.free(pending);
        const output=if(self.opts.redact.len==0) (if(committed.items.len==0) empty else try committed.toOwnedSliceSentinel(a,0)) else blk:{''').replace('            break :blk try self.redactor.?.publish(a, &self.private_tail, final);','''            const masked=try self.redactor.?.publish(a,&self.private_tail,final);
            defer a.free(masked);
            break :blk if(masked.len==0) empty else try a.dupeSentinel(u8,masked,0);''')
p.write_text(s)
p=Path('src/capi.zig')
s=p.read_text().replace('    confirmed_z: [:0]u8,\n    tentative_z: [:0]u8,','    update:speech.StreamUpdate,')
i=s.index('fn wrapStreamUpdate(');j=s.index('export fn zsr_stream_push_pcm_f32',i)
s=s[:i]+'''fn wrapStreamUpdate(owned:*OwnedStreamUpdate,upd:speech.StreamUpdate) void {
    owned.*=.{.update=upd,.c_upd=.{
        .confirmed_text=upd.confirmed_text.ptr,.confirmed_len=upd.confirmed_text.len,
        .tentative_text=upd.tentative_text.ptr,.tentative_len=upd.tentative_text.len,
        .audio_cursor_ms=@intCast(@min(upd.audio_cursor_ms,std.math.maxInt(u32))),
    }};
}

export fn zsr_stream_update_time_ms_v1(update:?*const StreamUpdateC) u64 {
    const owned:*const OwnedStreamUpdate=@fieldParentPtr("c_upd",update orelse return 0);
    return owned.update.audio_cursor_ms;
}

export fn zsr_stream_update_changed_v1(update:?*const StreamUpdateC) bool {
    const owned:*const OwnedStreamUpdate=@fieldParentPtr("c_upd",update orelse return false);
    return owned.update.tentative_changed;
}

export fn zsr_stream_configure_v1(stream:?*StreamHandle,redact:?[*:0]const u8, changes_only:bool,threshold:f32) Status {
    clearLastError();
    const sh=stream orelse return mapError(error.InvalidArgument);
    if(sh.session.total_samples_seen!=0 or sh.pcm.rate!=0 or !(threshold>=0 and threshold<=1)) return mapError(error.InvalidArgument);
    const a=capiAllocator();
    const categories=speech.decode.redact.RedactCategory.parseList(a,if(redact) |z| std.mem.span(z) else "") catch |err| return mapError(err);
    if(sh.session.redactor) |*r| r.deinit();
    sh.session.redactor=null;
    a.free(sh.session.opts.redact);
    sh.session.opts.redact=categories;
    sh.session.opts.changes_only=changes_only;
    sh.session.opts.silence_rms_threshold=threshold;
    return .ok;
}

export fn zsr_stream_reset_v1(stream:?*StreamHandle) void {
    const sh=stream orelse return;
    sh.pcm.deinit(capiAllocator());
    sh.session.reset();
}

'''+s[j:]
i=s.index('export fn zsr_stream_push_pcm_f32');j=s.index('export fn zsr_stream_update_free',i)
chunk=s[i:j].replace('    const a = capiAllocator();','''    out.*=null;
    const a=capiAllocator();
    const owned=a.create(OwnedStreamUpdate) catch return mapError(error.OutOfMemory);
    var delivered=false;
    defer if(!delivered) a.destroy(owned);''').replace('    defer upd.deinit(a);\n    const owned = wrapStreamUpdate(a, upd) catch |err| return mapError(err);','    wrapStreamUpdate(owned,upd);\n    delivered=true;')
s=s[:i]+chunk+s[j:]
s=s.replace('    a.free(owned.confirmed_z);\n    a.free(owned.tentative_z);','    owned.update.deinit(a);').replace('    sh.session.deinit();','    a.free(sh.session.opts.redact);\n    sh.session.deinit();')
p.write_text(s)
p=Path('include/zig_speech_recognition.h')
s=p.read_text().replace('zsr_status_t zsr_stream_push_pcm_f32_v1(','''/* Configure before input. Redaction is a comma-separated category list.
 * After a failed partial push, reset before continuing with a new recording. */
zsr_status_t zsr_stream_configure_v1(zsr_stream_t *stream, const char *redact, bool changes_only, float silence_rms_threshold);
void zsr_stream_reset_v1(zsr_stream_t *stream);
/* The legacy cursor saturates at UINT32_MAX. This accessor retains the full clock. */
uint64_t zsr_stream_update_time_ms_v1(const zsr_stream_update_v1 *update);
bool zsr_stream_update_changed_v1(const zsr_stream_update_v1 *update);
zsr_status_t zsr_stream_push_pcm_f32_v1(''')
if '#include <stdbool.h>' not in s:s=s.replace('#include <stdint.h>','#include <stdint.h>\n#include <stdbool.h>')
p.write_text(s)
p=Path('ts/index.ts')
s=p.read_text().replace('  zsr_stream_new_v1:', '''  zsr_stream_configure_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.bool, FFIType.f32], returns: FFIType.i32 },
  zsr_stream_reset_v1: { args: [FFIType.ptr], returns: FFIType.void },
  zsr_stream_update_time_ms_v1: { args: [FFIType.ptr], returns: FFIType.u64 },
  zsr_stream_update_changed_v1: { args: [FFIType.ptr], returns: FFIType.bool },
  zsr_stream_new_v1:''').replace('export interface StreamOptions {','''export interface StreamOptions {
  redact?: string[]
  changesOnly?: boolean
  silenceRmsThreshold?: number''').replace('  audioCursorMs: number','  tentativeChanged: boolean\n  audioCursorMs: number').replace('    const cursor = read.u32(p, 32)','    const cursor = Number(lib.symbols.zsr_stream_update_time_ms_v1(p))').replace('      audioCursorMs: cursor,','      tentativeChanged: lib.symbols.zsr_stream_update_changed_v1(p),\n      audioCursorMs: cursor,')
s=s.replace('      void langBytes\n    }\n    return new StreamSession','''      void langBytes
      const handle = Number(out[0]) as any
      try {
        const categories = stepMsOrOpts.redact?.join(',') ?? ''
        if (categories.includes('\\0')) throw new RangeError('Invalid redaction category')
        const list = encoder.encode(categories + '\\0')
        checkStatus(lib.symbols.zsr_stream_configure_v1(handle, ptr(list), stepMsOrOpts.changesOnly ?? false, stepMsOrOpts.silenceRmsThreshold ?? 0.0001))
      }
      catch (err) {
        lib.symbols.zsr_stream_free_v1(handle)
        throw err
      }
    }
    return new StreamSession''')
s=s.replace('export class StreamSession {','''export class StreamSession {
  reset(): void {
    if (this.handle === 0n) throw new Error('Stream is closed')
    lib.symbols.zsr_stream_reset_v1(Number(this.handle) as any)
  }
''')
p.write_text(s)

