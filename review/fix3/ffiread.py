from pathlib import Path
p=Path('src/capi.zig')
s=p.read_text()
i=s.index('export fn zsr_transcribe_bytes_v1(')
s=s[:i]+'''const ReadFn=*const fn(?*anyopaque,[*]u8,u32)callconv(.c)u32;
const EmitFn=*const fn(?*anyopaque,[*]const u8,usize)callconv(.c)bool;
const InputCallbacks=struct{
    reader:std.Io.Reader,
    context:?*anyopaque,
    pull:ReadFn,
    emit:?EmitFn,
    aborted:bool=false,

    fn stream(r:*std.Io.Reader,w:*std.Io.Writer,limit:std.Io.Limit)std.Io.Reader.StreamError!usize {
        const self:*InputCallbacks=@fieldParentPtr("reader",r);
        const buf=try w.writableSliceGreedy(1);
        const capacity:u32=@intCast(limit.minInt(@min(buf.len,32768)));
        if(capacity==0)return 0;
        const n=self.pull(self.context,buf.ptr,capacity);
        if(n>capacity){self.aborted=true;return error.ReadFailed;}
        if(n==0)return error.EndOfStream;
        w.advance(n);
        return n;
    }

    fn publish(raw:*anyopaque,seg:*const speech.Segment) !void {
        const self:*InputCallbacks=@ptrCast(@alignCast(raw));
        var copy=seg.*;
        const line=try speech.formats.renderJsonl(capiAllocator(),.{.text=&.{},.language=&.{},.language_prob=0,.duration_ms=0,.processing_ms=0,.rtf=0,.segments=(&copy)[0..1]});
        defer capiAllocator().free(line);
        if(!self.emit.?(self.context,line.ptr,line.len))return error.Cancelled;
    }
};

export fn zsr_transcribe_reader_v1(model:?*ModelHandle,ctx:?*anyopaque,pull:?ReadFn,emit:?EmitFn,opts:?*const TranscribeOptionsC,out_result:?*?*ResultC) Status {
    clearLastError();
    const h=model orelse return mapError(error.InvalidArgument);
    const out=out_result orelse return mapError(error.InvalidArgument);
    out.*=null;
    if(opts)|c|if(c.size<@sizeOf(TranscribeOptionsC))return mapError(error.InvalidOptionsSize);
    const a=capiAllocator();
    var buf:[32768]u8=undefined;
    var input=InputCallbacks{.reader=.{.buffer=&buf,.seek=0,.end=0,.vtable=&.{.stream=InputCallbacks.stream}},.context=ctx,.pull=pull orelse return mapError(error.InvalidArgument),.emit=emit};
    var hw:std.ArrayList([]const u8)=.empty;
    defer hw.deinit(a);
    var rc:std.ArrayList(speech.decode.redact.RedactCategory)=.empty;
    defer rc.deinit(a);
    var options=parseCOpts(a,opts,&hw,&rc) catch |err|return mapError(err);
    if(emit!=null){
        options.segment_cb=.{.ctx=&input,.write=InputCallbacks.publish};
        options.callback_only=true;
    }
    // User callbacks may release their model references during the call.
    _=h.refs.fetchAdd(1,.monotonic);
    defer zsr_model_free_v1(h);
    const draft=if(opts)|c|c.draft_model else null;
    if(draft)|d|_= @constCast(d).refs.fetchAdd(1,.monotonic);
    defer if(draft)|d|zsr_model_free_v1(@constCast(d));
    var threaded=std.Io.Threaded.init(a,.{});
    defer threaded.deinit();
    const tr=speech.decode.Transcriber.transcribe(a,&h.model,.{.reader=.{.input=&input.reader,.io=threaded.io()}},parsePreprocessOpts(opts),options) catch |err|return mapError(if(input.aborted)error.Cancelled else err);
    defer tr.deinit(a);
    const owned=buildResult(a,tr,resultMode(opts)) catch |err|return mapError(err);
    out.*=&owned.c_res;
    return .ok;
}

'''+s[i:]
p.write_text(s)
p=Path('include/zig_speech_recognition.h')
s=p.read_text().replace('zsr_status_t zsr_transcribe_bytes_v1(','''/* Synchronous callbacks, borrowed bytes valid only for that callback.
 * Return the number of bytes filled, zero for EOF or UINT32_MAX to cancel.
 * A non-null segment callback receives one JSON object at a time, returns
 * false to cancel, and leaves only summary metadata in the final result. */
typedef uint32_t (*zsr_read_fn_v1)(void *, uint8_t *, uint32_t);
typedef bool (*zsr_emit_fn_v1)(void *, const char *, size_t);
zsr_status_t zsr_transcribe_reader_v1(zsr_model_t *model, void *ctx, zsr_read_fn_v1 read_fn, zsr_emit_fn_v1 emit_fn, const zsr_transcribe_options_v1 *opts, zsr_result_v1 **out_result);
zsr_status_t zsr_transcribe_bytes_v1(''')
p.write_text(s)
p=Path('ts/index.ts')
s=p.read_text().replace('import { CString, dlopen,','import { CString, JSCallback, toArrayBuffer, dlopen,').replace('  zsr_transcribe_file_v1:','  zsr_transcribe_reader_v1: { args: [FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr, FFIType.ptr], returns: FFIType.i32 },\n  zsr_transcribe_file_v1:')
i=s.index('  /** Transcribe any in-memory')
s=s[:i]+'''  /** Fill a borrowed buffer synchronously. Return 0 at EOF or throw to cancel.
   * With onSegment the return value is a summary with no retained segments. */
  transcribeReader(readInto: (buffer: Uint8Array) => number, opts?: TranscribeOptions,
    onSegment?: (segment: Pick<TranscriptSegment, 'id' | 'text' | 'start' | 'end'>) => boolean | void): Transcript {
    if (onSegment && opts?.format) throw new TypeError('Segment delivery cannot retain a formatted transcript')
    const { buf, refs } = packOptions(opts)
    const out = new BigUint64Array(1)
    let failure: unknown
    const pull = new JSCallback((_, dest, capacity) => {
      try {
        const n = readInto(new Uint8Array(toArrayBuffer(dest, 0, capacity)))
        if (!Number.isInteger(n) || n < 0 || n > capacity) throw new RangeError('Invalid reader byte count')
        return n
      }
      catch (e) {
        failure = e
        return 0xffffffff
      }
    }, { args: [FFIType.ptr, FFIType.ptr, FFIType.u32], returns: FFIType.u32 })
    let emit: JSCallback | undefined
    try {
      if (onSegment) emit = new JSCallback((_, data, len) => {
        try { return onSegment(JSON.parse(new CString(data, 0, Number(len)).toString())) !== false }
        catch (e) { failure = e; return false }
      }, { args: [FFIType.ptr, FFIType.ptr, FFIType.u64], returns: FFIType.bool })
      const status = lib.symbols.zsr_transcribe_reader_v1(Number(this.rawHandle) as any, null, pull.ptr, emit?.ptr ?? null, ptr(buf), ptr(out))
      void refs
      if (failure !== undefined) throw failure
      checkStatus(status)
      return readResult(out[0]!, opts)
    }
    finally {
      emit?.close()
      pull.close()
    }
  }

'''+s[i:]
p.write_text(s)
p=Path('ts/index.test.ts')
s=p.read_text()+'''
test('encoded readers handle short reads, trailing MP4 and callback cancellation', async () => {
  using model = SpeechModel.synthetic()
  for (const name of ['pulse.flac', 'late.m4a']) {
    const data = new Uint8Array(await Bun.file(new URL('../src/audio/fixtures/' + name, import.meta.url)).arrayBuffer())
    const opts = { useVad: false, threads: 1 }
    const expected = model.transcribeBytes(data, opts)
    let offset = 0
    const pull = (buf: Uint8Array) => {
      const n = Math.min(data.length - offset, buf.length, 37)
      buf.set(data.subarray(offset, offset + n))
      offset += n
      return n
    }
    const actual = model.transcribeReader(pull, opts)
    expect(actual.duration).toBe(expected.duration)
    expect(actual.text).toBe(expected.text)
    offset = 0
    const texts: string[] = []
    const summary = model.transcribeReader(pull, opts, seg => { texts.push(seg.text) })
    expect(texts).toEqual(expected.segments.map(seg => seg.text))
    expect(summary.segments.length).toBe(0)
  }
  expect(() => model.transcribeReader(() => { throw new Error('cancel read') })).toThrow('cancel read')
})
'''
p.write_text(s)
