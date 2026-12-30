from pathlib import Path
p=Path('src/export/formats.zig')
s=p.read_text()
i=s.index('pub fn renderVerboseJson(');j=s.index('    return out.toOwnedSlice(allocator);',i)
s=s[:i]+'''pub fn renderVerboseJson(allocator:std.mem.Allocator,t:Transcript) ![]u8 {
    var out=try verboseBuffer(allocator,t);
    errdefer out.deinit(allocator);
    return out.toOwnedSlice(allocator);
}

pub fn renderVerboseJsonZ(allocator:std.mem.Allocator,t:Transcript) ![:0]u8 {
    var out=try verboseBuffer(allocator,t);
    errdefer out.deinit(allocator);
    return out.toOwnedSliceSentinel(allocator,0);
}

'''+s[i:j].replace('pub fn renderVerboseJson','fn verboseBuffer').replace('![]u8 {','!std.ArrayList(u8) {')+s[j:].replace('return out.toOwnedSlice(allocator);','return out;',1)
p.write_text(s)
p=Path('src/capi.zig')
s=p.read_text().replace('pub const WordC = extern struct {','''const ExtendedOptions=extern struct {
    base:TranscribeOptionsC,
    seed:u64,
    result_mode:u32,
    track_id:u32,
};
const Mode=enum(u32){both,json,native};
fn extension(opts:?*const TranscribeOptionsC) ?*const ExtendedOptions{
    const c=opts orelse return null;
    if(c.size<@sizeOf(ExtendedOptions))return null;
    return @fieldParentPtr("base",c);
}
fn resultMode(opts:?*const TranscribeOptionsC) Mode{
    return if(extension(opts))|ex|@enumFromInt(ex.result_mode) else .both;
}

pub const WordC = extern struct {''').replace('    c_res: ResultC,','    c_res: ResultC,\n    mode:Mode=.both,').replace('    if (c.task > 1)','''    if(extension(c))|ex|{
        if(ex.result_mode>2)return error.InvalidArgument;
        out.seed=ex.seed;
    }
    if (c.task > 1)''')
s=s.replace('    const owned = try a.create(OwnedResult);','''    return buildResult(a,tr,.both);
}

fn buildResult(a:std.mem.Allocator,full:speech.Transcript,mode:Mode) !*OwnedResult{
    const json_z=if(mode==.native)try dupeZ(a,"") else try speech.formats.renderVerboseJsonZ(a,full);
    errdefer a.free(json_z);
    var tr=full;
    if(mode==.json){
        tr.text=&.{};
        tr.language=&.{};
        tr.segments=&.{};
    }
    const owned = try a.create(OwnedResult);''',1)
i=s.index('    const json_raw = try speech.formats.renderVerboseJson');j=s.index('    const segments = try a.alloc',i)
s=s[:i]+s[j:]
s=s.replace('        .task = tr.task,','        .mode=mode,\n        .task = tr.task,',1).replace('const owned = buildOwnedResult(a, tr) catch','const owned = buildResult(a,tr,resultMode(opts)) catch')
s=s.replace('    if (out_fmt == .txt) {','    if(owned.mode==.json and out_fmt!=.verbose_json)return mapError(error.UnsupportedFormat);\n    if (out_fmt == .txt) {',1).replace('    if (out_fmt == .verbose_json) {','    if (out_fmt == .verbose_json and owned.mode!=.native) {',1)
p.write_text(s)
p=Path('include/zig_speech_recognition.h')
s=p.read_text().replace('typedef struct zsr_word_v1 {','''/* Optional extension. Initialize base with zsr_default_options_v1(), set
 * base.size to sizeof(zsr_extended_options_v1), and pass &options.base.
 * Mode 0 supplies both representations, 1 only JSON, 2 only native fields.
 * Native mode can still render verbose_json on demand through result_format. */
typedef struct zsr_extended_options_v1 {
    zsr_transcribe_options_v1 base;
    uint64_t seed;
    uint32_t result_mode;
    uint32_t track_id; /* zero selects the first supported track */
} zsr_extended_options_v1;

typedef struct zsr_word_v1 {''')
p.write_text(s)
p=Path('ts/index.ts')
s=p.read_text().replace('export interface StageTimings {','''export interface StageTimings {
  wall_ms: number
  input_ms: number
  queue_ms: number
  publish_ms: number
  inference_ms: number''').replace('export interface TranscribeOptions {','''export interface TranscribeOptions {
  seed?: bigint
  trackId?: number''').replace('const buf = new Uint8Array(96)','const buf = new Uint8Array(112)').replace('view.setUint32(0, 96, true)','''view.setUint32(0, buf.byteLength, true)
  const seed = opts?.seed ?? 0n
  if (seed < 0n || seed > 0xffffffffffffffffn) throw new RangeError('Invalid seed')
  view.setBigUint64(96, seed, true)
  view.setUint32(104, opts?.format ? 0 : 1, true)
  view.setUint32(108, integer('trackId', opts?.trackId ?? 0), true)''')
p.write_text(s)
