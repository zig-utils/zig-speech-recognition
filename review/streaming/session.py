from pathlib import Path
import re
p=Path('src/decode/Transcriber.zig')
s=p.read_text().replace('const std = @import("std");','''const std = @import("std");
const ingest = @import("../audio/ingest.zig");
const Windows = @import("../audio/windows.zig").Windows;''')
s=s.replace('    segments: []Segment,','    segments: []Segment,\n    segment_count: usize = 0,')
s=s.replace('    segment_cb: ?SegmentCallback = null,','''    segment_cb: ?SegmentCallback = null,
    /// Deliver borrowed segments to segment_cb and retain only summary metadata.
    callback_only: bool = false,''')
i=s.index('    try decoder.validateLanguage')
j=s.index('    var t_vad_ns',i)
k=s.index('    const tv0',j)
l=s.index('    var vad_opts =',k)
m=s.index('    var spans:',l)
n=s.index('        var cursor = region.start_sample;',m)
o=s.index('                if (redactor == null',n)
r=s.index('    // 4. Join',o)
t=s.index('fn speakerAt',r)
def qualify(txt):
    return re.sub(r'(?<![.\w])(t_\w+_ns|t0_ns|first_decode|shared_cross_kv|shared_enc_ws|shared_draft_cross_kv|shared_draft_enc_ws|dec_scratch|prev_tokens|detected_lang_prob|detected_lang|hw_trie|draft)\b',r'self.\1',txt)
loop=qualify(s[n:o].replace('region.','bounds.').replace('pcm_16k[span.start_sample..span.end_sample]', 'pcm_16k[span.start_sample-base..span.end_sample-base]').replace('if (segments.items.len == 0)', 'if (self.segment_count == 0 and segments.items.len == 0)'))
loop=loop.replace('Optional self.draft','Optional draft')
last=qualify(s[r:t]).replace('        .segments = try segments.toOwnedSlice(allocator),','        .segments = try segments.toOwnedSlice(allocator),\n        .segment_count=self.segment_count,')
s=s[:i]+'''    return transcribe(allocator,model,.{.mono=pcm_16k},.{.remove_dc=false},opts);
}

/// Decode and infer synchronously. Backpressure from inference or the segment
/// callback stops the producer before it can queue another block.
pub fn transcribe(a:std.mem.Allocator, model:*const wm_mod.WhisperModel, source:ingest.Source, pre:ingest.PreprocessOptions, opts:TranscribeOptions) !Transcript {
    var session=try Session.init(a,model,opts);
    defer session.deinit();
    try source.conditioned(a,pre,.{.ctx=&session,.write=Session.receive});
    return session.finish();
}

pub const Session=struct {
    allocator:std.mem.Allocator,
    model:*const wm_mod.WhisperModel,
    opts:TranscribeOptions,
    windows:Windows,
    closed:bool=false,
    hw_trie:?hotwords_mod.HotwordTrie=null,
    redactor:?redact_mod.Redactor=null,
    prev_tokens:std.ArrayList(u32)=.empty,
    segments:std.ArrayList(Segment)=.empty,
    segment_count:usize=0,
    detected_lang:[]const u8,
    detected_lang_prob:f32=1,
    speakers:diarize_mod.Speakers=.{},
    shared_cross_kv:?kv_mod.CrossKVCache=null,
    shared_enc_ws:engine.EncodeWorkspace=.{},
    shared_draft_cross_kv:?kv_mod.CrossKVCache=null,
    shared_draft_enc_ws:engine.EncodeWorkspace=.{},
    dec_scratch:decoder.Scratch=.{},
    draft:?*const wm_mod.WhisperModel=null,
    first_decode:bool=true,
    t0_ns:u64,
'''+s[j:k].replace('var ','').replace(';',',')+'''
    pub fn init(allocator:std.mem.Allocator,model:*const wm_mod.WhisperModel,opts:TranscribeOptions) !Session {
        if(opts.callback_only and opts.segment_cb==null) return error.InvalidArgument;
        try decoder.validateLanguage(model,opts.language,opts.task);
        try decoder.validateSearch(opts.beam_size,opts.best_of,opts.patience,opts.temperature);
'''+s[l:m]+'''
        if(opts.use_vad) try vad_mod.validate(&.{},vad_opts);
        var self=Session{
            .allocator=allocator,.model=model,.opts=opts,
            .windows=.{.a=allocator,.context=@as(usize,context_ms)*16,.options=if(opts.use_vad) vad_opts else null,.neural=opts.silero_vad},
            .detected_lang=opts.language orelse "en",.t0_ns=monotonicNs(),
            .draft=if(decoder.canSpeculate(opts.temperature,opts.beam_size)) opts.draft_model else null,
        };
        errdefer self.deinit();
        if(opts.hotwords.len>0) self.hw_trie=try hotwords_mod.HotwordTrie.init(allocator,&model.tokenizer,opts.hotwords,opts.hotword_boost);
        if(opts.redact.len>0) self.redactor=try redact_mod.Redactor.init(allocator,opts.redact);
        if(opts.prompt) |prompt| {
            const tokens=try model.tokenizer.encode(allocator,prompt);
            defer allocator.free(tokens);
            try self.prev_tokens.appendSlice(allocator,tokens);
        }
        if(self.draft) |dm| try self.dec_scratch.checkDraft(model,dm);
        return self;
    }

    pub fn deinit(self:*Session) void {
        const a=self.allocator;
        self.windows.deinit();
        self.speakers.deinit(a);
        if(self.hw_trie) |*trie| trie.deinit(a);
        if(self.redactor) |*redactor| redactor.deinit();
        self.prev_tokens.deinit(a);
        for(self.segments.items) |seg| seg.deinit(a);
        self.segments.deinit(a);
        if(self.shared_cross_kv) |*kv| kv.deinit(a);
        self.shared_enc_ws.deinit(a);
        if(self.shared_draft_cross_kv) |*kv| kv.deinit(a);
        self.shared_draft_enc_ws.deinit(a);
        self.dec_scratch.deinit(a);
    }

    fn receive(ctx:*anyopaque, block:[]const f32) !void {
        const self:*Session=@ptrCast(@alignCast(ctx));
        try self.push(block);
    }

    fn check(self:*Session) !void {
        if(self.closed) return error.SessionClosed;
        if(self.opts.cancelled) |flag| if(flag.load(.acquire)) return error.Cancelled;
    }

    /// Push preconditioned mono PCM. No input memory is retained after return.
    pub fn push(self:*Session,block:[]const f32) !void {
        try self.check();
        errdefer self.closed=true;
        try ingest.validateSamples(block);
        const start=monotonicNs();
        const before=self.inferenceNs();
        try self.windows.push(block,self);
        self.t_vad_ns+=(monotonicNs()-|start)-|(self.inferenceNs()-|before);
    }

    fn inferenceNs(self:*const Session) u64 {
        return self.t_mel_ns+self.t_enc_ns+self.t_ckv_ns+self.t_draft_ns+self.t_retry_ns+self.t_dec_ns+self.t_align_ns+self.t_diar_ns;
    }

    pub fn region(self:*Session,pcm_16k:[]const f32,base:usize) !void {
        const allocator=self.allocator;
        const model=self.model;
        const opts=self.opts;
        const h=model.hparams;
        const bounds=vad_mod.SpeechSpan{.start_sample=base,.end_sample=base+pcm_16k.len};
        var segments:std.ArrayList(Segment)=.empty;
        defer {
            for(segments.items) |seg| seg.deinit(allocator);
            segments.deinit(allocator);
        }
'''+loop+'''
            }
        }
        try self.check();
        if (opts.diarize and segments.items.len>0) {
            const start=monotonicNs();
            var config=opts.diarize_opts;
            config.n_threads=opts.n_threads;
            try splitTurns(allocator,pcm_16k,&segments,config,opts.word_timestamps,&self.speakers,@intCast(base/16));
            self.t_diar_ns+=monotonicNs()-|start;
        }
        for(segments.items) |*seg| {
            seg.id=@intCast(self.segment_count);
            for(seg.words) |*word| word.segment_index=seg.id;
            self.segment_count+=1;
        }
        try self.segments.appendSlice(allocator,segments.items);
        segments.clearRetainingCapacity();
        try self.publish(false);
    }

    published:usize=0,

    fn publish(self:*Session,final:bool) !void {
        const items=self.segments.items;
        var end=items.len;
        if(self.redactor) |*redactor| {
            if(!final and items.len-self.published<32) return;
            end=self.published+try redactor.redactReady(self.allocator,items[self.published..],final);
        }
        if(self.opts.segment_cb) |cb| for(items[self.published..end]) |*seg| {
            try self.check();
            cb.on_segment(cb.ctx,seg);
        };
        if(self.opts.callback_only) {
            for(items[0..end]) |seg| seg.deinit(self.allocator);
            std.mem.copyForwards(Segment,items[0..items.len-end],items[end..]);
            self.segments.items.len-=end;
        } else self.published=end;
    }

    pub fn finish(self:*Session) !Transcript {
        try self.check();
        defer self.closed=true;
        const start=monotonicNs();
        const before=self.inferenceNs();
        try self.windows.finish(self);
        self.t_vad_ns+=(monotonicNs()-|start)-|(self.inferenceNs()-|before);
        try self.publish(true);
        try self.check();
        const allocator=self.allocator;
        const opts=self.opts;
        const duration_ms:u32=@intCast(self.windows.position()/16);
        const segments=&self.segments;
'''+last+'''};

'''+s[t:]
s=s.replace('    published:usize=0,\n','').replace('    closed:bool=false,','    closed:bool=false,\n    published:usize=0,')
s=s.replace('fn speakerAt(labels: []const u32, start:', 'fn speakerAt(labels: []const u32, offset:u32, start:').replace('labels[@min(mid / 500','labels[@min((mid -| offset) / 500').replace('speakerAt(labels, ', 'speakerAt(labels,offset, ')
s=s.replace('keep_words: bool) !void','keep_words: bool,speakers:?*diarize_mod.Speakers,offset:u32) !void').replace('diarize_mod.diarizeSegments(a, pcm, spans, opts)','diarize_mod.diarizeWindow(a, pcm, spans, opts,speakers)').replace('.num_speakers = 2 }, false);','.num_speakers = 2 }, false,null,0);')
s=s[:s.index('fn fixedWindowSpans')]+s[s.index('pub fn monotonicNs'):]
p.write_text(s)
