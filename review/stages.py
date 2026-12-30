p='src/decode/decoder.zig'
s=open(p).read().replace('    silence: f32 = 0,','    silence: f32 = 0,\n    retry_ns:u64=0,')
i=s.index('    const sp =',s.index('pub fn decodeWithScratch'))
s=s[:i]+'''    scratch.retry_ns=0;
'''+s[i:]
s=s.replace('        // When temperature > 0', '''        const retry_start=if(ti==0)0 else @import("Transcriber.zig").monotonicNs();
        defer if(ti!=0){scratch.retry_ns+=@import("Transcriber.zig").monotonicNs()-|retry_start;};
        // When temperature > 0''')
open(p,'w').write(s)
p='src/decode/Transcriber.zig'
s=open(p).read().replace('    diarize_ms: f32 = 0.0,','''    diarize_ms: f32 = 0.0,
    /// Disjoint stages. Draft preparation excludes target-model work.
    draft_ms:f32=0,
    retry_ms:f32=0,
    other_ms:f32=0,''').replace('    var t_dec_ns:', '''    var t_draft_ns:u64=0;
    var t_retry_ns:u64=0;
    var t_dec_ns:''')
s=s.replace('                t_mel_ns += monotonicNs() -| dm0;\n                const de0 = monotonicNs();\n','').replace('                t_enc_ns += monotonicNs() -| de0;\n                const dc0 = monotonicNs();\n','').replace('                t_ckv_ns += monotonicNs() -| dc0;','                t_draft_ns += monotonicNs() -| dm0;')
s=s.replace('            t_dec_ns += monotonicNs() -| td0;', '''            t_dec_ns += (monotonicNs() -| td0) -| dec_scratch.retry_ns;
            t_retry_ns += dec_scratch.retry_ns;''')
s=s.replace('    const elapsed_ms: u32 = @intCast(@max(1, (monotonicNs() -| t0_ns) / std.time.ns_per_ms));','''    const elapsed_ns=monotonicNs()-|t0_ns;
    const other=elapsed_ns -| (t_vad_ns+t_mel_ns+t_enc_ns+t_ckv_ns+t_draft_ns+t_dec_ns+t_retry_ns+t_align_ns+t_diar_ns);
    const elapsed_ms: u32 = @intCast(@max(1,elapsed_ns/std.time.ns_per_ms));''').replace('            .diarize_ms = @as', '''            .draft_ms=@as(f32,@floatFromInt(t_draft_ns))/1_000_000.0,
            .retry_ms=@as(f32,@floatFromInt(t_retry_ns))/1_000_000.0,
            .other_ms=@as(f32,@floatFromInt(other))/1_000_000.0,
            .diarize_ms = @as''').replace('fn monotonicNs()', 'pub fn monotonicNs()')
open(p,'w').write(s)
p='src/export/formats.zig'
s=open(p).read().replace(r'\"diarize_ms\":{d:.2}',r'\"diarize_ms\":{d:.2},\"draft_ms\":{d:.2},\"retry_ms\":{d:.2},\"other_ms\":{d:.2}').replace('        t.timings.diarize_ms,','        t.timings.diarize_ms,\n        t.timings.draft_ms,t.timings.retry_ms,t.timings.other_ms,')
open(p,'w').write(s)
p='src/main.zig'
s=open(p).read().replace('dec={d:.1}ms) segments=', 'dec={d:.1}ms draft={d:.1}ms retry={d:.1}ms other={d:.1}ms) segments=').replace('                    transcript.timings.decode_ms,','                    transcript.timings.decode_ms,\n                    transcript.timings.draft_ms,transcript.timings.retry_ms,transcript.timings.other_ms,')
s=s.replace(r'\"align_ms\":{d:.2}}}}}',r'\"align_ms\":{d:.2},\"vad_ms\":{d:.2},\"diarize_ms\":{d:.2},\"draft_ms\":{d:.2},\"retry_ms\":{d:.2},\"other_ms\":{d:.2}}}}}').replace('                last_timings.align_ms,','                last_timings.align_ms,\n                last_timings.vad_ms,last_timings.diarize_ms,last_timings.draft_ms,last_timings.retry_ms,last_timings.other_ms,',1)
open(p,'w').write(s)
