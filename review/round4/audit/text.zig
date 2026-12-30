const std = @import("std");
const s = @import("speech");
const a = std.heap.page_allocator;
pub fn main() !void {
    const R = s.decode.redact;
    var r = try R.Redactor.init(a, &R.RedactCategory.all_default);
    defer r.deinit();
    for ([_][]const u8{"212-555-0123","(212) 555-0123","212 555 0 1 2 3","212 555 0123 ext 456","+44 20 7946 0123","alice @ example . org","Alice at example.com","first.last@example.co.uk","résumé@example.org","o'neil@example.org","123 45 6789","123456789","192.0.2.1","192. 0. 2. 1","2001:db8::1","999.999.999.999","1995-04-12","12/31/1995","HTTPS://example.org/profile","https://example.org/profile","4111 1111 1111 1111","1 2 3 4 5 6 7 8 9 0 1 2 3"}) |t| {
        const out=try r.redact(a,t);
        defer a.free(out);
        std.debug.print("{s} -> {s}\n",.{t,out});
    }
    var words=[_]s.decode.align_mod.WordTiming{.{.text=@constCast("你"),.start_ms=400,.end_ms=555,.probability=0.9,.approximate=true},.{.text=@constCast("好"),.start_ms=1400,.end_ms=1600,.probability=0.5}};
    var segs=[_]s.Segment{.{.id=0,.text=@constCast("你好"),.speaker=34,.start_ms=0,.end_ms=1650,.words=&words},.{.id=1,.text=@constCast("a\nb"),.start_ms=1650,.end_ms=1653}};
    const tr=s.Transcript{.text=@constCast("你好 a\nb"),.language=@constCast("zh"),.language_prob=1,.duration_ms=1653,.processing_ms=100,.rtf=0.06,.segments=&segs};
    for ([_]s.OutputFormat{.ass,.srt,.vtt,.jsonl,.tsv,.lrc,.html}) |fmt|{
        const txt=try s.formats.renderWithOptions(a,tr,fmt,.{.max_line_width=4});
        defer a.free(txt);
        std.debug.print("** {s} **\n{s}\n",.{@tagName(fmt),txt});
    }
}
