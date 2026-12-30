p='src/audio/mel.zig'
s=open(p).read()
i=s.index('pub fn computePrepared')
j=s.index('    const n_mels',i)
s=s[:i]+'''/// One append-only PCM stream and filter bank. Entries contain unclamped
/// log energies followed by the frame peak. Both boundary regions are dynamic.
pub const FrameCache=struct {
    rows:std.ArrayList(f32)=.empty,
    stride:usize=0,

    pub fn deinit(self:*FrameCache,a:std.mem.Allocator)void { self.rows.deinit(a); }
    pub fn advance(self:*FrameCache,samples:usize) void {
        const drop=samples/HOP_LENGTH*self.stride;
        if(samples%HOP_LENGTH!=0 or drop>=self.rows.items.len){
            self.rows.clearRetainingCapacity();
            return;
        }
        std.mem.copyForwards(f32,self.rows.items[0..self.rows.items.len-drop],self.rows.items[drop..]);
        self.rows.items.len-=drop;
    }
};

'''+s[i:j]+'''    return computeCached(allocator,samples,filters,filter_ranges,min_frames,n_threads,null);
}

'''+s[i:j].replace('computePrepared','computeCached').replace('n_threads: usize)','n_threads: usize, cache:?*FrameCache)')+s[j:]
s=s.replace('    const MelCtx = struct {','''    const stride=n_mels+1;
    const stable=@min(n_frames,if(samples.len<N_FFT/2)0 else (samples.len-N_FFT/2)/HOP_LENGTH+1);
    var reused:usize=0;
    if(cache)|c|{
        if(c.stride!=stride)c.rows.clearRetainingCapacity();
        c.stride=stride;
        reused=@min(stable,c.rows.items.len/stride);
        try c.rows.ensureTotalCapacity(allocator,stable*stride);
    }
    const MelCtx = struct {
        reused:usize,
        raw:[]const f32,''').replace('    var ctx = MelCtx{','''    var ctx = MelCtx{
        .reused=reused,
        .raw=if(cache)|c|c.rows.items else &.{},''').replace('            const pad: isize = N_FFT / 2;', '''            if(t>=2 and t<c.reused){
                const row=c.raw[t*(c.n_mels+1)..];
                for(0..c.n_mels)|m|c.mel_data[m*c.n_frames+t]=row[m];
                c.frame_maxes[t]=row[c.n_mels];
                return;
            }
            const pad: isize = N_FFT / 2;''').replace('    var global_max:', '''    if(cache)|c|{
        c.rows.items.len=stable*stride;
        for(reused..stable)|t|{
            const row=c.rows.items[t*stride..];
            for(0..n_mels)|m|row[m]=mel_data[m*n_frames+t];
            row[n_mels]=frame_maxes[t];
        }
    }
    var global_max:''')
s+='''
test "cached spectra remain exact across a loud burst and a rotated left edge" {
    const a=std.testing.allocator;
    const filters=try computeSlaneyMelFilters(a,80);
    defer a.free(filters);
    var ranges:[80]FilterRange=undefined;
    prepareRanges(filters,&ranges);
    var cache:FrameCache=.{};
    defer cache.deinit(a);
    var samples:[8000]f32=undefined;
    for(&samples,0..)|*x,i| x.*=@sin(@as(f32,@floatFromInt(i))*0.073)*(if(i<4639)@as(f32,0.00001) else 1);
    for([_]usize{4000,4639,7200,8000},[_]usize{0,0,0,960})|end,start|{
        cache.advance(start);
        const cached=try computeCached(a,samples[start..end],filters,&ranges,150,2,&cache);
        defer cached.deinit(a);
        const exact=try computePrepared(a,samples[start..end],filters,&ranges,150,1);
        defer exact.deinit(a);
        try std.testing.expectEqualSlices(f32,exact.data,cached.data);
    }
}
'''
open(p,'w').write(s)
p='src/decode/stream.zig'
s=open(p).read().replace('    enc_ws: engine','    spectra:mel_mod.FrameCache=.{},\n    enc_ws: engine').replace('        self.enc_ws.deinit','        self.spectra.deinit(self.allocator);\n        self.enc_ws.deinit').replace('        self.pcm_buf.clearRetainingCapacity();','        self.spectra.rows.clearRetainingCapacity();\n        self.pcm_buf.clearRetainingCapacity();').replace('        std.mem.copyForwards(f32, self.pcm_buf','        self.spectra.advance(self.pcm_buf.items.len-n);\n        std.mem.copyForwards(f32, self.pcm_buf').replace('const mel = try self.model.logMel','const mel = if(self.model.mel_ranges.len!=0)try mel_mod.computeCached(self.allocator,self.pcm_buf.items,self.model.mel_filters,self.model.mel_ranges,active_enc_frames*2,self.opts.decode.n_threads,&self.spectra) else try self.model.logMel')
open(p,'w').write(s)
