p='src/model/WhisperModel.zig'
s=open(p).read().replace('        if (h.n_audio_layer == 4 and h.n_text_layer == 4) return','''        const width:u32=switch(h.n_audio_layer){4=>384,6=>512,12=>768,24=>1024,32=>1280,else=>return "custom"};
        if(h.n_audio_state!=width or h.n_text_state!=width or h.n_audio_head!=width/64 or h.n_text_head!=width/64 or h.n_audio_ctx!=1500 or h.n_text_ctx!=448)return "custom";
        if(h.n_audio_layer==32){
            if(h.n_mels==128){
                if(h.n_vocab!=51866)return "custom";
            }else if(h.n_mels!=80 or h.n_vocab!=51865 or h.n_text_layer==4)return "custom";
        }else{
            if(h.n_mels!=80 or (h.n_vocab!=51864 and h.n_vocab!=51865))return "custom";
            if(h.n_text_layer!=h.n_audio_layer and h.n_vocab!=51864)return "custom";
        }
        if (h.n_audio_layer == 4 and h.n_text_layer == 4) return''')
open(p,'w').write(s)
p='src/model/hub.zig'
s=open(p).read().replace('return loadFromFile(allocator, io, cached_path);','return loadPreset(allocator,io,cached_path,preset);').replace('return loadFromFile(allocator, io, dl.path);','return loadPreset(allocator,io,dl.path,preset);')
i=s.index('    if (preset) |p| {\n        const base')
j=s.index('pub fn downloadModel(',i)
s=s[:i]+'''    if(preset)|p|try checkPreset(&model,p);
}

fn loadPreset(a:std.mem.Allocator,io:std.Io,path:[]const u8,preset:ModelPreset) !WhisperModel{
    var model=try loadFromFile(a,io,path);
    errdefer model.deinit(a);
    try checkPreset(&model,preset);
    return model;
}

fn checkPreset(model:*const WhisperModel,p:ModelPreset) !void {
    const base=model.modelPresetName();
    if(!std.mem.startsWith(u8,p.alias,base))return error.UnexpectedModelPreset;
    const suffix=p.alias[base.len..];
    const q=if(suffix.len==0)quant.QuantType.f16 else if(suffix[0]=='-')std.meta.stringToEnum(quant.QuantType,suffix[1..]) orelse return error.UnexpectedModelPreset else return error.UnexpectedModelPreset;
    if(model.d_te.qtype!=q or model.e_conv1_w.qtype!=.f16 or model.e_conv2_w.qtype!=.f16)return error.UnexpectedModelPreset;
    inline for(.{model.e_layers,model.d_layers}) |layers|{
        for(layers)|*layer|{
            inline for(@typeInfo(@TypeOf(layer.*)).@"struct".field_names)|name|{
                const weight=@field(layer,name);
                if(@TypeOf(weight)==wm_mod.WeightMatrix and weight.qtype!=q)return error.UnexpectedModelPreset;
            }
        }
    }
}

test "preset validation rejects a swapped quantization, one mixed block or wrong dimensions" {
    var enc=[_]wm_mod.EncoderLayer{.{}} ** 4;
    var dec=[_]wm_mod.DecoderLayer{.{}} ** 4;
    var m:WhisperModel=undefined;
    m.hparams=.{.n_vocab=51864};
    m.e_layers=&enc;
    m.d_layers=&dec;
    m.e_conv1_w=.{.qtype=.f16};
    m.e_conv2_w=.{.qtype=.f16};
    m.d_te=.{.qtype=.q8_0};
    inline for(.{m.e_layers,m.d_layers})|layers|{
        for(layers)|*layer|{
            inline for(@typeInfo(@TypeOf(layer.*)).@"struct".field_names)|name|{
                if(@TypeOf(@field(layer,name))==wm_mod.WeightMatrix)@field(layer,name).qtype=.q8_0;
            }
        }
    }
    const preset=findPreset("tiny.en-q8_0").?;
    try checkPreset(&m,preset);
    try std.testing.expectError(error.UnexpectedModelPreset,checkPreset(&m,findPreset("tiny.en-q5_1").?));
    dec[3].mlp_2_w.qtype=.f16;
    try std.testing.expectError(error.UnexpectedModelPreset,checkPreset(&m,preset));
    dec[3].mlp_2_w.qtype=.q8_0;
    m.hparams.n_text_state=512;
    try std.testing.expectError(error.UnexpectedModelPreset,checkPreset(&m,preset));
}

'''.replace('var enc=[_]wm_mod.EncoderLayer{.{}} ** 4;','var enc:[4]wm_mod.EncoderLayer=@splat(.{});').replace('var dec=[_]wm_mod.DecoderLayer{.{}} ** 4;','var dec:[4]wm_mod.DecoderLayer=@splat(.{});')+s[j:]
open(p,'w').write(s)
