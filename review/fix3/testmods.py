from pathlib import Path
p=Path('build.zig')
s=p.read_text()
for file,mod in [('capi','capiModule(b, target, optimize, lib_mod, strip)'),('main','exe_mod')]:
 i=s.index('        .root_module = b.createModule(.{\n            .root_source_file = b.path("src/'+file+'.zig"),',s.index('    const test_step'))
 j=s.index('        .filters = test_filters,',i)
 s=s[:i]+'        .root_module = '+mod+',\n'+s[j:]
s=s.replace('            .root_source_file = b.path("src/server.zig"),','''            .root_source_file = b.path("src/server.zig"),
            .strip = strip,
            .unwind_tables = unwind_tables,
            .error_tracing = error_tracing,
            .omit_frame_pointer = omit_frame_pointer,''')
p.write_text(s)
