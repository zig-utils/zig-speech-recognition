set -eu
audio=$1
mime=(zig-pkg/zig_mime-*/src/root.zig)
regex=(zig-pkg/zig_regex-*/src/root.zig)
echo 'pub const use_accelerate = false; pub const use_metal = false; pub const version = "0.1.28";' >review/options.zig
zig build-exe --dep speech -Mmain=review/compressed/asr.zig -j1 -fno-strip -Ofast --dep audio --dep mime --dep regex --dep build_options -Mspeech=src/lib.zig -Maudio=$audio -Mmime=$mime -Mregex=$regex -Mbuild_options=review/options.zig -lc -femit-bin=review/compressed/$2
