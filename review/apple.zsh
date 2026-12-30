set -eu
audio=(zig-pkg/zig_audio-*/src/audio.zig)
mime=(zig-pkg/zig_mime-*/src/root.zig)
regex=(zig-pkg/zig_regex-*/src/root.zig)
echo 'pub const use_accelerate = true; pub const use_metal = true; pub const version = "0.1.28";' >review/options-apple.zig
zig test -j1 -fstrip --dep audio --dep mime --dep regex --dep build_options -Mroot=src/lib.zig -Maudio=$audio -Mmime=$mime -Mregex=$regex -Mbuild_options=review/options-apple.zig -lc -framework Foundation -framework Metal -framework Accelerate -lobjc "$@"
