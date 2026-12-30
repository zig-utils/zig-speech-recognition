set -eu
audio=(zig-pkg/zig_audio-*/src/audio.zig)
mime=(zig-pkg/zig_mime-*/src/root.zig)
regex=(zig-pkg/zig_regex-*/src/root.zig)
echo 'pub const use_accelerate = true; pub const use_metal = false; pub const version = "0.1.28";' >review/amx-options.zig
zig build-exe --dep speech -Mmain=review/accel.zig -j1 -Ofast -fno-strip -framework Accelerate --dep audio --dep mime --dep regex --dep build_options -Mspeech=src/lib.zig -Maudio=$audio -Mmime=$mime -Mregex=$regex -Mbuild_options=review/amx-options.zig -lc -femit-bin=review/accel && /usr/bin/time -l review/accel
