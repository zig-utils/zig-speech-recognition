set -eu
cd "$(git rev-parse --show-toplevel)"
d=review/round4/audit
models=${ZSR_CACHE_DIR:-$HOME/.cache/zig-speech-recognition/models}
audio=$(awk '/.hash = "zig_audio-/{print $3}' build.zig.zon|tr -d '",')
mime=(zig-pkg/zig_mime-*/src/root.zig)
regex=(zig-pkg/zig_regex-*/src/root.zig)
echo 'pub const use_accelerate = false; pub const use_metal = false; pub const version = "0.1.28";' >$d/options.zig
zig build-exe -j1 -fstrip -O${OPT:-fast} --dep speech -Mmain=$d/$1.zig --dep audio --dep mime --dep regex --dep build_options -Mspeech=src/lib.zig -Maudio=zig-pkg/$audio/src/audio.zig -Mmime=$mime[1] -Mregex=$regex[1] -Mbuild_options=$d/options.zig -lc -femit-bin=$d/$1
if [[ $1 == ingress ]]; then exit 0; fi
$d/$1 $models/ggml-tiny.en-q8_0.bin ${PCM:-review/ms/ref.pcm}
