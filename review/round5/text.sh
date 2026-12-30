#!/bin/sh
# Run at the project root after zig build with the pinned dependencies.
set -eu
D=review/round5
out=zig-out/probes5
mkdir -p "$out"
printf '%s\n' 'pub const version: []const u8 = "0.1.28";' 'pub const use_accelerate: bool = false;' 'pub const use_metal: bool = false;' > "$out/options.zig"
printf '%s\n' 'pub const version: []const u8 = "0.1.1";' > "$out/audio.zig"
# Use matching generated modules when the build already made them.
matching_options() {
    for file in .zig-cache/o/*/options.zig
    do
        if [ -f "$file" ] && cmp -s "$file" "$1"; then printf '%s\n' "$file"; return; fi
    done
    printf '%s\n' "$1"
}
speech_opts=$(matching_options "$out/options.zig")
audio_opts=$(matching_options "$out/audio.zig")
for entry in "$D/text.zig" review/round4/ingress.zig
do
    name=$(basename "$entry" .zig)
    echo "$entry"
    "$(command -v zig)" build-exe -fno-strip -Odebug --dep speech -Mroot="$entry" -fno-strip -Odebug --dep audio --dep mime --dep regex --dep build_options -Mspeech=src/lib.zig -Odebug -Mmime=zig-pkg/zig_mime-0.1.3-Hf4nP2JlAgAonavx7xfpmRAi96aK-HAu6Gx6Ira2exCP/src/root.zig -fno-strip -Odebug --dep build_options=build_options0 -Maudio=zig-pkg/zig_audio-0.1.1-0YRSCKRdHABryygsrcKnNt4ldRZ0dxYvsLTn0U_RRSrO/src/audio.zig -Odebug -Mregex=zig-pkg/zig_regex-0.5.4-omky0WwMLAB1d7YI_CCMShnD-Qq4NhwXA6so9RQylrKf/src/root.zig -Mbuild_options="$speech_opts" -Mbuild_options0="$audio_opts" -lc --cache-dir .zig-cache --global-cache-dir "$HOME/.cache/zig" --build-root . --name "$name" --zig-lib-dir "$(cd "$(dirname "$(command -v zig)")/../lib" && pwd)/" -femit-bin="$out/$name" -j1
done
"$out/text" 2>"$D/text.txt"
python3 "$D/viewer.py" >"$D/viewer.txt"
python3 "$D/mix.py" >"$D/mix.txt"
cc -Iinclude "$D/reader.c" -Lzig-out/lib -lzig-speech-recognition -Wl,-rpath,"$PWD/zig-out/lib" -o "$out/reader"
"$out/reader" >"$D/reader.txt"
