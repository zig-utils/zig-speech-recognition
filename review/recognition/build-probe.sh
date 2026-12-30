#!/bin/sh
# Run after fetching the pinned dependencies with zig build.
set -eu
out=${RESULTS_DIR:-zig-out/quality2/check}
mkdir -p "$out"
speech_opts="$out/options.zig"
audio_opts="$out/audio.zig"
printf '%s\n' 'pub const version: []const u8 = "0.1.28";' 'pub const use_accelerate: bool = false;' 'pub const use_metal: bool = false;' > "$speech_opts"
printf '%s\n' 'pub const version: []const u8 = "0.1.1";' > "$audio_opts"
case "${1-}" in
    matches) entry=review/recognition/voices/matches.zig; mode=-Ofast ;;
    scheduler) entry=review/recognition/answers/scheduler.zig; mode=-Osmall ;;
    *) echo "Expected matches or scheduler" >&2; exit 1 ;;
esac
name=$1
zig build-exe -fstrip "$mode" --dep speech -Mroot="$entry" \
    -fstrip "$mode" --dep audio --dep mime --dep regex --dep build_options -Mspeech="${SOURCE_DIR:-src}/lib.zig" \
    "$mode" -Mmime=zig-pkg/zig_mime-0.1.3-Hf4nP2JlAgAonavx7xfpmRAi96aK-HAu6Gx6Ira2exCP/src/root.zig \
    -fstrip "$mode" --dep build_options=build_options0 -Maudio=zig-pkg/zig_audio-0.1.1-0YRSCKRdHABryygsrcKnNt4ldRZ0dxYvsLTn0U_RRSrO/src/audio.zig \
    "$mode" -Mregex=zig-pkg/zig_regex-0.5.4-omky0WwMLAB1d7YI_CCMShnD-Qq4NhwXA6so9RQylrKf/src/root.zig \
    -Mbuild_options="$speech_opts" -Mbuild_options0="$audio_opts" \
    -lc --name "$name" -femit-bin="$out/$name" -j1
