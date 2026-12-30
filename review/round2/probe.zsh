#!/bin/zsh
# Run from the repository root with Zig 0.17.1 and the existing Pantry dependencies.
set -eu
root=review/round2
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
zigbin=${ZIG:-zig}
models=${ZSR_CACHE_DIR:-$HOME/.cache/zig-speech-recognition/models}
audio=(zig-pkg/zig_audio-*/src/audio.zig)
mime=(zig-pkg/zig_mime-*/src/root.zig)
regex=(zig-pkg/zig_regex-*/src/root.zig)
apple=false
extra=()
if [[ $1 == metal ]]; then
    apple=true
    extra=(-framework Foundation -framework Metal -framework Accelerate -lobjc)
fi
echo "pub const use_accelerate = $apple; pub const use_metal = $apple; pub const version = \"0.1.28\";" > "$temp/options.zig"
deps=(--dep audio --dep mime --dep regex --dep build_options -Mspeech=src/lib.zig -Maudio=$audio -Mmime=$mime -Mregex=$regex -Mbuild_options=$temp/options.zig -lc)
case $1 in
    checks|workers|private_tail|metal)
        "$zigbin" test -j1 -fstrip --dep speech -Mroot=$root/$1.zig $deps $extra ;;
    speech|silence)
        "$zigbin" build-exe -j1 -Odebug -fstrip --dep speech -Mroot=$root/$1.zig $deps -femit-bin=$temp/probe
        q8=$models/ggml-tiny.en-q8_0.bin
        if [[ $1 == silence ]]; then
            "$temp/probe" "$q8"
            exit
        fi
        say -v Samantha -o "$temp/ref.wav" --data-format=LEI16@16000 'The quick brown fox jumps over the lazy dog. Please call me back on Friday morning.'
        python3 - "$temp" <<'PY'
import array, pathlib, sys, wave
p = pathlib.Path(sys.argv[1])
with wave.open(str(p/'ref.wav'),'rb') as f:
    assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1,16000,2)
    raw = f.readframes(f.getnframes())
(p/'ref.pcm').write_bytes(raw)
(p/'quiet.pcm').write_bytes(array.array('h',(int(v/32) for v in array.array('h',raw))).tobytes())
(p/'silence.pcm').write_bytes(bytes(96000))
PY
        "$temp/probe" "$q8" "$temp/ref.pcm" v1w w1 n1 b1 s1 f1
        "$temp/probe" "$models/ggml-tiny.en-q5_1.bin" "$temp/ref.pcm" v1w w1 n1
        "$temp/probe" "$q8" "$temp/quiet.pcm" vt1 t1
        "$temp/probe" "$q8" "$temp/silence.pcm" 1 n1 t1 tn1
        "$temp/probe" "$q8" "$temp/ref.pcm" g ;;
    *) echo "Select checks, workers, private_tail, metal, silence or speech"; exit 2 ;;
esac
