set -eu
d=review/round4
source review/compressed/verify.zsh
verify_step $d/build.log zig build -p "$d/out" -j1 -Doptimize=fast --summary all
verify_step $d/lib.log zig build lib -p "$d/out" -j1 -Doptimize=fast --summary all
