set -eu
source review/compressed/verify.zsh
logs=$PWD/review/late
(cd ../zig-audio && verify_step $logs/audio-safe.log zig build test -j1 -Doptimize=safe --summary all)
verify_step $logs/safe.log zig build test -j1 -Doptimize=safe --summary all
verify_step $logs/apple.log zig build test -j1 -Daccelerate=true -Dmetal=true --summary all
