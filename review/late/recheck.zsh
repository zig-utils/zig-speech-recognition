set -eu
source review/compressed/verify.zsh
logs=$PWD/review/late
function clear_test_outputs() {
 find .zig-cache/o -type f \( -name 'test' -o -name 'test_zcu.o' -o -name 'c-smoke' -o -name 'libzig-*.a' -o -name 'zig-*_zcu.o' \) -delete
 df -h .
}
verify_step $logs/apple-fixed.log zig build test -j1 -Daccelerate=true -Dmetal=true --summary all
clear_test_outputs
(cd ../zig-audio && verify_step $logs/audio-safe-fixed.log zig build test -j1 -Doptimize=safe --summary all && clear_test_outputs)
verify_step $logs/safe-fixed.log zig build test -j1 -Doptimize=safe --summary all
