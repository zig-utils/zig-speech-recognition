set -eu
logdir=$PWD/review/streaming
source review/compressed/verify.zsh
verify_step $logdir/build.log zig build -j1
verify_step $logdir/test.log zig build test -j1 --summary all
verify_step $logdir/lib.log zig build lib -j1 -Doptimize=fast
verify_step $logdir/bun.log bun test ts
verify_step $logdir/integration.log bun tests/integration.ts
verify_step $logdir/fuzz.log zig build fuzz -j1 -Dfuzz-iterations=100000 -Dfuzz-seed=1
verify_step $logdir/apple.log zig build test -j1 -Daccelerate=true -Dmetal=true --summary all
verify_step $logdir/safe.log zig build test -j1 -Doptimize=safe --summary all
verify_step $logdir/bench.log zig build bench -j1 -- review/streaming/bench.json
