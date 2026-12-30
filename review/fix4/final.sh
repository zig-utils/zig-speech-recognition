set -eu
D=review/fix4
zig build -j1 -Doptimize=fast >$D/c14 2>&1
zig build lib -j1 >$D/lib5 2>&1
bun test ts >$D/ts6 2>&1
bun tests/integration.ts >$D/integration4 2>&1
sh $D/package.sh >$D/package2.log 2>&1
zig build bench -j1 -- zig-out/bench.json >$D/bench2 2>&1
echo 'final checks passed'
