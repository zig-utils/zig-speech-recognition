set -eu
zig build -j1
zig build lib -j1 -Doptimize=fast
bun test ts
bun tests/integration.ts
zig build fuzz -j1 -Dfuzz-iterations=100000 -Dfuzz-seed=1
zig build bench -j1 -- review/finalbench.json
