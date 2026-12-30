set -eu
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/node_modules/@types" "$root/scripts"
cp -R ts "$root/"
cp scripts/{check-pin,corpus,contention}.ts "$root/scripts/"
cache="$HOME/.bun/install/cache"
cd "$root"
ln -s "$cache/bun-types@1.5.0@@@1" node_modules/bun-types
ln -s "$cache/@types/node@26.6.12@@@1" node_modules/@types/node
ln -s "$cache/undici-types@8.14.0@@@1" node_modules/undici-types
bun "$cache/typescript@5.9.3@@@1/bin/tsc" --strict --types bun-types,node --module esnext --target esnext --moduleResolution bundler --skipLibCheck --noEmit --allowImportingTsExtensions ts/index.ts ts/worker.ts scripts/*.ts
