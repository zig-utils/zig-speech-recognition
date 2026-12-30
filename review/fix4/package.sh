set -eu
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
platform=$(bun -e 'console.log(process.platform+"-"+process.arch)')
mkdir -p "$root/package/prebuilt/$platform" "$root/consumer" "$root/staged"
cp -R package.json bin include ts src README.md LICENSE build.zig build.zig.zon "$root/package"
cp zig-out/bin/asr zig-out/lib/libzig-speech-recognition.dylib "$root/package/prebuilt/$platform"
cd "$root/package"
bun pm pack --destination ../staged
cd ../consumer
echo '{"private":true}' > package.json
bun add ../staged/*.tgz
bun node_modules/zig-speech-recognition/bin/asr.ts version
bun -e 'import { SpeechModel } from "zig-speech-recognition"; using m = SpeechModel.synthetic(); if (m.info().n_mels !== 80) throw new Error("Synthetic FFI smoke failed");console.log("packaged FFI ok")'
