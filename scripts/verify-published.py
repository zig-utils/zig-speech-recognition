"""Read back the exact public versions after release, without installing them."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import runpy
import re
from pathlib import PurePosixPath
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen

inventory = runpy.run_path(str(Path(__file__).with_name("compare-packages.py")))["inventory"]


deadline = ContextVar("verification_deadline", default=None)


@contextmanager
def registry_budget(seconds=180):
    token = deadline.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        deadline.reset(token)


def remaining():
    limit = deadline.get()
    left = 60 if limit is None else limit - time.monotonic()
    if left <= 0:
        raise TimeoutError("Registry verification deadline exceeded")
    return left


def pause(delay):
    if delay:
        time.sleep(min(delay, remaining()))
    remaining()


def download(url):
    for delay in (0, 5, 15, 30):
        pause(delay)
        try:
            with urlopen(url, timeout=min(60, remaining())) as response:
                chunks = []
                while True:
                    remaining()
                    chunk = response.read1(256 * 1024)
                    if not chunk:
                        remaining()
                        return b"".join(chunks)
                    chunks.append(chunk)
        except OSError:
            remaining()
            if delay == 30:
                raise


def require_roots(roots, entries):
    for root in roots:
        if not any(name == root or name.startswith(root + "/") for name in entries):
            raise ValueError(f"Missing Zig package root {root}")
    for name in ("build.zig", "build.zig.zon", "src/lib.zig", "src/main.zig", "include/zig_speech_recognition.h",
                 "tests/c/smoke.c", "tools/fuzz.zig", "bench/main.zig"):
        if name not in entries:
            raise ValueError(f"Missing Zig package file {name}")


def require_checkout(staged, names):
    for name in names:
        file = Path(name)
        record = staged.get("package/" + file.as_posix())
        if not record or record[1] != hashlib.sha256(file.read_bytes()).digest():
            raise ValueError(f"Staged file missing or different from tested checkout {name}")


def verify_zig(path, staged):
    # Match the Zig package's declared roots, independent of the tar prefix.
    zon = Path("build.zig.zon").read_text()
    paths = re.search(r"\.paths\s*=\s*\.\{([^}]*)\}", zon)
    if not paths:
        raise ValueError("Missing Zig package paths")
    roots = re.findall(r'"([^"]+)"', paths.group(1))
    checkout = [p for name in roots for p in ([Path(name)] if Path(name).is_file() else Path(name).rglob("*")) if p.is_file()]
    require_checkout(staged, checkout)
    required = {}
    for path_name, (mode, digest) in staged.items():
        name = path_name.removeprefix("package/")
        if any(name == root or name.startswith(root + "/") for root in roots):
            if not mode & 0o400:
                raise ValueError(f"Unreadable staged file {name}")
            required[name] = (bool(mode & 0o111), digest)
    require_roots(roots, required)
    actual = {}
    with tarfile.open(path) as archive:
        entries = archive.getmembers()
        [manifest] = [e for e in entries if e.isfile() and PurePosixPath(e.name).name == "build.zig.zon"]
        with archive.extractfile(manifest) as raw:
            if raw.read() != Path("build.zig.zon").read_bytes():
                raise ValueError("Packaged Zig manifest differs from tested checkout")
        prefix = PurePosixPath(manifest.name).parent
        for entry in entries:
            if entry.isdir():
                continue
            member = PurePosixPath(entry.name)
            if member.is_absolute() or ".." in member.parts or not entry.isfile():
                raise ValueError(f"Expected a regular Zig file under one root: {member}")
            name = member.relative_to(prefix).as_posix()
            if name in actual:
                raise ValueError(f"Duplicate Zig entry {name}")
            if not entry.mode & 0o400:
                raise ValueError(f"Unreadable Zig file {name}")
            with archive.extractfile(entry) as stream:
                actual[name] = (bool(entry.mode & 0o111), hashlib.file_digest(stream, "sha256").digest())
    require_roots(roots, actual)
    changed = sorted(k for k in required.keys() | actual.keys() if required.get(k) != actual.get(k))
    if changed:
        raise ValueError(f"Zig package inventory, execute bits or bytes differ for {changed}")


def version_metadata(registry, name, version):
    location = f"{name}@{version} at {registry}"
    failure = "Missing version"
    for delay in (0, 5, 15, 30):
        pause(delay)
        try:
            root = json.loads(download(f"{registry}/{name}"))
        except (ValueError, UnicodeError):
            failure = "Unreadable registry JSON"
            continue
        remaining()
        if not isinstance(root, dict):
            raise ValueError(f"Expected a registry object for {location}")
        if root.get("name", name) != name:
            raise ValueError(f"Registry root name mismatch for {location}")
        versions = root.get("versions", {})
        if not isinstance(versions, dict):
            raise ValueError(f"Expected versions object for {location}")
        if version not in versions:
            continue
        entry = versions[version]
        if not isinstance(entry, dict):
            raise ValueError(f"Expected version object for {location}")
        if entry.get("name", name) != name or entry.get("version", version) != version:
            raise ValueError(f"Registry identity mismatch for {location}")
        dist = entry.get("dist", {})
        if not isinstance(dist, dict):
            raise ValueError(f"Expected dist object for {location}")
        url = dist.get("tarball")
        if isinstance(url, str) and url.strip():
            if entry.get("name") != name or entry.get("version") != version:
                raise ValueError(f"Missing version identity for {location}")
            return entry
        failure = "Missing tarball"
    raise ValueError(f"{failure} for {location}")


def check_stage(archive, staged, pkg):
    with tarfile.open(archive) as tar:
        with tar.extractfile("package/package.json") as raw:
            manifest = json.load(raw)
    if not isinstance(manifest, dict) or any(manifest.get(k) != pkg[k] for k in ("name", "version", "bin")):
        raise ValueError("Staged package identity or CLI mapping differs from checkout")
    for key in ("type", "module", "exports", "license", "files", "engines", "dependencies",
                "optionalDependencies", "peerDependencies", "types", "main", "scripts", "repository"):
        if (key in manifest) != (key in pkg) or manifest.get(key) != pkg.get(key):
            raise ValueError(f"Staged package differs for {key}")
    for filename in pkg["bin"].values():
        name = "package/" + filename.removeprefix("./")
        if name not in staged or not staged[name][0] & 0o100 or staged[name][1] == hashlib.sha256(b"").digest():
            raise ValueError(f"Missing or non-executable CLI entry {name}")
    require_checkout(staged, ["ts/index.ts", "ts/worker.ts", "ts/catalog.ts", "ts/index.test.ts", "bin/asr.ts",
                              "deps.yaml", "scripts/check-pin.ts", ".github/workflows/ci.yml", ".github/workflows/release.yml"])
    if "prebuilt" not in pkg["files"]:
        return
    platforms = re.findall(r'\.slug = "([^"]+)"', Path("build.zig").read_text())
    if not platforms:
        raise ValueError("Empty release matrix")
    for slug in platforms:
        folder = f"package/prebuilt/{slug}/"
        windows = slug.startswith("windows")
        binary = folder + ("asr.exe" if windows else "asr")
        suffix = ".dylib" if slug.startswith("darwin") else ".so"
        library = folder + ("zig-speech-recognition.dll" if windows else "libzig-speech-recognition" + suffix)
        if binary not in staged or library not in staged or (not windows and not staged[binary][0] & 0o100):
            raise ValueError(f"Missing release executable or library for {slug}")
        if any(staged[name][1] == hashlib.sha256(b"").digest() for name in (binary, library)):
            raise ValueError(f"Empty release executable or library for {slug}")


def check_size(path, dist):
    if "fileCount" in dist:
        with tarfile.open(path) as archive:
            count = sum(file.isfile() for file in archive)
        if type(dist["fileCount"]) is not int or dist["fileCount"] != count:
            raise ValueError(f"Registry fileCount differs from {count}")
    if "unpackedSize" in dist:
        size = dist["unpackedSize"]
        with tarfile.open(path) as archive:
            total = sum(file.size for file in archive if file.isfile())
        if type(size) is not int or size != total:
            raise ValueError(f"Registry unpackedSize {size!r} differs from {total} bytes")


def check(archive):
    pkg = json.loads(Path("package.json").read_text())
    name, version = pkg["name"], pkg["version"]
    staged = inventory(archive)
    for filename, (mode, _) in staged.items():
        if not mode & 0o400:
            raise ValueError(f"Unreadable file {filename}")
    for file in ["ts/worker.ts", "ts/index.ts", "ts/catalog.ts"]:
        if "package/" + file not in staged:
            raise ValueError(f"Missing {file}")
    check_stage(archive, staged, pkg)
    pantry = "https://registry.pantry.dev"
    registries = [pantry]
    if os.getenv("CHECK_NPM") == "true":
        registries.append("https://registry.npmjs.org")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "version.tgz"
        for registry in registries:
            with registry_budget():
                if registry == pantry:
                    path.write_bytes(download(f"{pantry}/zig/packages/{name}/{version}/tarball"))
                    verify_zig(path, staged)
                meta = version_metadata(registry, name, version)
                path.write_bytes(download(meta["dist"]["tarball"]))
                remaining()
                check_size(path, meta["dist"])
            actual = inventory(path)
            changed = [key for key in staged.keys() | actual.keys() if staged.get(key) != actual.get(key)]
            if changed:
                raise ValueError(f"{registry} payload differs for {changed}")
            print(f"Verified {name}@{version} from {registry}")


if __name__ == "__main__":
    check(sys.argv[1])
