"""Run distribution guard checks on disposable headers and local archives."""
import io
import json
import hashlib
import runpy
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def check(command, cwd, failure=None):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if failure is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode and failure in result.stderr, result.stderr


def header(slug, library):
    data = bytearray(1024)
    arm = slug.endswith("arm64")
    if slug.startswith("windows"):
        data[:2] = b"MZ"
        struct.pack_into("<I", data, 60, 128)
        struct.pack_into("<IH", data, 128, 0x4550, 0xAA64 if arm else 0x8664)
        struct.pack_into("<HH", data, 150, 0x2000 if library else 2, 0x20B)
    elif slug.startswith("darwin"):
        struct.pack_into("<IIII", data, 0, 0xFEEDFACF, 0x100000C if arm else 0x1000007, 0, 6 if library else 2)
    else:
        data[:6] = b"\x7fELF\x02\x01"
        data[7] = 9 if slug.startswith("freebsd") else 0
        struct.pack_into("<HH", data, 16, 3 if library else 2, 183 if arm else 62)
        struct.pack_into("<Q", data, 24, 0 if library else 4096)
    return data


def archive(path, mode, content, directory=None):
    with tarfile.open(path, "w:gz") as tar:
        if directory is not None:
            parent = tarfile.TarInfo("package")
            parent.type = tarfile.DIRTYPE
            parent.mode = directory
            tar.addfile(parent)
        entry = tarfile.TarInfo("package/package.json")
        entry.mode, entry.size = mode, len(content)
        tar.addfile(entry, io.BytesIO(content))


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for name in ["build.zig", "build.zig.zon", "package.json", "deps.yaml", "README.md",
                 ".github/workflows/ci.yml", ".github/workflows/release.yml",
                 "scripts/check-pin.ts", "bin/asr.ts", "ts/index.ts"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, root / name)
    for slug in re.findall(r'\.slug = "([^"]+)"', (root / "build.zig").read_text()):
        folder = root / "prebuilt" / slug
        folder.mkdir(parents=True)
        windows = slug.startswith("windows")
        ext = ".dylib" if slug.startswith("darwin") else ".so"
        lib = "zig-speech-recognition.dll" if windows else "libzig-speech-recognition" + ext
        (folder / lib).write_bytes(header(slug, True))
        exe = folder / ("asr.exe" if windows else "asr")
        exe.write_bytes(header(slug, False))
        exe.chmod(0o755)
    validate = ["bun", "scripts/check-pin.ts", "--artifacts"]
    check(validate, root)
    assets = root / "dist"
    assets.mkdir()
    verify = [sys.executable, str(Path("scripts/verify-archives.py").resolve())]
    for platform in (root / "prebuilt").iterdir():
        for binary in platform.iterdir():
            if binary.name == "asr.exe":
                with zipfile.ZipFile(assets / f"asr-{platform.name}.zip","w") as bundle:
                    bundle.write(binary, binary.name)
            else:
                prefix = "asr" if binary.name == "asr" else "zig-speech-recognition-lib"
                with tarfile.open(assets / f"{prefix}-{platform.name}.tar.gz","w:gz") as bundle:
                    bundle.add(binary, binary.name)
    check(verify, root)
    shutil.copyfile(assets / "asr-linux-x64.tar.gz", assets / "asr-linux-arm64.tar.gz")
    check(verify, root, "Wrong member or bytes")
    loader = root / "bin/asr.ts"
    original = loader.read_text()
    key = "'darwin-x64': 'darwin-x64',"
    for changed, reason in [(key + key, "duplicate"), ("//" + key, "Unexpected mappings"),
                            (key + "'old-platform': 'old-platform',", "Unexpected mappings")]:
        loader.write_text(original.replace(key, changed))
        check(validate, root, reason)
    loader.write_text(original)
    exe = root / "prebuilt/darwin-arm64/asr"
    if os.name == "posix":
        exe.chmod(0o644)
        check(validate, root, "Missing execute")
        exe.chmod(0o755)
    exe.write_bytes(header("darwin-x64", False))
    check(validate, root, "Wrong platform")
    exe.write_bytes(b"")
    check(validate, root, "Invalid artifact")
    staged, candidate = root / "a.tgz", root / "b.tgz"
    compare = [sys.executable, str(Path("scripts/compare-packages.py").resolve()), staged, candidate]
    archive(staged, 0o644, b"{}")
    archive(candidate, 0o644, b"{}")
    check(compare, root)
    archive(candidate, 0o755, b"{}")
    check(compare, root, "0644 -> 0755 package/package.json")
    archive(candidate, 0o644, b'{"version":"changed"}')
    check(compare, root, "Changed content package/package.json")

    def report(exit_code):
        p = subprocess.run([*compare, "--json"], cwd=root, text=True, capture_output=True)
        assert p.returncode == exit_code, p
        return json.loads(p.stdout)

    assert report(1)["changes"][0]["delta"] == len(b'{"version":"changed"}') - 2
    archive(candidate, 0o755, b"[]")
    content, mode = report(1)["changes"]
    assert content["kind"] == "content" and content["delta"] == 0
    import hashlib
    assert content["old_sha256"] == hashlib.sha256(b"{}").hexdigest()
    assert content["new_sha256"] == hashlib.sha256(b"[]").hexdigest()
    assert (mode["old_mode"], mode["new_mode"]) == (0o644, 0o755)
    candidate.unlink()
    assert report(2)["role"] == "candidate"
    with tarfile.open(candidate, "w:gz"):
        pass
    assert "Missing package manifest" in report(2)["error"]
    p = subprocess.run(compare[:2], cwd=root, capture_output=True, text=True)
    assert p.returncode == 2 and "staged" in p.stderr and "candidate" in p.stderr
    archive(candidate, 0o644, b"{}", 0o755)
    check(compare, root, "Added package")
    check([*compare[:2], candidate, staged], root, "Removed package")
    archive(staged, 0o644, b"{}", 0o700)
    check(compare, root, "0700 -> 0755 package")
    verify = runpy.run_path("scripts/verify-published.py")["verify_zig"]
    sources = ["build.zig.zon","src/lib.zig","build.zig","README.md","LICENSE"]
    sources.extend(str(f) for root_path in ["src","tests/c","tools","bench","include"]
                   for f in Path(root_path).rglob("*") if f.is_file() and str(f) not in sources)
    files = [(name,Path(name).read_bytes(),0o644 | (Path(name).stat().st_mode & 0o111)) for name in sources]
    inventory = {"package/" + name: (mode, hashlib.sha256(data).digest()) for name, data, mode in files}
    extra = ("src/extra.zig", b"extra", 0o644)
    duplicate = ("src/./lib.zig", b"duplicate", 0o644)
    executable = ("src/lib.zig", b"source", 0o755)
    for case in [files, files[:1], files + [extra], [duplicate] + files, files + [duplicate], [files[0], executable, *files[2:]], [files[0], ("src/lib.zig", b"source", 0), *files[2:]], files[:-1]]:
        with tarfile.open(candidate, "w:gz") as tar:
            for name, data, mode in case:
                entry = tarfile.TarInfo("version/" + name)
                entry.size, entry.mode = len(data), mode
                tar.addfile(entry, io.BytesIO(data))
        try:
            verify(candidate, dict(list(inventory.items())[:-1]) if case == files[:-1] else inventory)
        except ValueError:
            assert case != files
        else:
            assert case == files
    from unittest.mock import patch
    guards = runpy.run_path("scripts/verify-published.py")
    import json
    pkg = json.loads(Path("package.json").read_text())
    candidate_files = {"package/" + p.relative_to(root).as_posix(): (p.stat().st_mode, "")
                       for p in (root / "prebuilt").glob("*/*") if p.is_file()}
    wrapper = "package/" + pkg["bin"]["asr"].removeprefix("./")
    for name in ("ts/index.ts","ts/worker.ts","ts/catalog.ts","ts/index.test.ts","bin/asr.ts","scripts/check-pin.ts",
                 "deps.yaml",".github/workflows/ci.yml",".github/workflows/release.yml"):
        candidate_files["package/"+name] = (0o755,hashlib.sha256(Path(name).read_bytes()).digest())
    archive(candidate, 0o644, json.dumps(pkg).encode())
    guards["check_stage"](candidate, candidate_files, pkg)
    for missing in candidate_files:
        partial = candidate_files.copy()
        del partial[missing]
        try:
            guards["check_stage"](candidate, partial, pkg)
            raise AssertionError(missing)
        except ValueError:
            pass
    for name in (wrapper, "package/ts/worker.ts", next(n for n in candidate_files if n.endswith(".so"))):
        try:
            guards["check_stage"](candidate, {**candidate_files, name: (0o755,hashlib.sha256(b"").digest())}, pkg)
            raise AssertionError(name)
        except ValueError:
            pass
    for key in ("name", "version", "bin","type","module","exports","files","license","engines"):
        archive(candidate, 0o644, json.dumps({**pkg, key: "wrong"}).encode())
        try:
            guards["check_stage"](candidate, candidate_files, pkg)
            raise AssertionError(key)
        except ValueError:
            pass
    lookup = guards["version_metadata"]
    clock = [0]
    records = iter([{}, {"dist": {}}, {"dist": {"tarball": "ok"}}])
    def metadata(_):
        import json
        return json.dumps({"name": "pkg", "versions": {"1": {"name":"pkg","version":"1", **next(records)}}})
    with patch.dict(lookup.__globals__, download=metadata), patch("time.sleep", lambda n: clock.__setitem__(0,clock[0]+n)), patch("time.monotonic", lambda:clock[0]):
        with guards["registry_budget"](30):
            assert lookup("stub","pkg","1")["dist"]["tarball"] == "ok"
        records = iter([{}, {}, {}])
        with guards["registry_budget"](8):
            try:
                lookup("stub","pkg","1")
                raise AssertionError("expired budget")
            except TimeoutError:
                assert clock[0] == 28
        for field in ("name","version"):
            records = iter([{field:"wrong","dist":{"tarball":"ok"}}])
            try:
                lookup("stub","pkg","1")
                raise AssertionError(field)
            except ValueError:
                pass
    import json
    for malformed in ({"versions":[]}, {"versions":{"1":"bad"}}, {"versions":{"1":{"dist":[]}}}, {"name":"different"}):
        with patch.dict(lookup.__globals__, download=lambda _: json.dumps(malformed)):
            try:
                lookup("stub", "pkg", "1")
                raise AssertionError(malformed)
            except ValueError:
                pass
    responses = iter([b"{", b'{"versions":{"1":{"name":"pkg","version":"1","dist":{"tarball":"ok"}}}}'])
    with patch.dict(lookup.__globals__, download=lambda _: next(responses), pause=lambda _: None):
        assert lookup("stub", "pkg", "1")["dist"]["tarball"] == "ok"
    guards["check_size"](staged,{"fileCount":1})
    for invalid in [0, True, "1"]:
        try:
            guards["check_size"](staged,{"fileCount":invalid})
            raise AssertionError(invalid)
        except ValueError:
            pass
    guards["check_size"](staged,{})
    guards["check_size"](staged,{"unpackedSize":2})
    try:
        guards["check_size"](staged,{"unpackedSize":0})
        raise AssertionError("wrong size")
    except ValueError:
        pass
print("Distribution guards passed")
