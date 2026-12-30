"""Compare every standalone asset to the files going into the staged package."""
from pathlib import Path
import stat
import tarfile
import zipfile


def verify(asset, source, executable):
    if asset.suffix == ".zip":
        with zipfile.ZipFile(asset) as archive:
            [entry] = archive.infolist()
            mode = entry.external_attr >> 16
            name, payload = entry.filename, archive.read(entry)
            if stat.S_IFMT(mode) and not stat.S_ISREG(mode):
                raise ValueError(f"Expected regular file in {asset}")
    else:
        with tarfile.open(asset, "r:gz") as archive:
            [entry] = archive.getmembers()
            if not entry.isfile():
                raise ValueError(f"Expected regular file in {asset}")
            name, mode = entry.name, entry.mode
            payload = archive.extractfile(entry).read()
    if name != source.name or not payload or source.read_bytes() != payload:
        raise ValueError(f"Wrong member or bytes in {asset}")
    if not mode & 0o400 or (executable and not mode & 0o100):
        raise ValueError(f"Wrong permissions in {asset}")


def check(root):
    expected = set()
    for target in (root / "prebuilt").iterdir():
        if not target.is_dir():
            continue
        windows = target.name.startswith("windows-")
        cli = target / ("asr.exe" if windows else "asr")
        [lib] = [p for p in target.iterdir() if p != cli]
        for prefix, source in [("asr-", cli), ("zig-speech-recognition-lib-", lib)]:
            ext = ".zip" if windows and source == cli else ".tar.gz"
            asset = root / "dist" / (prefix + target.name + ext)
            expected.add(asset)
            verify(asset, source, source == cli and not windows)
    if not expected or expected != set((root / "dist").iterdir()):
        raise ValueError("Unexpected standalone archive inventory")
    print(f"Verified {len(expected)} standalone archives")


if __name__ == "__main__":
    check(Path("."))
