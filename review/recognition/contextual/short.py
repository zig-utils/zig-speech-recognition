"""Select previously unused short recordings without consulting the references."""

from collections import defaultdict
import hashlib
import io
from pathlib import Path
import sys
import tarfile
import wave

from context import HASHES, capture, compare, model, report, verify, write
from compare_search import table
import real
from verify import parity


def samples(flac):
    # STREAMINFO stores sample rate, channel count, sample width and
    # total samples together in eight bytes, 10 bytes into the block.
    if len(flac) < 42 or flac[:4] != b"fLaC" or flac[4] & 127 or flac[5:8] != b"\x00\x00\x22":
        raise ValueError("Missing FLAC stream info")
    packed = int.from_bytes(flac[18:26], "big")
    if packed >> 44 != 16000 or (packed >> 41) & 7:
        raise ValueError("Expected 16 kHz mono")
    return packed & ((1 << 36) - 1)


def prepare(folder, source):
    if hashlib.md5(source).hexdigest() != "32fa31d27d2e1cad72775fee3f4849a9":
        raise ValueError("Unexpected OpenSLR 12 test-clean archive")
    labels = {}
    groups = defaultdict(list)
    audio = {}
    with tarfile.open(fileobj=io.BytesIO(source), mode="r|gz") as tar:
        for entry in tar:
            if not entry.isfile():
                continue
            if entry.name.endswith(".trans.txt"):
                for line in tar.extractfile(entry):
                    key, text = line.decode().strip().split(" ", 1)
                    labels[key] = text
            elif entry.name.endswith(".flac"):
                key = Path(entry.name).stem
                groups[key.split("-")[0]].append(key)
                data = tar.extractfile(entry).read()
                if 28800 <= samples(data) <= 80000:
                    audio[key] = data
    if len(labels) != 2620 or len(groups) != 40:
        raise ValueError("Missing speakers or recordings")
    folder.mkdir(exist_ok=True, parents=True)
    real.root = folder
    prior = {r["id"] for r in table(Path(__file__).resolve().parents[1] / "selection/q8.csv")}
    with (folder / "short.tsv").open("w") as out:
        for speaker in sorted(groups, key=int):
            ordered = sorted(groups[speaker], key=lambda k: hashlib.sha256(k.encode()).digest())
            if set(ordered[:20]) != {k for k in prior if k.split("-")[0] == speaker}:
                raise ValueError("Unexpected earlier sample")
            for key in [k for k in ordered[20:] if k in audio][:8]:
                real.write_clip(out, key, labels[key], audio[key])


def run(folder, cp, before, after):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong checkpoint")
    clips = []
    for line in (folder / "short.tsv").read_text().splitlines():
        key, label = line.split("\t")
        path = folder / f"{key}.wav"
        with wave.open(str(path), "rb") as wav:
            if not 28800 <= wav.getnframes() <= 80000 or wav.getframerate() != 16000:
                raise ValueError(key)
        clips.append((key, label, path, hashlib.sha256(path.read_bytes()).hexdigest()))
    old = capture(before, clips, folder / f"prior-{cp}")
    new = capture(after, clips, folder / f"new-{cp}")
    rows = list(compare("short", clips, old, new))
    for clip, row, b in zip(clips, rows, new, strict=True):
        if row["context_checks"]:
            verify(after, clip, b)
    revisions = [c[2] for c, r in zip(clips, rows, strict=True) if r["context_revisions"]]
    if revisions:
        parity(revisions)
    print(cp, report(rows), flush=True)
    write(rows, folder / f"short-{cp}.csv")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if sys.argv[2:] == ["prepare"]:
        prepare(directory, sys.stdin.buffer.read(346663985))
    else:
        run(directory, sys.argv[2], *map(Path, sys.argv[3:]))
