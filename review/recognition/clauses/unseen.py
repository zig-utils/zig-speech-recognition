"""Short test-clean recordings outside the preceding 1,145-recording comparison."""

from collections import defaultdict
import hashlib
import io
from pathlib import Path
import sys
import tarfile

from clauses import compare, totals
from boundaries import HASHES, aligned, capture, model, parity, table, write
from short import samples
import real

PREVIOUS = Path(__file__).resolve().parents[1] / "omissions" / "q8.csv"


def prepare(out):
    previous = {row["id"] for row in table(PREVIOUS)}
    labels, audio = {}, {}
    groups = defaultdict(list)
    # Cap input at the published size plus one byte. Verify before decoding.
    source = sys.stdin.buffer.read(346663985)
    if hashlib.md5(source).hexdigest() != "32fa31d27d2e1cad72775fee3f4849a9":
        raise ValueError("Unexpected OpenSLR test-clean archive")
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
                if key in previous:
                    continue
                data = tar.extractfile(entry).read()
                if 28800 <= samples(data) <= 80000:
                    audio[key] = data
                    groups[key.split("-")[0]].append(key)
    if (
        len(labels) != 2620
        or len(previous) != 1145
        or not audio.keys() <= labels.keys()
        or not audio
    ):
        raise ValueError("Missing speech")
    # Interleave readers, choosing only by ID and duration.
    for items in groups.values():
        items.sort(key=lambda k: hashlib.sha256(k.encode()).digest())
    keys = [
        groups[s][i]
        for i in range(max(map(len, groups.values())))
        for s in sorted(groups, key=int)
        if i < len(groups[s])
    ][:120]
    print(len(keys), "clips from", len(groups), "readers", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    real.root = out
    with (out / "unseen.tsv").open("w") as f:
        for key in keys:
            real.write_clip(f, key, labels[key], audio[key])


def main(cp, before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    clips = []
    for line in (out / "unseen.tsv").read_text().splitlines():
        key, ref = line.split("\t")
        path = out / f"{key}.wav"
        clips.append((key, ref, path, hashlib.sha256(path.read_bytes()).hexdigest()))
    prior = capture(before, clips, out / f"old-{cp}")
    current = capture(after, clips, out / f"new-{cp}")
    rows = list(compare("unseen", clips, prior, current))
    print(cp, totals(rows), flush=True)
    checked = []
    for row, c, r in zip(rows, clips, current, strict=True):
        if row["reviewed"]:
            aligned(after, c, r)
            checked.append(c[2])
    if checked:
        parity(checked)
    write(rows, out / f"unseen-{cp}.csv")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    else:
        main(sys.argv[1], *map(Path, sys.argv[2:]))
