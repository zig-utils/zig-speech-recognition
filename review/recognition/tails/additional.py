"""Select additional LibriSpeech test-clean utterances independently of the decoder outputs."""

from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, "review/recognition/omissions")
from boundaries import table
from short import samples
import real

PREVIOUS = Path(__file__).resolve().parents[1] / "clauses"


def prepare(source, dest, *, offset=0):
    exclude = {r["id"] for name in ("q8.csv", "unseen-q8.csv") for r in table(PREVIOUS / name)}
    if len(exclude) != 1265:
        raise ValueError("Missing earlier identifiers")
    audio = {}
    readers = defaultdict(list)
    labels = {}
    with source.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != "32fa31d27d2e1cad72775fee3f4849a9":
            raise ValueError("Wrong test-clean archive")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r|gz") as tar:
            for entry in tar:
                if not entry.isfile():
                    continue
                if entry.name.endswith(".trans.txt"):
                    for line in tar.extractfile(entry):
                        key, label = line.decode().strip().split(" ", 1)
                        labels[key] = label
                elif entry.name.endswith(".flac"):
                    key = Path(entry.name).stem
                    if key in exclude:
                        continue
                    data = tar.extractfile(entry).read()
                    if 16000 <= samples(data) <= 128000:
                        audio[key] = data
                        readers[key.split("-")[0]].append(key)
    if len(labels) != 2620 or not audio.keys() <= labels.keys():
        raise ValueError("Incomplete archive")
    for group in readers.values():
        group.sort(key=lambda key: hashlib.sha256(key.encode()).digest())
    keys = [
        readers[r][i]
        for i in range(max(map(len, readers.values())))
        for r in sorted(readers, key=int)
        if i < len(readers[r])
    ][offset : offset + 120]
    if len(keys) != 120:
        raise ValueError("Too few eligible clips")
    dest.mkdir(parents=True, exist_ok=True)
    real.root = dest
    with (dest / "additional.tsv").open("w") as out:
        for key in keys:
            real.write_clip(out, key, labels[key], audio[key])
    print(len(keys), "recordings", len({k.split("-")[0] for k in keys}), "readers")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
