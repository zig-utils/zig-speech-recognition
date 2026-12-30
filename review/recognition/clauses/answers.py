"""Replay the earlier human replies, retaining a separate measure of reply endings."""

import hashlib
from pathlib import Path
import sys

from clauses import compare, totals
from boundaries import HASHES, aligned, capture, load, model, parity, words, write
from replies import fixtures


def evaluate(cp, before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    out.mkdir(exist_ok=True, parents=True)
    clips, meta, suffixes = zip(*fixtures(out))
    a, b = [
        capture(exe, clips, out / f"{tag}-{cp}") if before else load(out / f"{tag}-{cp}")
        for tag, exe in (("old", before), ("new", after))
    ]
    rows = list(compare("answers", clips, a, b))
    changed = []
    for row, clip, details, suffix, old, new in zip(rows, clips, meta, suffixes, a, b, strict=True):
        row.update(details)
        for side, result in (("before", old), ("after", new)):
            row[side + "_suffix"] = int(words(result["output"])[-len(suffix) :] == suffix)
        if row["before_suffix"] > row["after_suffix"]:
            raise ValueError(f"Lost reply in {row['id']}")
        if row["reviewed"]:
            aligned(after, clip, new)
            changed.append(clip[2])
    print(cp, totals(rows), flush=True)
    if changed:
        parity(changed)
    write(rows, out / f"answers-{cp}.csv")


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
