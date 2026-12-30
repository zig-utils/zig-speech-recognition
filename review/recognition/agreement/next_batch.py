"""An independent recording selection for continued caption warnings."""

import csv
import hashlib
from pathlib import Path
import sys

from agreement import HASHES, PRIOR, capture, compare, edit, model, parity, table, words
from additional import prepare
from tails import manifest


def main(cp, before, after, out, mode):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    clips = manifest(out, "additional")
    known = [r for prefix in ("", "additional-") for r in table(PRIOR / f"{prefix}{cp}.csv")]
    for index, k in ((0, "id"), (3, "sha")):
        if {r[k] for r in known} & {c[index] for c in clips}:
            raise ValueError("Overlapping speech samples")
    if mode == "interfaces":
        paths = []
        for clip, row in zip(clips, table(out / f"next-{cp}.csv"), strict=True):
            if clip[3] != row["sha"] or row["id"] != clip[0]:
                raise ValueError("Wrong inputs")
            if int(row["continued"]):
                paths.append(clip[2])
        if paths:
            parity(paths)
        return
    if mode != "measure" or before.resolve() == after.resolve():
        raise ValueError("Expected different builds and a comparison mode")
    items = [(c, None) for c in clips]
    rows = []
    paths = []
    for clip, a, b in zip(clips, capture(before, items), capture(after, items), strict=True):
        windows = a["timings"]["windows"]
        _, s, d, i = edit(words(clip[1]), words(a["text"]))
        prior = dict(
            group="next",
            after_continued_endings=windows["continued_endings"],
            after_warnings=a["timings"]["low_confidence_windows"],
            after_sub=s,
            after_del=d,
            after_ins=i,
            after_samples=windows["decoded_samples"],
        )
        row = compare(clip, prior, a, b)
        rows.append(row)
        if row["added"]:
            paths.append(clip[2])
        if len(rows) % 16 == 0:
            print(cp, len(rows), flush=True)
    with (out / f"next-{cp}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        cp, "total", len(rows), "continued", sum(r["continued"] for r in rows), "added", len(paths)
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]), Path(sys.argv[3]) / "additional", offset=120)
    else:
        main(sys.argv[1], *map(Path, sys.argv[2:5]), sys.argv[5])
