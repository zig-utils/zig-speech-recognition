"""Check sensitivity to changing levels on both development cases."""

import hashlib
from pathlib import Path
import sys

from boundaries import HASHES, aligned, capture, compare, model, recordings, totals, write
from levels import attenuate

DB = (0, 6, 12, 18, 24, 36, 48, 58)


def main(cp, before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong checkpoint")
    sources = [c for c in recordings("tune", out) if c[0] in ("672-122797-0012", "6930-81414-0008")]
    if len(sources) != 2:
        raise ValueError("Missing source recordings")
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for db in DB:
        clips = [attenuate(c, db, out) for c in sources] if db else sources
        prior = capture(before, clips, out / f"old-{cp}-{db}")
        new = capture(after, clips, out / f"new-{cp}-{db}")
        batch = list(compare("levels", clips, prior, new))
        for row, c, r in zip(batch, clips, new, strict=True):
            row["attenuation_db"] = db
            if row["boundary_checks"]:
                aligned(after, c, r)
        rows.extend(batch)
    print(cp, totals(rows))
    write(rows, out / f"levels-{cp}.csv")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
