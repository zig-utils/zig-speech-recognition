"""Re-run every Q8 development retry at two lower input levels."""

import hashlib
from pathlib import Path
import sys

from context import HASHES, capture, compare, model, recordings, report, verify, write
from compare_search import table
from levels import attenuate


def main(before, after, baseline, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q8"]:
        raise ValueError("Use Tiny English Q8")
    out.mkdir(exist_ok=True, parents=True)
    original = {
        r["id"]: r
        for r in table(baseline)
        if r["group"] in ("read", "tune") and int(r["context_checks"])
    }
    selected = [c for g in ("read", "tune") for c in recordings(g, out) if c[0] in original]
    if (
        not selected
        or len(original) != len(selected)
        or any(c[3] != original[c[0]]["sha"] for c in selected)
    ):
        raise ValueError("Missing or changed recordings")
    rows = []
    for db in (24, 58):
        clips = [attenuate(c, db, out) for c in selected]
        a = capture(before, clips, out / f"old-quiet-{db}")
        b = capture(after, clips, out / f"new-quiet-{db}")
        batch = list(compare("quiet", clips, a, b))
        for clip, row, current in zip(clips, batch, b, strict=True):
            row.update(attenuation_db=db, original_sha=original[row["id"]]["sha"])
            if row["context_revisions"]:
                verify(after, clip, current)
        print(db, report(batch), flush=True)
        rows.extend(batch)
    write(rows, out / "quiet.csv")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
