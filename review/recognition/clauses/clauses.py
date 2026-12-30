"""Matched speech and repeat controls for compressed caption alignment."""

import hashlib
from pathlib import Path
import sys

from controls import CASES, make_clips
from boundaries import (
    HASHES,
    aligned,
    capture,
    inputs,
    load,
    model,
    paired,
    parity,
    summarize,
    write,
)

FIELDS = ("context_checks", "context_revisions", "boundary_checks", "continued_endings")
TRACK = ("output", "segments", "warning", "failed", "decoded")


def compare(group, clips, old, new):
    for row, clip, a, b in zip(paired(group, clips, old, new), clips, old, new, strict=True):
        name = clip[0]
        row["sha"] = clip[3]
        for side, r in (("before", a), ("after", b)):
            row[side + "_warnings"] = r.get("warning", 0)
            row[side + "_samples"] = r.get("decoded", 0)
            for k in FIELDS:
                row[side + "_" + k] = r.get(k, 0)
            if (
                not 0 <= r.get("context_revisions", 0) <= r.get("context_checks", 0)
                or (r.get("context_revisions") and not r["warning"])
                or min(r.get("continued_endings", 0), r.get("resumed_phrases", 0)) < 0
                or 2 * r.get("continued_endings", 0) + r.get("resumed_phrases", 0)
                > r.get("boundary_checks", 0)
            ):
                raise ValueError(f"Invalid review counts for {name}")
        accepted = any(
            a.get(k, 0) != b.get(k, 0) for k in ("context_revisions", "continued_endings")
        )
        if not accepted:
            if any(a.get(k) != b.get(k) for k in TRACK if k != "decoded"):
                raise ValueError(f"Unexpected transcript or timing change for {name}")
            if a.get("context_checks", 0) == b.get("context_checks", 0) and a.get(
                "decoded"
            ) != b.get("decoded"):
                raise ValueError(f"Unexpected sample count change for {name}")
        row["retimed"] = int(
            [s[:2] for s in a.get("segments", [])] != [s[:2] for s in b.get("segments", [])]
        )
        row["reviewed"] = int(any(a.get(k, 0) != b.get(k, 0) for k in FIELDS))
        if group == "controls":
            source, number = name.rsplit("-", 1)
            rate, gap, db = CASES[int(number)]
            row.update(
                source=source,
                rate_pct=rate,
                gap_ms=gap,
                attenuation_db=db,
                copies=1 + int(gap >= 0),
            )
        yield row


def totals(rows):
    result = summarize(rows)
    for key in ("changed", "retimed", "reviewed"):
        result[key] = sum(int(r[key]) for r in rows)
    for side in ("before", "after"):
        for k in (*FIELDS, "warnings", "samples", "sub", "del", "ins"):
            key = side + "_" + k
            result[key] = sum(int(r[key]) for r in rows)
    return result


def evaluate(cp, before, after, out, controls=False, prior="old", current="new"):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    groups = {"controls": list(make_clips(cp, out))} if controls else inputs(cp, out)
    rows = []
    changed = []
    for g, clips in groups.items():
        old_path, new_path = [out / f"{tag}-{cp}-{g}" for tag in (prior, current)]
        old = capture(before, clips, old_path) if before else load(old_path)
        new = capture(after, clips, new_path) if before else load(new_path)
        for row, clip, r in zip(compare(g, clips, old, new), clips, new, strict=True):
            if row["reviewed"]:
                aligned(after, clip, r)
                changed.append(clip[2])
            rows.append(row)
    print(cp, totals(rows), flush=True)
    if changed:
        parity(changed)
    write(rows, out / (f"controls-{cp}.csv" if controls else f"{cp}.csv"))


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in HASHES:
        sys.exit("Usage: clauses.py q8|q5 BEFORE AFTER OUTPUT")
    for controls in (False, True):
        evaluate(sys.argv[1], *map(Path, sys.argv[2:]), controls=controls)
