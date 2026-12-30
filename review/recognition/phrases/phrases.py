"""Compare localized sentence corrections on matched recordings and controls."""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, "review/recognition/tails")
from tails import (
    HASHES,
    aligned,
    batches,
    capture,
    manifest,
    model,
    paired,
    parity,
    words,
    write,
)

# tails adds the earlier study directories to the import path.
# isort: split
from boundaries import summarize, table
from challenges import challenges
from thanks import THANKS

PRIOR = Path(__file__).resolve().parents[1]
CONTROLS = ("pairs", "controls", "answers", "challenges", "thanks")
DISAGREEMENT = 2  # Transcriber.Warning.disagreement


def corpus(cp, out):
    groups, _ = batches(cp, out)
    groups["thanks"] = [c for c, _, _ in challenges(cp, out, THANKS, (0, 18), "thanks")]
    groups["next"] = manifest(out / "next", "additional")
    original = table(PRIOR / "tails" / f"{cp}.csv")
    for g, clips in groups.items():
        if g == "next":
            rows = table(PRIOR / "agreement" / f"next-{cp}.csv")
        elif g in CONTROLS or g == "additional":
            rows = table(PRIOR / "tails" / f"{g}-{cp}.csv")
        else:
            rows = [r for r in original if r["group"] == g]
        for clip, row in zip(clips, rows, strict=True):
            if (g, clip[0], clip[3], len(words(clip[1]))) != (
                row["group"],
                row["id"],
                row["sha"],
                int(row["words"]),
            ):
                raise ValueError(f"Wrong audio, reference or order for {g} {clip[0]}")
    return groups


def compare(group, clips, old, new):
    for row, clip, a, b in zip(paired(group, clips, old, new), clips, old, new, strict=True):
        for side, record in (("before", a), ("after", b)):
            checks = record.get("lexical_checks", 0)
            revisions = record.get("lexical_revisions", 0)
            if not 0 <= 2 * revisions <= checks:
                raise ValueError(f"Inconsistent search counters for {clip[0]}")
            row[side + "_checks"] = checks
            row[side + "_revisions"] = revisions
            row[side + "_warnings"] = record.get("warning", 0)
            row[side + "_disputes"] = sum(
                bool(flags & DISAGREEMENT) for _, _, _, flags in record.get("segments", [])
            )
        row["sha"] = clip[3]
        row["retimed"] = int(
            [s[:2] for s in a.get("segments", [])] != [s[:2] for s in b.get("segments", [])]
        )
        extra = row["after_checks"] - row["before_checks"]
        accepted = row["after_revisions"] - row["before_revisions"]
        if not 0 <= 2 * accepted <= extra:
            raise ValueError(f"Lost a previous review for {clip[0]}")
        if accepted:
            if not row["after_disputes"]:
                raise ValueError(f"Missing disagreement flag for {clip[0]}")
            if not b.get("warning") or not row["changed"] or a["failed"] or b["failed"]:
                raise ValueError(f"Invalid revision for {clip[0]}")
        elif any(a.get(k) != b.get(k) for k in (a.keys() | b.keys()) - {"time", "lexical_checks"}):
            raise ValueError(f"Unexplained change for {clip[0]}")
        yield row


def evaluate(cp, before, after, out, stored=None):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    if before.resolve() == after.resolve():
        raise ValueError("Expected separate builds")
    rows = []
    changed = []
    for g, clips in corpus(cp, out).items():
        old, new = [
            stored(side, g) if stored else capture(exe, clips, out / f"{side}-{cp}-{g}")
            for side, exe in (("before", before), ("after", after))
        ]
        batch = list(compare(g, clips, old, new))
        print(g, summarize(batch), flush=True)
        rows.extend(batch)
        for row, c, a, b in zip(batch, clips, old, new, strict=True):
            if row["changed"]:
                aligned(before, c, a)
                aligned(after, c, b)
                changed.append(c[2])
    if changed:
        parity(changed)
    write(rows, out / f"{cp}.csv")
    for controls in (False, True):
        subset = [r for r in rows if (r["group"] in CONTROLS) == controls]
        print(cp, "controls" if controls else "recordings", summarize(subset))


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
