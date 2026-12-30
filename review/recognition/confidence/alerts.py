"""Reproduce paired warning measurements from the repository root."""

import hashlib
import math
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition/selection")
sys.path.insert(0, "review/recognition/levels")
from compare_search import HASHES, SAMPLES, manifest, model
from levels import attenuate, capture, load, paired, write

LEXICAL = 128


def fixtures(checkpoint, audio, out):
    for group in SAMPLES:
        directory = {
            "extra": Path("zig-out/quality4/unseen"),
            "fresh": Path("zig-out/quality8/fresh"),
        }.get(group, audio)
        if checkpoint == "q5" and group not in ("tune", "hold"):
            continue
        items = manifest(group, directory)
        if checkpoint == "q8":
            yield group, 0, items
        if group in ("tune", "hold", "fresh"):
            subset = items if group == "fresh" else items[:40]
            yield group, 50, [attenuate(item, 50, out) for item in subset]


def validate(a, b):
    """Allow only elapsed time, new alerts and their window counts to differ."""
    ignore = {"time", "warning", "segments"}
    if (
        a["failed"]
        or b["failed"]
        or a.keys() != b.keys()
        or any(a[k] != b[k] for k in a.keys() - ignore)
    ):
        raise ValueError(f"Changed recognition or failed trial {a['id']}")
    count = 0
    for old, new in zip(a["segments"], b["segments"], strict=True):
        if (
            old[:3] != new[:3]
            or not math.isfinite(old[2])
            or not 0 <= old[3] < LEXICAL
            or old[3] != new[3] & ~LEXICAL
        ):
            raise ValueError(f"Changed timing, score or previous warning {a['id']}")
        count += bool(new[3] & LEXICAL)
    if not 0 <= a["warning"] <= b["warning"] <= a["warning"] + count or (
        count and not b["warning"]
    ):
        raise ValueError(f"Inconsistent warned window count {a['id']}")
    return count


def compare(group, db, items, before, after):
    pairs = paired(group, items, before, after)
    for r, a, b in zip(pairs, before, after, strict=True):
        count = validate(a, b)
        errors = r["before_sub"] + r["before_del"] + r["before_ins"]
        if errors != a["edits"] or bool(a["output"]) != bool(a["segments"]):
            raise ValueError(f"Unexpected error count or inconsistent captions {a['id']}")
        yield dict(
            group=group,
            attenuation_db=db,
            id=a["id"],
            sha=a["sha"],
            words=r["words"],
            sub=r["before_sub"],
            delete=r["before_del"],
            insert=r["before_ins"],
            segments=len(a["segments"]),
            lexical_segments=count,
            before_warned=a["warning"],
            after_warned=b["warning"],
            mean_alert=int(any(s[2] < -0.30 for s in a["segments"])),
        )


def summary(rows):
    """Clip-level confusion counts and edits on clips selected for review."""
    errors = [sum(int(r[k]) for k in ("sub", "delete", "insert")) for r in rows]
    result = {
        "clips": len(rows),
        "words": sum(int(r["words"]) for r in rows),
        "incorrect": sum(e > 0 for e in errors),
        "edits": sum(errors),
    }
    for method in ("before", "mean", "after"):
        selected = [
            e
            for r, e in zip(rows, errors, strict=True)
            if (
                int(r["after_warned"])
                if method == "after"
                else int(r["before_warned"]) or (method == "mean" and int(r["mean_alert"]))
            )
        ]
        result[method] = (len(selected) - selected.count(0), selected.count(0), sum(selected))
    return result


def publish(rows, checkpoint, out):
    write(rows, out / f"{checkpoint}.csv")
    for db in (0, 50):
        batch = [r for r in rows if int(r["attenuation_db"]) == db]
        if batch:
            print(checkpoint, db, summary(batch))
            for groups in (("read", "tune"), ("hold", "extra", "fresh")):
                subset = [r for r in batch if r["group"] in groups]
                if subset:
                    print(groups, summary(subset))


def main():
    if len(sys.argv) != 6 or sys.argv[1] not in HASHES:
        sys.exit("Usage: alerts.py q8|q5 BEFORE AFTER AUDIO OUTPUT")
    cp = sys.argv[1]
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        sys.exit(f"Unexpected checkpoint for {cp}")
    before, after, audio, out = (Path(p).resolve() for p in sys.argv[2:])
    work = out / cp
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for group, db, items in fixtures(cp, audio, work):
        for exe, tag in ((before, "before"), (after, "after")):
            capture(exe, work, tag, {(group, db): items})
        rows.extend(
            compare(
                group,
                db,
                items,
                load(work / f"before-{group}-{db}"),
                load(work / f"after-{group}-{db}"),
            )
        )
    publish(rows, cp, out)


if __name__ == "__main__":
    main()
