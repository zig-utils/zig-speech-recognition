"""Measure full-context checks for a single word heard in place of two."""

import hashlib
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "quiet_turns"))
import turns


def short_inputs(groups, cp):
    previous = turns.table(HERE.parent / "phrases" / f"{cp}.csv")
    ordered = ((group, clip) for group, clips in groups.items() for clip in clips)
    selected = {}
    for (group, clip), row in zip(ordered, previous, strict=True):
        key, _, path, sha = clip
        if (group, key, sha) != (row["group"], row["id"], row["sha"]):
            raise ValueError(f"Unexpected input {group} {key}")
        if int(row["after_checks"]) == 0:
            continue
        with wave.open(str(path)) as wav:
            if wav.getnframes() * 2 <= 11 * wav.getframerate():
                selected.setdefault(group, []).append(clip)
    return selected


def inputs(cp, out):
    groups = turns.corpus(cp, out)
    yield from short_inputs(groups, cp).items()
    for group, items in turns.inputs(groups, out):
        yield group, [clip for clip, _ in items]


def compare(group, clips, old, new):
    rows = turns.compare_openings(group, clips, old, new)
    for row, a, b in zip(rows, old, new, strict=True):
        for side, record in (("before", a), ("after", b)):
            for field in ("context_checks", "context_revisions"):
                row[f"{side}_{field}"] = record.get(field, 0)
        checks = row["after_context_checks"] - row["before_context_checks"]
        revisions = row["after_context_revisions"] - row["before_context_revisions"]
        if not 0 <= revisions <= checks or (checks > 0) != (
            row["after_samples"] > row["before_samples"]
        ):
            raise ValueError(f"Unexpected full-context work for {a['id']}")
        row["extension_ms"] = 0
        if revisions:
            if a["failed"] or b["failed"] or not row["changed"] or not b["warning"]:
                raise ValueError(f"Missing transcript change or warning for {a['id']}")
            changed = [(x, y) for x, y in zip(a["segments"], b["segments"], strict=True) if x != y]
            if (
                len(changed) != revisions
                or len(turns.words(b["output"])) != len(turns.words(a["output"])) + revisions
            ):
                raise ValueError(f"Unexpected number of changed captions or words for {a['id']}")
            for x, y in changed:
                extension = round(1000 * y[1]) - round(1000 * x[1])
                if x[0] != y[0] or not 0 <= extension <= 120 or not y[3] & 2 or x[3] & 2:
                    raise ValueError(f"Missing new warning or unexpected timing for {a['id']}")
                row["extension_ms"] += extension
        else:
            ignored = {"time", "decoded", "context_checks"}
            if any(a.get(k) != b.get(k) for k in (a.keys() | b.keys()) - ignored):
                raise ValueError(f"Unexplained change for {a['id']}")
        yield row


def evaluate(cp, before, after, out):
    if (
        before.resolve() == after.resolve()
        or hashlib.sha256(turns.model.read_bytes()).hexdigest() != turns.HASHES[cp]
    ):
        raise ValueError("Expected separate builds and the selected checkpoint")
    expected = turns.table(HERE / f"{cp}.csv")
    rows = []
    revised = []
    for group, clips in inputs(cp, out):
        ids = [(c[0], c[3], len(turns.words(c[1]))) for c in clips]
        if ids != [(r["id"], r["sha"], int(r["words"])) for r in expected if r["group"] == group]:
            raise ValueError(f"Unexpected audio or reference lengths in {group}")
        old, new = [
            turns.capture(exe, clips, out / f"splits-{cp}-{side}-{group}")
            for exe, side in ((before, "before"), (after, "after"))
        ]
        batch = list(compare(group, clips, old, new))
        for row, clip, a, b in zip(batch, clips, old, new, strict=True):
            if row["reviewed"]:
                turns.aligned(before, clip, a)
                turns.aligned(after, clip, b)
            if row["changed"]:
                revised.append(clip[2])
        print(cp, group, turns.summarize(batch), flush=True)
        rows.extend(batch)
    if not revised or len(rows) != len(expected):
        raise ValueError("Missing revisions or trials")
    turns.verify_interfaces(after, revised)
    turns.write(rows, out / f"splits-{cp}.csv")


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
