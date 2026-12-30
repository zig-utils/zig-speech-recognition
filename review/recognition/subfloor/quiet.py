"""Paired evaluation of default energy detection at very low levels."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition/levels")
sys.path.insert(0, "review/recognition/selection")
from levels import attenuate, load, paired, run, summarize, write
from compare_search import HASHES, SAMPLES, manifest, model


def items(group, db, out):
    audio = Path(
        {"fresh": "zig-out/quality8/fresh", "extra": "zig-out/quality4/unseen"}.get(
            group, "zig-out/quality1"
        )
    )
    batch = manifest(group, audio)
    if not db:
        return batch
    selected = batch if group == "fresh" else batch[: 80 if group == "extra" else 40]
    return [attenuate(item, db, out) for item in selected]


def cases(cp):
    for db in (50, 58):
        for group in ("tune", "hold", "fresh") if cp == "q8" else ("tune", "hold"):
            yield group, db
    if cp == "q8":
        yield "extra", 56


def capture(exe, clips, dest, options=()):
    with dest.open("w") as f:
        for r in run(exe, "auto", clips, options=options):
            print(json.dumps(r), file=f, flush=True)
    return load(dest)


def compare(group, db, clips, old, new):
    for row, item, a, b in zip(paired(group, clips, old, new), clips, old, new, strict=True):
        row.update(sha=item[3], attenuation_db=db)
        for side, record in (("before", a), ("after", b)):
            row[side + "_empty"] = int(not record["output"].strip())
            row[side + "_warned"] = record.get("warning", 0)
            row[side + "_decoded"] = record.get("decoded", 0)
            row[side + "_active"] = record.get("active_frames", 0)
            row[side + "_faint"] = record.get("faint_frames", 0)
            if not 0 <= row[side + "_faint"] <= row[side + "_active"]:
                raise ValueError(f"Invalid frame counters {item[0]}")
        yield row


def totals(rows):
    result = summarize(rows)
    for side in ("before", "after"):
        for k in ("sub", "del", "ins", "empty"):
            result[side + "_" + k] = sum(int(r[side + "_" + k]) for r in rows)
    return result


def publish(cp, rows, out):
    for db in sorted({int(row["attenuation_db"]) for row in rows}):
        print(cp, db, totals([r for r in rows if int(r["attenuation_db"]) == db]))
    write(rows, out / f"{cp}.csv")


def unchanged(clips, old, new):
    for (key, _, _, digest), a, b in zip(clips, old, new, strict=True):
        if (
            a["id"] != key
            or a["sha"] != digest
            or a["failed"]
            or a.keys() != b.keys()
            or any(a[k] != b[k] for k in a if k != "time")
        ):
            raise ValueError(f"Changed control {key}")
    return len(clips)


def main():
    if len(sys.argv) != 5 or sys.argv[1] not in HASHES:
        sys.exit("Usage: quiet.py q8|q5 BEFORE AFTER OUTPUT")
    cp = sys.argv[1]
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        sys.exit(f"Unexpected model for {cp}")
    old, new, out = (Path(p).resolve() for p in sys.argv[2:])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g, db in cases(cp):
        clips = items(g, db, out)
        a = capture(old, clips, out / f"before-{cp}-{g}-{db}")
        b = capture(new, clips, out / f"after-{cp}-{g}-{db}")
        rows.extend(compare(g, db, clips, a, b))
    publish(cp, rows, out)
    if cp == "q8":
        normalized = []
        for g in ("tune", "hold"):
            clips = items(g, 58, out)
            a = capture(old, clips, out / f"normalized-before-{g}", ["--normalize"])
            b = capture(new, clips, out / f"normalized-after-{g}", ["--normalize"])
            normalized.extend(compare(g, 58, clips, a, b))
        print("Normalized", totals(normalized))
        write(normalized, out / "normalized.csv")
        for g in SAMPLES:
            clips = items(g, 0, out)
            a = capture(old, clips, out / f"before-{cp}-{g}-0")
            b = capture(new, clips, out / f"after-{cp}-{g}-0")
            print(g, unchanged(clips, a, b), "unchanged")


if __name__ == "__main__":
    main()
