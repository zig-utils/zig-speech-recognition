"""Compare offline speech detection with all decoder settings held fixed."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition/levels")
sys.path.insert(0, "review/recognition/selection")
from compare_search import HASHES, manifest
from levels import DB, GROUPS, attenuate, check_words, load, model, paired, run, summarize, write


def fixtures(audio, folder, checkpoint):
    result = {}
    for group in (*GROUPS, "fresh"):
        if checkpoint == "q5" and group == "fresh":
            continue
        items = manifest(group, audio)
        if group != "fresh":
            items = items[:40]
        for db in DB if group != "fresh" and checkpoint == "q8" else (50,):
            result[group, db] = [attenuate(item, db, folder) for item in items]
    return result


def capture(exe, path, items, options=()):
    with path.open("w") as f:
        for row in run(exe, "auto", items, options=options):
            print(json.dumps(row), file=f, flush=True)


def unchanged(a, b):
    return all(a[k] == b.get(k) for k in a if k != "time")


def compare(exe, out, clips, *, verify_threshold):
    rows = []
    for (g, db), items in clips.items():
        a, b = [load(out / f"{side}-{g}-{db}") for side in ("before", "after")]
        batch = list(paired(g, items, a, b))
        if verify_threshold and g in GROUPS and db == 50:
            path = out / f"fixed-{g}-{db}"
            capture(exe, path, items, ("--vad-threshold", "0.0001"))
            for prev, fixed in zip(a, load(path), strict=True):
                if fixed.get("faint_frames") or not unchanged(prev, fixed):
                    raise ValueError(f"Explicit threshold changed result on {prev['id']}")
        for item, prev, curr, row in zip(items, a, b, batch, strict=True):
            key, label, path, digest = item
            row.update(
                sha=digest,
                attenuation_db=db,
                before_warned=prev.get("warning", 0),
                after_warned=curr.get("warning", 0),
                active=curr.get("active_frames", 0),
                recovered=curr.get("faint_frames", 0),
                retimed=int(
                    [s[:2] for s in prev.get("segments", [])]
                    != [s[:2] for s in curr.get("segments", [])]
                ),
            )
            if curr["failed"]:
                continue
            if not 0 <= row["recovered"] <= row["active"]:
                raise ValueError(f"Invalid recovered frame count for {key}")
            if not row["recovered"] and not unchanged(prev, curr):
                raise ValueError(f"Unexpected change without recovery on {key}")
            if row["changed"] or row["retimed"]:
                check_words(exe, "auto", key, label, path, row, curr["output"])
        print(g, db, summarize(batch), flush=True)
        rows.extend(batch)
    return rows


def main():
    if len(sys.argv) != 6 or sys.argv[1] not in HASHES:
        sys.exit("Usage: faint.py q8|q5 BEFORE_EXE AFTER_EXE AUDIO OUTPUT")
    checkpoint = sys.argv[1]
    before, after, audio, folder = (Path(p).resolve() for p in sys.argv[2:])
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[checkpoint]:
        sys.exit("Set ASR_MODEL to the matching checkpoint")
    out = folder / checkpoint
    clips = fixtures(audio, out, checkpoint)
    for (g, db), items in clips.items():
        for tag, exe in (("before", before), ("after", after)):
            capture(exe, out / f"{tag}-{g}-{db}", items)
    rows = compare(after, out, clips, verify_threshold=checkpoint == "q8")
    write(rows, folder / f"{checkpoint}.csv")


if __name__ == "__main__":
    main()
