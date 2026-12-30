"""Evaluate the optional RMS normalizer on identical quantized input."""

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition/levels")
sys.path.insert(0, "review/recognition/selection")
from levels import attenuate, load, paired, run, summarize, write
from compare_search import HASHES, manifest, model


def cases(cp):
    for db in (50, 58) if cp == "q8" else (50,):
        for group in ("tune", "hold", "fresh"):
            if group == "fresh" and (cp != "q8" or db != 50):
                continue
            yield group, db


def prepare(group, db, out):
    audio = Path("zig-out/quality8/fresh" if group == "fresh" else "zig-out/quality1")
    items = manifest(group, audio)[: 160 if group == "fresh" else 40]
    return [attenuate(item, db, out) for item in items]


def compare(group, db, items, control, before, after):
    baseline = paired(group, items, control, before)
    rows = paired(group, items, before, after)
    for item, d, r, c, a, b in zip(items, baseline, rows, control, before, after, strict=True):
        r.update(sha=item[3], attenuation_db=db)
        for k in ("sub", "del", "ins", "failed"):
            r["default_" + k] = d["before_" + k]
        for side, record in (("default", c), ("before", a), ("after", b)):
            r[side + "_empty"] = int(not record["output"].strip())
            r[side + "_warned"] = record.get("warning", 0)
        yield r


def totals(rows):
    stats = summarize(rows)
    for side in ("default", "before", "after"):
        stats[side + "_empty"] = sum(int(r[side + "_empty"]) for r in rows)
        for k in ("sub", "del", "ins"):
            stats[side + "_" + k] = sum(int(r[side + "_" + k]) for r in rows)
    stats["default_errors"] = sum(stats["default_" + k] for k in ("sub", "del", "ins"))
    return stats


def publish(rows, cp, out):
    write(rows, out / f"{cp}.csv")
    for db in (50, 58) if cp == "q8" else (50,):
        print(cp, db, totals([r for r in rows if int(r["attenuation_db"]) == db]))


def retry_empty(exe, rows, out):
    """Diagnostic only. References establish that these clips contain speech."""
    empty = {r["id"]: r for r in rows if r["attenuation_db"] == 58 and r["after_empty"]}
    if not empty:
        return
    items = []
    for group in ("tune", "hold"):
        for key, label, _, _ in manifest(group, Path("zig-out/quality1"))[:40]:
            if key not in empty:
                continue
            path = out / "58" / (key + ".wav")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != empty[key]["sha"]:
                raise ValueError(f"Changed retry audio {key}")
            items.append((key, label, path, digest))
    if len(items) != len(empty):
        raise ValueError("Missing retry inputs")
    retries = run(exe, "auto", items, options=["--normalize", "--no-vad"])
    for item, result in zip(items, retries, strict=True):
        if result["id"] != item[0] or result["sha"] != item[3]:
            raise ValueError("Retry mismatch")
        print("No VAD", item[0], result.get("edits", result["words"]), result.get("warning", 0))


def ordinary(old, new):
    items = manifest("tune", Path("zig-out/quality1"))[:40]
    results = [run(exe, "auto", items, options=["--normalize"]) for exe in (old, new)]
    for (key, _, _, digest), a, b in zip(items, *results, strict=True):
        if a["failed"] or b["failed"] or a["id"] != key or a["sha"] != digest:
            raise ValueError(f"Failed or mismatched ordinary trial {key}")
        for record in (a, b):
            del record["time"]
        if a != b:
            raise ValueError(f"Unexpected change at original volume {key}")
    print("Unchanged ordinary recordings", len(items))


def main():
    if len(sys.argv) != 5 or sys.argv[1] not in HASHES:
        sys.exit("Usage: normalize.py q8|q5 BEFORE AFTER OUTPUT")
    cp = sys.argv[1]
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        sys.exit(f"Unexpected checkpoint for {cp}")
    old, new, out = (Path(p).resolve() for p in sys.argv[2:])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g, db in cases(cp):
        items = prepare(g, db, out)
        results = []
        for label, exe in (("default", old), ("before", old), ("after", new)):
            options = [] if label == "default" else ["--normalize"]
            path = out / f"{label}-{cp}-{g}-{db}"
            with path.open("w") as f:
                for r in run(exe, "auto", items, options=options):
                    print(json.dumps(r), file=f, flush=True)
            results.append(load(path))
        rows.extend(compare(g, db, items, *results))
    if cp == "q8":
        ordinary(old, new)
        retry_empty(new, rows, out)
    publish(rows, cp, out)


if __name__ == "__main__":
    main()
