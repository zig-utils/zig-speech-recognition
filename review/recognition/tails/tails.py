"""Compare both decoders on matched speech, including repetitions and appended replies."""

import hashlib
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition/clauses")
from clauses import FIELDS, totals
from controls import CASES, make_clips
from boundaries import HASHES, aligned, capture, inputs, load, model, paired, parity, words, write
from replies import fixtures
from challenges import challenges


def manifest(root, group):
    clips = []
    for line in (root / group / f"{group}.tsv").read_text().splitlines():
        key, label = line.split("\t")
        path = root / group / f"{key}.wav"
        clips.append((key, label, path, hashlib.sha256(path.read_bytes()).hexdigest()))
    if len(clips) != (32 if group == "pairs" else 120) or len({c[0] for c in clips}) != len(clips):
        raise ValueError(group)
    return clips


def batches(cp, out):
    groups = inputs(cp, out)
    groups["unseen"] = manifest(out, "unseen")
    groups["additional"] = manifest(out, "additional")
    groups["pairs"] = manifest(out, "pairs")
    groups["controls"] = list(make_clips(cp, out))
    meta = {}
    folder = out / "answers"
    folder.mkdir(exist_ok=True, parents=True)
    for g, trial in (("answers", fixtures(folder)), ("challenges", challenges(cp, out))):
        groups[g] = []
        for clip, details, suffix in trial:
            groups[g].append(clip)
            meta[g, clip[0]] = details, suffix
    return groups, meta


def compare(g, clips, old, new, meta):
    for row, c, a, b in zip(paired(g, clips, old, new), clips, old, new, strict=True):
        row["sha"] = c[3]
        for tag, r in (("before", a), ("after", b)):
            row[tag + "_warnings"] = r.get("warning", 0)
            row[tag + "_samples"] = r.get("decoded", 0)
            row[tag + "_segments"] = len(r.get("segments", []))
            for field in FIELDS:
                row[tag + "_" + field] = r.get(field, 0)
            if (
                not 0 <= r.get("context_revisions", 0) <= r.get("context_checks", 0)
                or (r.get("context_revisions") and not r.get("warning"))
                or min(r.get("continued_endings", 0), r.get("resumed_phrases", 0)) < 0
                or 2 * r.get("continued_endings", 0) + r.get("resumed_phrases", 0)
                > r.get("boundary_checks", 0)
            ):
                raise ValueError("Inconsistent search counts")
        row["retimed"] = int(
            [s[:2] for s in a.get("segments", [])] != [s[:2] for s in b.get("segments", [])]
        )
        row["reviewed"] = int(any(a.get(k) != b.get(k) for k in set(a) | set(b) if k != "time"))
        if (row["changed"] or row["retimed"]) and not (
            b.get("context_revisions") or b.get("continued_endings")
        ):
            raise ValueError(f"Unexplained change for {c[0]}")
        if g == "controls":
            source, index = c[0].rsplit("-", 1)
            rate, gap, db = CASES[int(index)]
            row.update(
                source=source,
                rate_pct=rate,
                gap_ms=gap,
                attenuation_db=db,
                copies=1 + int(gap >= 0),
            )
        if (g, c[0]) in meta:
            details, suffix = meta[g, c[0]]
            row.update(details)
            for tag, r in (("before", a), ("after", b)):
                row[tag + "_suffix"] = int(words(r["output"])[-len(suffix) :] == suffix)
        yield row


def evaluate(cp, before, after, out, stored=None):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    groups, meta = batches(cp, out)
    combined = []
    changed = []
    for g, clips in groups.items():
        old, new = [
            load(stored(tag, g)) if stored else capture(exe, clips, out / f"{tag}-{cp}-{g}")
            for tag, exe in (("before", before), ("after", after))
        ]
        rows = list(compare(g, clips, old, new, meta))
        for row, c, r in zip(rows, clips, new, strict=True):
            if row["reviewed"]:
                aligned(after, c, r)
                changed.append(c[2])
        if g in ("controls", "challenges", "answers", "additional", "pairs"):
            write(rows, out / f"{g}-{cp}.csv")
            print(cp, g, totals(rows), flush=True)
        else:
            combined.extend(rows)
    if changed:
        parity(changed)
    print(cp, "original", totals(combined), flush=True)
    write(combined, out / f"{cp}.csv")


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
