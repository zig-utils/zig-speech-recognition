"""Paired automatic decoding with verification on the same recordings and model."""

import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition/sentences")
from trials import GROUPS, HERE, MODEL, check_words, inputs, model, paired, run, summarize

SAMPLES = (*GROUPS, "fresh")
HASHES = {
    "q8": MODEL,
    "q5": "c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b",
}


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def manifest(group, audio):
    items = list(inputs(group, audio))
    if group == "fresh":
        for (key, _, _, sha), row in zip(items, table(HERE / "fresh-auto.csv"), strict=True):
            if key != row["id"] or sha != row["sha"]:
                raise ValueError(f"Wrong additional audio for {key}")
    return items


def capture(exe, group, audio, dest):
    with dest.open("w") as stream:
        for row in run(exe, "auto", manifest(group, audio)):
            print(json.dumps(row), file=stream, flush=True)


def local(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def evaluate(exe, group, audio, previous, current):
    items = manifest(group, audio)
    old, new = local(previous), local(current)
    rows = list(paired(group, items, old, new))
    for (key, label, path, digest), a, b, row in zip(items, old, new, rows, strict=True):
        row.update(
            sha=digest,
            searches=b.get("lexical_checks", 0),
            revisions=b.get("lexical_revisions", 0),
            warned=b.get("warning", 0),
        )
        if row["after_failed"]:
            continue
        if not row["revisions"] and (
            a["failed"]
            or a["output"] != b["output"]
            or a["segments"] != b["segments"]
            or a["decoded"] != b["decoded"]
            or a["warning"] != b["warning"]
        ):
            raise ValueError(f"Unexpected effect without a revision on {key}")
        if row["searches"]:
            check_words(exe, "auto", key, label, path, row, b["output"])
        if row["revisions"]:
            print(group, key, a["edits"], b["edits"], flush=True)
    print(group, summarize(rows), flush=True)
    return rows


def publish(rows, output):
    print("All", summarize(rows))
    print("Outside development", summarize([r for r in rows if r["group"] not in ("read", "tune")]))
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    if len(args) != 6 or args[1] not in HASHES:
        sys.exit("Usage: compare_search.py q8|q5 BEFORE AFTER AUDIO OUTPUT")
    key = args[1]
    before, after, audio, output = map(Path, args[2:])
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[key]:
        sys.exit("Set ASR_MODEL to the matching checkpoint")
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    for group in SAMPLES:
        old, new = [output / f"{key}-{side}-{group}.jsonl" for side in ("old", "new")]
        capture(before, group, audio, old)
        capture(after, group, audio, new)
        rows.extend(evaluate(after, group, audio, old, new))
    publish(rows, output / f"{key}.csv")


if __name__ == "__main__":
    main(sys.argv)
