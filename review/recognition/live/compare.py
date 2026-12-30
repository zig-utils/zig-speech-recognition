"""Compare matched streaming runs on the existing synthetic recordings."""

import csv
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition/openings")
from rhythm import MODEL, edit, words

root = Path(__file__).resolve().parent.parent


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def references(group):
    if group == "pairs":
        for row in read(root / "repeats/pairs.csv"):
            yield (
                row["voice"] + row["word"] + ".wav",
                row["sample"],
                row["reference"],
                row["pcmHash"],
            )
    elif group in ("cases", "transfer"):
        for row in read(root / f"openings/{group}.csv"):
            yield row["name"] + ".wav", row["kind"], row["text"], row["sha"]
    else:
        raise ValueError(f"Unknown group {group}")


def load(path):
    runs = {}
    for row in map(json.loads, path.read_text().splitlines()):
        name = row["name"]
        if row["modelHash"] != MODEL or name in runs or not row["live"].startswith(row["prefix"]):
            raise ValueError(f"Unexpected model, duplicate output or revised prefix for {name}")
        runs[name] = row
    return runs


def compare(group, audio, before, after):
    previous = load(before)
    current = load(after)
    for name, kind, reference, expected in references(group):
        raw = (audio / name).read_bytes()
        pcm = hashlib.sha256(raw[44:]).hexdigest()
        digest = pcm if group == "pairs" else hashlib.sha256(raw).hexdigest()
        if digest != expected:
            raise ValueError(f"Recording changed for {name}")
        result = dict(name=name, kind=kind, reference=reference, pcmHash=pcm)
        for side, runs in (("before", previous), ("after", current)):
            row = runs.pop(name, None)
            if not row or row["pcmHash"] != pcm:
                raise ValueError(f"Missing or mismatched audio for {side} {name}")
            result[side + "_failure"] = row.get("failure", "")
            result[side] = row["live"]
            result[side + "_edits"] = edit(words(reference), words(row["live"]))[0]
        yield result
    if previous or current:
        raise ValueError("Unexpected output names")


def totals(rows):
    a = [int(row["before_edits"]) for row in rows]
    b = [int(row["after_edits"]) for row in rows]
    return (
        len(rows),
        a.count(0),
        b.count(0),
        sum(a),
        sum(b),
        sum(y < x for x, y in zip(a, b)),
        sum(y > x for x, y in zip(a, b)),
    )


def distinct(rows):
    recordings = {}
    for row in rows:
        key = row["pcmHash"]
        if key in recordings:
            other = recordings[key]
            if words(row["reference"]) != words(other["reference"]) or any(
                row[k] != other[k] for k in ("before", "after", "before_failure", "after_failure")
            ):
                raise ValueError(f"Inconsistent duplicate recording {key}")
        else:
            recordings[key] = row
    return list(recordings.values())


def aggregate():
    rows = [
        row
        for group in ("pairs", "cases", "transfer")
        for row in read(root / "live" / f"{group}.csv")
    ]
    unique = distinct(rows)
    word_count = sum(len(words(row["reference"])) for row in unique)
    print("Rows, exact before/after, edits before/after, better, worse")
    print("all rows", totals(rows))
    print("unique audio", totals(unique))
    print("changed command", totals([r for r in unique if r["kind"] == "change"]))
    for side in ("before", "after"):
        scores = [edit(words(r["reference"]), words(r[side])) for r in unique]
        errors, sub, delete, insert = map(sum, zip(*scores))
        print(
            side,
            f"{errors}/{word_count} errors, {100 * errors / word_count:.2f}% WER",
            f"({sub} substitutions, {delete} deletions, {insert} insertions)",
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--aggregate"]:
        aggregate()
        sys.exit(0)
    if len(sys.argv) != 6:
        sys.exit("Usage: compare.py GROUP AUDIO BEFORE.jsonl AFTER.jsonl OUTPUT.csv")
    results = list(compare(sys.argv[1], *map(Path, sys.argv[2:5])))
    print("Rows, exact before/after, edits before/after, better, worse")
    print("overall", totals(results))
    for row in results:
        for side in ("before", "after"):
            if row[side + "_failure"]:
                print(side, row["name"], row[side + "_failure"])
    for kind in sorted({row["kind"] for row in results}):
        print(kind, totals([r for r in results if r["kind"] == kind]))
    with Path(sys.argv[5]).open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
