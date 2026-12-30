"""Validate paired trials, write a transcript-free result table, summarize it."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from real import edit, words

fields = ("sub", "delete", "insert", "decoded")
columns = ["id", "sha", "words"] + [
    side + "_" + stat for side in ("before", "after") for stat in fields
]


def read(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["id"] in rows:
            raise ValueError(f"Duplicate trial {row['id']}")
        rows[row["id"]] = row
    return rows


def validate_timing(row):
    duration = row["duration_ms"]
    last = 0.0
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid duration {row['id']}")
    for start, end, *_ in row["segments"]:
        # The CLI emits seconds with millisecond precision.
        if not last <= start <= end <= (duration + 1) / 1000:
            raise ValueError(f"Overlapping or unbounded caption {row['id']}")
        last = end


def collect(manifest, before, after, dest):
    items = [line.split("\t") for line in manifest.read_text().splitlines()]
    a, b = read(before), read(after)
    if not items or len(a) != len(items) or set(a) != set(b) or set(a) != {key for key, _ in items}:
        raise ValueError("Unmatched inputs")
    results = []
    for key, label in items:
        audio = manifest.parent / (key + ".wav")
        digest = hashlib.sha256(audio.read_bytes()).hexdigest()
        ref = words(label)
        pair = [key, digest, len(ref)]
        for row in (a[key], b[key]):
            validate_timing(row)
            if row["sha"] != digest or row["words"] != len(ref):
                raise ValueError(f"Mismatched audio or word count {key}")
            score = edit(ref, words(row["output"]))
            if score != tuple(row[k] for k in ("edits", "sub", "delete", "insert")):
                raise ValueError(f"Incorrect score {key}")
            pair.extend(row[f] for f in fields)
        results.append(pair)
    with dest.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(results)


def summarize(path):
    totals = Counter()
    speakers = Counter()
    seen = set()
    with path.open() as src:
        reader = csv.DictReader(src)
        if reader.fieldnames != columns:
            raise ValueError(path)
        for row in reader:
            key = row["id"]
            if key in seen or len(bytes.fromhex(row["sha"])) != 32:
                raise ValueError(key)
            seen.add(key)
            values = {name: int(row[name]) for name in columns[2:]}
            if min(values.values()) < 0 or not values["words"]:
                raise ValueError(key)
            totals.update(values)
            counts = []
            for side in ("before", "after"):
                s, d, i = (values[side + "_" + k] for k in fields[:3])
                if s + d > values["words"]:
                    raise ValueError(key)
                counts.append(s + d + i)
                totals[side + "_exact"] += int(not counts[-1])
                totals[side + "_errors"] += counts[-1]
            delta = counts[1] - counts[0]
            speakers[key.split("-")[0]] += delta
            totals["better" if delta < 0 else "worse" if delta > 0 else "tied"] += 1
    for side in ("before", "after"):
        totals[side + "_wer"] = round(totals[side + "_errors"] * 100 / totals["words"], 3)
    totals.update(
        clips=len(seen),
        speakers=len(speakers),
        speakers_better=sum(d < 0 for d in speakers.values()),
        speakers_worse=sum(d > 0 for d in speakers.values()),
    )
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--collect", type=Path, nargs=3, metavar=("MANIFEST", "BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.collect:
        collect(*args.collect, args.csv)
    print(json.dumps(summarize(args.csv), sort_keys=True))
