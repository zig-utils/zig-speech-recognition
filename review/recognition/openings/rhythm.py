"""Validate the extended rhythm sweep and compare the original 57 inputs."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "review/recognition")
from real import edit, words  # noqa: E402

FIELDS = [
    "voice",
    "word",
    "count",
    "tempo",
    "gain",
    "pad",
    "cap",
    "pcmHash",
    "group",
    "text",
    "edits",
    "lowConfidence",
    "beam",
    "expandedBeam",
]
MODEL = "5bc2b3860aa151a4c6e7bb095e1fcce7cf12c7b020ca08dcec0c6d018bb7dd94"


def key(row):
    return tuple(str(row[k]) for k in FIELDS[:7])


def verify(rows):
    original = Path("review/round13/after/rhythm.jsonl")
    old = {key(r): r for r in map(json.loads, original.read_text().splitlines()) if "word" in r}
    seen = set()
    counts = Counter()
    for row in rows:
        idx = key(row)
        if idx in seen or len(row["pcmHash"]) != 64:
            raise ValueError(idx)
        seen.add(idx)
        if idx in old:
            base = old.pop(idx)
            if base["pcmHash"] != row["pcmHash"] or base["text"] != row["text"]:
                raise ValueError(f"Changed original trial {idx}")
        cap = int(row["cap"])
        if cap and max(int(row["beam"]), int(row["expandedBeam"])) > cap:
            raise ValueError(f"Exceeded search cap {idx}")
        ordinary = (
            cap == 0 and int(row["pad"]) == 0 and float(row["gain"]) == float(row["tempo"]) == 1
        )
        group = "ordinary" if ordinary else "stress"
        tail = "I said go" if row["word"] == "Wait" else "Please listen"
        ref = words(row["word"]) * int(row["count"]) + words(tail)
        hyp = ["five" if w == "5" else w for w in words(row["text"])]
        errors = edit(ref, hyp)[0]
        if errors != int(row["edits"]) or row["group"] != group:
            raise ValueError(f"Invalid score {idx}")
        counts[group] += 1
        counts[group + "_exact"] += errors == 0
        counts[group + "_unwarned"] += errors != 0 and int(row["lowConfidence"]) == 0
    if old or (counts["ordinary"], counts["stress"]) != (42, 201):
        raise ValueError("Incomplete sweep")
    return counts


if __name__ == "__main__":
    records = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    rows = [r for r in records if "word" in r]
    if any(r["modelHash"] != MODEL for r in rows):
        raise ValueError("Unexpected model")
    print(verify(rows))
    with Path(sys.argv[2]).open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
