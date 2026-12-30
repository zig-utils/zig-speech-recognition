"""Rescore the repeat sweep against the previous 243 recorded settings."""

import csv
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition/openings")
from rhythm import FIELDS, MODEL, edit, key, verify, words

here = Path(__file__).resolve().parent


def compare(rows):
    with (here.parent / "openings" / "rhythm.csv").open() as f:
        previous = list(csv.DictReader(f))
    verify(previous)
    counts = Counter()
    for old, row in zip(previous, rows, strict=True):
        if key(old) != key(row) or old["pcmHash"] != row["pcmHash"] or old["group"] != row["group"]:
            raise ValueError(f"Different input for {key(old)}")
        cap = int(row["cap"])
        widths = (int(row["beam"]), int(row["expandedBeam"]))
        if min(widths) < 0 or (cap and max(widths) > cap):
            raise ValueError(f"Exceeded beam cap for {key(old)}")
        closing = "I said go" if row["word"] == "Wait" else "Please listen"
        reference = words(row["word"]) * int(row["count"]) + words(closing)
        actual = ["five" if w == "5" else w for w in words(row["text"])]
        errors = edit(reference, actual)[0]
        if int(row["edits"]) != errors or int(row["lowConfidence"]) < 0:
            raise ValueError(f"Invalid score for {key(old)}")
        before = int(old["edits"])
        counts["before"] += before
        counts["after"] += errors
        counts["better"] += errors < before
        counts["worse"] += errors > before
        counts["unwarned"] += errors > 0 and not int(row["lowConfidence"])
        counts["lost_exact"] += errors > 0 and not before
        counts["warned_correct"] += not errors and int(row["lowConfidence"]) > 0
        counts[row["group"] + "_exact"] += errors == 0
    return counts


if __name__ == "__main__":
    source = map(json.loads, Path(sys.argv[1]).read_text().splitlines())
    rows = [r for r in source if "word" in r]
    if any(r["modelHash"] != MODEL for r in rows):
        raise ValueError("Different checkpoint")
    print(compare(rows))
    with Path(sys.argv[2]).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
