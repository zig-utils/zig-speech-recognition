"""Match each binding run to the paired commands by voice, target and raw PCM."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

from sweep import MODEL, edit, words


def collect(pairs, records):
    by_name = {}
    for record in records:
        name = record["name"]
        if name in by_name or record["modelHash"] != MODEL:
            raise ValueError(f"Duplicate output or unexpected model for {name}")
        by_name[name] = record
    for pair in pairs:
        name = pair["voice"] + pair["word"] + ".wav"
        item = by_name.pop(name, None)
        if not item or item["pcmHash"] != pair["pcmHash"]:
            raise ValueError(f"Missing or changed input for {name}")
        row = dict(name=name, pcmHash=item["pcmHash"])
        for mode in ("offline", "live"):
            row[mode] = item[mode]
            row[mode + "_edits"] = edit(words(pair["reference"]), words(item[mode]))[0]
        yield row
    if by_name:
        raise ValueError(f"Unexpected inputs {list(by_name)}")


def summarize(pairs, rows, side="after"):
    counts = Counter()
    for pair, row in zip(pairs, rows, strict=True):
        counts["cli_diff"] += words(row["offline"]) != words(pair[side + "_text"])
        for mode in ("offline", "live"):
            errors = int(row[mode + "_edits"])
            counts[mode + "_exact"] += errors == 0
            counts[mode + "_edits"] += errors
        delta = int(row["live_edits"]) - int(row["offline_edits"])
        counts["live_better"] += delta < 0
        counts["offline_better"] += delta > 0
    return counts


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] != "--before"):
        sys.exit("Usage: bindings.py BINDINGS.jsonl OUTPUT.csv [--before]")
    side = "before" if len(sys.argv) == 4 else "after"
    with Path(__file__).with_name("pairs.csv").open() as source:
        pairs = list(csv.DictReader(source))
    with Path(sys.argv[1]).open() as source:
        results = list(collect(pairs, map(json.loads, source)))
    print(summarize(pairs, results, side))
    with Path(sys.argv[2]).open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
