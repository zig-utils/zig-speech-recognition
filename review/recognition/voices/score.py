"""Validate the matched speaker trials. Run from the repository root."""

import csv
import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

modes = ["return", "new", "choice"]


def read_trials(path):
    trials = {}
    with path.open() as source:
        for row in csv.reader(source):
            split, index, shift, mode, expected, actual, flagged = map(int, row)
            key = (split, index, shift, mode)
            if key in trials or not (
                split in range(2)
                and index in range(160)
                and shift in range(1, 8)
                and mode in range(3)
            ):
                raise ValueError(key)
            if expected != (int((index + shift) % 2 == 0) if mode == 2 else mode):
                raise ValueError("Unexpected reference speaker")
            if actual not in range(3 if mode == 2 else 2):
                raise ValueError("Unassigned or invalid speaker")
            if flagged not in (0, 1):
                raise ValueError("Invalid ambiguity count")
            outcome = "correct" if actual == expected else ("new" if actual == 2 else "wrong")
            trials[key] = outcome, flagged
    if len(trials) != 6720:
        raise ValueError("Incomplete speaker comparisons")
    return trials


def human(work, dest):
    before, after = [read_trials(work / name) for name in ("initial.csv", "final.csv")]
    summary = {}
    for split, name in enumerate(("tune", "hold")):
        summary[name] = {}
        for mode, trial in enumerate(modes):
            keys = [key for key in before if key[0] == split and key[3] == mode]
            counts = Counter(f"{before[k][0]}_to_{after[k][0]}" for k in keys)
            changed = [k for k in keys if before[k][0] != after[k][0]]
            summary[name][trial] = {
                "transitions": dict(sorted(counts.items())),
                "changed": len(changed),
                "changed_and_flagged": sum(after[k][1] for k in changed),
                "flagged_before": sum(before[k][1] for k in keys),
                "flagged_after": sum(after[k][1] for k in keys),
            }
    (dest / "replies.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def pattern(ids):
    labels = {}
    return "".join(str(labels.setdefault(x, len(labels))) if x is not None else "-" for x in ids)


def assign(segments, parts):
    labels = []
    for _, start, end in parts:
        # Use the caption with the greatest overlap for each input turn.
        # Do not assign a speaker from an unrelated caption across a gap.
        def overlap(s):
            return min(s["end"] * 1000, end) - max(s["start"] * 1000, start)

        best = max(segments, key=overlap, default=None)
        labels.append(best.get("speaker") if best and overlap(best) > 0 else None)
    return pattern(labels)


def errors(expected, actual):
    missed = joined = unknown = 0
    for i, j in itertools.combinations(range(len(expected)), 2):
        if "-" in (actual[i], actual[j]):
            unknown += 1
        elif expected[i] == expected[j]:
            missed += actual[i] != actual[j]
        else:
            joined += actual[i] == actual[j]
    return [int(expected == actual), missed, joined, unknown]


def synthetic(work, dest, group, expected_size, current_dir="final"):
    mixtures = json.loads((work / (group + ".json")).read_text())
    if len(mixtures) != expected_size or len({v["wav"] for v in mixtures.values()}) != len(
        mixtures
    ):
        raise ValueError("Duplicate or missing mixtures")
    rows = []
    for key, fixture in mixtures.items():
        audio = (work / (key + ".wav")).read_bytes()
        if hashlib.sha256(audio).hexdigest() != fixture["wav"]:
            raise ValueError(key)
        parts = fixture["turns"]
        expected = pattern([v for v, _, _ in parts])
        a, b = [
            json.loads((work / name / (key + ".json")).read_text())
            for name in ("base", current_dir)
        ]
        prior, current = [assign(row["segments"], parts) for row in (a, b)]
        rows.append(
            [
                key,
                fixture["wav"],
                expected,
                prior,
                current,
                int(a["text"] != b["text"]),
                a["speaker_stats"]["ambiguous_windows"],
                b["speaker_stats"]["ambiguous_windows"],
            ]
        )
    with (dest / (group + ".csv")).open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "clip",
                "wav",
                "reference",
                "before",
                "after",
                "text_changed",
                "ambiguous_before",
                "ambiguous_after",
            ]
        )
        writer.writerows(rows)
    print(group, "exact patterns, missed returns, false joins, unassigned pairs")
    for idx in [3, 4]:
        print([sum(v) for v in zip(*(errors(row[2], row[idx]) for row in rows))])
    print("transcript changes", sum(row[5] for row in rows))


if __name__ == "__main__":
    work, dest = map(Path, sys.argv[1:])
    dest.mkdir(exist_ok=True, parents=True)
    human(work, dest)
    synthetic(work, dest, "mixtures", 60)
    synthetic(work, dest, "repeated", 5)
