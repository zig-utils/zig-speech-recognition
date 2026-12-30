"""Score paired CLI runs on synthetic openings, including all decode failures."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

from fixtures import plans, select

sys.path.insert(0, "review/recognition")
from real import edit, words  # noqa: E402

sides = ("base", "final")


def read_side(root, side, names):
    failures = set(
        re.findall(
            r"(case[0-9]+)\.wav \(transcribe\) LowQualityTranscript",
            (root / (side + ".trace")).read_text(),
        )
    )
    files = {f.stem for f in (root / side).glob("*.json")}
    if failures & files or failures | files != names:
        raise ValueError(f"Missing, stale or unsupported output in {side}")
    rows = {key: None for key in failures}
    for key in files:
        rows[key] = json.loads((root / side / (key + ".json")).read_text())
    return rows


def measure(result, ref):
    if result is None:
        # A failed request has no usable hypothesis. Score all words as deletions.
        return dict(failed=1, text="", edits=len(ref), sub=0, delete=len(ref), insert=0, warned="")
    last = 0
    for seg in result["segments"]:
        if not last <= seg["start"] <= seg["end"] <= result["duration"] + 0.001:
            raise ValueError("Invalid caption order or duration")
        last = seg["start"]
        for w in seg.get("words", []):
            if not last <= w["start"] <= w["end"] <= seg["end"]:
                raise ValueError("Invalid word timing")
            last = w["end"]
        last = seg["end"]
    text = result["text"]
    hyp = words(text)
    if hyp != words(" ".join(s["text"] for s in result["segments"])):
        raise ValueError("Transcript differs from captions")
    if hyp != words(" ".join(w["word"] for s in result["segments"] for w in s.get("words", []))):
        raise ValueError("Transcript differs from timed words")
    cost, sub, delete, insert = edit(ref, hyp)
    return dict(
        failed=0,
        text=text,
        edits=cost,
        sub=sub,
        delete=delete,
        insert=insert,
        warned=int(result["timings"]["low_confidence_windows"] > 0),
    )


def collect(root, plan=plans):
    data = json.loads((root / "audio/cases.json").read_text())
    names = {row["name"] for row in data}
    expected_cases = list(plan())
    if len(names) != len(expected_cases) or len({row["sha"] for row in data}) != len(
        expected_cases
    ):
        raise ValueError("Incomplete or duplicate cases")
    results = {key: read_side(root, key, names) for key in sides}
    records = []
    for i, (expected, item) in enumerate(zip(expected_cases, data, strict=True)):
        name = item["name"]
        if (
            name != f"case{i:03}"
            or tuple(item[k] for k in ("voice", "word", "count", "kind", "text")) != expected
        ):
            raise ValueError(name)
        if (
            hashlib.sha256((root / "audio" / (name + ".wav")).read_bytes()).hexdigest()
            != item["sha"]
        ):
            raise ValueError(name)
        row = dict(item)
        for side in sides:
            try:
                stats = measure(results[side][name], words(row["text"]))
            except ValueError as exc:
                raise ValueError(f"{side} {name}") from exc
            row.update({side + "_" + k: v for k, v in stats.items()})
        records.append(row)
    return records


def totals(rows, side):
    key = side + "_"
    return (
        sum(int(r[key + "edits"]) == 0 for r in rows),
        sum(int(r[key + "edits"]) for r in rows),
        sum(int(r[key + "failed"]) for r in rows),
        sum(int(r[key + "edits"]) != 0 and str(r[key + "warned"]) == "0" for r in rows),
    )


def summarize(rows):
    print("Group, cases, (exact, errors, failures, unflagged misses) before and after")
    for kind in ["all", *dict.fromkeys(r["kind"] for r in rows)]:
        group = [r for r in rows if kind == "all" or r["kind"] == kind]
        print(kind, len(group), *(totals(group, side) for side in sides))
    print(
        "Lost exact matches",
        [r["name"] for r in rows if not int(r["base_edits"]) and int(r["final_edits"])],
    )


if __name__ == "__main__":
    records = collect(Path(sys.argv[1]), select(sys.argv[3:]))
    summarize(records)
    with Path(sys.argv[2]).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
