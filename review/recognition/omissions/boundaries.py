"""Evaluate speech on both sides of uncertain caption boundaries."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, "review/recognition/contextual")
from context import (
    HASHES,
    SAMPLES,
    capture,
    load,
    measure,
    model,
    paired,
    recordings,
    summarize,
    words,
    write,
)
from compare_search import table
from verify import parity

PREVIOUS = Path(__file__).resolve().parents[1] / "contextual"
COUNTERS = ("boundary_checks", "continued_endings", "resumed_phrases")


def inputs(cp, out):
    groups = {g: recordings(g, out) for g in SAMPLES}
    root = out / "short"
    labels = (root / "short.tsv").read_text().splitlines()
    groups["short"] = []
    for line in labels:
        key, label = line.split("\t")
        path = root / f"{key}.wav"
        groups["short"].append((key, label, path, hashlib.sha256(path.read_bytes()).hexdigest()))
    reference = table(PREVIOUS / f"{cp}.csv") + table(PREVIOUS / f"short-{cp}.csv")
    expected = [(r["group"], r["id"], int(r["words"]), r["sha"]) for r in reference]
    actual = [
        (g, k, len(words(label)), digest)
        for g, items in groups.items()
        for k, label, _, digest in items
    ]
    if actual != expected or len(actual) != 1145:
        raise ValueError("Wrong audio or reference")
    return groups


def compare(group, clips, prior, current):
    for row, clip, a, b in zip(
        paired(group, clips, prior, current), clips, prior, current, strict=True
    ):
        key = clip[0]
        checks, continued, resumed = (b.get(k, 0) for k in COUNTERS)
        if min(continued, resumed) < 0 or 2 * continued + resumed > checks:
            raise ValueError(f"Invalid boundary counters for {key}")
        if not (continued or resumed):
            for k in (
                "output",
                "segments",
                "warning",
                "failed",
                "decoded",
                "ending_checks",
                "confirmed_endings",
                "lexical_checks",
                "lexical_revisions",
                "context_checks",
                "context_revisions",
            ):
                if a.get(k) != b.get(k):
                    raise ValueError(f"Unexplained {k} change for {key}")
        if resumed and not b["warning"]:
            raise ValueError(f"Unwarned wording change for {key}")
        row.update(
            sha=clip[3],
            boundary_checks=checks,
            continued_endings=continued,
            resumed_phrases=resumed,
        )
        row["retimed"] = int(
            [s[:2] for s in a.get("segments", [])] != [s[:2] for s in b.get("segments", [])]
        )
        for tag, r in (("before", a), ("after", b)):
            row[tag + "_warnings"] = r.get("warning", 0)
            row[tag + "_samples"] = r.get("decoded", 0)
        yield row


def totals(rows):
    t = summarize(rows)
    for k in (
        *COUNTERS,
        "retimed",
        "changed",
        "before_warnings",
        "after_warnings",
        "before_samples",
        "after_samples",
    ):
        t[k] = sum(int(r[k]) for r in rows)
    return t


def aligned(exe, clip, record):
    key, label, path, _ = clip
    data = json.loads(
        subprocess.check_output(
            [
                exe,
                "transcribe",
                "-m",
                model,
                "-t",
                "4",
                "-f",
                "verbose_json",
                "--word-timestamps",
                path,
            ],
            timeout=120,
        )
    )
    result = measure(data, words(label))
    timing = data["timings"]
    windows = timing["windows"]
    if (
        result["text"] != record["output"]
        or result["edits"] != record["edits"]
        or timing["low_confidence_windows"] != record["warning"]
        or windows["decoded_samples"] != record["decoded"]
        or any(windows[k] != record[k] for k in COUNTERS)
        or [(s["start"], s["end"]) for s in data["segments"]]
        != [(s[0], s[1]) for s in record["segments"]]
    ):
        raise ValueError(f"Word timestamps changed the result for {key}")


def evaluate(cp, before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong checkpoint")
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    changes = []
    for g, clips in inputs(cp, out).items():
        old = out / f"prior-{cp}-{g}"
        new = out / f"new-{cp}-{g}"
        a = capture(before, clips, old) if before else load(old)
        b = capture(after, clips, new) if before else load(new)
        batch = list(compare(g, clips, a, b))
        print(g, totals(batch), flush=True)
        rows.extend(batch)
        for row, clip, record in zip(batch, clips, b, strict=True):
            if row["boundary_checks"]:
                aligned(after, clip, record)
            if row["continued_endings"] or row["resumed_phrases"]:
                changes.append(clip[2])
    print("total", totals(rows), flush=True)
    if changes:
        parity(changes)
    write(rows, out / f"{cp}.csv")


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in HASHES:
        sys.exit("Usage: boundaries.py q8|q5 BEFORE AFTER OUTPUT")
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
