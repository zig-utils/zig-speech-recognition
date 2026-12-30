"""Alternating matched batches for timing. Use the same machine and idle load."""

from collections import Counter
import csv
import hashlib
import resource
from pathlib import Path
import sys

from compare_search import HASHES, manifest, model, run


def child_cpu_ms():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round(1000 * (usage.ru_utime + usage.ru_stime))


def main():
    before, after, audio, output = map(Path, sys.argv[1:])
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q8"]:
        raise ValueError("Time the same Q8 checkpoint as the reported comparison")
    # The first recording from each test-clean speaker, in manifest order.
    items = [r for g in ("tune", "hold") for r in manifest(g, audio)[:20]]
    if len({r[0].split("-")[0] for r in items}) != 40:
        raise ValueError("Expected one clip per speaker")
    for exe in (before, after):
        list(run(exe, "auto", items[:2]))
    seen = {}
    results = []
    for trial in range(4):
        for exe in (before, after) if trial % 2 == 0 else (after, before):
            counts = Counter()
            cpu_start = child_cpu_ms()
            for row in run(exe, "auto", items):
                key = exe, row["id"]
                state = (row["sha"], row["output"], row["lexical_checks"], row["lexical_revisions"])
                if seen.setdefault(key, state) != state or row["failed"]:
                    raise ValueError(f"Unstable or failed timing case {key}")
                for field in ("time", "duration_ms", "lexical_checks", "lexical_revisions"):
                    counts[field] += row[field]
            counts["cpu_ms"] = child_cpu_ms() - cpu_start
            results.append(
                dict(trial=trial, build="before" if exe == before else "after", **counts)
            )
            print(results[-1], flush=True)
    with output.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(results)


if __name__ == "__main__":
    main()
