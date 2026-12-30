"""Reverse the build order across two trials of the same 40 recordings."""

from pathlib import Path
import hashlib
import sys

from context import HASHES, capture, model, recordings, write
from cost import child_cpu_ms


def main(before, after, output):
    if (
        before.resolve() == after.resolve()
        or hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q8"]
    ):
        raise ValueError("Expected a pair of builds and the Q8 checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    clips = [c for g in ("tune", "hold") for c in recordings(g, output.parent)[:20]]
    if len({c[0].split("-")[0] for c in clips}) != 40:
        raise ValueError("Expected a recording from each speaker")
    path = output.parent / "warmup.jsonl"
    for exe in (before, after):
        capture(exe, clips[:2], path)
    measured = []
    baseline = {}
    for trial, pair in enumerate(((before, after), (after, before))):
        for exe in pair:
            build = "before" if exe == before else "after"
            started = child_cpu_ms()
            result = capture(exe, clips, output.parent / f"cost-{build}-{trial}")
            cpu = child_cpu_ms() - started
            state = [{k: v for k, v in r.items() if k != "time"} for r in result]
            if (
                len(result) != 40
                or any(r["failed"] for r in result)
                or state != baseline.setdefault(build, state)
            ):
                raise ValueError("Unstable or incomplete timing results")
            row = dict(trial=trial, build=build, cpu_ms=cpu)
            for k in (
                "time",
                "duration_ms",
                "edits",
                "decoded",
                "context_checks",
                "context_revisions",
            ):
                row[k] = sum(r[k] for r in result)
            measured.append(row)
            print(row, flush=True)
    write(measured, output)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
