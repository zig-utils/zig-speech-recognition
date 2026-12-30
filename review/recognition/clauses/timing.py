"""Measure CPU time on recordings whose review counts changed, in both build orders."""

import hashlib
from pathlib import Path
import sys

from clauses import compare, totals
from boundaries import HASHES, capture, inputs, model, table, write
from cost import child_cpu_ms


def main(cp, before, after, out):
    if (
        before.resolve() == after.resolve()
        or hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]
    ):
        raise ValueError("Expected different binaries and the matching checkpoint")
    selected = [r for r in table(Path(__file__).with_name(cp + ".csv")) if int(r["reviewed"])]
    keys = {r["id"] for r in selected}
    clips = [c for g in inputs(cp, out).values() for c in g if c[0] in keys]
    if not clips or [c[0] for c in clips] != [r["id"] for r in selected]:
        raise ValueError("Mismatched timing inputs")
    for exe in (before, after):
        capture(exe, clips[:2], out / f"warmup-{cp}")
    measured = []
    baseline = {}
    for trial in range(4):
        pair = {}
        for exe in (after, before) if trial % 2 else (before, after):
            tag = "after" if exe == after else "before"
            started = child_cpu_ms()
            rows = capture(exe, clips, out / f"timed-{cp}-{tag}-{trial}")
            cpu = child_cpu_ms() - started
            state = [{k: v for k, v in r.items() if k != "time"} for r in rows]
            if any(r["failed"] for r in rows) or state != baseline.setdefault(tag, state):
                raise ValueError("Unstable timing comparison")
            pair[tag] = rows
            measured.append(
                dict(
                    trial=trial,
                    build=tag,
                    clips=len(rows),
                    cpu_ms=cpu,
                    elapsed_ms=sum(r["time"] for r in rows),
                    audio_ms=sum(r["duration_ms"] for r in rows),
                    errors=sum(r["edits"] for r in rows),
                )
            )
        checks = list(compare("timed", clips, pair["before"], pair["after"]))
        if totals(checks) != totals(selected):
            raise ValueError("Replay differs from the speech evaluation")
    write(measured, out / f"timing-{cp}.csv")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
