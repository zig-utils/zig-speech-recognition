"""Alternate the same hinted files and check stable results before timing."""

from pathlib import Path
import sys
import hashlib

from names import NAMES, items, HASHES, model, write
from quiet import run
from cost import child_cpu_ms


def main(before, after, output):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q8"] or before == after:
        raise ValueError("Expected two executables and the Tiny English Q8 model")
    # Manifest order cycles once through the 20 speakers of each group.
    clips = {g: items(g, 0, output.parent)[:20] for g in ("tune", "hold")}
    if len({r[0].split("-")[0] for group in clips.values() for r in group}) != 40:
        raise ValueError("Unexpected speaker selection")

    def batch(exe, g, n):
        return list(run(exe, "auto", clips[g][:n], options=["--hotword", NAMES[g]]))

    for exe in (before, after):
        batch(exe, "tune", 2)
    seen = {}
    results = []
    for trial in range(2):
        for exe in (before, after) if trial == 0 else (after, before):
            start = child_cpu_ms()
            rows = [r for g in clips for r in batch(exe, g, 20)]
            elapsed = child_cpu_ms() - start
            if len(rows) != 40 or any(r["failed"] for r in rows):
                raise ValueError("Incomplete timing run")
            state = [{k: v for k, v in r.items() if k != "time"} for r in rows]
            if seen.setdefault(exe, state) != state:
                raise ValueError("Unstable replay")
            result = dict(trial=trial, build="before" if exe == before else "after", cpu_ms=elapsed)
            for field in ("time", "duration_ms", "spelling_checks", "spelling_revisions", "edits"):
                result[field] = sum(r[field] for r in rows)
            results.append(result)
            print(result, flush=True)
    write(results, output)


if __name__ == "__main__":
    main(*(Path(s).resolve() for s in sys.argv[1:]))
