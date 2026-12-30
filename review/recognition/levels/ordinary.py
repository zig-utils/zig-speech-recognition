"""Verify the original-level Q8 baseline, including timing and decoder decisions."""

import hashlib
from pathlib import Path
import sys

sys.path.insert(0, "review/recognition/selection")
from compare_search import MODEL, SAMPLES, capture, local, manifest, model, table


def verify(group, audio, previous, current):
    frozen = table(Path(__file__).resolve().parent.parent / "selection" / "q8.csv")
    expected = [row for row in frozen if row["group"] == group]
    clips = manifest(group, audio)
    count = 0
    errors = 0
    for (key, _, _, digest), ref, a, b in zip(clips, expected, previous, current, strict=True):
        if (
            key != ref["id"]
            or key != a["id"]
            or digest != ref["sha"]
            or digest != a["sha"]
            or int(ref["words"]) != a["words"]
            or a["failed"]
            or a["edits"] != sum(int(ref["after_" + k]) for k in ("sub", "del", "ins"))
        ):
            raise ValueError(f"Unexpected reference for {key}")
        if (
            b["quiet_regions"]
            or b["level_scratch_bytes"]
            or any(b.get(k) != value for k, value in a.items() if k != "time")
        ):
            raise ValueError(f"Unexpected change at original level for {key}")
        count += 1
        errors += b["edits"]
    print(group, count, errors, flush=True)
    return count, errors


def main():
    if len(sys.argv) != 5:
        sys.exit("Usage: ordinary.py BEFORE_EXE AFTER_EXE AUDIO OUTPUT")
    before, after, audio, out = (Path(p).resolve() for p in sys.argv[1:])
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL:
        sys.exit("Expected Tiny English Q8")
    out.mkdir(parents=True, exist_ok=True)
    for group in SAMPLES:
        old, new = [out / f"ordinary-{side}-{group}.jsonl" for side in ("before", "after")]
        capture(before, group, audio, old)
        capture(after, group, audio, new)
        verify(group, audio, local(old), local(new))


if __name__ == "__main__":
    main()
