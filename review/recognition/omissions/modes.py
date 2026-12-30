"""Compare opt-outs and caller settings at a late and an early timestamp."""

from pathlib import Path
import sys
import hashlib

from boundaries import HASHES, capture, model, recordings
from quiet import unchanged


def main(before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q8"]:
        raise ValueError("Use Q8")
    out.mkdir(exist_ok=True, parents=True)
    ids = {"6930-81414-0008", "672-122797-0012"}
    clips = [c for c in recordings("tune", out) if c[0] in ids]
    if len(clips) != 2:
        raise ValueError("Expected both sentence types")
    common = ["--word-timestamps"]
    baseline = capture(after, clips, out / "default", common)
    if (
        sum(r["continued_endings"] for r in baseline) != 1
        or sum(r["resumed_phrases"] for r in baseline) != 1
    ):
        raise ValueError("Expected one adjustment of each kind")
    for i, mode in enumerate(
        [
            ["--beam-size", "1"],
            ["--beam-size", "2"],
            ["--beam-size", "3"],
            ["--without-timestamps"],
            ["--diarize"],
            ["--best-of", "2"],
            ["--hotword", "lighthouse"],
            ["--hotword", "Hector,Calvin"],
            ["--prompt", "A reading."],
        ]
    ):
        options = common + mode
        old = capture(before, clips, out / f"before-{i}", options)
        new = capture(after, clips, out / f"after-{i}", options)
        unchanged(clips, old, new)
        if any(r["boundary_checks"] for r in new):
            raise ValueError(mode)
    zero = capture(
        after, clips, out / "zero", common + ["--hotword", "lighthouse", "--hotword-boost", "0"]
    )
    unchanged(clips, baseline, zero)
    print("Both adjustments, nine opt-outs and zero boost passed")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
