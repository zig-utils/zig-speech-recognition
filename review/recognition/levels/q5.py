"""Check quiet speech at one fixed level on the second English Tiny checkpoint."""

import hashlib
from pathlib import Path
import sys

from levels import GROUPS, attenuate, capture, compare, inputs, model, write

sys.path.insert(0, "review/recognition/selection")
from compare_search import HASHES


def main():
    if len(sys.argv) != 5:
        sys.exit("Usage: q5.py BEFORE_EXE AFTER_EXE AUDIO OUTPUT")
    before, after, audio, folder = (Path(p).resolve() for p in sys.argv[1:])
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q5"]:
        sys.exit("Set ASR_MODEL to the Q5 checkpoint")
    out = folder / "q5"
    clips = {
        (g, 40): [attenuate(item, 40, out) for item in list(inputs(g, audio))[:40]] for g in GROUPS
    }
    capture(before, out, "before", clips)
    capture(after, out, "after", clips)
    write(compare(after, out, clips), folder / "q5.csv")


if __name__ == "__main__":
    main()
