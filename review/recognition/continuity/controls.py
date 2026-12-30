"""Exercise disabled hints, automatic review and caller-selected modes."""

from pathlib import Path
import sys

from names import NAMES, items, capture
from quiet import unchanged


def main(old, new, out):
    selected = {"1272-128104-0001", "1272-141231-0003", "237-134500-0029", "672-122797-0049"}
    clips = [c for g in ("read", "tune") for c in items(g, 0, out) if c[0] in selected]
    if {c[0] for c in clips} != selected:
        raise ValueError("Missing control")
    out.mkdir(exist_ok=True, parents=True)
    hints = ["--hotword", NAMES["read"]]

    def record(exe, key, options):
        return capture(exe, clips, out / key, ["--word-timestamps", *options])

    baseline = record(old, "plain-before", [])
    plain = record(new, "plain-after", [])
    unchanged(clips, baseline, plain)
    for index, vocab in enumerate([hints, ["--hotword", "stop,resume"]]):
        zero = record(new, f"zero-{index}", [*vocab, "--hotword-boost", "0"])
        unchanged(clips, plain, zero)
    names = record(new, "names", hints)
    if not any(r["spelling_revisions"] and r["warning"] for r in names):
        raise ValueError("Expected a warned spelling change")
    modes = [
        [*hints, "--beam-size", "1"],
        [*hints, "--beam-size", "2"],
        [*hints, "--without-timestamps"],
        [*hints, "--prompt", "Good morning."],
        [*hints, "--best-of", "2"],
        [*hints, "--diarize"],
        ["--hotword", "Leighton"],
        ["--hotword", "stop,resume"],
        ["--hotword", "Harry Quilter,Brion"],
    ]
    for i, opts in enumerate(modes):
        a = record(old, f"before-control-{i}", opts)
        b = record(new, f"after-control-{i}", opts)
        unchanged(clips, a, b)
        if any(r["spelling_checks"] for r in b):
            raise ValueError(opts)
    print(f"Checked {len(clips)} recordings, zero boost and {len(modes)} opt-outs")


if __name__ == "__main__":
    main(*(Path(s).resolve() for s in sys.argv[1:]))
