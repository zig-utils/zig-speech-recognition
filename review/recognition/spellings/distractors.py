"""Check the effect of deliberately wrong hints near correctly spelled words."""

from pathlib import Path
import hashlib
import sys

sys.path.insert(0, "review/recognition/continuity")
from names import HASHES, capture, items, compare, controls, report, model, write
from levels import words
from transfer import batches

# Each list is fixed for a group. Select clips by reference alone.
PAIRS = {
    "read": {
        "Harry": "Barry",
        "Frederick": "Fredrick",
        "Quilter": "Quiltere",
        "Shaggy": "Shagley",
        "Ruskin": "Riskin",
        "Collier": "Collyer",
        "Betsy": "Betty",
    },
    "tune": {
        "Edison": "Eddison",
        "Hester": "Lester",
        "Robin": "Robyn",
        "Pearl": "Pearce",
        "Captain": "Caplan",
        "Jasper": "Casper",
    },
    "hold": {
        "Silvia": "Sylvia",
        "Turner": "Tanner",
        "Douglas": "Douglass",
        "Griffin": "Griffith",
        "Martha": "Marta",
        "Montrose": "Montross",
    },
}


def samples(output, additional):
    if additional:
        for group in ("fresh", "extra"):
            for g, recordings in batches(group, output):
                yield g, group, recordings
    else:
        for g in PAIRS:
            yield g, "main", items(g, 0, output)


def main(before, after, output, additional=False):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q8"]:
        raise ValueError("Expected the Q8 model")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for group, tag, recordings in samples(output, additional):
        pairs = PAIRS[group]
        terms = {w.lower() for w in pairs}
        clips = [c for c in recordings if terms.intersection(words(c[1]))]
        if not clips:
            continue
        flags = ["--hotword", ",".join(pairs.values())]
        a = capture(before, clips, output / f"old-wrong-{tag}-{group}", flags)
        b = capture(after, clips, output / f"new-wrong-{tag}-{group}", flags)
        batch = list(compare(group, clips, a, b, hints=flags[1]))
        if any(r["names"] for r in batch):
            raise ValueError("A distractor is present in the reference")
        controls(after, group, clips, batch, b, hints=flags[1])
        rows.extend(batch)
        print(group, report(batch), flush=True)
    write(rows, output / ("additional.csv" if additional else "distractors.csv"))
    print("Total", report(rows))


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] != "additional"):
        sys.exit("Usage: distractors.py BEFORE AFTER OUT [additional]")
    main(*map(Path, sys.argv[1:4]), additional=len(sys.argv) == 5)
