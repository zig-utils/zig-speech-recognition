"""Check that real occurrences of 'thank you' survive the early-end review."""

import hashlib
from pathlib import Path
import sys

from tails import HASHES, aligned, capture, compare, model, parity, totals, words, write
from challenges import challenges

THANKS = ("5683-32879-0025", "237-134500-0034", "4446-2273-0012", "5683-32879-0012")


def count_thanks(text):
    tokens = words(text)
    return sum(pair == ("thank", "you") for pair in zip(tokens, tokens[1:]))


def main(cp, before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    group = "thanks"
    clips = []
    meta = {}
    for clip, details, suffix in challenges(cp, out, THANKS, (0, 18), group):
        if suffix[:2] != ["thank", "you"] or count_thanks(clip[1]) != 1:
            raise ValueError("Expected one genuine thank you in the reference")
        clips.append(clip)
        meta[group, clip[0]] = details, suffix
    a, b = [
        capture(exe, clips, out / f"{tag}-thanks-{cp}")
        for tag, exe in (("before", before), ("after", after))
    ]
    reviewed = []
    rows = list(compare(group, clips, a, b, meta))
    for row, c, prior, current in zip(rows, clips, a, b, strict=True):
        for tag, record in (("before", prior), ("after", current)):
            row[tag + "_thanks"] = count_thanks(record["output"])
        if row["reviewed"]:
            aligned(after, c, current)
            reviewed.append(c[2])
        if row["changed"] or row["before_thanks"] != row["after_thanks"]:
            print(c[0], prior["output"], "=>", current["output"], flush=True)
    if reviewed:
        parity(reviewed)
    print(cp, totals(rows), flush=True)
    write(rows, out / f"thanks-{cp}.csv")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
