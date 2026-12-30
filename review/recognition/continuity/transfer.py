"""Apply the two existing speaker-group lists to additional recordings."""

import hashlib
from pathlib import Path
import sys

from names import NAMES, HASHES, capture, items, compare, controls, report, model, write
from compare_search import manifest


def batches(group, out):
    per_group = {"fresh": 80, "extra": 160}[group]
    audio = Path("zig-out/quality1")
    sample = manifest(group, audio) if (audio / f"{group}.tsv").exists() else items(group, 0, out)
    seen = set()
    for g in ("tune", "hold"):
        speakers = {c[0].split("-")[0] for c in items(g, 0, out)}
        clips = [c for c in sample if c[0].split("-")[0] in speakers]
        ids = {c[0] for c in clips}
        if len(ids) != per_group or len(ids) != len(clips) or not seen.isdisjoint(ids):
            raise ValueError("Unexpected transfer sample")
        seen.update(ids)
        yield g, clips
    if len(seen) != len(sample):
        raise ValueError("Unassigned recordings")


def main(before, after, out, group="fresh"):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q8"]:
        raise ValueError("Expected the Q8 model")
    out.mkdir(exist_ok=True, parents=True)
    tag = "transfer" if group == "fresh" else group
    rows = []
    for g, clips in batches(group, out):
        flags = ["--hotword", NAMES[g]]
        a = capture(before, clips, out / f"prior-{tag}-{g}", flags)
        b = capture(after, clips, out / f"new-{tag}-{g}", flags)
        batch = list(compare(g, clips, a, b))
        controls(after, g, clips, batch, b)
        rows.extend(batch)
        print(g, report(batch), flush=True)
    write(rows, out / f"{tag}.csv")
    print("Total", report(rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), *sys.argv[4:])
