"""Compare segmentation and requested RMS leveling on original and attenuated samples."""

import hashlib
from pathlib import Path
import sys

from levels import MODEL, attenuate, inputs, model, paired, run, summarize, write


def collect(before, after, audio, folder, group):
    original = list(inputs(group, audio))[:40]
    quiet = [attenuate(item, 40, folder) for item in original]
    rows = []
    flags = ("--no-vad", "--normalize") if group == "tune" else ("--normalize",)
    for option in flags:
        for db, items in ((0, original), (40, quiet)):
            a, b = [list(run(exe, "auto", items, options=[option])) for exe in (before, after)]
            batch = list(paired(group, items, a, b))
            for item, prev, curr, row in zip(items, a, b, batch, strict=True):
                row.update(
                    option=option[2:],
                    attenuation_db=db,
                    sha=item[3],
                    regions=curr.get("quiet_regions", 0),
                )
                if option == "--no-vad" and (
                    row["regions"] or any(curr.get(k) != v for k, v in prev.items() if k != "time")
                ):
                    raise ValueError(f"Unexpected change without VAD for {item[0]}")
            print(option, db, summarize(batch), flush=True)
            rows.extend(batch)
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("Usage: controls.py BEFORE_EXE AFTER_EXE AUDIO OUTPUT")
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL:
        sys.exit("Expected Tiny English Q8")
    before, after, audio, folder = (Path(p).resolve() for p in sys.argv[1:])
    rows = collect(before, after, audio, folder, "tune")
    rows.extend(collect(before, after, audio, folder, "hold"))
    write(rows, folder / "controls.csv")
