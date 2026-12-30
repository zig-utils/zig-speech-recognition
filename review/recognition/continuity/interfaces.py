"""Run CLI, file and PCM comparisons for every accepted spelling change."""

import os
from pathlib import Path
import subprocess
import sys

from names import NAMES, items
from compare_search import table
from transfer import batches


def main(model, path):
    results = table(path)
    group = {"extra": "extra", "transfer": "fresh"}.get(path.stem)
    source = (
        batches(group, path.parent) if group else ((g, items(g, 0, path.parent)) for g in NAMES)
    )
    row_count = 0
    for g, recordings in source:
        hints = NAMES[g]
        group_rows = [r for r in results if r["group"] == g]
        row_count += len(recordings)
        clips = []
        for row, (key, _, audio, digest) in zip(group_rows, recordings, strict=True):
            if row["id"] != key or row["sha"] != digest:
                raise ValueError(key)
            if int(row["revisions"]):
                clips.append(audio)
        if clips:
            subprocess.run(
                ["bun", "tests/recognition-parity.ts", model, *clips],
                check=True,
                env={**os.environ, "ASR_PARITY_NAMES": hints, "ASR_PARITY_NORMALIZE": "0"},
            )
    if len(results) != row_count:
        raise ValueError("Unexpected recording count")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
