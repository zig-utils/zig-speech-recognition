"""Replay changed contexts with per-word alignment and verify caller choices."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from context import HASHES, SAMPLES, capture, model, recordings
from compare_search import table
from quiet import unchanged


def interfaces(csv):
    rows = table(csv)
    cp = csv.stem
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong checkpoint")
    paths = []
    for group in SAMPLES:
        clips = recordings(group, csv.parent)
        for clip, row in zip(clips, (r for r in rows if r["group"] == group), strict=True):
            if row["id"] != clip[0] or row["sha"] != clip[3]:
                raise ValueError(clip[0])
            if int(row["context_revisions"]):
                paths.append(clip[2])
    if len(rows) != 873 or not paths:
        raise ValueError("Missing measurements")
    parity(paths)


def parity(paths):
    env = {**os.environ, "ASR_PARITY_NORMALIZE": "0"}
    env.pop("ASR_PARITY_NAMES", None)
    subprocess.run(
        ["bun", "tests/recognition-parity.ts", model, *paths],
        check=True,
        env=env,
    )


def controls(before, after, out):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES["q8"]:
        raise ValueError("Use Q8 for the controls")
    out.mkdir(exist_ok=True, parents=True)
    ids = {"8463-294828-0008", "237-134500-0027", "4992-23283-0003", "1995-1836-0011"}
    clips = [c for c in recordings("tune", out) if c[0] in ids]
    if len(clips) != len(ids):
        raise ValueError("Invalid selection")
    ordinary = capture(after, clips, out / "ordinary", ["--word-timestamps"])
    if not any(r["context_revisions"] for r in ordinary):
        raise ValueError("Expected at least one full context revision")
    for i, flags in enumerate(
        [
            ["--no-dynamic-ctx"],
            ["--beam-size", "1"],
            ["--beam-size", "2"],
            ["--without-timestamps"],
            ["--prompt", "A passage."],
            ["--best-of", "2"],
            ["--diarize"],
            ["--hotword", "lighthouse"],
            ["--hotword", "Laurence,Isabel"],
        ]
    ):
        options = ["--word-timestamps", *flags]
        a = capture(before, clips, out / f"old-{i}", options)
        b = capture(after, clips, out / f"new-{i}", options)
        unchanged(clips, a, b)
        if any(r["context_checks"] for r in b):
            raise ValueError(flags)
    zero = capture(
        after,
        clips,
        out / "zero",
        ["--word-timestamps", "--hotword", "Isabel,Laurence", "--hotword-boost", "0"],
    )
    unchanged(clips, ordinary, zero)

    # A fresh full-context decode has its own KV cache. On these
    # single-window revisions its time intervals should be identical.
    def timed(path, *flags):
        data = json.loads(
            subprocess.check_output(
                [
                    after,
                    "transcribe",
                    "-m",
                    model,
                    "-t",
                    "4",
                    "-f",
                    "verbose_json",
                    "--word-timestamps",
                    *flags,
                    path,
                ],
                timeout=120,
            )
        )
        return [(s["text"], s["start"], s["end"], s["words"]) for s in data["segments"]]

    for c, r in zip(clips, ordinary, strict=True):
        if r["context_revisions"] and timed(c[2]) != timed(
            c[2], "--no-dynamic-ctx", "--beam-size", "2"
        ):
            raise ValueError(f"Unexpected alignment for {c[0]}")
    print(
        "Checked four inputs, nine opt-outs, zero boost and",
        sum(r["context_revisions"] for r in ordinary),
        "full-context alignments",
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        interfaces(Path(sys.argv[1]))
    else:
        controls(*map(Path, sys.argv[1:]))
