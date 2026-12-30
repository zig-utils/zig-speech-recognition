"""Verify caller-selected decoding modes and the alignment of accepted readings."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from controls import FOCUS
from boundaries import HASHES, capture, inputs, model
from quiet import unchanged


def timed(exe, path, *flags):
    result = json.loads(
        subprocess.check_output(
            [
                exe,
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
    return [(s["text"], s["start"], s["end"], s["words"]) for s in result["segments"]]


def main(cp, before, after, folder):
    if hashlib.sha256(model.read_bytes()).hexdigest() != HASHES[cp]:
        raise ValueError("Wrong model")
    out = folder / f"modes-{cp}"
    out.mkdir(exist_ok=True, parents=True)
    targets = set(FOCUS) | {"5683-32866-0000", "4970-29095-0000"}
    clips = [c for group in inputs(cp, folder).values() for c in group if c[0] in targets]
    if len(clips) != len(targets):
        raise ValueError("Missing examples")
    common = ["--word-timestamps"]
    default = capture(after, clips, out / "default", common)
    revised = {c[0] for c, r in zip(clips, default, strict=True) if r["context_revisions"]}
    if revised != (
        targets - {"4970-29095-0000"} if cp == "q5" else targets - {"4970-29095-0000", FOCUS[1]}
    ):
        raise ValueError(revised)
    for i, flags in enumerate(
        [
            ["--beam-size", "1"],
            ["--beam-size", "2"],
            ["--beam-size", "3"],
            ["--without-timestamps"],
            ["--diarize"],
            ["--best-of", "2"],
            ["--hotword", "lighthouse"],
            ["--hotword", "Irene,Matilda"],
            ["--prompt", "A reading."],
        ]
    ):
        a = capture(before, clips, out / f"old-{i}", common + flags)
        b = capture(after, clips, out / f"new-{i}", common + flags)
        unchanged(clips, a, b)
    zero = capture(
        after, clips, out / "zero", common + ["--hotword", "lighthouse", "--hotword-boost", "0"]
    )
    unchanged(clips, default, zero)
    for key, _, path, _ in clips:
        if key in revised and timed(after, path) != timed(
            after, path, "--no-dynamic-ctx", "--beam-size", "2"
        ):
            raise ValueError(f"Wrong word times for {key}")
    print(cp, "nine settings, zero boost and", len(revised), "independent alignments passed")


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
