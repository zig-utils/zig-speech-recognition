"""Ensure the same weak sentence respects caller-selected search settings."""

import json
from pathlib import Path
import subprocess
import sys

from compare_search import manifest, model


def decode(exe, path, flags):
    p = subprocess.run(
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
        capture_output=True,
        check=True,
        timeout=120,
        text=True,
    )
    data = json.loads(p.stdout)
    timings = data["timings"]
    windows = timings["windows"]
    return (
        windows.get("lexical_checks", 0),
        windows.get("lexical_revisions", 0),
        timings["low_confidence_windows"],
        windows["decoded_samples"],
        data["text"],
        data["segments"],
    )


def main():
    before, after, audio = map(Path, sys.argv[1:])
    path = next(r[2] for r in manifest("tune", audio) if r[0] == "237-134500-0029")
    controls = [
        ["--beam-size", "1"],
        ["--beam-size", "2"],
        ["--beam-size", "3"],
        ["--without-timestamps"],
        ["--prompt", "Reading."],
        ["--hotword", "lighthouse"],
        ["--diarize"],
    ]
    for flags in controls:
        previous = decode(before, path, flags)
        current = decode(after, path, flags)
        if current[:2] != (0, 0) or previous != current:
            raise ValueError(f"Changed behavior with {flags}")
    old = decode(before, path, [])
    new = decode(after, path, [])
    if new[:2] != (2, 1) or not new[2] or old[3] != new[3] or old[4] == new[4]:
        raise ValueError("Expected a warned automatic revision with no extra audio encoding")
    print(f"Confirmed automatic revision and {len(controls)} caller-selected modes")


if __name__ == "__main__":
    main()
