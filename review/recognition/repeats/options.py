"""Compare caller-selected modes on clips where default recovery changes the words."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

from pairs import measure, words
from sweep import MODEL


def decode(exe, model, audio, args, reference):
    output = subprocess.run(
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
            *args,
            audio,
        ],
        check=True,
        capture_output=True,
        timeout=90,
    )
    record = json.loads(output.stdout)
    score = measure(record, words(reference))
    stats = record["timings"]
    windows = stats["windows"]
    return (
        score,
        record["segments"],
        windows["decoded_samples"],
        windows["retry_count"],
        stats["joint_searches"],
        stats["low_confidence_windows"],
    )


def check(before, after, model, folder):
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL:
        raise ValueError("Unexpected model")
    with Path(__file__).with_name("pairs.csv").open() as table:
        recordings = {row["voice"] + row["word"]: row for row in csv.DictReader(table)}
    options = [
        ["--beam-size", "1"],
        ["--beam-size", "3"],
        ["--prompt", "Reading."],
        ["--hotword", "lighthouse"],
        ["--diarize"],
    ]
    for stem in ("DanielStop", "KarenRight", "SamanthaRide"):
        row = recordings[stem]
        path = folder / (stem + ".wav")
        with wave.open(str(path)) as file:
            if hashlib.sha256(file.readframes(file.getnframes())).hexdigest() != row["pcmHash"]:
                raise ValueError(f"Changed audio for {stem}")
        for flags in [[], *options]:
            old, new = (
                decode(exe, model, path, flags, row["reference"]) for exe in (before, after)
            )
            if flags:
                if old != new:
                    raise ValueError(f"Caller-selected mode changed for {stem} {flags}")
            elif (old[0]["text"], new[0]["text"]) != (
                row["before_text"],
                row["after_text"],
            ) or not (old[0]["edits"] > new[0]["edits"] == 0 and new[0]["warned"]):
                raise ValueError(f"Unexpected default result for {stem}")
        print(
            f"{stem} recovered with a warning and preserved {len(options)} caller-selected results"
        )


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("Usage: options.py BEFORE AFTER MODEL AUDIO")
    check(*map(Path, sys.argv[1:]))
