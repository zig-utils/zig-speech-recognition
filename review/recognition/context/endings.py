"""Replay real endings with timed words and caller-selected search options."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "review/recognition")
sys.path.insert(0, "review/recognition/openings")
from score import measure
from real import cli, model, root, words


def transcribe(path, flags):
    result = subprocess.run(
        [
            cli,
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
        timeout=90,
    )
    return json.loads(result.stdout)


def run():
    cases = {
        "7127-75947-0017": "they said to her",
        "672-122797-0065": "is over",
        "4077-13754-0014": "of the measure",
        "1089-134686-0034": "before him went on",
    }
    with (Path(__file__).resolve().parents[1] / "tune.csv").open() as table:
        hashes = {row["id"]: row["sha"] for row in csv.DictReader(table)}
    labels = dict(line.split("\t") for line in (root / "tune.tsv").read_text().splitlines())
    for key, ending in cases.items():
        path = root / (key + ".wav")
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[key]:
            raise ValueError(f"Different audio for {key}")
        ref = words(labels[key])
        expected = words(ending)
        result = transcribe(path, [])
        stats = result["timings"]["windows"]
        if not 0 < stats["confirmed_endings"] <= stats["ending_checks"]:
            raise ValueError(f"Missing confirmation for {key}")
        score = measure(result, ref)
        if words(score["text"])[-len(expected) :] != expected or ref[-len(expected) :] != expected:
            raise ValueError(f"Incorrect ending for {key}")
        strict = transcribe(path, ["--beam-size", "1"])
        if (
            strict["timings"]["windows"]["ending_checks"]
            or measure(strict, ref)["edits"] <= score["edits"]
        ):
            raise ValueError(f"Unexpected strict result for {key}")
    for flags in [
        ["--without-timestamps"],
        ["--prompt", "Reading."],
        ["--hotword", "lighthouse"],
        ["--diarize"],
    ]:
        result = transcribe(root / "7127-75947-0017.wav", flags)
        stats = result["timings"]["windows"]
        if stats["ending_checks"] or stats["confirmed_endings"]:
            raise ValueError(f"Unexpected second reading with {flags}")
    print(f"Verified {len(cases)} timed endings and strict comparisons, plus four option checks")


def check_sample(sample, results):
    # Replay every second reading, including those that left the boundary intact.
    with Path(__file__).with_name(sample + ".csv").open() as table:
        hashes = {row["id"]: row["sha"] for row in csv.DictReader(table)}
    labels = dict(line.split("\t") for line in (root / (sample + ".tsv")).read_text().splitlines())
    if set(labels) != set(hashes):
        raise ValueError("Different recording manifest")
    checks = extensions = 0
    for line in results.read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        if hashes.pop(key) != row["sha"]:
            raise ValueError(f"Different trial for {key}")
        if not row["ending_checks"]:
            continue
        path = root / (key + ".wav")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha"]:
            raise ValueError(f"Different audio for {key}")
        result = transcribe(path, [])
        stats = result["timings"]["windows"]
        for field in ("ending_checks", "confirmed_endings"):
            if stats[field] != row[field]:
                raise ValueError(f"Different {field} for {key}")
        if words(measure(result, words(labels[key]))["text"]) != words(row["output"]):
            raise ValueError(f"Timed transcript changed for {key}")
        checks += row["ending_checks"]
        extensions += row["confirmed_endings"]
    if hashes or not checks:
        raise ValueError("Missing trials or ending checks")
    print(sample, checks, "checks,", extensions, "extensions")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    elif len(sys.argv) == 3 and sys.argv[1] in {"read", "tune", "hold", "extra"}:
        check_sample(sys.argv[1], Path(sys.argv[2]))
    else:
        sys.exit("Usage: endings.py [SAMPLE UPDATED.jsonl]")
