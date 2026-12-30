"""Paired CLI runs including complete failures. Run from the project root."""

import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from collections import Counter

sys.path.insert(0, "review/recognition")
sys.path.insert(0, "review/recognition/openings")
from compare import validate_timing
from real import edit, model, score, words
from rhythm import MODEL
from score import measure

HERE = Path(__file__).resolve().parent
GROUPS = ("read", "tune", "hold", "extra")
MODES = ("auto", "2", "3")


def schedule(mode):
    if mode not in MODES:
        raise ValueError(mode)
    return [] if mode == "auto" else ["--beam-size", mode]


def inputs(group, directory):
    labels = [r.split("\t") for r in (directory / (group + ".tsv")).read_text().splitlines()]
    if group == "fresh":
        # These labels and waveforms are drawn after freezing the decoder.
        if len(labels) != 160 or len({key for key, _ in labels}) != 160:
            raise ValueError("Incomplete fresh sample")
        for key, label in labels:
            path = directory / f"{key}.wav"
            yield key, label, path, hashlib.sha256(path.read_bytes()).hexdigest()
        return
    with (HERE.parent / "context" / f"{group}.csv").open() as stream:
        for (key, label), ref in zip(labels, csv.DictReader(stream), strict=True):
            if key != ref["id"] or int(ref["words"]) != len(words(label)):
                raise ValueError(f"Mismatched manifest {key}")
            path = directory / f"{key}.wav"
            if hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha"]:
                raise ValueError(f"Changed audio {key}")
            yield key, label, path, ref["sha"]


def run(exe, mode, items, *, options=()):
    for start in range(0, len(items), 32):
        batch = items[start : start + 32]
        with tempfile.TemporaryDirectory() as out:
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
                    "--output-dir",
                    out,
                    *schedule(mode),
                    *options,
                    *(r[2] for r in batch),
                ],
                capture_output=True,
                text=True,
                timeout=900,
            )
            failed = re.findall(r"([0-9-]+)\.wav \(transcribe\) LowQualityTranscript", p.stderr)
            files = {f.stem for f in Path(out).glob("*.json")}
            if (
                p.returncode != int(bool(failed))
                or len(set(failed)) != len(failed)
                or set(failed) & files
                or set(failed) | files != {r[0] for r in batch}
            ):
                raise RuntimeError(f"Unexpected batch result {p.returncode}: {p.stderr[-500:]}")
            for key, label, path, digest in batch:
                if key in failed:
                    print(f"{key} LowQualityTranscript", file=sys.stderr)
                    yield dict(id=key, sha=digest, failed=1, output="", words=len(words(label)))
                else:
                    data = json.loads((Path(out) / f"{key}.json").read_text())
                    yield dict(score(key, label, data, path), failed=0)


def paired(group, items, before, after):
    for (key, label, _, digest), a, b in zip(items, before, after, strict=True):
        ref = words(label)
        row = dict(group=group, id=key, words=len(ref))
        for side, result in (("before", a), ("after", b)):
            if (
                result["id"] != key
                or result["sha"] != digest
                or result["words"] != len(ref)
                or result["failed"] not in (0, 1)
            ):
                raise ValueError(f"Mismatched trial {key}")
            if result["failed"]:
                if result["output"]:
                    raise ValueError(f"Text on failed trial {key}")
            else:
                validate_timing(result)
            _, s, d, i = edit(ref, words(result["output"]))
            row.update(
                {
                    side + "_failed": result["failed"],
                    side + "_sub": s,
                    side + "_del": d,
                    side + "_ins": i,
                }
            )
        if group == "fresh":
            row["sha"] = digest
        row["changed"] = int(words(a["output"]) != words(b["output"]))
        row["checks"] = b.get("ending_checks", 0)
        row["confirmed"] = b.get("confirmed_endings", 0)
        row["quality_checks"] = b.get("quality_checks", 0)
        row["recoveries"] = b.get("confirmed_recoveries", 0)
        yield row


def summarize(rows):
    c = Counter()
    for r in rows:
        c["clips"] += 1
        n = int(r["words"])
        c["words"] += n
        errors = []
        for side in ("before", "after"):
            s, d, i, failed = [
                int(r[side + "_" + field]) for field in ("sub", "del", "ins", "failed")
            ]
            if (
                n <= 0
                or min(s, d, i) < 0
                or s + d > n
                or failed not in (0, 1)
                or (failed and (s, d, i) != (0, n, 0))
            ):
                raise ValueError(r["id"])
            errors.append(s + d + i)
            c[side + "_errors"] += s + d + i
            c[side + "_exact"] += s + d + i == 0
            c[side + "_failed"] += failed
        x, y = errors
        changed = int(r["changed"])
        if (
            not 0 <= int(r["confirmed"]) <= int(r["checks"])
            or not 0 <= int(r["recoveries"]) <= int(r["quality_checks"])
            or changed not in (0, 1)
            or (x != y and not changed)
            or (changed and int(r["before_failed"]) and int(r["after_failed"]))
        ):
            raise ValueError(r["id"])
        if not int(r["before_failed"]) and not int(r["after_failed"]):
            c["shared_clips"] += 1
            c["shared_words"] += n
            c["shared_before"] += x
            c["shared_after"] += y
        c["better"] += y < x
        c["worse"] += y > x
    return dict(c)


def write(rows, path):
    print(path, summarize(rows))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_words(exe, mode, key, label, path, row, expected):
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
            *schedule(mode),
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    raw = json.loads(p.stdout)
    result = measure(raw, words(label))
    stats = raw["timings"]
    windows = stats["windows"]
    if (
        windows["ending_checks"] != int(row["checks"])
        or windows["confirmed_endings"] != int(row["confirmed"])
        or windows["confirmed_recoveries"] != int(row["recoveries"])
        or windows["quality_checks"] != int(row["quality_checks"])
        or (windows["confirmed_recoveries"] and not stats["low_confidence_windows"])
        or stats["expanded_beam_size"] > (3 if mode == "auto" else int(mode))
        or ("searches" in row and windows["lexical_checks"] != int(row["searches"]))
        or ("revisions" in row and windows["lexical_revisions"] != int(row["revisions"]))
        or ("warned" in row and stats["low_confidence_windows"] != int(row["warned"]))
    ):
        raise ValueError(f"Unexpected recovery or beam limit for {key}")
    if words(result["text"]) != words(expected) or result["edits"] != sum(
        int(row["after_" + k]) for k in ("sub", "del", "ins")
    ):
        raise ValueError(f"Timed transcript changed for {key}")


if __name__ == "__main__":
    fresh = sys.argv[-1] == "--fresh"
    if len(sys.argv) != 5 + int(fresh):
        sys.exit("Usage: trials.py BEFORE AFTER AUDIO OUTPUT_DIR [--fresh]")
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL:
        sys.exit("Unexpected model")
    prev, current, audio, output = map(Path, sys.argv[1:5])
    output.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        rows = []
        for group in ("fresh",) if fresh else GROUPS:
            items = list(inputs(group, audio))
            old = list(run(prev, mode, items))
            new = list(run(current, mode, items))
            batch = list(paired(group, items, old, new))
            for (key, label, path, _), r, result in zip(items, batch, new, strict=True):
                if (r["changed"] or r["checks"] or r["quality_checks"]) and not r["after_failed"]:
                    check_words(current, mode, key, label, path, r, result["output"])
            rows.extend(batch)
        write(rows, output / (("fresh-" if fresh else "") + mode + ".csv"))
